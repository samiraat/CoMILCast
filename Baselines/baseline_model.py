"""
Paper: Experimental Evaluation > Baselines.  All learned baselines share the
splits, baked targets, softmax (simplex) output and KL objective of the
CoMILCast models (`loss.loss_type: kl`), so the rows differ only in the
sequence model, and all read ONLY the composition history (no imagery).

  LSTMIceForecast      LSTM (Hochreiter & Schmidhuber 1997)  — family (3)
  DLinearIceForecast   DLinear (Zeng et al. 2023)            — family (3)
  PatchTSTIceForecast  PatchTST (Nie et al. 2023)            — family (3), revin=false
  DeepARIceForecast    DeepAR (Salinas et al. 2020), Dirichlet head trained by NLL
  DUETIceForecast      DUET (Qiu et al. 2025)                — family (3), revin=false
  Parameter count of the LSTM row: 0.28 M (Supplementary App. B, Table 7).
  (The "Loss: MSE" note below is the generic regression option; the paper uses KL.)

baseline_model.py  —  Sea Ice Forecast Baseline
=================================================
LSTM temporal model operating on per-region ice-class label sequences.

Two prediction modes (set via config prediction_mode):

  'regression'  : predict 7 continuous proportions (how much of each ice type)
                  Output head → softmax → values in [0,1] that sum to 1
                  Loss: MSE   Metrics: MAE, RMSE, R²

  'multilabel'  : predict presence/absence of each ice type  (0 or 1 per class)
                  Output head → raw logits  (sigmoid applied outside in loss/metrics)
                  Loss: Binary cross-entropy   Metrics: F1, Precision, Recall

Interface:
  forward(x, lengths) → {'pred': (B, NUM_CLASSES)}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 7   # must match baseline_data.py


class LSTMIceForecast(nn.Module):
    """
    Stacked LSTM for sea-ice forecasting.

    Architecture:
      1. Linear input projection  (NUM_CLASSES → embed_dim)
      2. Stacked LSTM             (processes sequence step-by-step)
      3. Output head              (embed_dim → NUM_CLASSES)
         - regression  → softmax activation  (proportions summing to 1)
         - multilabel  → raw logits          (BCE loss handles sigmoid)
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        embed_dim:       int   = 64,
        num_layers:      int   = 2,
        dropout:         float = 0.1,
        prediction_mode: str   = 'regression',
    ):
        super().__init__()
        self.prediction_mode = prediction_mode

        self.input_proj = nn.Sequential(
            nn.Linear(num_classes, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = embed_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> dict:
        """
        x       : (B, T, NUM_CLASSES)  padded input sequences
        lengths : (B,)                            actual sequence lengths

        Returns
        -------
        {'pred': (B, NUM_CLASSES)}
          regression : sigmoid-activated fractions in [0, 1]
          multilabel : raw logits (apply sigmoid externally for metrics)
        """
        emb    = self.input_proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)

        h_last = h_n[-1]           # (B, embed_dim)
        logits = self.head(h_last) # (B, NUM_CLASSES)

        if self.prediction_mode == 'regression':
            # Proportion forecasting: softmax gives a valid simplex
            # (all classes in [0,1] AND summing to 1) — matches the
            # concentration targets, which also sum to 1.
            pred = torch.softmax(logits, dim=-1)
        else:
            pred = logits                  # raw logits for BCE

        return {'pred': pred}


def _right_align(x: torch.Tensor, lengths: torch.Tensor,
                 seq_len: int) -> torch.Tensor:
    """(B, T_pad, C) left-aligned zero-padded → (B, seq_len, C) right-aligned.

    Takes each sample's last min(L, seq_len) observed steps and left-pads by
    replicating its earliest observed step (edge padding) — so no zero frames
    reach the fixed-window models (DLinear, PatchTST).
    """
    B, _, C = x.shape
    out = x.new_empty(B, seq_len, C)
    for i in range(B):
        L   = min(int(lengths[i]), seq_len)
        obs = x[i, int(lengths[i]) - L:int(lengths[i])]      # last L observed steps
        if L < seq_len:
            obs = torch.cat([obs[:1].repeat(seq_len - L, 1), obs], dim=0)
        out[i] = obs
    return out


class _MovingAvg(nn.Module):
    """Moving average with edge replication — the trend extractor of DLinear."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        pad_front = (self.kernel_size - 1) // 2
        pad_end   = self.kernel_size - 1 - pad_front
        front = x[:, :1, :].repeat(1, pad_front, 1)
        end   = x[:, -1:, :].repeat(1, pad_end, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinearIceForecast(nn.Module):
    """
    DLinear benchmark baseline (Zeng et al., "Are Transformers Effective for
    Time Series Forecasting?", AAAI 2023) adapted to the compositional task.

    Canonical DLinear: decompose the input series into trend (moving average)
    and seasonal (residual) parts, forecast each with ONE per-channel linear
    layer over the time axis, and sum. The only departure from the reference
    implementation is the task-required output map — softmax onto the simplex
    in regression mode, identical to the LSTM baseline's head — so the two
    neural rows differ only in the sequence model, not the output space.

    Variable-length handling: inputs arrive left-aligned and zero-padded
    (collate_label_sequences); each sample's observed steps are right-aligned
    into a fixed seq_len window, left-padded by replicating its earliest
    observed step (edge padding — no zero frames enter the linear layers).
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        seq_len:         int   = 3,
        kernel_size:     int   = 3,
        individual:      bool  = True,
        prediction_mode: str   = 'regression',
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.seq_len         = seq_len
        self.individual      = individual
        self.num_classes     = num_classes
        self.decomp          = _MovingAvg(min(kernel_size, seq_len))

        if individual:
            self.linear_seasonal = nn.ModuleList(
                nn.Linear(seq_len, 1) for _ in range(num_classes))
            self.linear_trend = nn.ModuleList(
                nn.Linear(seq_len, 1) for _ in range(num_classes))
        else:
            self.linear_seasonal = nn.Linear(seq_len, 1)
            self.linear_trend    = nn.Linear(seq_len, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> dict:
        x = _right_align(x, lengths, self.seq_len)   # (B, seq_len, C)
        trend    = self.decomp(x)
        seasonal = x - trend

        seasonal = seasonal.permute(0, 2, 1)         # (B, C, seq_len)
        trend    = trend.permute(0, 2, 1)
        if self.individual:
            out = torch.stack(
                [self.linear_seasonal[c](seasonal[:, c]) +
                 self.linear_trend[c](trend[:, c])
                 for c in range(self.num_classes)], dim=1)   # (B, C, 1)
            logits = out.squeeze(-1)
        else:
            logits = (self.linear_seasonal(seasonal) +
                      self.linear_trend(trend)).squeeze(-1)  # (B, C)

        if self.prediction_mode == 'regression':
            pred = torch.softmax(logits, dim=-1)
        else:
            pred = logits
        return {'pred': pred}


class PatchTSTIceForecast(nn.Module):
    """
    PatchTST benchmark baseline (Nie et al., "A Time Series is Worth 64 Words",
    ICLR 2023; a top performer in the TFB benchmark, PVLDB 2024) adapted to
    the compositional task.

    Canonical PatchTST kept intact: channel-independence (one shared backbone
    applied to every class series separately), patching of the input series,
    linear patch embedding + learned positional encoding, vanilla transformer
    encoder, and a flatten head per channel. Departures, forced by the task:

      * seq_len is tiny (history 3 charts vs the canonical 96/336 steps), so
        the default patching is patch_len=2, stride=1 → 2 patch tokens.
      * RevIN is norm-only (optional, instance-norm on the input): the output
        passes through softmax onto the simplex — identical to the LSTM and
        DLinear rows — so the canonical de-normalisation step cannot apply.

    Same splits, baked targets, KL loss, and output head as the other neural
    rows: only the sequence model differs.
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        seq_len:         int   = 3,
        patch_len:       int   = 2,
        stride:          int   = 1,
        d_model:         int   = 64,
        nhead:           int   = 4,
        num_layers:      int   = 2,
        dropout:         float = 0.1,
        revin:           bool  = True,
        prediction_mode: str   = 'regression',
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.seq_len         = seq_len
        self.num_classes     = num_classes
        self.revin           = revin
        patch_len            = min(patch_len, seq_len)
        stride               = max(1, min(stride, patch_len))
        self.patch_len       = patch_len
        self.stride          = stride
        self.num_patches     = (seq_len - patch_len) // stride + 1

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed   = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout     = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = d_model * 4,
            dropout         = dropout,
            activation      = 'gelu',
            batch_first     = True,
            norm_first      = True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.head = nn.Linear(self.num_patches * d_model, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> dict:
        x = _right_align(x, lengths, self.seq_len)   # (B, seq_len, C)
        B, L, C = x.shape

        # Channel-independence: each class series is its own instance.
        x = x.permute(0, 2, 1).reshape(B * C, L)     # (B·C, seq_len)
        if self.revin:                               # norm-only instance norm
            mu  = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True) + 1e-5
            x   = (x - mu) / std

        # Patching: (B·C, num_patches, patch_len)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        tok = self.dropout(self.patch_embed(patches) + self.pos_embed)
        tok = self.encoder(tok)                      # (B·C, num_patches, d_model)

        logits = self.head(tok.flatten(1))           # (B·C, 1)
        logits = logits.view(B, C)

        if self.prediction_mode == 'regression':
            pred = torch.softmax(logits, dim=-1)
        else:
            pred = logits
        return {'pred': pred}


class DUETIceForecast(nn.Module):
    """
    DUET benchmark baseline (Qiu et al., "DUET: Dual Clustering Enhanced
    Multivariate Time Series Forecasting", KDD 2025) — the leading method on
    the OpenTS-Bench / TFB live leaderboard (PVLDB 2024 benchmark suite, same
    research group) — adapted to the compositional task.

    DUET's dual-clustering essence kept intact:

      * Temporal Clustering Module (TCM): a noisy top-k Mixture-of-Experts —
        each expert a decomposition Linear Pattern Extractor (moving-average
        trend + seasonal linear maps, DLinear-style) applied channel-
        independently; a router soft-clusters each series onto its k most
        suitable experts, with the standard importance (load-balancing) aux
        loss added to the training objective.
      * Channel Clustering Module (CCM): channel attention whose scores are
        gated by a learned frequency-domain similarity mask (rFFT amplitude
        spectra → learned metric → sigmoid mask), so each ice class attends
        only to spectrally correlated classes.

    Task-forced departures (same policy as the PatchTST row): seq_len is 3
    (vs the canonical 96+), so expert windows and the rFFT spectra (2 bins)
    are coarse; instance norm is norm-only; the output is softmax onto the
    simplex — identical head/loss to the other point rows.
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        seq_len:         int   = 3,
        d_model:         int   = 64,
        n_experts:       int   = 4,
        topk:            int   = 2,
        kernel_size:     int   = 3,
        dropout:         float = 0.1,
        revin:           bool  = True,
        aux_weight:      float = 0.01,
        prediction_mode: str   = 'regression',
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.seq_len         = seq_len
        self.num_classes     = num_classes
        self.n_experts       = n_experts
        self.topk            = max(1, min(topk, n_experts))
        self.revin           = revin
        self.aux_weight      = aux_weight

        # ── TCM: K decomposition-linear experts + noisy top-k router ──
        self.decomp = _MovingAvg(min(kernel_size, seq_len))
        self.expert_seasonal = nn.ModuleList(
            nn.Linear(seq_len, d_model) for _ in range(n_experts))
        self.expert_trend = nn.ModuleList(
            nn.Linear(seq_len, d_model) for _ in range(n_experts))
        self.router     = nn.Linear(seq_len, n_experts)
        self.router_noise = nn.Linear(seq_len, n_experts)

        # ── CCM: frequency-similarity-masked channel attention ──
        n_freq = seq_len // 2 + 1                      # rFFT bins
        self.freq_metric = nn.Linear(n_freq, d_model // 2)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.dropout   = nn.Dropout(dropout)

        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> dict:
        x = _right_align(x, lengths, self.seq_len)     # (B, L, C)
        B, L, C = x.shape
        series = x.permute(0, 2, 1).reshape(B * C, L)  # channel-independent

        if self.revin:                                 # norm-only instance norm
            mu  = series.mean(dim=-1, keepdim=True)
            std = series.std(dim=-1, keepdim=True) + 1e-5
            series = (series - mu) / std

        # ── TCM: noisy top-k gating over the experts ──
        clean = self.router(series)                                # (B·C, K)
        if self.training:
            noise = torch.randn_like(clean) * F.softplus(self.router_noise(series))
            logits = clean + noise
        else:
            logits = clean
        top_val, top_idx = logits.topk(self.topk, dim=-1)
        gates = torch.zeros_like(logits).scatter(
            -1, top_idx, torch.softmax(top_val, dim=-1))           # sparse gates

        trend    = self.decomp(series.unsqueeze(-1)).squeeze(-1)   # (B·C, L)
        seasonal = series - trend
        expert_out = torch.stack(
            [self.expert_seasonal[e](seasonal) + self.expert_trend[e](trend)
             for e in range(self.n_experts)], dim=1)               # (B·C, K, d)
        h = (gates.unsqueeze(-1) * expert_out).sum(dim=1)          # (B·C, d)
        h = h.view(B, C, -1)

        # Load-balancing aux loss (importance CV², Shazeer et al.).
        importance = torch.softmax(clean, dim=-1).sum(dim=0)       # (K,)
        aux = importance.var(unbiased=False) / (importance.mean() ** 2 + 1e-8)

        # ── CCM: channel attention gated by frequency similarity ──
        spec = torch.fft.rfft(x.permute(0, 2, 1), dim=-1).abs()    # (B, C, n_freq)
        f    = F.normalize(self.freq_metric(spec), dim=-1)         # (B, C, d/2)
        mask = torch.sigmoid(f @ f.transpose(1, 2) * 5.0)          # (B, C, C)

        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        scores  = q @ k.transpose(1, 2) / (q.shape[-1] ** 0.5)
        scores  = scores + (mask + 1e-6).log()                     # soft cluster gate
        h = self.attn_norm(h + self.dropout(torch.softmax(scores, -1) @ v))

        logits_out = self.head(h).squeeze(-1)                      # (B, C)

        if self.prediction_mode == 'regression':
            pred = torch.softmax(logits_out, dim=-1)
        else:
            pred = logits_out
        return {'pred': pred, 'aux_loss': self.aux_weight * aux}


class DeepARIceForecast(nn.Module):
    """
    DeepAR benchmark baseline (Salinas et al., Int. J. Forecasting 2020) —
    the representative PROBABILISTIC forecaster of the ProbTS benchmark
    (NeurIPS 2024 Datasets & Benchmarks, Microsoft) — adapted to the
    compositional task.

    DeepAR's essence kept intact: an autoregressive LSTM encoder over the
    observed history whose output parameterises a full predictive
    DISTRIBUTION, trained by negative log-likelihood (not a point loss).
    Task adaptations:

      * Observation model = Dirichlet (canonical DeepAR uses Gaussian/StudentT
        per dimension; the targets here live on the simplex, so the Dirichlet
        is the natural likelihood — same choice as dirichlet_compositional_TS).
        Targets are smoothed to the simplex interior (boundary_eps) exactly as
        in that folder, since 0-proportions have zero density under α<1.
      * The pipeline's targets are single baked steps at horizon h, so the
        multi-step ancestral-sampling rollout reduces to a one-shot
        distribution head over the target step.

    Point prediction reported to the shared metrics = the Dirichlet mean
    α/α₀ (a valid simplex vector), so MAE/JSD/… stay comparable with the
    LSTM / DLinear / PatchTST rows; only the training objective differs
    (NLL vs KL) — which is precisely the point/probabilistic axis ProbTS
    benchmarks. Model selection (val loss) is therefore val NLL.

    In 'multilabel' (presence) mode there is no simplex likelihood; the model
    degrades to the plain logit head + BCE like the other rows.
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        embed_dim:       int   = 64,
        num_layers:      int   = 2,
        dropout:         float = 0.1,
        boundary_eps:    float = 1e-3,
        prediction_mode: str   = 'regression',
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.boundary_eps    = boundary_eps
        self.num_classes     = num_classes

        self.input_proj = nn.Sequential(
            nn.Linear(num_classes, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = embed_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> dict:
        emb    = self.input_proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        raw = self.head(h_n[-1])                     # (B, C)

        if self.prediction_mode != 'regression':
            return {'pred': raw}                     # logits for BCE

        alpha = F.softplus(raw) + 1e-3               # Dirichlet concentrations
        pred  = alpha / alpha.sum(dim=-1, keepdim=True)   # predictive mean
        return {'pred': pred, 'alpha': alpha}

    def nll(self, out: dict, target: torch.Tensor) -> torch.Tensor:
        """Dirichlet negative log-likelihood — the DeepAR training objective.

        Targets are pulled to the simplex interior (y·(1−C·ε)+ε) so the 63%
        structural-zero classes have finite density; same smoothing as
        dirichlet_compositional_TS (boundary_eps convention).
        """
        eps = self.boundary_eps
        y   = target.clamp_min(0.0)
        y   = y / y.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        y   = y * (1.0 - self.num_classes * eps) + eps
        return -torch.distributions.Dirichlet(out['alpha']).log_prob(y).mean()


def build_baseline_model(config: dict,
                         label_mode: str = None) -> nn.Module:
    """
    Build the neural baseline from config.

    arch       : 'lstm' (default) | 'dlinear' (AAAI 2023) |
                 'patchtst' (ICLR 2023) | 'deepar' (ProbTS probabilistic row)
    label_mode : 'presence'      →  multilabel (BCE loss, logit head)
                 'concentration' →  regression (MSE loss, sigmoid head)
    """
    lm   = label_mode or config.get('label_mode', 'presence')
    mode = 'multilabel' if lm == 'presence' else 'regression'
    arch = str(config.get('arch', 'lstm')).lower()

    if arch == 'duet':
        seq_len = int(config.get('history_len', 3))
        model = DUETIceForecast(
            num_classes     = NUM_CLASSES,
            seq_len         = seq_len,
            d_model         = int(config.get('duet_d_model',
                                             config.get('embed_dim', 64))),
            n_experts       = int(config.get('duet_n_experts', 4)),
            topk            = int(config.get('duet_topk', 2)),
            kernel_size     = int(config.get('duet_kernel', 3)),
            dropout         = float(config.get('dropout', 0.1)),
            revin           = bool(config.get('duet_revin', True)),
            aux_weight      = float(config.get('duet_aux_weight', 0.01)),
            prediction_mode = mode,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Built DUET baseline  "
              f"(label_mode={lm}, task={mode}, seq_len={seq_len}, "
              f"experts={model.n_experts}, topk={model.topk}, "
              f"revin={model.revin}, aux_w={model.aux_weight}, "
              f"params={n_params:,})")
        return model

    if arch == 'deepar':
        embed_dim  = int(config.get('embed_dim',  64))
        num_layers = int(config.get('num_layers',  2))
        model = DeepARIceForecast(
            num_classes     = NUM_CLASSES,
            embed_dim       = embed_dim,
            num_layers      = num_layers,
            dropout         = float(config.get('dropout', 0.1)),
            boundary_eps    = float(config.get('deepar_boundary_eps', 1e-3)),
            prediction_mode = mode,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Built DeepAR baseline  "
              f"(label_mode={lm}, task={mode}, likelihood=dirichlet, "
              f"embed_dim={embed_dim}, layers={num_layers}, "
              f"boundary_eps={model.boundary_eps}, params={n_params:,})")
        return model

    if arch == 'patchtst':
        seq_len   = int(config.get('history_len', 3))
        patch_len = int(config.get('patchtst_patch_len', 2))
        stride    = int(config.get('patchtst_stride', 1))
        d_model   = int(config.get('patchtst_d_model',
                                   config.get('embed_dim', 64)))
        model = PatchTSTIceForecast(
            num_classes     = NUM_CLASSES,
            seq_len         = seq_len,
            patch_len       = patch_len,
            stride          = stride,
            d_model         = d_model,
            nhead           = int(config.get('patchtst_nhead', 4)),
            num_layers      = int(config.get('num_layers', 2)),
            dropout         = float(config.get('dropout', 0.1)),
            revin           = bool(config.get('patchtst_revin', True)),
            prediction_mode = mode,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Built PatchTST baseline  "
              f"(label_mode={lm}, task={mode}, seq_len={seq_len}, "
              f"patch_len={model.patch_len}, stride={model.stride}, "
              f"patches={model.num_patches}, d_model={d_model}, "
              f"layers={config.get('num_layers', 2)}, "
              f"revin={model.revin}, params={n_params:,})")
        return model

    if arch == 'dlinear':
        seq_len = int(config.get('history_len', 3))
        kernel  = int(config.get('dlinear_kernel', 3))
        indiv   = bool(config.get('dlinear_individual', True))
        model = DLinearIceForecast(
            num_classes     = NUM_CLASSES,
            seq_len         = seq_len,
            kernel_size     = kernel,
            individual      = indiv,
            prediction_mode = mode,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Built DLinear baseline  "
              f"(label_mode={lm}, task={mode}, seq_len={seq_len}, "
              f"kernel={min(kernel, seq_len)}, individual={indiv}, "
              f"params={n_params:,})")
        return model

    embed_dim  = config.get('embed_dim',  64)
    num_layers = config.get('num_layers',  2)
    dropout    = config.get('dropout',   0.1)

    model = LSTMIceForecast(
        num_classes     = NUM_CLASSES,
        embed_dim       = embed_dim,
        num_layers      = num_layers,
        dropout         = dropout,
        prediction_mode = mode,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Built LSTM baseline  "
          f"(label_mode={lm}, task={mode}, "
          f"embed_dim={embed_dim}, layers={num_layers}, "
          f"params={n_params:,})")
    return model