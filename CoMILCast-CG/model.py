"""
model.py — CoMILCast-CG (class-gated bag-level forecaster)
===========================================================

Paper references (section titles of the main paper / supplementary appendix):

  * Methodology › "CoMILCast-CG: Bag-Level Forecasting with Class-Gated
    Attention"  — the model as a whole (Figure 2; detailed Figure in App. I).
  * Supplementary App. C, Algorithm 1 — the forward pass.  Every line of the
    algorithm is anchored below with a `# [Alg. 1, line N]` comment.
  * Supplementary App. B, Table 5 — the hyper-parameters (adapter 512, D=128,
    attention hidden 128, 2-layer LSTM, dropout 0.1).

Classes that implement the paper model (`mil_mode: flat`):

    FeatureHead           g_theta, the trainable 2-layer MLP adapter
    ClassGatedAttention   class-specific gated-attention MIL pooling
    LabelHistoryEncoder   MLP_lbl + LayerNorm over the past compositions
    PerClassTemporal      one LSTM shared across the K class channels
    PerClassHead          Head_k, one logit per class
    FlatMILForecastV2     the full CoMILCast-CG forward pass

Everything else in this file (Mean/TopK aggregators, the transformer temporal
encoder, Hierarchical/SpatioTemporal variants, TrainableBackbone, the instance
classifier and the presence head) is an optional variant kept so that every
config key still resolves; none of it is used by the configurations reported
in the paper.

────────────────────────────────────────────────────────────────────────────
Map to Algorithm 1 (CoMILCast-CG forward pass)
────────────────────────────────────────────────────────────────────────────
  REQUIRE X_{t-L+1:t}, pi_{t-L+1:t}   FlatMILForecastV2.forward(features_list,
                                        ..., label_hist=...)
  line 1   for tau = t-L+1 to t       the `for t in range(lengths[b])` loop
  line 2   h_{tau,i} = g_theta(...)   FeatureHead  (g_backbone is frozen and
                                        precomputed by precompute_features.py)
  line 3   for class k = 1 to K       the `for c in range(self.n_classes)` loop
  line 4   a^{(k)}_{tau,i} = softmax  ClassGatedAttention.forward
  line 5   z^{(k)}_tau = sum_i a h    ClassGatedAttention.forward
  line 7   l^{(k)} = LN(MLP_lbl(pi))  LabelHistoryEncoder
  line 8   z~ = z + l                 _apply_label_history
  line 10  r^{(k)} = LSTM(z~)         PerClassTemporal  (one shared LSTM,
                                        applied per class by reshape)
  line 11  s^{(k)} = Head_k(r^{(k)})  PerClassHead  (self.prop_head)
  line 13  pi_hat = softmax(s)        _MILBaseV2._temporal_and_heads

Notation: the paper's K classes are `n_classes` (=7), its D is `embed_dim`,
and i indexes the instances (64x64 SAR patches) of one bag state X_tau.
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


N_LABEL_DIMS = 7
# Pooled feature dim per backbone (precomputed mode). Covers the ImageNet
# resnets plus the SAR patch-classifier encoders this folder swaps in
# (precompute_features.py). model.feat_dim in the YAML overrides this.
FEAT_DIMS = {
    'resnet50': 2048, 'resnet18': 512, 'custom': 2048,
    'resnet101': 2048, 'resnet152': 2048,
    'efficientnet_v2_s': 1280, 'efficientnet_b0': 1280,
    'efficientnet_b2': 1408, 'efficientnet_b4': 1792,
    'densenet121': 1024, 'convnext_small': 768, 'swin_t': 768,
}


# ═════════════════════════════════════════════════════════════════════════════
# Inlined V1 building blocks
# ═════════════════════════════════════════════════════════════════════════════

class MeanAggregator(nn.Module):
    def forward(self, h, mask=None):
        if mask is not None:
            h = h * mask.unsqueeze(-1)
            bag = h.sum(1) / mask.float().sum(1, keepdim=True).clamp(min=1)
        else:
            bag = h.mean(1)
        return torch.nan_to_num(bag, nan=0.), \
               torch.ones(h.shape[0], h.shape[1], device=h.device) / h.shape[1]


class TopKAggregator(nn.Module):
    def __init__(self, d: int, k: int = 10):
        super().__init__()
        self.k = k
        self.scorer = nn.Linear(d, 1)

    def forward(self, h, mask=None):
        B, N, D = h.shape
        sc = self.scorer(h).squeeze(-1)
        if mask is not None:
            sc = sc.masked_fill(~mask, float('-inf'))
        k = min(self.k, N)
        tv, ti = sc.topk(k, dim=1)
        tw = torch.nan_to_num(F.softmax(tv, dim=1), nan=1./k)
        attn = torch.zeros(B, N, device=h.device)
        attn.scatter_(1, ti, tw)
        sel = h.gather(1, ti.unsqueeze(-1).expand(-1, -1, D))
        return torch.nan_to_num((tw.unsqueeze(-1)*sel).sum(1), nan=0.), attn


class AttentionAggregator(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        hd = max(d // 2, 32)
        self.V = nn.Linear(d, hd); self.U = nn.Linear(d, hd)
        self.w = nn.Linear(hd, 1)

    def forward(self, h, mask=None):
        A = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))
        A = self.w(A).squeeze(-1)
        if mask is not None:
            A = A.masked_fill(~mask, float('-inf'))
        attn = torch.nan_to_num(F.softmax(A, dim=1), nan=0.)
        return torch.nan_to_num((attn.unsqueeze(-1)*h).sum(1), nan=0.), attn


def build_aggregator(t, d, k=10):
    if t == 'mean':        return MeanAggregator()
    elif t == 'topk':      return TopKAggregator(d, k)
    elif t == 'attention': return AttentionAggregator(d)
    raise ValueError(f"Unknown aggregator '{t}'.")


class TimeDeltaPE(nn.Module):
    def __init__(self, d, dropout=0.1, max_days=365.):
        super().__init__()
        self.dropout  = nn.Dropout(dropout)
        self.max_days = max_days
        self.scale    = nn.Parameter(torch.ones(1))

    def forward(self, x, deltas=None):
        B, T, D = x.shape
        if deltas is None:
            deltas = torch.arange(T, device=x.device, dtype=torch.float32
                                  ).unsqueeze(0).expand(B, -1)
        t   = (deltas / self.max_days).unsqueeze(-1)
        div = torch.exp(torch.arange(0, D, 2, device=x.device,
                                     dtype=torch.float32) * (-math.log(10000.) / D))
        pe              = torch.zeros(B, T, D, device=x.device)
        pe[:, :, 0::2] = torch.sin(t * div)
        pe[:, :, 1::2] = torch.cos(t * div[:D // 2])
        return self.dropout(x + self.scale * pe)


class Time2VecPE(nn.Module):
    """Learnable time encoding (PAPER ablation for irregular spacing).

    Drop-in replacement for TimeDeltaPE with the same (x, deltas) -> x+enc
    signature.  Time2Vec (Kazemi et al. 2019): one LINEAR term + (D-1) learnable
    periodic terms with learnable frequencies ω and phases φ:
        t2v(τ)[0] = ω0·τ + φ0
        t2v(τ)[i] = sin(ωi·τ + φi),  i ≥ 1
    Unlike TimeDeltaPE's fixed geometric frequencies, ω/φ are learned, so the
    model can fit the chart cadence rather than assume it.  Zero-scaled at init
    (scale=0) so it starts as a no-op and can't destabilise training."""
    def __init__(self, d, dropout=0.1, max_days=365.):
        super().__init__()
        self.dropout  = nn.Dropout(dropout)
        self.max_days = max_days
        self.w  = nn.Parameter(torch.randn(d) * 0.01)
        self.b  = nn.Parameter(torch.zeros(d))
        self.scale = nn.Parameter(torch.zeros(1))   # start as identity

    def forward(self, x, deltas=None):
        B, T, D = x.shape
        if deltas is None:
            deltas = torch.arange(T, device=x.device, dtype=torch.float32
                                  ).unsqueeze(0).expand(B, -1)
        t   = (deltas / self.max_days).unsqueeze(-1)          # (B, T, 1)
        lin = self.w * t + self.b                             # (B, T, D)
        enc = lin.clone()
        enc[..., 1:] = torch.sin(lin[..., 1:])
        return self.dropout(x + self.scale * enc)


# Module-level switch set by build_model_v2 from `model.temporal.time_encoding`.
_TIME_ENCODING = 'sinusoid'   # 'sinusoid' (TimeDeltaPE) | 'time2vec' (Time2VecPE)


def build_time_pe(d, drop):
    if _TIME_ENCODING == 'time2vec':
        return Time2VecPE(d, drop)
    return TimeDeltaPE(d, drop)


class TemporalTransformer(nn.Module):
    def __init__(self, d, nhead, nl, drop):
        super().__init__()
        self.pe  = build_time_pe(d, drop)
        layer    = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=d*4,
            dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=nl)

    def forward(self, seq, pad_mask, deltas, lengths=None):
        x = self.pe(seq, deltas)
        x = self.enc(x, src_key_padding_mask=pad_mask)
        if pad_mask is not None:
            valid    = ~pad_mask
            last_idx = (valid.cumsum(1) * valid).argmax(1)
            return x[torch.arange(x.size(0)), last_idx]
        return x[:, -1]


class TemporalLSTM(nn.Module):
    def __init__(self, d, nl, drop):
        super().__init__()
        self.lstm = nn.LSTM(d, d*2, num_layers=nl, batch_first=True,
                            dropout=drop if nl > 1 else 0.)
        self.proj = nn.Linear(d*2, d)

    def forward(self, seq, pad_mask, deltas, lengths=None):
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (h_n, _) = self.lstm(packed)
        else:
            _, (h_n, _) = self.lstm(seq)
        return self.proj(h_n[-1])


def build_temporal(t, d, nl, nh, drop):
    if t == 'transformer': return TemporalTransformer(d, nh, nl, drop)
    elif t == 'lstm':      return TemporalLSTM(d, nl, drop)
    raise ValueError(f"Unknown temporal type '{t}'.")


# ═════════════════════════════════════════════════════════════════════════════
# V2 architecture
# ═════════════════════════════════════════════════════════════════════════════

# ─── Diff 3 ─────────────────────────────────────────────────────────────────
class FeatureHead(nn.Module):
    """Trainable projection / adapter on top of (frozen) patch features.

    [Alg. 1, line 2]  h_{tau,i} = g_theta(g_backbone(x_{tau,i})).  This module
    is g_theta; g_backbone is the frozen EfficientNetV2-S patch classifier,
    whose 1280-d output (d_feat) is precomputed once by precompute_features.py and read
    from disk, so it never appears in the forward pass.


    Default (hidden_dim=None or n_layers<=1) reproduces the original single
    Linear→LayerNorm→GELU head, so trainable/cached_stem behaviour is
    unchanged.  In the frozen-backbone variant the backbone is precomputed and
    frozen, so this head is the ONLY thing that adapts the 2048-d ImageNet
    features to the SAR/sea-ice domain — give it depth via `model.adapter`
    (hidden_dim / num_layers / dropout) to recover most of what fine-tuning
    layer4 would have bought, at near-zero per-step cost."""
    def __init__(self, feat_dim: int, embed_dim: int, normalize: bool = False,
                 hidden_dim: int | None = None, n_layers: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.normalize = normalize
        if not hidden_dim or n_layers <= 1:
            # Original behaviour: single projection.
            self.net = nn.Sequential(
                nn.Linear(feat_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
            )
        else:
            # Deep MLP adapter: (n_layers-1) hidden blocks → embed projection.
            layers: list[nn.Module] = []
            d = feat_dim
            for _ in range(n_layers - 1):
                layers += [nn.Linear(d, hidden_dim),
                           nn.LayerNorm(hidden_dim),
                           nn.GELU(),
                           nn.Dropout(dropout)]
                d = hidden_dim
            layers += [nn.Linear(d, embed_dim),
                       nn.LayerNorm(embed_dim),
                       nn.GELU()]
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        if self.normalize:
            h = F.normalize(h, dim=-1)
        return h

    def encode_poly(self, feat_arr, device: torch.device) -> torch.Tensor:
        """Accepts both np.ndarray (precomputed mode) and torch.Tensor (raw mode)."""
        if isinstance(feat_arr, torch.Tensor):
            if feat_arr.shape[0] == 0:
                return torch.zeros(0, self.embed_dim, device=device)
            return self.forward(feat_arr.to(device))
        if feat_arr.shape[0] == 0:
            return torch.zeros(0, self.embed_dim, device=device)
        return self.forward(torch.from_numpy(feat_arr).to(device))


# ─── Diff 4a ────────────────────────────────────────────────────────────────
class ClassGatedAttention(nn.Module):
    """Per-class gated attention pool. Returns (B, C, D).

    [Alg. 1, lines 3-6]  One gated-attention head per ice class, so every class
    k pools the bag with its own weights: V_k, U_k and w_k below are the
    paper's V_k, U_k, w_k.  The bag index i of the algorithm is dim 1 of `h`."""
    def __init__(self, embed_dim: int, n_classes: int = 7, hidden: int = 128):
        super().__init__()
        self.n_classes = n_classes
        self.V = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.U = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.w = nn.ModuleList([nn.Linear(hidden, 1)         for _ in range(n_classes)])

    def forward(self, h, mask=None):
        outs, attns = [], []
        for c in range(self.n_classes):            # [Alg. 1, line 3] for class k = 1..K
            # [Alg. 1, line 4] a^{(k)}_{tau,i}
            #   = softmax_i[ w_k^T ( tanh(V_k h_{tau,i}) (*) sigmoid(U_k h_{tau,i}) ) ]
            A = torch.tanh(self.V[c](h)) * torch.sigmoid(self.U[c](h))
            A = self.w[c](A).squeeze(-1)
            if mask is not None:
                A = A.masked_fill(~mask, float('-inf'))   # padded bag slots score -inf
            a = torch.nan_to_num(F.softmax(A, dim=1), nan=0.)   # softmax over i
            # [Alg. 1, line 5] z^{(k)}_tau = sum_i a^{(k)}_{tau,i} h_{tau,i}
            outs.append((a.unsqueeze(-1) * h).sum(1))
            attns.append(a)
        return torch.stack(outs, dim=1), torch.stack(attns, dim=-1)


# ─── Diff 4b ────────────────────────────────────────────────────────────────
class InstanceClassifier(nn.Module):
    """Per-patch class logits → max-pool for MIL auxiliary supervision."""
    def __init__(self, embed_dim: int, n_classes: int = 7, dropout: float = 0.1):
        super().__init__()
        h = max(embed_dim // 2, 32)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, n_classes),
        )

    def forward(self, h):
        return self.net(h)


# ─── Diff 4c ────────────────────────────────────────────────────────────────
class PerClassTemporal(nn.Module):
    """Shared temporal encoder applied per-class via (B*C, T, D) reshape.

    [Alg. 1, line 10]  r^{(k)} = LSTM(z~^{(k)}_{t-L+1:t}) for all k.  "One LSTM
    shared across classes" is implemented by folding the class axis into the
    batch axis (B, T, C, D) -> (B*C, T, D), so the same weights process every
    class channel; the reshape back to (B, C, D) recovers r^{(k)}."""
    def __init__(self, embed_dim, n_classes, temporal_type='lstm',
                 num_layers=2, nhead=4, dropout=0.1):
        super().__init__()
        self.n_classes = n_classes
        self.temporal_type = temporal_type
        self.temporal = build_temporal(temporal_type, embed_dim,
                                       num_layers, nhead, dropout)
        # The LSTM path ignores `deltas`, so the chart spacing is invisible to it
        # unless we inject a time encoding here (PAPER irregular-time ablation).
        # The transformer path already applies TimeDeltaPE internally, so we only
        # add an external encoder for LSTM, and only when the ablation is on.
        self.time_pe = (build_time_pe(embed_dim, dropout)
                        if (temporal_type == 'lstm'
                            and _TIME_ENCODING in ('sinusoid', 'time2vec'))
                        else None)

    def forward(self, scene_emb_c, pad_mask, deltas, lengths_t):
        B, T, C, D = scene_emb_c.shape
        x  = scene_emb_c.permute(0, 2, 1, 3).reshape(B * C, T, D)
        pm = pad_mask.repeat_interleave(C, dim=0)
        dl = deltas.repeat_interleave(C, dim=0)
        ln = lengths_t.repeat_interleave(C, dim=0)
        if self.time_pe is not None:
            x = self.time_pe(x, dl)
        out = self.temporal(x, pm, dl, ln)
        return out.reshape(B, C, D)


# ─── Diff 4d ────────────────────────────────────────────────────────────────
class PerClassHead(nn.Module):
    """One MLP per class, each producing one logit. (B, C, D) → (B, C).

    [Alg. 1, line 11]  s^{(k)} = Head_k(r^{(k)}).  `self.heads[k]` is Head_k;
    the concatenated output is the logit vector (s^{(1)},...,s^{(K)}) that
    line 13 turns into the forecast composition."""
    def __init__(self, embed_dim: int, n_classes: int = 7, dropout: float = 0.1):
        super().__init__()
        h = max(embed_dim // 2, 32)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h, 1),
            ) for _ in range(n_classes)
        ])

    def forward(self, x):
        outs = [self.heads[c](x[:, c]) for c in range(len(self.heads))]
        return torch.cat(outs, dim=-1)


# ─── Label-as-history ────────────────────────────────────────────────────────
class LabelHistoryEncoder(nn.Module):
    """Embed the sequence of past OBSERVED scene compositions into the per-class
    scene-embedding space.

    Input  : label_hist (B, T, L)  — the egg-code composition of each INPUT
             chart (L = N_LABEL_DIMS = 7). The target chart is never included,
             so this is leakage-free: past compositions are known at inference.
    Output : (B, T, C, D) — added to (concat mode) or used in place of (only
             mode) the SAR-derived per-class scene embeddings, BEFORE the
             per-class temporal encoder, so the model forecasts from the known
             history of composition (autoregressive) as well as the imagery.

    A shared MLP maps the whole 7-d composition to C*D, so every class channel
    sees the full past mix rather than just its own share; the LayerNorm keeps
    the output scale comparable to the embeddings it is fused with.

    [Alg. 1, line 7]  [l^{(1)}_tau, ..., l^{(K)}_tau] = LN(MLP_lbl(pi_tau)).
    `self.net` is MLP_lbl (7 -> hidden -> C*D), the view splits the C*D output
    into the K per-class embeddings, and `self.norm` is the LN."""

    def __init__(self, n_classes: int, embed_dim: int, n_label_dims: int = 7,
                 hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(n_label_dims, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes * embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, label_hist: torch.Tensor) -> torch.Tensor:
        B, T, _ = label_hist.shape
        x = self.net(label_hist).view(B, T, self.n_classes, self.embed_dim)
        return self.norm(x)


def _labels_only(core: nn.Module) -> bool:
    """True when the core should ignore SAR and forecast from labels alone."""
    return (getattr(core, 'label_history_enabled', False)
            and getattr(core, 'label_history_mode', 'concat') == 'only')


def _apply_label_history(core: nn.Module, scene_emb_c: torch.Tensor,
                         label_hist: torch.Tensor | None) -> torch.Tensor:
    """Fuse past-composition history into the per-class scene embeddings.

    [Alg. 1, line 8]  z~^{(k)}_tau = z^{(k)}_tau + l^{(k)}_tau for all k — the
    `scene_emb_c + le` return below.  ('only' is the label-only ablation, which
    drops the SAR term z and is NOT the paper model.)

    No-op when label-history is disabled or no labels were supplied, so the
    forward stays identical to the SAR-only base in that case."""
    if not getattr(core, 'label_history_enabled', False):
        return scene_emb_c
    enc = getattr(core, 'label_encoder', None)
    if enc is None or label_hist is None:
        return scene_emb_c
    le = enc(label_hist.to(scene_emb_c.device))           # (B, T, C, D)
    if getattr(core, 'label_history_mode', 'concat') == 'only':
        return le
    return scene_emb_c + le


def attach_label_history(core: nn.Module, cfg: dict | None,
                         n_classes: int, embed_dim: int) -> None:
    """Configure a built core for label-as-history per the `label_history` cfg.

    Always sets the gating attributes (so the forwards' getattr defaults are
    explicit) and registers a LabelHistoryEncoder submodule when enabled."""
    cfg = cfg or {}
    core.label_history_enabled = bool(cfg.get('enabled', False))
    core.label_history_mode    = str(cfg.get('mode', 'concat')).lower()
    if core.label_history_mode not in ('concat', 'only'):
        raise ValueError(f"label_history.mode must be 'concat' or 'only', "
                         f"got '{core.label_history_mode}'")
    if core.label_history_enabled:
        core.label_encoder = LabelHistoryEncoder(
            n_classes=n_classes, embed_dim=embed_dim,
            n_label_dims=N_LABEL_DIMS,
            hidden=int(cfg.get('hidden_dim', 64)),
            dropout=float(cfg.get('dropout', 0.0)))
    else:
        core.label_encoder = None


# ─── Geo/time conditioning (PAPER ablation — opt-in, default OFF) ────────────
GEO_TIME_DIM = 5   # must match data.GEO_TIME_DIM


class GeoTimeConditioner(nn.Module):
    """Maps the fixed geo/time 5-vector → an additive per-class bias on the
    forecast representation.  The final layer is ZERO-initialised, so at the
    start of training the conditioner is exactly the identity (adds nothing) —
    the main-table model is bit-for-bit unchanged when this is off, and turning
    it on only *adds* signal the optimiser can choose to use."""
    def __init__(self, embed_dim: int, hidden: int = 64,
                 in_dim: int = GEO_TIME_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, seq_repr: torch.Tensor, geo_time: torch.Tensor
                ) -> torch.Tensor:
        # seq_repr (B, C, D) ; geo_time (B, in_dim) → bias (B, 1, D)
        bias = self.net(geo_time.to(seq_repr.dtype)).unsqueeze(1)
        return seq_repr + bias


def attach_geo_time(core: nn.Module, cfg: dict | None, embed_dim: int) -> None:
    """Register the geo/time conditioner per the `model.geo_time` cfg."""
    cfg = cfg or {}
    core.geo_time_enabled = bool(cfg.get('enabled', False))
    core.geo_time_cond = (GeoTimeConditioner(embed_dim,
                                             hidden=int(cfg.get('hidden_dim', 64)))
                          if core.geo_time_enabled else None)


# ─── Per-scene encoders ─────────────────────────────────────────────────────

def _is_nonempty(f):
    """Works for both np.ndarray and torch.Tensor."""
    return f.shape[0] > 0


def encode_scene_flat_v2(feat_head, class_attn, scene_feat_list, device):
    parts = [feat_head.encode_poly(f, device) for f in scene_feat_list
             if _is_nonempty(f)]
    if not parts:
        return (torch.zeros(class_attn.n_classes, feat_head.embed_dim, device=device),
                torch.zeros(0, feat_head.embed_dim, device=device))
    h = torch.cat(parts, dim=0)
    out, _ = class_attn(h.unsqueeze(0))
    return torch.nan_to_num(out.squeeze(0), nan=0.), h


def encode_scene_hier_v2(feat_head, patch_aggregator, class_attn,
                         scene_feat_list, device):
    D = feat_head.embed_dim
    poly_vecs, all_patches = [], []
    for f in scene_feat_list:
        if not _is_nonempty(f):
            continue
        emb = feat_head.encode_poly(f, device)
        all_patches.append(emb)
        v, _ = patch_aggregator(emb.unsqueeze(0))
        poly_vecs.append(v.squeeze(0))
    if not poly_vecs:
        return (torch.zeros(class_attn.n_classes, D, device=device),
                torch.zeros(0, D, device=device))
    polys = torch.stack(poly_vecs).unsqueeze(0)
    scene_c, _ = class_attn(polys)
    patch_emb = torch.cat(all_patches, dim=0)
    return torch.nan_to_num(scene_c.squeeze(0), nan=0.), patch_emb


# ─── Phase-I model classes (V2) ─────────────────────────────────────────────

class _MILBaseV2(nn.Module):
    """Shared logic for FlatMILForecastV2 and HierarchicalMILForecastV2."""

    def _build_shared(self, feat_dim, embed_dim, n_classes,
                      temporal_type, num_layers, nhead, dropout,
                      normalize_features, use_instance_classifier,
                      attn_hidden, label_mode):
        self.embed_dim     = embed_dim
        self.n_classes     = n_classes
        self.label_mode    = label_mode
        self.use_instance_classifier = use_instance_classifier

        self.feat_head  = FeatureHead(feat_dim, embed_dim, normalize=normalize_features)
        self.class_attn = ClassGatedAttention(embed_dim, n_classes, attn_hidden)
        self.temporal   = PerClassTemporal(embed_dim, n_classes,
                                           temporal_type, num_layers, nhead, dropout)

        self.pres_head = (PerClassHead(embed_dim, n_classes, dropout)
                          if label_mode in ('presence', 'both') else None)
        self.prop_head = (PerClassHead(embed_dim, n_classes, dropout)
                          if label_mode in ('proportion', 'both') else None)
        self.instance_clf = (InstanceClassifier(embed_dim, n_classes, dropout)
                             if use_instance_classifier else None)

    def _temporal_and_heads(self, scene_emb_c, lengths, deltas,
                            patch_emb_last_per_b, geo_time=None):
        dev = scene_emb_c.device
        B, T_max, C, D = scene_emb_c.shape

        scene_emb_c = torch.clamp(scene_emb_c, -10., 10.)
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=dev)
        pad_mask  = (torch.arange(T_max, device=dev).unsqueeze(0)
                     >= lengths_t.unsqueeze(1))

        # [Alg. 1, line 10] r^{(k)} = LSTM(z~^{(k)}_{t-L+1:t}) for all k
        seq_repr = self.temporal(scene_emb_c, pad_mask, deltas.to(dev), lengths_t)
        seq_repr = torch.nan_to_num(seq_repr, nan=0.)

        # Geo/time conditioning (opt-in; identity at init when off / first step).
        if getattr(self, 'geo_time_cond', None) is not None and geo_time is not None:
            seq_repr = self.geo_time_cond(seq_repr, geo_time.to(dev))

        out = {'scene_embeds': scene_emb_c}
        if self.pres_head is not None:
            # Auxiliary presence head — not part of Algorithm 1 and unused by
            # the paper models, which train the proportion objective only.
            out['presence_logits']   = self.pres_head(seq_repr)
        if self.prop_head is not None:
            # [Alg. 1, line 11] s^{(k)} = Head_k(r^{(k)}) for all k
            prop_logits = self.prop_head(seq_repr)
            out['proportion_logits'] = prop_logits
            # [Alg. 1, line 13] pi_hat_{t+h} = softmax(s^{(1)},...,s^{(K)})
            out['proportion']        = F.softmax(prop_logits, dim=-1)

        if self.instance_clf is not None:
            bag_logits_aux = torch.zeros(B, C, device=dev)
            for b, pe in enumerate(patch_emb_last_per_b):
                if pe is not None and pe.shape[0] > 0:
                    pl = self.instance_clf(pe)
                    bag_logits_aux[b] = pl.max(dim=0).values
            out['mil_aux_logits'] = bag_logits_aux

        return out


class FlatMILForecastV2(_MILBaseV2):
    """Flat MIL with class-specific gated attention.

    This is the paper's CoMILCast-CG (Algorithm 1).  Arguments map to the
    algorithm's REQUIRE line as:
        features_list  X_{t-L+1:t}  — per chart, the bag of patch features
                                      (nested list [batch][time] -> (N_i, d_feat))
        lengths        L            — history length actually present per sample
        label_hist     pi_{t-L+1:t} — past observed compositions, (B, T, 7)
        deltas                      — day gaps; consumed only by the transformer
                                      temporal encoder, not by the paper's LSTM
    and the returned dict's `proportion` key is the ENSURE line, pi_hat_{t+h}."""

    def __init__(self, feat_dim, embed_dim=128, n_classes=7,
                 temporal_type='lstm', num_layers=2, nhead=4, dropout=0.1,
                 normalize_features=False, use_instance_classifier=True,
                 attn_hidden=128, label_mode='both'):
        super().__init__()
        self._build_shared(feat_dim, embed_dim, n_classes,
                           temporal_type, num_layers, nhead, dropout,
                           normalize_features, use_instance_classifier,
                           attn_hidden, label_mode)

    def forward(self, features_list, lengths, deltas, n_polys=None,
                label_hist=None, geo_time=None):
        B, T_max = len(features_list), max(lengths)
        D, C, dev = self.embed_dim, self.n_classes, next(self.parameters()).device

        scene_emb_c = torch.zeros(B, T_max, C, D, device=dev)
        last_patch_per_b = [None] * B

        if not _labels_only(self):
            for b in range(B):
                # [Alg. 1, line 1] for tau = t-L+1 to t  (t here indexes the
                # history window, so t = 0 is chart tau = t-L+1)
                for t in range(lengths[b]):
                    # [Alg. 1, lines 2-6] encode every patch of chart tau with
                    # g_theta, then class-gated-pool the bag into z^{(k)}_tau
                    scene_c, patch_emb = encode_scene_flat_v2(
                        self.feat_head, self.class_attn,
                        features_list[b][t], dev)
                    scene_emb_c[b, t] = scene_c          # z^{(k)}_tau for all k
                    if t == lengths[b] - 1:
                        last_patch_per_b[b] = patch_emb

        # [Alg. 1, lines 7-8] add the per-class label-history embeddings:
        #   z~^{(k)}_tau = z^{(k)}_tau + l^{(k)}_tau
        scene_emb_c = _apply_label_history(self, scene_emb_c, label_hist)
        # [Alg. 1, lines 10-13] shared LSTM over tau, per-class heads, softmax
        return self._temporal_and_heads(scene_emb_c, lengths, deltas,
                                        last_patch_per_b, geo_time)


class HierarchicalMILForecastV2(_MILBaseV2):
    """Hierarchical MIL with class-specific attention at the poly→scene step."""

    def __init__(self, feat_dim, embed_dim=128, n_classes=7,
                 patch_agg='topk', topk=10,
                 temporal_type='lstm', num_layers=2, nhead=4, dropout=0.1,
                 normalize_features=False, use_instance_classifier=True,
                 attn_hidden=128, label_mode='both'):
        super().__init__()
        self._build_shared(feat_dim, embed_dim, n_classes,
                           temporal_type, num_layers, nhead, dropout,
                           normalize_features, use_instance_classifier,
                           attn_hidden, label_mode)
        self.patch_aggregator = build_aggregator(patch_agg, embed_dim, topk)

    def forward(self, features_list, lengths, deltas, n_polys=None,
                label_hist=None, geo_time=None):
        B, T_max = len(features_list), max(lengths)
        D, C, dev = self.embed_dim, self.n_classes, next(self.parameters()).device

        scene_emb_c = torch.zeros(B, T_max, C, D, device=dev)
        last_patch_per_b = [None] * B

        if not _labels_only(self):
            for b in range(B):
                for t in range(lengths[b]):
                    scene_c, patch_emb = encode_scene_hier_v2(
                        self.feat_head, self.patch_aggregator, self.class_attn,
                        features_list[b][t], dev)
                    scene_emb_c[b, t] = scene_c
                    if t == lengths[b] - 1:
                        last_patch_per_b[b] = patch_emb

        scene_emb_c = _apply_label_history(self, scene_emb_c, label_hist)
        return self._temporal_and_heads(scene_emb_c, lengths, deltas,
                                        last_patch_per_b, geo_time)


# ─── Phase-II V2 ────────────────────────────────────────────────────────────

class MultiClassSpatialTransformer(nn.Module):
    """Spatial Transformer with C learnable [CLS] tokens (one per class)."""
    def __init__(self, embed_dim: int, n_classes: int, nhead: int,
                 num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.n_classes = n_classes
        self.cls_tokens = nn.Parameter(torch.zeros(1, n_classes, embed_dim))
        nn.init.trunc_normal_(self.cls_tokens, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm    = nn.LayerNorm(embed_dim)

    def forward(self, patches, key_padding_mask=None):
        B = patches.shape[0]
        cls = self.cls_tokens.expand(B, -1, -1)
        x   = torch.cat([cls, patches], dim=1)
        if key_padding_mask is not None:
            cls_mask = torch.zeros(B, self.n_classes, dtype=torch.bool,
                                   device=patches.device)
            mask = torch.cat([cls_mask, key_padding_mask], dim=1)
        else:
            mask = None
        out = self.encoder(x, src_key_padding_mask=mask)
        return self.norm(out[:, :self.n_classes])


class SpatioTemporalMILForecastV2(nn.Module):
    """Phase-II V2: spatial Transformer with C class-specific CLS tokens."""

    def __init__(self,
                 feat_dim:           int,
                 embed_dim:          int   = 128,
                 n_classes:          int   = 7,
                 spatial_nhead:      int   = 4,
                 spatial_num_layers: int   = 2,
                 spatial_dropout:    float = 0.1,
                 spatial_max_patches:int   = 256,
                 temporal_type:      str   = 'lstm',
                 temporal_nhead:     int   = 4,
                 temporal_num_layers:int   = 2,
                 temporal_dropout:   float = 0.1,
                 normalize_features: bool  = False,
                 use_instance_classifier: bool = True,
                 label_mode:         str   = 'both'):
        super().__init__()
        self.embed_dim   = embed_dim
        self.n_classes   = n_classes
        self.label_mode  = label_mode
        self.max_patches = spatial_max_patches
        self.use_instance_classifier = use_instance_classifier

        self.feat_head = FeatureHead(feat_dim, embed_dim, normalize=normalize_features)
        self.scorer    = nn.Linear(embed_dim, 1)
        self.spatial   = MultiClassSpatialTransformer(
            embed_dim, n_classes, spatial_nhead, spatial_num_layers, spatial_dropout)
        self.temporal  = PerClassTemporal(embed_dim, n_classes, temporal_type,
                                          temporal_num_layers, temporal_nhead,
                                          temporal_dropout)
        self.pres_head = (PerClassHead(embed_dim, n_classes, temporal_dropout)
                          if label_mode in ('presence', 'both') else None)
        self.prop_head = (PerClassHead(embed_dim, n_classes, temporal_dropout)
                          if label_mode in ('proportion', 'both') else None)
        self.instance_clf = (InstanceClassifier(embed_dim, n_classes, temporal_dropout)
                             if use_instance_classifier else None)

    def _select_patches(self, h):
        if h.shape[0] <= self.max_patches:
            return h
        s = self.scorer(h).squeeze(-1)
        _, idx = s.topk(self.max_patches, dim=0)
        return h[idx]

    def _encode_scene(self, scene_feat_list, dev):
        D = self.embed_dim
        parts = [self.feat_head.encode_poly(f, dev) for f in scene_feat_list
                 if _is_nonempty(f)]
        if not parts:
            return (torch.zeros(self.n_classes, D, device=dev),
                    torch.zeros(0, D, device=dev))
        h_full = torch.cat(parts, dim=0)
        h_sel  = self._select_patches(h_full)
        out = self.spatial(h_sel.unsqueeze(0))
        return torch.nan_to_num(out.squeeze(0), nan=0.), h_full

    def forward(self, features_list, lengths, deltas, n_polys=None,
                label_hist=None, geo_time=None):
        B, T_max = len(features_list), max(lengths)
        D, C, dev = self.embed_dim, self.n_classes, next(self.parameters()).device

        scene_emb_c = torch.zeros(B, T_max, C, D, device=dev)
        last_patch_per_b = [None] * B

        if not _labels_only(self):
            for b in range(B):
                for t in range(lengths[b]):
                    scene_c, patch_emb = self._encode_scene(features_list[b][t], dev)
                    scene_emb_c[b, t] = scene_c
                    if t == lengths[b] - 1:
                        last_patch_per_b[b] = patch_emb

        scene_emb_c = _apply_label_history(self, scene_emb_c, label_hist)
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=dev)
        pad_mask  = (torch.arange(T_max, device=dev).unsqueeze(0)
                     >= lengths_t.unsqueeze(1))
        seq_repr  = self.temporal(scene_emb_c, pad_mask, deltas.to(dev), lengths_t)
        seq_repr  = torch.nan_to_num(seq_repr, nan=0.)
        if getattr(self, 'geo_time_cond', None) is not None and geo_time is not None:
            seq_repr = self.geo_time_cond(seq_repr, geo_time.to(dev))

        out = {'scene_embeds': scene_emb_c}
        if self.pres_head is not None:
            out['presence_logits']   = self.pres_head(seq_repr)
        if self.prop_head is not None:
            prop_logits = self.prop_head(seq_repr)
            out['proportion_logits'] = prop_logits
            out['proportion']        = F.softmax(prop_logits, dim=-1)

        if self.instance_clf is not None:
            bag_logits_aux = torch.zeros(B, C, device=dev)
            for b, pe in enumerate(last_patch_per_b):
                if pe is not None and pe.shape[0] > 0:
                    pl = self.instance_clf(pe)
                    bag_logits_aux[b] = pl.max(dim=0).values
            out['mil_aux_logits'] = bag_logits_aux

        return out


# ─── Diff 1: Trainable backbone ─────────────────────────────────────────────

class TrainableBackbone(nn.Module):
    """Wraps a torchvision ResNet for end-to-end training."""

    def __init__(self, backbone: str = 'resnet50', pretrained: bool = True,
                 in_chans: int = 3, freeze_until: int = 0):
        super().__init__()
        import torchvision.models as M
        if backbone == 'resnet50':
            try:
                net = M.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
            except TypeError:
                net = M.resnet50(pretrained=pretrained)
            self.feat_dim = 2048
        elif backbone == 'resnet18':
            try:
                net = M.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
            except TypeError:
                net = M.resnet18(pretrained=pretrained)
            self.feat_dim = 512
        else:
            raise ValueError(f"Unsupported trainable backbone: {backbone}")

        if in_chans != 3:
            old = net.conv1
            new = nn.Conv2d(in_chans, old.out_channels,
                            kernel_size=old.kernel_size, stride=old.stride,
                            padding=old.padding, bias=False)
            with torch.no_grad():
                w = old.weight.mean(dim=1, keepdim=True)
                new.weight.copy_(w.repeat(1, in_chans, 1, 1) / in_chans * 3)
            net.conv1 = new

        net.fc = nn.Identity()
        self.net = net

        if freeze_until > 0:
            stages = [
                [net.conv1, net.bn1],
                [net.layer1],
                [net.layer2],
                [net.layer3],
                [net.layer4],
            ]
            for stage in stages[:freeze_until]:
                for module in stage:
                    for p in module.parameters():
                        p.requires_grad = False

    def forward(self, x):
        return self.net(x)


class CachedStemBackbone(nn.Module):
    """Backbone for `backbone_mode: cached_stem`.

    Consumes the layer3 feature maps cached on disk by precompute_layer3.py
    (feat3.npy per polygon, fp16) and runs ONLY layer4 + global average pool.

    With `freeze_until: 4`, conv1..layer3 of TrainableBackbone are frozen —
    their activations are identical for every patch in every epoch, yet the
    trainable path recomputes them ~50× per run. Caching them once makes
    training gradient-identical to `trainable` + `freeze_until: 4` at ~10%
    of the backbone compute. (Stem BatchNorm running stats are frozen at
    precompute time — matching RawPatchAdapter's chunked path, which already
    forces BN.eval() during the forward.)

    `patch_encoder.in_chans` / `freeze_until` are irrelevant here (the stem
    already consumed the input channels at precompute time); `backbone` and
    `pretrained` must match what precompute_layer3.py used — the precompute
    script records them in feat3.json next to each cache file.

    The layer4 params live under `self.net.` so make_param_groups() still
    routes them to the lower backbone LR ('backbone.net.' name match).
    """

    def __init__(self, backbone: str = 'resnet50', pretrained: bool = True):
        super().__init__()
        import torchvision.models as M
        if backbone == 'resnet50':
            try:
                full = M.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
            except TypeError:
                full = M.resnet50(pretrained=pretrained)
            self.feat_dim = 2048
        elif backbone == 'resnet18':
            try:
                full = M.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
            except TypeError:
                full = M.resnet18(pretrained=pretrained)
            self.feat_dim = 512
        else:
            raise ValueError(f"Unsupported cached_stem backbone: {backbone}")

        # Keep only the part AFTER the cached stem (conv1..layer3).
        self.net = nn.Sequential(full.layer4, full.avgpool)

    def forward(self, x):
        # x: (N, C3, h, w) cached layer3 maps  →  (N, feat_dim)
        return torch.flatten(self.net(x), 1)


class RawPatchAdapter(nn.Module):
    """
    Wraps a V2 model to consume raw patches.  Concatenates all patches across
    batch×time×polygon and runs the backbone over them in fixed-size chunks
    (default 256 patches per chunk), then routes the resulting features
    through the V2 model.

    Why chunking matters
    --------------------
    A single batch can contain thousands of patches (B × T × polys × patches/poly).
    Pushing them all through ResNet in one forward+backward causes:
        * huge peak memory (activations scale with N)
        * cuDNN re-autotuning every batch because the leading dim varies
        * fragmented allocator → slow allocs
    Chunking gives cuDNN a fixed-shape input it can pick a kernel for once,
    and keeps activations bounded.  This mirrors `forward_with_batching`
    in the standalone MIL codebase that handles up to 25k patches/bag.

    BatchNorm note
    --------------
    A chunk-of-1 (last chunk) breaks BN.train() because BN can't compute
    running stats over a single sample.  We temporarily put BN modules in
    eval mode while chunking, exactly like the reference impl
    (`model.features.eval()` while still computing gradients).  Affine
    weights (gamma/beta) still receive gradients; only running mean/var
    are frozen for the duration of the forward.
    """

    def __init__(self,
                 backbone: TrainableBackbone,
                 mil_model: nn.Module,
                 chunk_size: int = 256):
        super().__init__()
        self.backbone   = backbone
        self.mil_model  = mil_model
        self.chunk_size = int(chunk_size)

    def _set_bn_eval(self) -> list:
        """Put all BatchNorm modules into eval mode; return those we toggled
        so we can restore them.  Affine params keep requires_grad."""
        toggled = []
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                              nn.SyncBatchNorm)) and m.training:
                m.eval()
                toggled.append(m)
        return toggled

    @staticmethod
    def _restore_bn_train(toggled: list) -> None:
        for m in toggled:
            m.train()

    def forward(self, patches_list, lengths, deltas, n_polys=None,
                label_hist=None, geo_time=None):
        dev = next(self.parameters()).device
        flat = []
        sizes = []
        for scenes in patches_list:
            scene_sizes = []
            for polys in scenes:
                poly_sizes = []
                for p in polys:
                    poly_sizes.append(p.shape[0])
                    if p.shape[0] > 0:
                        flat.append(p)
                scene_sizes.append(poly_sizes)
            sizes.append(scene_sizes)

        if flat:
            # Keep `big` on CPU; transfer each chunk separately so the H2D
            # copies can overlap with backbone compute when the patch tensors
            # are pinned.  We do NOT pin in collate_fn_raw (workers can't
            # touch CUDA), so transfers are blocking by default; non_blocking
            # is kept as a no-op that pays off if pinning is added later.
            big = torch.cat(flat, dim=0)
            N   = big.shape[0]
            cs  = max(1, self.chunk_size)

            if N <= cs:
                feats = self.backbone(big.to(dev, non_blocking=True))
            else:
                toggled = self._set_bn_eval()
                try:
                    feats_list = []
                    for s in range(0, N, cs):
                        sub = big[s:s + cs].to(dev, non_blocking=True)
                        feats_list.append(self.backbone(sub))
                    feats = torch.cat(feats_list, dim=0)
                finally:
                    self._restore_bn_train(toggled)
        else:
            feats = torch.zeros(0, self.backbone.feat_dim, device=dev)

        # Reconstruct features_list as torch tensors (still on-graph for grad).
        features_list_torch = []
        idx = 0
        for scenes in sizes:
            scene_list = []
            for polys in scenes:
                poly_list = []
                for p_count in polys:
                    if p_count > 0:
                        poly_list.append(feats[idx:idx + p_count])
                        idx += p_count
                    else:
                        poly_list.append(feats.new_zeros(0, feats.shape[-1]))
                scene_list.append(poly_list)
            features_list_torch.append(scene_list)

        return self.mil_model(features_list=features_list_torch,
                              lengths=lengths, deltas=deltas, n_polys=n_polys,
                              label_hist=label_hist, geo_time=geo_time)


# ─── Factory ────────────────────────────────────────────────────────────────

def build_model_v2(model_cfg: dict):
    pe          = model_cfg.get('patch_encoder', {})
    mil_cfg     = model_cfg.get('mil', {})
    tmp         = model_cfg.get('temporal', {})
    if isinstance(tmp, str):
        tmp = {'type': tmp}
    mil_mode    = model_cfg.get('mil_mode', 'flat').lower()
    label_mode  = model_cfg.get('label_mode', 'both').lower()

    # Irregular-time ablation: choose how chart spacing is encoded.  'none'
    # reproduces the historical default (LSTM ignores spacing; transformer keeps
    # its internal sinusoid).  See Time2VecPE / build_time_pe / PerClassTemporal.
    global _TIME_ENCODING
    _TIME_ENCODING = str(tmp.get('time_encoding', 'none')).lower()
    backbone    = pe.get('backbone', 'resnet50')
    backbone_mode = model_cfg.get('backbone_mode', 'precomputed').lower()
    embed_dim   = pe.get('embed_dim', 128)
    n_classes   = model_cfg.get('n_classes', N_LABEL_DIMS)

    normalize_features = model_cfg.get('normalize_features', False)
    use_instance_clf   = model_cfg.get('use_instance_classifier', True)

    if backbone_mode == 'trainable':
        bb = TrainableBackbone(
            backbone=backbone,
            pretrained=pe.get('pretrained', True),
            in_chans=pe.get('in_chans', 3),
            freeze_until=pe.get('freeze_until', 0),
        )
        feat_dim = bb.feat_dim
    elif backbone_mode == 'cached_stem':
        # Layer4 + heads over cached layer3 maps (see precompute_layer3.py).
        # in_chans / freeze_until are ignored in this mode.
        bb = CachedStemBackbone(
            backbone=backbone,
            pretrained=pe.get('pretrained', True),
        )
        feat_dim = bb.feat_dim
    else:
        bb = None
        # Explicit model.feat_dim wins (swapped backbones whose pooled dim isn't
        # in FEAT_DIMS); else look up by backbone name.
        feat_dim = model_cfg.get('feat_dim') or FEAT_DIMS.get(backbone, 2048)

    if mil_mode == 'flat':
        core = FlatMILForecastV2(
            feat_dim=feat_dim, embed_dim=embed_dim, n_classes=n_classes,
            temporal_type=tmp.get('type', 'lstm'),
            num_layers=tmp.get('num_layers', 2),
            nhead=tmp.get('nhead', 4),
            dropout=tmp.get('dropout', 0.1),
            normalize_features=normalize_features,
            use_instance_classifier=use_instance_clf,
            attn_hidden=mil_cfg.get('attn_hidden', 128),
            label_mode=label_mode,
        )
    elif mil_mode == 'hierarchical':
        core = HierarchicalMILForecastV2(
            feat_dim=feat_dim, embed_dim=embed_dim, n_classes=n_classes,
            patch_agg=mil_cfg.get('patch_agg', 'topk'),
            topk=mil_cfg.get('topk', 10),
            temporal_type=tmp.get('type', 'lstm'),
            num_layers=tmp.get('num_layers', 2),
            nhead=tmp.get('nhead', 4),
            dropout=tmp.get('dropout', 0.1),
            normalize_features=normalize_features,
            use_instance_classifier=use_instance_clf,
            attn_hidden=mil_cfg.get('attn_hidden', 128),
            label_mode=label_mode,
        )
    elif mil_mode == 'spatiotemporal':
        sp_cfg       = model_cfg.get('spatiotemporal', {})
        spatial_cfg  = sp_cfg.get('spatial',  {})
        temporal_cfg = sp_cfg.get('temporal', tmp)
        core = SpatioTemporalMILForecastV2(
            feat_dim=feat_dim, embed_dim=embed_dim, n_classes=n_classes,
            spatial_nhead=spatial_cfg.get('nhead', 4),
            spatial_num_layers=spatial_cfg.get('num_layers', 2),
            spatial_dropout=spatial_cfg.get('dropout', 0.1),
            spatial_max_patches=spatial_cfg.get('max_patches', 256),
            temporal_type=temporal_cfg.get('type', 'lstm'),
            temporal_nhead=temporal_cfg.get('nhead', 4),
            temporal_num_layers=temporal_cfg.get('num_layers', 2),
            temporal_dropout=temporal_cfg.get('dropout', 0.1),
            normalize_features=normalize_features,
            use_instance_classifier=use_instance_clf,
            label_mode=label_mode,
        )
    else:
        raise ValueError(f"Unknown mil_mode '{mil_mode}'. "
                         "Choose: flat | hierarchical | spatiotemporal")

    # ── Trainable MLP adapter on the (frozen, precomputed) patch features ────
    # When the backbone is frozen + precomputed, the FeatureHead is the only
    # part that adapts ImageNet features to the SAR domain.  Replace the default
    # single-Linear head with a deeper MLP if `model.adapter` asks for it.  This
    # works for every mil_mode because all cores expose `core.feat_head`.
    adapter_cfg = model_cfg.get('adapter', {}) or {}
    if adapter_cfg.get('enabled', False) and hasattr(core, 'feat_head'):
        core.feat_head = FeatureHead(
            feat_dim, embed_dim, normalize=normalize_features,
            hidden_dim=adapter_cfg.get('hidden_dim', 512),
            n_layers=int(adapter_cfg.get('num_layers', 2)),
            dropout=float(adapter_cfg.get('dropout', 0.1)),
        )

    # ── Label-as-history ─────────────────────────────────────────────────────
    # Feed the OBSERVED composition of each input chart into the per-class
    # temporal path (concat = fuse with SAR features; only = labels-only
    # autoregressive baseline). Disabled → identical to the SAR-only base.
    attach_label_history(core, model_cfg.get('label_history'),
                         n_classes, embed_dim)

    # Geo/time scalar conditioning (opt-in ablation; identity when disabled).
    attach_geo_time(core, model_cfg.get('geo_time'), embed_dim)

    if bb is not None:
        # Sub-batch size for the backbone forward.  Mirrors
        # `patch_batch_size` in the standalone MIL training loop, where
        # 200–256 is the empirical sweet spot for ResNet-50 at 64×64.
        chunk_size = int(pe.get('chunk_size', 256))
        return RawPatchAdapter(bb, core, chunk_size=chunk_size)
    return core
