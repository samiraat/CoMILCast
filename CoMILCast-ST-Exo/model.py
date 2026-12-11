"""
model.py — CoMILCast-ST-Exo (factorized space-time forecaster over instances)
=============================================================================

Paper references (section titles of the main paper / supplementary appendix):

  * Methodology › "CoMILCast-ST: Bag-Level Forecasting with Spatial and
    Temporal Attention" — the model (Figure 3; detailed figure in App. I).
  * Methodology › "Conditioning on Exogenous Covariates" — the two
    conditioning branches: per-step conditioning (g_in, Alg. 2 line 4) and
    horizon FiLM conditioning (g_hor, Alg. 2 line 12).  See ExoConditioning.
  * Supplementary App. C, Algorithm 2 — the forward pass.  Every line of the
    algorithm is anchored below with a `# [Alg. 2, line N]` comment.
  * Supplementary App. B, Table 5 — the hyper-parameters (D=128, 3 layers,
    4 heads, dropout 0.1, class-gated readout hidden 128, GRU hidden 128).

What the model does.  The instance tensor built by data.InstanceScatterDataset
is (B, T, H, W, F): the instance at grid position (r, c) is the same place on
Earth at every input step, so every instance has its own time series and sits
next to the other instances of the bag.  Factorized (TimeSformer-style, Ho et
al. 2019) attention mixes information along three axes per block instead of one
O((T·H·W)^2) global attention:

    temporal   attend along T for every instance (r, c)   — each instance's history
    rows       attend along W for every (t, row)           ┐ interaction among the
    columns    attend along H for every (t, column)        ┘ instances of the bag

After the blocks, the last input state's instance representations are pooled
into the bag composition.  The paper model uses `model.readout: class_gated`
(the same class-gated attention + per-class heads as CoMILCast-CG, inlined
below so the folder is self-contained).  `per_tile` is an interpretability
variant that predicts one composition per instance and averages them; it is
not the reported model.

Unobserved instances (swath gaps, land) get a learned mask token and are
excluded from attention via key_padding_mask, so they never leak into the
forecast.

Optional pieces kept only so every config key resolves, all OFF in the paper
configs: the next-state reconstruction head (it is built when
`predict_recon: true`, but `training.aux_weight: 0.0` gives it zero weight —
the alpha = 0 "no-recon" setting reported in the paper), the pooling-ablation variants of
the class-gated pool, and real-gap time deltas (`time_delta.enabled: false`).

────────────────────────────────────────────────────────────────────────────
Map to Algorithm 2 (CoMILCast-ST forward pass) in the paper
────────────────────────────────────────────────────────────────────────────
The paper's CoMILCast-ST is `FactorizedSpaceTimeForecast` with arch='factorized',
readout='class_gated' and label history on.  Each algorithm line is anchored
in the code with a `# [Alg. 2, line N]` comment:

  REQUIRE G, M, pi, delta      FactorizedSpaceTimeForecast.forward(feats, mask,
                                 deltas, label_hist, ...);  G = feats
                                 (B,T,H,W,F), M = mask, R x C = H x W.
                                 delta = nominal times (0, g, 2g, ...) with
                                 g = 12 d, produced by the `use_time_delta`
                                 = False branch at the top of forward.
  line 1   H = proj(G)                self.proj  (Linear-LayerNorm-GELU)
  line 2   H[M=0] = e_mask            self.mask_token via torch.where
  line 3   H = H + PE(delta)          self.time_pe (TimeDeltaPE), broadcast HW
  lines 5-9  factorized blocks        self.blocks / FactorizedBlock.forward
             line 6 temporal attn       FactorizedBlock.temporal (seq = T)
             line 7 row attn            FactorizedBlock.rows     (seq = W)
             line 8 col attn            FactorizedBlock.cols     (seq = H)
  line 10  U = LN(H)_t                 self.norm then x[:, -1]
  line 11  ctx = GRU([pi; delta/365])  LabelSeqEncoder; added to every tile
  lines 13-15 class_gated readout      _readout_class_gated
             line 14 per-class pool      ClassGatedAttention over observed tiles
             line 15 softmax(Head(q))    self.prop_head + softmax
  lines 16-18 per_tile readout         _readout_per_tile (interpretability
                                         variant, not the reported model)
  line 21  RETURN pi_hat_{t+h}         out["proportion"]

  line 4   +Exo per-step conditioning  ExoConditioning.per_step_conditioning
                                         (g_in; c_tau added to every tile of
                                         its frame, before the blocks)
  line 12  +Exo horizon FiLM           ExoConditioning.horizon_conditioning
                                         (g_hor; (gamma, beta) from c_{t+h})
  Both branches are zero-initialised, so at initialisation this forward is
  identical to unconditioned CoMILCast-ST.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═════════════════════════════════════════════════════════════════════════════
# MIL readout pieces — inlined verbatim from the CG model
# so the class_gated readout matches the polygon-MIL model exactly while keeping
# this folder self-contained.
# ═════════════════════════════════════════════════════════════════════════════

class ClassGatedAttention(nn.Module):
    """Per-class gated attention pool. Returns (B, C, D)."""
    def __init__(self, embed_dim: int, n_classes: int = 7, hidden: int = 128):
        super().__init__()
        self.n_classes = n_classes
        self.V = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.U = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.w = nn.ModuleList([nn.Linear(hidden, 1)         for _ in range(n_classes)])

    def forward(self, h, mask=None):
        outs, attns = [], []
        for c in range(self.n_classes):
            A = torch.tanh(self.V[c](h)) * torch.sigmoid(self.U[c](h))
            A = self.w[c](A).squeeze(-1)
            if mask is not None:
                A = A.masked_fill(~mask, float('-inf'))
            a = torch.nan_to_num(F.softmax(A, dim=1), nan=0.)
            outs.append((a.unsqueeze(-1) * h).sum(1))
            attns.append(a)
        return torch.stack(outs, dim=1), torch.stack(attns, dim=-1)


class PerClassHead(nn.Module):
    """One MLP per class, each producing one logit. (B, C, D) → (B, C)."""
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


# ─────────────────────────────────────────────────────────────────────────────
# Label-as-history: encode the sequence of OBSERVED input-chart compositions.
# ─────────────────────────────────────────────────────────────────────────────

class LabelSeqEncoder(nn.Module):
    """GRU over the past scene compositions → one context vector (B, D).

    [Alg. 2, line 11]  ctx = GRU([pi_{t-L+1:t}; delta/365]).  The cumulative
    day-gaps are appended as an extra input channel, which is why the GRU sees
    `delta/365` alongside the compositions.

    Input  : label_hist (B, T, L) — the egg-code composition of each INPUT chart
             (target chart excluded → leakage-free), and deltas (B, T) the
             cumulative days of each frame (appended so the encoder sees the
             irregular ~12-day cadence). Output (B, embed_dim) is fused into the
             readout (concat mode) or mapped straight to a composition
             (only mode)."""

    def __init__(self, n_label_dims: int, embed_dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or embed_dim
        self.gru = nn.GRU(n_label_dims + 1, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, label_hist: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        d = (deltas / 365.0).unsqueeze(-1).to(label_hist.dtype)   # (B,T,1)
        x = torch.cat([label_hist, d], dim=-1)                    # (B,T,L+1)
        _, h = self.gru(x)                                        # h: (1,B,hidden)
        return self.norm(self.proj(h[-1]))                        # (B, embed_dim)


# ─────────────────────────────────────────────────────────────────────────────
# Time-delta positional embedding (handles the irregular ~12-day chart cadence)
# ─────────────────────────────────────────────────────────────────────────────

class TimeDeltaPE(nn.Module):
    def __init__(self, d: int, max_days: float = 365.0):
        super().__init__()
        self.d = d
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(max_days * 2) / d))
        self.register_buffer("div", div, persistent=False)

    def forward(self, deltas: torch.Tensor) -> torch.Tensor:
        # deltas: (B, T) cumulative days → (B, T, D)
        B, T = deltas.shape
        pe = torch.zeros(B, T, self.d, device=deltas.device, dtype=deltas.dtype)
        arg = deltas.unsqueeze(-1) * self.div
        pe[..., 0::2] = torch.sin(arg)
        pe[..., 1::2] = torch.cos(arg)
        return pe


# ─────────────────────────────────────────────────────────────────────────────
# One attention "axis": MHA over `seq` dim with a pre-norm transformer block.
# ─────────────────────────────────────────────────────────────────────────────

class AxisAttention(nn.Module):
    def __init__(self, d: int, nhead: int, dropout: float):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=d * 4,
            dropout=dropout, batch_first=True, norm_first=True)

    def forward(self, x, key_padding_mask=None):
        # x: (batch, seq, d).  Rows that are fully masked are protected so the
        # softmax never sees an all-(-inf) row (which would produce NaNs).
        if key_padding_mask is not None:
            all_masked = key_padding_mask.all(dim=1)        # (batch,)
            kpm = key_padding_mask.clone()
            kpm[all_masked] = False                          # let them self-attend
        else:
            kpm = None
        return self.layer(x, src_key_padding_mask=kpm)


# ─────────────────────────────────────────────────────────────────────────────
# Factorized space-time block:  temporal → rows → cols
# ─────────────────────────────────────────────────────────────────────────────

class FactorizedBlock(nn.Module):
    """Factorized axial block.  `axes` selects which sub-attentions run — this is
    the PAPER spatial-attention ablation, driven by config `model.arch`:

        arch='factorized'    → axes=('temporal','rows','cols')  (main model)
        arch='temporal_only' → axes=('temporal',)               (no spatial mixing)
        arch='spatial_only'  → axes=('rows','cols')             (no temporal mixing)

    Sub-modules not in `axes` are never constructed, so temporal_only/spatial_only
    have strictly fewer parameters than factorized — the ablation isolates the
    inductive bias, not just the forward path.
    """
    def __init__(self, d: int, nhead: int, dropout: float,
                 axes: tuple[str, ...] = ("temporal", "rows", "cols")):
        super().__init__()
        self.axes = tuple(axes)
        self.temporal = AxisAttention(d, nhead, dropout) if "temporal" in self.axes else None
        self.rows = AxisAttention(d, nhead, dropout) if "rows" in self.axes else None
        self.cols = AxisAttention(d, nhead, dropout) if "cols" in self.axes else None

    def forward(self, x, mask):
        # x: (B, T, H, W, D)   mask: (B, T, H, W) True=observed
        B, T, H, W, D = x.shape
        pad = ~mask  # True = padding/unobserved

        # [Alg. 2, line 6] Attn_temporal(H; seq = L, M)
        # ── temporal: seq over T, batch over (B·H·W) ──  (each pixel = a series)
        if self.temporal is not None:
            xt = x.permute(0, 2, 3, 1, 4).reshape(B * H * W, T, D)
            mt = pad.permute(0, 2, 3, 1).reshape(B * H * W, T)
            xt = self.temporal(xt, mt)
            x = xt.reshape(B, H, W, T, D).permute(0, 3, 1, 2, 4)

        # [Alg. 2, line 7] Attn_row(H; seq = C, M)
        # ── spatial rows: seq over W, batch over (B·T·H) ──
        if self.rows is not None:
            xr = x.reshape(B * T * H, W, D)
            mr = pad.reshape(B * T * H, W)
            xr = self.rows(xr, mr)
            x = xr.reshape(B, T, H, W, D)

        # [Alg. 2, line 8] Attn_col(H; seq = R, M) — neighbour mixing
        # ── spatial cols: seq over H, batch over (B·T·W) ──
        if self.cols is not None:
            xc = x.permute(0, 1, 3, 2, 4).reshape(B * T * W, H, D)
            mc = pad.permute(0, 1, 3, 2).reshape(B * T * W, H)
            xc = self.cols(xc, mc)
            x = xc.reshape(B, T, W, H, D).permute(0, 1, 3, 2, 4)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Environment fusion at the MIL readout: FiLM-conditions the per-class pooled
# scene embedding (B,C,D) — produced by ClassGatedAttention — on the
# scene-level exogenous context, the same way the polygon-MIL `..._modfuse`
# folder's ResolutionAwareFusion conditions its per-class embedding. Here it
# sits AFTER the gated-attention pool and BEFORE the per-class head, so the
# "better MIL readout" (class-gated, vs. the dumber per-tile area-mean) and
# "environment" both act at the same point: the scene-level composition read.
# ─────────────────────────────────────────────────────────────────────────────

class SceneEnvFusion(nn.Module):
    def __init__(self, n_context: int, embed_dim: int, hidden: int = 64,
                 mode: str = "film", dropout: float = 0.0):
        super().__init__()
        self.mode = str(mode).lower()
        if self.mode not in ("film", "add"):
            raise ValueError(f"context_fusion.mode must be 'film' or 'add', got '{mode}'")
        out_dim = 2 * embed_dim if self.mode == "film" else embed_dim
        self.encoder = nn.Sequential(
            nn.Linear(n_context, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, scene_c: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # scene_c: (B,C,D)   ctx: (B,n_context)
        h = self.encoder(ctx)                         # (B,2D) or (B,D)
        if self.mode == "film":
            gamma, beta = h.chunk(2, dim=-1)           # (B,D) each
            return scene_c * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return scene_c + h.unsqueeze(1)


# ─────────────────────────────────────────────────────────────────────────────
# ERA5/AMSR2 CONDITIONING ON EXOGENOUS COVARIATES
# Paper: Methodology › "Conditioning on Exogenous Covariates"; Alg. 2 lines 4
# and 12.  Added on top of CoMILCast-ST (model.exo_conditioning.enabled=false ≡
# CoMILCast-ST exactly; both terms are zero-init → identity at epoch 0):
#   * per_step : encode each INPUT chart's scene covariates (B,T,n_ctx) → (B,T,D)
#                and ADD it to every tile of that frame BEFORE the factorized
#                blocks — the temporal axis attention integrates a *conditioned*
#                sequence (observed past covariates, no leakage).
#   * horizon  : encode the TARGET-time covariates and FiLM-condition the last
#                input frame's per-tile representation (the temporal OUTPUT)
#                before the readout — the covariates across the prediction gap,
#                which SAR alone cannot provide ("forced dynamical system").
# Leakage: the target-time covariates are EXOGENOUS (not the ice label). Default
# `horizon_use: era5` (reanalysis ≈ the NWP forecast an operational system
# would have); AMSR2-over-horizon is a near-real-time ice OBSERVATION → gated
# behind `horizon_use: amsr2|all` as an explicit nowcasting ablation. Both
# terms are readout-agnostic (they act on tile embeddings, not the pooled
# scene vector — unlike SceneEnvFusion above, the env arm's pathway).
# ─────────────────────────────────────────────────────────────────────────────

class ExoContextEncoder(nn.Module):
    """Tiny MLP over the scene-level covariate vector. The spatial pooling a CNN
    would have done was applied at precompute time (AMSR2/ERA5 carry ~no
    within-patch texture), so an MLP is the honest encoder."""
    def __init__(self, n_context: int, hidden: int = 64, out_dim: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_context, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(ctx)


def _zero_init_last(enc: ExoContextEncoder) -> None:
    """Zero the encoder's final projection so a conditioning term is the IDENTITY at
    init → epoch-0 is exactly the SAR+label parent."""
    nn.init.zeros_(enc.net[-1].weight)
    nn.init.zeros_(enc.net[-1].bias)


class ExoConditioning(nn.Module):
    """Condition the space-time forecaster on the coarse exogenous-covariate
    context.

    Paper: Methodology › "Conditioning on Exogenous Covariates".
      per-step conditioning  h~_{tau,r,q} = h_{tau,r,q} + g_in(c_tau)   (Alg. 2, line 4)
      horizon conditioning   u_{r,q} <- (1 + gamma) * u_{r,q} + beta,
                             (gamma, beta) = g_hor(c_{t+h})            (Alg. 2, line 12)
    c_tau in R^9 = 4 AMSR2 brightness temperatures + 5 ERA5 variables, mean-
    pooled over the region; the horizon branch sees only the 5 ERA5 channels.

    per_step: context_hist (B,T,n_context) → (B,T,D), ADDED to every tile of
        the corresponding frame (broadcast over H,W) before the factorized
        blocks — a conditioned input sequence.
    horizon: TARGET-time context (B,n_horizon) → fuse into the last-frame tile
        representation (B,H,W,D) before the readout. mode='film' (γ,β) | 'add'.
    Both zero-init (identity at epoch 0). `horizon_idx` selects which context
    channels are exposed as 'future' conditioning (default ERA5 only)."""
    def __init__(self, n_context: int, embed_dim: int, hidden: int = 64,
                 per_step: bool = True, horizon: bool = True,
                 horizon_idx: list[int] | None = None,
                 mode: str = 'film', dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.per_step  = bool(per_step)
        self.horizon   = bool(horizon)
        self.mode      = str(mode).lower()
        if self.mode not in ('film', 'add'):
            raise ValueError(f"exo_conditioning.mode must be 'film' or 'add', got '{mode}'")

        if self.per_step:
            self.step_enc = ExoContextEncoder(n_context, hidden, embed_dim, dropout)
            _zero_init_last(self.step_enc)

        if self.horizon:
            hidx = list(range(n_context)) if horizon_idx is None else list(horizon_idx)
            self.register_buffer('horizon_idx',
                                 torch.tensor(hidx, dtype=torch.long), persistent=False)
            out_dim = 2 * embed_dim if self.mode == 'film' else embed_dim
            self.horizon_enc = ExoContextEncoder(len(hidx), hidden, out_dim, dropout)
            _zero_init_last(self.horizon_enc)

    def per_step_conditioning(self, x: torch.Tensor,
                         context_hist: torch.Tensor) -> torch.Tensor:
        # x (B,T,H,W,D), context_hist (B,T,n_context)
        if not self.per_step:
            return x
        B, T, _, _, D = x.shape
        # [Alg. 2, line 4, +Exo] h_{tau,r,c} += g_in(c_tau) for all (tau,r,c):
        # the observed context of a frame is added to every tile of that frame
        f = self.step_enc(context_hist)                # (B,T,D)
        return x + f.view(B, T, 1, 1, D)               # broadcast over H,W

    def horizon_conditioning(self, last: torch.Tensor,
                        context_target: torch.Tensor) -> torch.Tensor:
        # last (B,H,W,D), context_target (B,n_context)
        if not self.horizon:
            return last
        B, _, _, D = last.shape
        # [Alg. 2, line 12, +Exo] (gamma, beta) = g_hor(c_{t+h});
        #   u_{r,c} = (1 + gamma) (*) u_{r,c} + beta  for all (r,c)
        ctx = context_target.index_select(-1, self.horizon_idx)   # (B, n_horizon)
        h = self.horizon_enc(ctx)                                 # (B, 2D) or (B, D)
        if self.mode == 'film':
            gamma, beta = h.chunk(2, dim=-1)
            return (last * (1.0 + gamma.view(B, 1, 1, D))
                    + beta.view(B, 1, 1, D))
        return last + h.view(B, 1, 1, D)


def attach_exo_conditioning(core: nn.Module, cfg: dict | None,
                           embed_dim: int) -> None:
    """Configure a built model for ERA5/AMSR2 exogenous conditioning per the
    `model.exo_conditioning` cfg. No-op (identity) when disabled.

    `horizon_use` selects the channels exposed as future/horizon conditioning, from
    the AMSR2-then-ERA5 context layout (`amsr2_dim` AMSR2 channels followed by
    `era5_dim` ERA5 channels): 'era5' (default, exogenous) | 'amsr2' | 'all'."""
    cfg = cfg or {}
    core.exo_conditioning_enabled = bool(cfg.get('enabled', False))
    if not core.exo_conditioning_enabled:
        core.exo_conditioning = None
        return
    n_context = int(cfg.get('n_context', 9))
    amsr2_dim = int(cfg.get('amsr2_dim', 4))
    era5_dim  = int(cfg.get('era5_dim', 5))
    horizon_use = str(cfg.get('horizon_use', 'era5')).lower()
    if horizon_use == 'era5':
        horizon_idx = list(range(amsr2_dim, amsr2_dim + era5_dim))
    elif horizon_use == 'amsr2':
        horizon_idx = list(range(0, amsr2_dim))
    elif horizon_use == 'all':
        horizon_idx = list(range(n_context))
    else:
        raise ValueError(f"exo_conditioning.horizon_use must be 'era5'|'amsr2'|'all', "
                         f"got '{horizon_use}'")
    core.exo_conditioning = ExoConditioning(
        n_context=n_context, embed_dim=embed_dim,
        hidden=int(cfg.get('hidden_dim', 64)),
        per_step=bool(cfg.get('per_step', True)),
        horizon=bool(cfg.get('horizon', True)),
        horizon_idx=horizon_idx,
        mode=str(cfg.get('mode', 'film')),
        dropout=float(cfg.get('dropout', 0.0)))


def _apply_exo_perstep(core: nn.Module, x: torch.Tensor,
                           context_hist: torch.Tensor | None) -> torch.Tensor:
    """Add per-step exogenous conditioning to the frame embeddings. No-op when disabled
    or no context supplied."""
    if not getattr(core, 'exo_conditioning_enabled', False):
        return x
    exo = getattr(core, 'exo_conditioning', None)
    if exo is None or not exo.per_step or context_hist is None:
        return x
    return exo.per_step_conditioning(x, context_hist.to(x.device))


def _apply_exo_horizon(core: nn.Module, last: torch.Tensor,
                           context_target: torch.Tensor | None) -> torch.Tensor:
    """Condition the last-frame tile representation on the target-time
    (forecast-gap) covariates. No-op when disabled or no target context supplied."""
    if not getattr(core, 'exo_conditioning_enabled', False):
        return last
    exo = getattr(core, 'exo_conditioning', None)
    if exo is None or not exo.horizon or context_target is None:
        return last
    return exo.horizon_conditioning(last, context_target.to(last.device))


# ─────────────────────────────────────────────────────────────────────────────
# Full model
# ─────────────────────────────────────────────────────────────────────────────

class FactorizedSpaceTimeForecast(nn.Module):
    """Factorized axial space-time over a tensor of instances, two readout heads.

    readout = 'per_tile'    → per-tile softmax + area-weighted scene mean
    readout = 'class_gated' → per-class gated-attention pool over observed
                              last-frame tiles → per-class head → softmax
    """

    def __init__(self,
                 feat_dim: int,
                 embed_dim: int = 128,
                 n_classes: int = 7,
                 num_layers: int = 3,
                 nhead: int = 4,
                 dropout: float = 0.1,
                 predict_recon: bool = True,
                 arch: str = "factorized",
                 readout: str = "per_tile",
                 attn_hidden: int = 128,
                 label_history: bool = False,
                 label_history_mode: str = "concat",
                 label_hidden: int | None = None,
                 context_fusion: bool = False,
                 n_context: int = 9,
                 context_hidden: int = 64,
                 context_mode: str = "film",
                 context_dropout: float = 0.0,
                 use_time_delta: bool = True,
                 nominal_gap_days: float = 12.0):
        super().__init__()
        # ── Elapsed-time (δτ) conditioning ablation (config model.time_delta) ──
        # use_time_delta=True  → the real cumulative day-gaps feed TimeDeltaPE and
        #                        the label GRU (the historical CoMILCast-ST default; the
        #                        ONLY paper model that conditions on δτ).
        # use_time_delta=False → "assume fixed cadence": overwrite the real deltas
        #                        with regular nominal_gap_days times (0,12,24,…) so
        #                        the model never sees the irregular chart spacing —
        #                        matching CoMILCast-CG, which ignores δτ.
        self.use_time_delta   = bool(use_time_delta)
        self.nominal_gap_days = float(nominal_gap_days)
        # ── PAPER spatial-attention ablation (config model.arch) ──
        # which axes each FactorizedBlock mixes over.
        arch = str(arch).lower()
        _ARCH_AXES = {
            "factorized":    ("temporal", "rows", "cols"),
            "temporal_only": ("temporal",),
            "spatial_only":  ("rows", "cols"),
        }
        if arch not in _ARCH_AXES:
            raise ValueError(f"model.arch must be one of {list(_ARCH_AXES)}, got '{arch}'")
        self.arch = arch
        block_axes = _ARCH_AXES[arch]
        readout = str(readout).lower()
        if readout not in ("per_tile", "class_gated"):
            raise ValueError(f"readout must be 'per_tile' or 'class_gated', "
                             f"got '{readout}'")
        if context_fusion and readout != "class_gated":
            raise ValueError("context_fusion (scene-level env fusion) requires "
                             "readout='class_gated'")
        label_history_mode = str(label_history_mode).lower()
        if label_history_mode not in ("concat", "only"):
            raise ValueError(f"label_history.mode must be 'concat' or 'only', "
                             f"got '{label_history_mode}'")
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.predict_recon = predict_recon
        self.readout = readout
        self.label_history_enabled = bool(label_history)
        self.label_history_mode = label_history_mode

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.mask_token = nn.Parameter(torch.zeros(embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.time_pe = TimeDeltaPE(embed_dim)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [FactorizedBlock(embed_dim, nhead, dropout, axes=block_axes)
             for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

        # ── readout heads ──
        if readout == "per_tile":
            self.tile_head = nn.Linear(embed_dim, n_classes)
        else:  # class_gated — same MIL pieces as the CG model
            self.class_attn = ClassGatedAttention(embed_dim, n_classes, attn_hidden)
            self.prop_head = PerClassHead(embed_dim, n_classes, dropout)

        self.context_fusion_enabled = bool(context_fusion)
        self.env_fusion = (SceneEnvFusion(n_context, embed_dim, context_hidden,
                                          context_mode, context_dropout)
                           if self.context_fusion_enabled else None)

        # ── optional dense recon SSL (readout-agnostic) ──
        self.recon_head = nn.Linear(embed_dim, feat_dim) if predict_recon else None

        # ── label-as-history ──
        # concat: a context vector from the past compositions is added to every
        #         last-frame tile embedding before the readout.
        # only:   the instances are bypassed entirely — the composition is read
        #         straight off the label sequence (autoregressive baseline).
        if self.label_history_enabled:
            self.label_encoder = LabelSeqEncoder(
                n_label_dims=n_classes, embed_dim=embed_dim, hidden=label_hidden)
            self.label_only_head = nn.Linear(embed_dim, n_classes)
        else:
            self.label_encoder = None
            self.label_only_head = None

    # ── readouts ──────────────────────────────────────────────────────────────
    def _readout_per_tile(self, last, last_mask):
        """[Alg. 2, lines 16-18] the per_tile readout (interpretability
        variant; the reported model uses the class_gated branch)."""
        # last (B,H,W,D)  last_mask (B,H,W)
        # [Alg. 2, line 17] pi_hat_{t+h,r,c} = softmax(W u_{r,c}) for all (r,c)
        tile_logits = self.tile_head(last)                # (B,H,W,C)
        tile_prop = F.softmax(tile_logits, dim=-1)
        # [Alg. 2, line 18] mask-weighted mean over observed tiles, renormalised
        m = last_mask.unsqueeze(-1).float()               # (B,H,W,1)
        denom = m.sum(dim=(1, 2)).clamp_min(1.0)          # (B,1)
        scene = (tile_prop * m).sum(dim=(1, 2)) / denom    # (B,C)
        scene = scene / scene.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return scene, tile_prop

    def _readout_class_gated(self, last, last_mask, ctx=None):
        # last (B,H,W,D)  last_mask (B,H,W)  ctx (B,n_context) or None
        B, H, W, D = last.shape
        tokens = last.reshape(B, H * W, D)                # (B,N,D)
        kmask = last_mask.reshape(B, H * W)               # (B,N) True=observed
        # [Alg. 2, line 14] {q^{(k)}} = ClassGatedAttn(U, M_t): one gated
        # attention pool per class, over the OBSERVED tiles only
        scene_c, _ = self.class_attn(tokens, mask=kmask)  # (B,C,D)
        scene_c = torch.nan_to_num(scene_c, nan=0.0)
        if self.context_fusion_enabled and ctx is not None:
            scene_c = self.env_fusion(scene_c, ctx)        # environment conditions the MIL readout
        # [Alg. 2, line 15] pi_hat_{t+h} = softmax(Head(q^{(1)},...,q^{(K)}))
        logits = self.prop_head(scene_c)                  # (B,C)
        scene = F.softmax(logits, dim=-1)
        return scene, logits

    # ── forward ─────────────────────────────────────────────────────────────--
    def forward(self, feats, mask, deltas, label_hist=None, context_hist=None,
                context_target=None):
        # feats (B,T,H,W,F)  mask (B,T,H,W)  deltas (B,T)
        # label_hist (B,T,C) past observed compositions (label-as-history)
        # context_hist (B,T,n_context) mean-pooled AMSR2/ERA5 per input chart;
        # used by the per-step exogenous conditioning (and, in the env arm, the LAST
        # input frame's context conditions the class-gated readout).
        # context_target (B,n_context) TARGET-time covariates — horizon conditioning of
        # the temporal output before the readout (ERA5-only by default).
        B, T, H, W, Fdim = feats.shape
        D = self.embed_dim

        # [Alg. 2, REQUIRE] delta = nominal frame times (0, g, 2g, …), g = 12 d.
        # This is the paper setting (`model.time_delta.enabled: false` in every
        # shipped config): the real cumulative day-gaps are replaced by a regular
        # nominal spacing, so neither TimeDeltaPE nor the label GRU sees the
        # irregular chart spacing.
        if not self.use_time_delta:
            deltas = (torch.arange(T, device=feats.device, dtype=deltas.dtype)
                      .unsqueeze(0).expand(B, -1) * self.nominal_gap_days)

        # labels-only: skip the instances; forecast from the composition seq.
        if self.label_history_enabled and self.label_history_mode == "only":
            ctx = self.label_encoder(label_hist.to(feats.device),
                                     deltas.to(feats.device))      # (B,D)
            logits = self.label_only_head(ctx)                     # (B,C)
            return {"proportion": F.softmax(logits, dim=-1),
                    "proportion_logits": logits}

        # [Alg. 2, line 1] H = proj(G): Linear-LayerNorm-GELU, d_feat -> D
        x = self.proj(feats)                              # (B,T,H,W,D)
        m = mask.unsqueeze(-1)
        # [Alg. 2, line 2] H[M=0] = e_mask: learned token for unobserved cells
        x = torch.where(m, x, self.mask_token.view(1, 1, 1, 1, D))
        # [Alg. 2, line 3] H = H + PE(delta): sinusoidal temporal PE, one vector
        # per frame, broadcast over the R x C instance layout
        x = x + self.time_pe(deltas).view(B, T, 1, 1, D)  # broadcast over HW
        # per-step exogenous conditioning: each frame integrates its observed
        # covariates BEFORE the factorized space-time attention (conditioned
        # input sequence).
        x = _apply_exo_perstep(self, x, context_hist)
        x = self.drop(x)

        # [Alg. 2, lines 5-9] for block = 1..N_layers: temporal, row, col attn
        for blk in self.blocks:
            x = blk(x, mask)
        # [Alg. 2, line 10] U = LN(H)_t — normalise, then take the LAST observed
        # input frame; the forecast is read out from it.
        x = self.norm(x)

        # Read out the last INPUT frame's per-tile representation.
        last = x[:, -1]                                   # (B,H,W,D)
        last_mask = mask[:, -1]                            # (B,H,W)

        # [Alg. 2, line 11] ctx = GRU([pi_{t-L+1:t}; delta/365]);
        #                    u_{r,c} = u_{r,c} + ctx for all (r,c)
        # concat: add the past-composition context to every last-frame tile.
        if self.label_history_enabled and label_hist is not None:
            ctx = self.label_encoder(label_hist.to(feats.device),
                                     deltas.to(feats.device))      # (B,D)
            last = last + ctx.view(B, 1, 1, D)

        # horizon conditioning: the TARGET-time exogenous covariates condition the
        # temporal output (last-frame tiles) before the readout — the model
        # sees the covariates over the prediction gap ("forced dynamical system").
        last = _apply_exo_horizon(self, last, context_target)

        if self.readout == "per_tile":
            scene, tile_prop = self._readout_per_tile(last, last_mask)
            out = {"proportion": scene, "tile_proportion": tile_prop}
        else:
            ctx = (context_hist[:, -1].to(last.device)
                   if context_hist is not None else None)
            scene, logits = self._readout_class_gated(last, last_mask, ctx=ctx)
            out = {"proportion": scene, "proportion_logits": logits}

        if self.recon_head is not None:
            out["recon"] = self.recon_head(last)          # (B,H,W,F)
        return out


def build_model(cfg: dict, feat_dim: int) -> FactorizedSpaceTimeForecast:
    m = cfg["model"]
    lh = m.get("label_history", {}) or {}
    cf = m.get("context_fusion", {}) or {}
    td = m.get("time_delta", {}) or {}
    core = FactorizedSpaceTimeForecast(
        feat_dim=feat_dim,
        embed_dim=m.get("embed_dim", 128),
        n_classes=m.get("n_classes", 7),
        num_layers=m.get("num_layers", 3),
        nhead=m.get("nhead", 4),
        dropout=m.get("dropout", 0.1),
        predict_recon=m.get("predict_recon", True),
        arch=m.get("arch", "factorized"),
        readout=m.get("readout", "per_tile"),
        attn_hidden=m.get("attn_hidden", 128),
        label_history=bool(lh.get("enabled", False)),
        label_history_mode=lh.get("mode", "concat"),
        label_hidden=lh.get("hidden_dim"),
        context_fusion=bool(cf.get("enabled", False)),
        n_context=int(cf.get("n_context", 9)),
        context_hidden=int(cf.get("hidden_dim", 64)),
        context_mode=cf.get("mode", "film"),
        context_dropout=float(cf.get("dropout", 0.0)),
        use_time_delta=bool(td.get("enabled", True)),
        nominal_gap_days=float(td.get("nominal_gap_days", 12.0)),
    )
    # ── ERA5/AMSR2 exogenous conditioning (THIS folder's novelty; additive) ──
    # exo_conditioning absent/disabled → attribute None, forward is byte-
    # identical to CoMILCast-ST.
    attach_exo_conditioning(core, m.get("exo_conditioning"),
                           m.get("embed_dim", 128))
    return core
