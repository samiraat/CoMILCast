"""
model.py — CoMILCast-ST (factorized space-time forecaster over instances)
=========================================================================

Paper references (section titles of the main paper / supplementary appendix):

  * Methodology › "CoMILCast-ST: Bag-Level Forecasting with Spatial and
    Temporal Attention" — the model (Figure 3; detailed figure in App. I).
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

  lines 4 and 12 (+Exo) are absent here by construction: this is the
  unconditioned CoMILCast-ST.  They live in ../CoMILCast-ST-Exo/model.py.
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


# ─── PAPER class-gating ablation — ONE attention shared by all classes ────────
# Drop-in for ClassGatedAttention (same call signature, same (pooled, attn)
# return shapes) that collapses the C class-specific attention heads into a
# SINGLE scene-level head: every class then reads the *same* weighted set of
# tiles.  Class differentiation survives only downstream, in the per-class head
# — so the gap isolates the contribution of class-conditional tile selection.
# Ported verbatim from the CoMILCast-CG pooling ablation.  Ablation only — the
# paper model uses ClassGatedAttention.
class SharedAttention(nn.Module):
    """Class-agnostic gated attention pool. Returns (B, C, D) with the same
    pooled vector broadcast across C, and (B, N, C) with the same attention
    distribution broadcast across C."""
    def __init__(self, embed_dim: int, n_classes: int = 7, hidden: int = 128):
        super().__init__()
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.V = nn.Linear(embed_dim, hidden)
        self.U = nn.Linear(embed_dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, h, mask=None):
        A = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))
        A = self.w(A).squeeze(-1)                              # (B, N)
        if mask is not None:
            A = A.masked_fill(~mask, float('-inf'))
        a = torch.nan_to_num(F.softmax(A, dim=1), nan=0.)      # (B, N)
        pooled = (a.unsqueeze(-1) * h).sum(1)                  # (B, D)
        return (pooled.unsqueeze(1).expand(-1, self.n_classes, -1),
                a.unsqueeze(-1).expand(-1, -1, self.n_classes))


# ─── PAPER pooling ablation — distribution (moment) pooling ───────────────────
# Verbatim port of ClassGatedStatsPool from the CoMILCast-CG pooling ablation, so
# the SAME pooling study (class-gated attention vs mean vs mean+std vs NetVLAD)
# runs on the readout.  Drop-in for ClassGatedAttention (same call
# signature and (pooled, attn) return); pool_type='mean' reproduces the
# gated-attention mean, i.e. it is ClassGatedAttention with the same params.
class ClassGatedStatsPool(nn.Module):
    """Per-class gated-attention pool that summarises a DISTRIBUTION of tile
    embeddings, not just their mean.  Drop-in for ClassGatedAttention.

        pool_type
        ---------
        'mean'          mu_c                          gated-attention mean
        'mean_std'      proj([ mu_c ‖ sigma_c ])      statistics pooling
        'second_order'  proj([ mu_c ‖ vec(Cov_c) ])   compact 2nd-order pooling
        'netvlad'       proj([ mu_c ‖ VLAD_c ])       learned cluster pooling
    """

    def __init__(self, embed_dim: int, n_classes: int = 7, hidden: int = 128,
                 pool_type: str = 'mean_std', so_rank: int = 16,
                 vlad_clusters: int = 8, proj_dropout: float = 0.0,
                 eps: float = 1e-5):
        super().__init__()
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.pool_type = str(pool_type).lower()
        self.eps       = float(eps)

        self.V = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.U = nn.ModuleList([nn.Linear(embed_dim, hidden) for _ in range(n_classes)])
        self.w = nn.ModuleList([nn.Linear(hidden, 1)         for _ in range(n_classes)])

        if self.pool_type == 'mean':
            stat_dim = embed_dim          # unused — no projection path
        elif self.pool_type == 'mean_std':
            stat_dim = 2 * embed_dim
        elif self.pool_type == 'second_order':
            self.so_rank = int(so_rank)
            self.so_proj = nn.Linear(embed_dim, self.so_rank, bias=False)
            stat_dim = embed_dim + self.so_rank * self.so_rank
        elif self.pool_type == 'netvlad':
            self.vlad_clusters = int(vlad_clusters)
            self.nv_assign  = nn.Linear(embed_dim, self.vlad_clusters)
            self.nv_centers = nn.Parameter(
                torch.randn(self.vlad_clusters, embed_dim) * 0.01)
            stat_dim = embed_dim + self.vlad_clusters * embed_dim
        else:
            raise ValueError(f"Unknown pool_type '{pool_type}'. Choose: "
                             "mean | mean_std | second_order | netvlad")

        self.proj = None if self.pool_type == 'mean' else nn.Sequential(
            nn.Linear(stat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Dropout(proj_dropout),
        )

    def _attn(self, c: int, h: torch.Tensor, mask) -> torch.Tensor:
        A = torch.tanh(self.V[c](h)) * torch.sigmoid(self.U[c](h))
        A = self.w[c](A).squeeze(-1)
        if mask is not None:
            A = A.masked_fill(~mask, float('-inf'))
        return torch.nan_to_num(F.softmax(A, dim=1), nan=0.)

    def forward(self, h, mask=None):
        B = h.shape[0]
        outs, attns = [], []
        for c in range(self.n_classes):
            a  = self._attn(c, h, mask)                       # (B, N)
            mu = (a.unsqueeze(-1) * h).sum(1)                 # (B, D) weighted mean

            if self.pool_type == 'mean':
                pooled = mu

            elif self.pool_type == 'mean_std':
                ex2    = (a.unsqueeze(-1) * (h * h)).sum(1)   # (B, D) E[x²]
                var    = (ex2 - mu * mu).clamp(min=0.)        # weighted variance
                std    = torch.sqrt(var + self.eps)
                pooled = self.proj(torch.cat([mu, std], dim=-1))

            elif self.pool_type == 'second_order':
                z    = self.so_proj(h)                        # (B, N, p)
                zbar = (a.unsqueeze(-1) * z).sum(1)           # (B, p)
                ezz  = torch.einsum('bn,bnp,bnq->bpq', a, z, z)   # (B, p, p) E[zzᵀ]
                cov  = ezz - zbar.unsqueeze(-1) * zbar.unsqueeze(-2)
                pooled = self.proj(torch.cat([mu, cov.reshape(B, -1)], dim=-1))

            else:  # netvlad
                s    = F.softmax(self.nv_assign(h), dim=-1)   # (B, N, K) soft assign
                aw   = a.unsqueeze(-1) * s                    # (B, N, K) gated by a_c
                vlad = (torch.einsum('bnk,bnd->bkd', aw, h)
                        - aw.sum(1).unsqueeze(-1) * self.nv_centers.unsqueeze(0))
                vlad = F.normalize(vlad, dim=-1)              # intra-norm per cluster
                vlad = F.normalize(vlad.reshape(B, -1), dim=-1)   # global L2 norm
                pooled = self.proj(torch.cat([mu, vlad], dim=-1))

            outs.append(torch.nan_to_num(pooled, nan=0.))
            attns.append(a)
        return torch.stack(outs, dim=1), torch.stack(attns, dim=-1)


def build_class_pool(embed_dim: int, n_classes: int, attn_hidden: int,
                     pooling_cfg: dict | None) -> nn.Module:
    """PAPER pooling ablation (config model.pooling.type).

    'attention' / absent → the base ClassGatedAttention, constructed with
    EXACTLY the same call as before this knob existed, so the default path is
    bit-identical (same modules in the same order ⇒ same init RNG stream) to
    every run already on disk.  'shared' → the class-gating ablation;
    mean | mean_std | second_order | netvlad → ClassGatedStatsPool.
    """
    pcfg  = pooling_cfg or {}
    ptype = str(pcfg.get("type", "attention")).lower()
    if ptype in ("attention", "class_gated", "gated", ""):
        return ClassGatedAttention(embed_dim, n_classes, attn_hidden)
    if ptype in ("shared", "shared_attention"):
        return SharedAttention(embed_dim, n_classes, attn_hidden)
    return ClassGatedStatsPool(
        embed_dim, n_classes, attn_hidden,
        pool_type     = ptype,
        so_rank       = int(pcfg.get("so_rank", 16)),
        vlad_clusters = int(pcfg.get("clusters", 8)),
        proj_dropout  = float(pcfg.get("dropout", 0.0)))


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
# 2-D spatial positional embedding — ONLY for the arch='joint'/'divided'
# attention-design ablations, whose spatial attention runs over the FLATTENED
# H·W tokens and is therefore permutation-invariant without one (a PE-free
# joint baseline would be a strawman). The axial archs (factorized /
# temporal_only / spatial_only) encode position structurally through the axis
# batching and stay byte-identical to the already-trained runs: this module is
# not constructed for them.
# ─────────────────────────────────────────────────────────────────────────────

class SpatialPE2D(nn.Module):
    def __init__(self, d: int, max_len: float = 200.0):
        super().__init__()
        self.d = d
        q = d // 4
        div = torch.exp(torch.arange(0, q, dtype=torch.float32)
                        * (-math.log(max_len * 2) / q))
        self.register_buffer("div", div, persistent=False)

    def forward(self, H: int, W: int, device, dtype) -> torch.Tensor:
        q = self.div.numel()
        r = torch.arange(H, device=device, dtype=torch.float32).unsqueeze(-1) * self.div  # (H,q)
        c = torch.arange(W, device=device, dtype=torch.float32).unsqueeze(-1) * self.div  # (W,q)
        pe = torch.zeros(H, W, self.d, device=device, dtype=torch.float32)
        pe[..., 0 * q:1 * q] = torch.sin(r).unsqueeze(1).expand(H, W, q)
        pe[..., 1 * q:2 * q] = torch.cos(r).unsqueeze(1).expand(H, W, q)
        pe[..., 2 * q:3 * q] = torch.sin(c).unsqueeze(0).expand(H, W, q)
        pe[..., 3 * q:4 * q] = torch.cos(c).unsqueeze(0).expand(H, W, q)
        return pe.to(dtype)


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
        arch='space_only'    → axes=('space',)                  (divided's 2-D spatial
                                                                 attn alone, no temporal)
        arch='divided'       → axes=('temporal','space')        (TimeSformer divided
                                                                 ST: full 2-D spatial
                                                                 attn within each frame)
        arch='joint'         → axes=('joint',)                  (full space-time attn
                                                                 over all T·H·W tokens)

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
        self.space = AxisAttention(d, nhead, dropout) if "space" in self.axes else None
        self.joint = AxisAttention(d, nhead, dropout) if "joint" in self.axes else None

    def forward(self, x, mask):
        # x: (B, T, H, W, D)   mask: (B, T, H, W) True=observed
        B, T, H, W, D = x.shape
        pad = ~mask  # True = padding/unobserved

        # ── joint space-time: seq over T·H·W, batch over B ──  (full attention)
        if self.joint is not None:
            xj = x.reshape(B, T * H * W, D)
            mj = pad.reshape(B, T * H * W)
            xj = self.joint(xj, mj)
            x = xj.reshape(B, T, H, W, D)

        # [Alg. 2, line 6] Attn_temporal(H; seq = L, M)
        # ── temporal: seq over T, batch over (B·H·W) ──  (each pixel = a series)
        if self.temporal is not None:
            xt = x.permute(0, 2, 3, 1, 4).reshape(B * H * W, T, D)
            mt = pad.permute(0, 2, 3, 1).reshape(B * H * W, T)
            xt = self.temporal(xt, mt)
            x = xt.reshape(B, H, W, T, D).permute(0, 3, 1, 2, 4)

        # ── full 2-D space: seq over H·W, batch over (B·T) ──  (divided ST)
        if self.space is not None:
            xs = x.reshape(B * T, H * W, D)
            ms = pad.reshape(B * T, H * W)
            xs = self.space(xs, ms)
            x = xs.reshape(B, T, H, W, D)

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
                 nominal_gap_days: float = 12.0,
                 pooling: dict | None = None,
                 dirichlet: dict | None = None):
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
        # ── PAPER attention-design ablation (config model.arch) ──
        # which axes each FactorizedBlock mixes over. The comparison mirrors the
        # TimeSformer/ViViT design menu: joint ST, divided ST, axial (=ours),
        # space-only, time-only.
        arch = str(arch).lower()
        _ARCH_AXES = {
            "factorized":    ("temporal", "rows", "cols"),
            "temporal_only": ("temporal",),
            "spatial_only":  ("rows", "cols"),
            "space_only":    ("space",),
            "divided":       ("temporal", "space"),
            "joint":         ("joint",),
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
        # Flattened-space attention needs an explicit 2-D spatial PE (see
        # SpatialPE2D docstring); axial archs stay PE-free ≡ existing runs.
        self.spatial_pe = (SpatialPE2D(embed_dim)
                           if arch in ("joint", "divided", "space_only") else None)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [FactorizedBlock(embed_dim, nhead, dropout, axes=block_axes)
             for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

        # ── readout heads ──
        if readout == "per_tile":
            self.tile_head = nn.Linear(embed_dim, n_classes)
        else:  # class_gated — same MIL pieces as the CG model
            # PAPER pooling ablation (model.pooling.type); absent → the base
            # ClassGatedAttention, bit-identical to every existing run.
            self.class_attn = build_class_pool(embed_dim, n_classes,
                                               attn_hidden, pooling)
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

        # ── PAPER loss-geometry ablation: Dirichlet log-concentration ─────────
        # Only the loss.geometry='dirichlet' arm needs it.  The NLL forms
        # α = softplus(log_concentration)·ŷ, turning the point forecast into a
        # distribution on the simplex.  A single learnable scalar (global
        # spread), created LAST and from a Python float, so it draws NOTHING
        # from the init RNG stream — with it disabled (or enabled) every other
        # module is initialised exactly as before.  Mirrors attach_dirichlet()
        # in the CoMILCast-CG loss-ablation code (not used by the paper configs).
        dcfg = dirichlet or {}
        if bool(dcfg.get("enabled", False)):
            init_conc = float(dcfg.get("init_concentration", 50.0))
            self.log_concentration = nn.Parameter(
                torch.tensor(math.log(max(init_conc, 1e-3))))
        else:
            self.log_concentration = None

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
    def forward(self, feats, mask, deltas, label_hist=None, context_hist=None):
        # feats (B,T,H,W,F)  mask (B,T,H,W)  deltas (B,T)
        # label_hist (B,T,C) past observed compositions (label-as-history)
        # context_hist (B,T,n_context) mean-pooled AMSR2/ERA5 per input chart;
        # the LAST input frame's context conditions the readout (target-adjacent).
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
            out = {"proportion": F.softmax(logits, dim=-1),
                   "proportion_logits": logits}
            if self.log_concentration is not None:
                out["log_concentration"] = self.log_concentration
            return out

        # [Alg. 2, line 1] H = proj(G): Linear-LayerNorm-GELU, d_feat -> D
        x = self.proj(feats)                              # (B,T,H,W,D)
        m = mask.unsqueeze(-1)
        # [Alg. 2, line 2] H[M=0] = e_mask: learned token for unobserved cells
        x = torch.where(m, x, self.mask_token.view(1, 1, 1, 1, D))
        # [Alg. 2, line 3] H = H + PE(delta): sinusoidal temporal PE, one vector
        # per frame, broadcast over the R x C instance layout
        x = x + self.time_pe(deltas).view(B, T, 1, 1, D)  # broadcast over HW
        if self.spatial_pe is not None:                   # flattened-space archs (joint/divided/space_only)
            x = x + self.spatial_pe(H, W, x.device, x.dtype).view(1, 1, H, W, D)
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
        # Loss-geometry='dirichlet': expose the learnable log-concentration so
        # train.py can form α = softplus(log_conc)·ŷ (absent when disabled).
        if self.log_concentration is not None:
            out["log_concentration"] = self.log_concentration
        return out


def build_model(cfg: dict, feat_dim: int) -> FactorizedSpaceTimeForecast:
    m = cfg["model"]
    lh = m.get("label_history", {}) or {}
    cf = m.get("context_fusion", {}) or {}
    td = m.get("time_delta", {}) or {}
    return FactorizedSpaceTimeForecast(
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
        pooling=m.get("pooling"),
        dirichlet=m.get("dirichlet"),
    )
