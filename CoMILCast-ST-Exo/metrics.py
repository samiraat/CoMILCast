"""
metrics.py — Compositional + transition-operator diagnostics
=======================================================================

Deterministic compositional metrics use the SAME definitions as
mil_compositional_TS/train.py and dirichlet_compositional_TS/metrics_dirichlet.py
so the unmix→evolve→remix model is directly comparable to the flat / hier /
Dirichlet baselines:
    mae, rmse, r2, kl_div, jsd, tvd, hellinger, aitchison, top1_acc

Plus diagnostics unique to this model:
    chapman_kolmogorov_residual : ‖P(2h) − P(h)·P(h)‖  (≈0 by construction —
                                  a sanity check on horizon consistency)
    abundance_entropy           : mean H(scene abundance) — how mixed the
                                  forecast compositions are
    rate_offdiag_l1             : mean ‖off-diagonal(Q)‖₁ — how active the
                                  learned dynamics are (sparsity / parsimony)
    transition_simplex_error    : max row-sum deviation of P(h) from 1
                                  (should be ~0 — confirms P is stochastic)

If the Dirichlet-over-abundances variant is enabled (out['alpha']), the
probabilistic metrics (NLL, CRPS, coverage) from the Dirichlet sibling are
reused unchanged.
"""

from __future__ import annotations
import math

import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic compositional metrics (identical math to the MIL / Dirichlet)
# ─────────────────────────────────────────────────────────────────────────────

def _clr(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp(min=0) + eps
    p = p / p.sum(dim=-1, keepdim=True)
    logp = torch.log(p)
    return logp - logp.mean(dim=-1, keepdim=True)


def aitchison_distance(pred, tgt, eps: float = 1e-6) -> torch.Tensor:
    d = _clr(pred, eps) - _clr(tgt, eps)
    return torch.sqrt((d * d).sum(dim=-1))


def jsd(pred, tgt, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence, Methodology › "Training Objective and
    Evaluation": JSD = 1/2 KL(pi || m) + 1/2 KL(pi_hat || m), m = (pi + pi_hat)/2.
    Divided by ln 2, i.e. reported in bits, so JSD lies in [0, 1]."""
    p = pred.clamp(min=eps); p = p / p.sum(-1, keepdim=True)
    q = tgt.clamp(min=eps);  q = q / q.sum(-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(-1)
    kl_qm = (q * (q.log() - m.log())).sum(-1)
    return 0.5 * (kl_pm + kl_qm) / math.log(2.0)


def tvd(pred, tgt) -> torch.Tensor:
    return 0.5 * (pred - tgt).abs().sum(-1)


def hellinger(pred, tgt) -> torch.Tensor:
    p = pred.clamp(min=0); q = tgt.clamp(min=0)
    return (0.5 * (p.sqrt() - q.sqrt()).pow(2).sum(-1)).sqrt()


def deterministic_metrics(pred: torch.Tensor, tgt: torch.Tensor) -> dict:
    """pred / tgt: (N, 7) compositions.

    The paper reports `mae` and `jsd` (Table 1; Methodology › "Training
    Objective and Evaluation"): MAE = (1/K) sum_k |pi_k - pi_hat_k|, averaged
    over test samples.  `per_class_mae` is Supplementary Table 9.  The other
    entries are extra diagnostics not reported in the paper."""
    abs_err = (pred - tgt).abs()
    ss_res  = ((pred - tgt) ** 2).sum(dim=0)
    ss_tot  = ((tgt - tgt.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    r2      = (1.0 - ss_res / (ss_tot + 1e-8)).mean().item()
    kl      = F.kl_div(pred.clamp(min=1e-12).log(), tgt,
                       reduction='batchmean').item()
    return {
        'mae':       round(abs_err.mean().item(), 6),
        'rmse':      round(torch.sqrt(((pred - tgt) ** 2).mean()).item(), 6),
        'r2':        round(r2, 6),
        'kl_div':    round(kl, 6),
        'jsd':       round(jsd(pred, tgt).mean().item(), 6),
        'tvd':       round(tvd(pred, tgt).mean().item(), 6),
        'hellinger': round(hellinger(pred, tgt).mean().item(), 6),
        'aitchison': round(aitchison_distance(pred, tgt).mean().item(), 6),
        'top1_acc':  round((pred.argmax(-1) == tgt.argmax(-1))
                           .float().mean().item(), 6),
        'per_class_mae': [round(float(v), 6) for v in abs_err.mean(dim=0)],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Transition-operator diagnostics
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def transition_diagnostics(Q: torch.Tensor, horizon: int) -> dict:
    """Diagnostics on the learned generators Q (N, C, C).

    chapman_kolmogorov_residual : mean ‖expm(2h·Q) − expm(h·Q)²‖_F.  This is
        ~0 to numerical precision because a single generator governs all
        horizons — it documents that horizon consistency holds by construction.
    transition_simplex_error    : max |rowsum(P(h)) − 1|, confirming P is
        row-stochastic (forecasts are valid simplex points).
    rate_offdiag_l1             : mean total off-diagonal rate ‖Q_offdiag‖₁
        (how much mass the dynamics move per unit time).
    """
    C = Q.shape[-1]
    h = float(max(int(horizon), 1))
    P_h  = torch.matrix_exp(Q * h)
    P_2h = torch.matrix_exp(Q * (2.0 * h))
    ck_res = (P_2h - P_h @ P_h).norm(dim=(-2, -1)).mean().item()

    rowsum_err = (P_h.sum(dim=-1) - 1.0).abs().max().item()

    eye = torch.eye(C, device=Q.device).unsqueeze(0)
    offdiag = (Q * (1.0 - eye)).abs().sum(dim=(-2, -1))
    return {
        'chapman_kolmogorov_residual': round(ck_res, 8),
        'transition_simplex_error':    round(rowsum_err, 8),
        'rate_offdiag_l1':             round(offdiag.mean().item(), 6),
    }


@torch.no_grad()
def abundance_entropy(pred: torch.Tensor, eps: float = 1e-8) -> float:
    """Mean Shannon entropy (nats) of the forecast compositions (N, C)."""
    p = pred.clamp(min=eps)
    return round((-(p * p.log()).sum(-1)).mean().item(), 6)


# ─────────────────────────────────────────────────────────────────────────────
# Optional: probabilistic metrics for the Dirichlet-over-abundances variant
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def dirichlet_metrics(alpha: torch.Tensor, tgt: torch.Tensor,
                      n_samples: int = 200, boundary_eps: float = 1e-3) -> dict:
    """NLL / CRPS / coverage for a single Dirichlet(α) over the 7 classes."""
    from torch.distributions import Dirichlet
    K = tgt.shape[-1]
    y_int = (tgt + boundary_eps) / (1.0 + K * boundary_eps)
    nll = -Dirichlet(alpha).log_prob(y_int)
    nll = nll[torch.isfinite(nll)]
    out = {'nll': round(nll.mean().item(), 6) if nll.numel() else float('nan')}

    samples = Dirichlet(alpha).sample((n_samples,))           # (S, B, C)
    S = samples.shape[0]
    term1 = (samples - tgt.unsqueeze(0)).abs().mean(dim=0)     # (B, C)
    srt, _ = samples.sort(dim=0)
    i = torch.arange(1, S + 1, device=samples.device,
                     dtype=samples.dtype).view(S, 1, 1)
    pair = (2 * (2 * i - S - 1) * srt).sum(dim=0)
    term2 = pair / (2.0 * S * S)
    crps_pc = (term1 - term2).mean(dim=0)
    out['crps'] = round(crps_pc.mean().item(), 6)

    for q in (0.5, 0.9):
        lo = samples.quantile((1 - q) / 2, dim=0)
        hi = samples.quantile((1 + q) / 2, dim=0)
        inside = ((tgt >= lo) & (tgt <= hi)).float().mean().item()
        out[f'coverage_{int(q * 100)}'] = round(inside, 6)
        if abs(q - 0.9) < 1e-9:
            out['sharpness_90'] = round((hi - lo).mean().item(), 6)
    out['precision'] = round(alpha.sum(-1).mean().item(), 4)
    return out
