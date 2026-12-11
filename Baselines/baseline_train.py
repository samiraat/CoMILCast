"""
Paper: Experimental Evaluation > Baselines.  All learned baselines share the
splits, baked targets, softmax (simplex) output and KL objective of the
CoMILCast models (`loss.loss_type: kl`), so the rows differ only in the
sequence model, and all read ONLY the composition history (no imagery).

Also computes the two naive rows of family (1) on every split: persistence
(repeat the last observed composition) and history-mean climatology (mean of
the observed input compositions).  Hyper-parameters of the LSTM row:
Supplementary App. B, Table 5 (2-layer LSTM, hidden 128, lr 1e-3, batch 8).

baseline_train.py  —  Sea Ice Forecast Baseline
=================================================
Trains the LSTM label-only baseline and compares against non-learned
persistence and climatology references.

Data flow:
  base_dir/
    66_-58/  ← region 1 (independent sequence)
      DMI_1305_20250109_66_-58.nc
      DMI_1305_20250112_66_-58.nc
      ...
    70_-55/  ← region 2 (independent sequence)
      ...

  Each region's files are sorted by date.
  Labels are extracted from SA/SB/SC polygon codes per file.
  Sequences NEVER cross region boundaries.

Usage:
  python baseline_train.py --config config.yaml
  python baseline_train.py --config config.yaml --from_patches
  python baseline_train.py --config config.yaml --horizon_days 3
"""

import os
import json
import math
import argparse
import shutil
import yaml
from datetime import datetime

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    import matplotlib
    matplotlib.use('Agg')   # non-interactive backend — safe on servers
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from data  import (SeaIceLabelDataset, SplitSeaIceLabelDataset,
                             collate_label_sequences,
                             build_region_timeseries,
                             build_region_timeseries_from_patches,
                             load_baseline_split,
                             gap_for_horizon,
                             FORECAST_HORIZON)
from baseline_model import build_baseline_model


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str, overrides: dict = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    flat = {}
    flat.update(cfg.get('paths',    {}))
    flat.update(cfg.get('data',     {}))
    flat.update(cfg.get('training', {}))
    flat.update(cfg.get('loss',     {}))
    flat.update(cfg.get('baseline', {}))   # baseline block overrides shared keys

    # Agency filter — stored as a set of uppercase strings
    filter_agencies = cfg.get('filter', {}).get('agencies', None)
    flat['agency_filter'] = (
        {a.upper() for a in filter_agencies} if filter_agencies else None)
    flat['agencies_list'] = list(filter_agencies) if filter_agencies else None

    # Split method — single source of truth is training.split_method.
    # Both baseline_train.py and train.py read it from the same place so
    # they always operate on the same split folder.
    flat['split_method'] = (
        cfg.get('training', {}).get('split_method')
        or 'region'
    )

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                flat[k] = v

    flat.setdefault('train_seed',    42)
    flat.setdefault('embed_dim',     64)
    flat.setdefault('num_layers',     2)
    flat.setdefault('dropout',       0.1)

    flat.setdefault('horizon_days',   1)
    flat.setdefault('horizons',  [1, 3, 5, 9])
    flat.setdefault('label_mode', 'presence')
    flat.setdefault('val_fraction',  0.2)
    flat.setdefault('epochs',        50)
    flat.setdefault('batch_size',     8)
    flat.setdefault('lr',           1e-3)
    flat.setdefault('weight_decay', 1e-4)
    flat.setdefault('patience',      15)

    return flat


# ─────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Seed all RNG sources for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark    = False
    torch.backends.cudnn.deterministic = True


# ─────────────────────────────────────────────────────────────
# Loss & metrics
# ─────────────────────────────────────────────────────────────

# ── prediction_mode = 'regression' ─────────────────────────────────
# Label  : 7 continuous fractions  e.g. [0.0, 0.15, 0.0, 0.60, 0.20, 0.05, 0.0]
# Loss   : MSE on those 7 values
# Metrics: MAE, RMSE, R²
#
# ── prediction_mode = 'multilabel' ──────────────────────────────────
# Label  : 7 binary values  e.g. [0, 1, 0, 1, 1, 1, 0]  (is each class present?)
# Loss   : Binary cross-entropy per class (sigmoid output)
# Metrics: F1, precision, recall  (averaged across the 7 classes)

class ForecastLoss(nn.Module):
    def __init__(self, prediction_mode: str = 'regression',
                 loss_type: str = 'mse',
                 class_weights: torch.Tensor | None = None):
        super().__init__()
        self.mode = prediction_mode
        self.loss_type = loss_type          # 'mse' | 'kl' (regression only)
        # Per-class weight (C,) for the composition-imbalance ablation; None ⇒
        # unweighted. Normalized to mean 1 upstream, so it preserves loss scale.
        self.register_buffer('class_weights',
                             class_weights if class_weights is not None else None)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mode == 'multilabel':
            # pred is raw logits here; target is 0/1
            return F.binary_cross_entropy_with_logits(pred, target)
        w = None if self.class_weights is None else self.class_weights.to(pred.dtype)
        if self.loss_type == 'kl':
            # KL(target || pred) on the composition simplex — matches the KL
            # objective used by the CoMILCast models so the LSTM is
            # trained under the same divergence.  pred is already softmax
            # proportions; both are simplex vectors summing to 1.
            p = pred.clamp_min(1e-8)
            t = target.clamp_min(1e-8)
            kl_per = t * (t.log() - p.log())
            if w is not None:
                kl_per = kl_per * w
            return kl_per.sum(dim=1).mean()
        else:
            # regression: pred is already softmax-activated proportions
            if w is not None:
                return (w * (pred - target).pow(2)).mean()
            return F.mse_loss(pred, target)


CLASS_NAMES = [
    'New/Nilas', 'Young', 'Thin FY', 'Med/Thick FY',
               'Old/MY', 'Glacier', 'Water'
]
NUM_CLASSES = 7


def compute_class_weights(loader, scheme: str = 'inv_proportion',
                          n_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Per-class weights for the compositional (KL/MSE) loss — imbalance
    ablation.  Accumulated from the train targets (proportions); normalized to
    mean 1 so 'none'/uniform reproduces the unweighted loss exactly.
      inv_proportion : w_c = 1 / mean_fraction_c   (recommended)
      inv_frequency   : w_c = n / #samples-with-class-c
    """
    prop_sum = torch.zeros(n_classes)
    pres_cnt = torch.zeros(n_classes)
    n = 0
    for _x, y, _lengths, _ in loader:
        y = y.float()
        prop_sum += y.sum(0)
        pres_cnt += (y > 0).float().sum(0)
        n += y.shape[0]
    n = max(n, 1)
    if scheme == 'inv_frequency':
        w = n / pres_cnt.clamp(min=1.)
    else:  # inv_proportion
        w = 1.0 / (prop_sum / n).clamp(min=1e-6)
    return w / w.mean().clamp(min=1e-8)


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor,
                    prediction_mode: str = 'regression',
                    presence_threshold: float = 0.0) -> dict:
    if prediction_mode == 'multilabel':
        binary = (preds >= 0.5).float()
        N = binary.size(0)

        # Per-class TP/FP/FN/TN  →  shape (NUM_CLASSES,)
        tp = (binary * targets).sum(0)
        fp = (binary * (1 - targets)).sum(0)
        fn = ((1 - binary) * targets).sum(0)
        tn = ((1 - binary) * (1 - targets)).sum(0)

        prec_pc = tp / (tp + fp + 1e-8)
        rec_pc  = tp / (tp + fn + 1e-8)
        f1_pc   = 2 * prec_pc * rec_pc / (prec_pc + rec_pc + 1e-8)
        sup_pc  = targets.sum(0).int()

        # Specificity (true negative rate) per class
        # "given class X is truly absent, how often does the model correctly say absent?"
        spec_pc = tn / (tn + fp + 1e-8)

        # Weighted F1 — weight each class by its support
        weights     = sup_pc.float() / (sup_pc.float().sum() + 1e-8)
        weighted_f1 = (f1_pc * weights).sum().item()

        macro_f1   = f1_pc.mean().item()
        macro_prec = prec_pc.mean().item()
        macro_rec  = rec_pc.mean().item()
        macro_spec = spec_pc.mean().item()

        tp_sum = tp.sum(); fp_sum = fp.sum(); fn_sum = fn.sum()
        micro_prec = (tp_sum / (tp_sum + fp_sum + 1e-8)).item()
        micro_rec  = (tp_sum / (tp_sum + fn_sum + 1e-8)).item()
        micro_f1   = 2 * micro_prec * micro_rec / (micro_prec + micro_rec + 1e-8)

        exact_acc = (binary == targets).all(dim=-1).float().mean().item()

        # Hamming loss — fraction of individual label bits that are wrong
        hamming = (binary != targets).float().mean().item()

        # Jaccard index (IoU) per sample — |predicted ∩ true| / |predicted ∪ true|
        inter = (binary * targets).sum(1)           # (N,)
        union = ((binary + targets).clamp(max=1)).sum(1)
        jaccard = (inter / (union + 1e-8)).mean().item()

        # Mean label cardinality — average number of classes predicted as present
        pred_card = binary.sum(1).mean().item()
        true_card = targets.sum(1).mean().item()

        return {
            # Scalars used by training loop / early stopping / _fmt_metrics
            'f1':           macro_f1,
            'precision':    macro_prec,
            'recall':       macro_rec,
            'specificity':  macro_spec,
            'weighted_f1':  weighted_f1,
            'micro_f1':     micro_f1,
            'exact_acc':    exact_acc,
            'hamming':      hamming,
            'jaccard':      jaccard,
            'pred_card':    pred_card,
            'true_card':    true_card,
            # Per-class lists (JSON-serialisable, used for the test table)
            'f1_per_class':   f1_pc.tolist(),
            'prec_per_class': prec_pc.tolist(),
            'rec_per_class':  rec_pc.tolist(),
            'spec_per_class': spec_pc.tolist(),
            'sup_per_class':  sup_pc.tolist(),
        }
    else:
        diff   = preds - targets
        mae    = diff.abs().mean().item()
        rmse   = diff.pow(2).mean().sqrt().item()
        ss_res = diff.pow(2).sum().item()
        ss_tot = (targets - targets.mean()).pow(2).sum().item()
        r2     = 1.0 - ss_res / (ss_tot + 1e-8)

        # ── Compositional / distributional metrics ────────────────────────────
        # Same definitions as mil_compositional_TS/train.py so the baseline
        # and MIL model are directly comparable.
        eps = 1e-12
        p = preds.clamp(min=0);  p = p / (p.sum(-1, keepdim=True) + eps)
        q = targets.clamp(min=0); q = q / (q.sum(-1, keepdim=True) + eps)

        # KL(target || pred) — batchmean, matches F.kl_div(pred.log(), target)
        kl = F.kl_div(p.clamp(min=eps).log(), q, reduction='batchmean').item()

        # Jensen-Shannon divergence (base-2, symmetric, bounded [0,1])
        pc = p.clamp(min=eps); qc = q.clamp(min=eps)
        m_ = 0.5 * (pc + qc)
        jsd = (0.5 * ((pc * (pc.log() - m_.log())).sum(-1)
                      + (qc * (qc.log() - m_.log())).sum(-1))
               / float(np.log(2.0))).mean().item()

        # Total-variation distance = ½·L1, in [0,1]
        tvd = (0.5 * (p - q).abs().sum(-1)).mean().item()

        # Hellinger distance, in [0,1] — well-defined at zeros (water=0 / ice=0)
        hellinger = ((0.5 * (p.sqrt() - q.sqrt()).pow(2).sum(-1))
                     .sqrt().mean().item())

        # Aitchison distance — Euclidean in CLR space after eps zero-replacement
        ce = 1e-6
        pa = (p + ce); pa = pa / pa.sum(-1, keepdim=True)
        qa = (q + ce); qa = qa / qa.sum(-1, keepdim=True)
        clr_p = pa.log() - pa.log().mean(-1, keepdim=True)
        clr_q = qa.log() - qa.log().mean(-1, keepdim=True)
        aitchison = (clr_p - clr_q).pow(2).sum(-1).sqrt().mean().item()

        # ── Implied-presence classification + top-1 (comparable to the MIL /
        #    spatio-temporal models) ────────────────────────────────────────────
        # A class is "present" when its proportion exceeds `presence_threshold`
        # (default 0.1). Identical convention to the CoMILCast
        # models, so the baseline's presence numbers are
        # directly comparable. Computed from the *raw* proportions (not renormed).
        thr       = float(presence_threshold)
        pred_pres = (preds > thr).float()
        tgt_pres  = (targets > thr).float()

        tp_pc = (pred_pres * tgt_pres).sum(0)
        fp_pc = (pred_pres * (1 - tgt_pres)).sum(0)
        fn_pc = ((1 - pred_pres) * tgt_pres).sum(0)
        prec_pc = tp_pc / (tp_pc + fp_pc + 1e-8)
        rec_pc  = tp_pc / (tp_pc + fn_pc + 1e-8)
        f1_pc   = 2 * prec_pc * rec_pc / (prec_pc + rec_pc + 1e-8)
        sup_pc  = tgt_pres.sum(0).int()

        macro_f1 = f1_pc.mean().item()
        w        = sup_pc.float() / (sup_pc.float().sum() + 1e-8)
        weighted_f1 = (f1_pc * w).sum().item()
        tps, fps, fns = tp_pc.sum(), fp_pc.sum(), fn_pc.sum()
        micro_prec = (tps / (tps + fps + 1e-8)).item()
        micro_rec  = (tps / (tps + fns + 1e-8)).item()
        micro_f1   = 2 * micro_prec * micro_rec / (micro_prec + micro_rec + 1e-8)

        top1 = (preds.argmax(-1) == targets.argmax(-1)).float().mean().item()
        per_class_mae = (preds - targets).abs().mean(0)
        # Normalized macro MAE: per-class MAE relative to that class's mean
        # proportion, averaged equally → rare classes count as much as Water.
        # (A naive mean of per-class MAE would just equal overall 'mae' here.)
        macro_mae = (per_class_mae / targets.mean(0).clamp(min=1e-6)).mean().item()

        return {'mae': mae, 'macro_mae': round(macro_mae, 6), 'rmse': rmse, 'r2': r2,
                'kl_div': kl, 'jsd': jsd, 'tvd': tvd,
                'hellinger': hellinger, 'aitchison': aitchison,
                # implied-presence (tau) + dominant-class accuracy
                'top1_acc':             round(top1, 6),
                'presence_threshold':   thr,
                'presence_macro_f1':    round(macro_f1, 6),
                'presence_micro_f1':    round(micro_f1, 6),
                'presence_weighted_f1': round(weighted_f1, 6),
                'per_class_mae': {CLASS_NAMES[i]: round(per_class_mae[i].item(), 6)
                                  for i in range(NUM_CLASSES)},
                'per_class_presence_f1': {CLASS_NAMES[i]: round(f1_pc[i].item(), 6)
                                          for i in range(NUM_CLASSES)},
                'per_class_support': {CLASS_NAMES[i]: int(sup_pc[i].item())
                                      for i in range(NUM_CLASSES)}}

def _fmt_metrics(m: dict) -> str:
    """Format a metrics dict to a readable string regardless of mode."""
    _skip = {'loss', 'f1_per_class', 'prec_per_class', 'rec_per_class', 'spec_per_class', 'sup_per_class'}
    parts = []
    for k, v in m.items():
        if k in _skip or not isinstance(v, (int, float)):
            continue
        parts.append(f"{k.upper()}={v:.4f}")
    return '  '.join(parts)


# ─────────────────────────────────────────────────────────────
# Non-learned reference baselines
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def persistence_baseline(val_loader, prediction_mode: str = 'regression') -> dict:
    """Repeat the last observed label vector as the forecast."""
    preds, targets = [], []
    for x, y, lengths, _ in val_loader:
        for i in range(x.size(0)):
            preds.append(x[i, lengths[i] - 1].unsqueeze(0))
            targets.append(y[i].unsqueeze(0))
    return compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)


@torch.no_grad()
def climatology_baseline(val_loader, prediction_mode: str = 'regression') -> dict:
    """Predict the temporal mean of the input sequence."""
    preds, targets = [], []
    for x, y, lengths, _ in val_loader:
        for i in range(x.size(0)):
            L = lengths[i].item()
            preds.append(x[i, :L].mean(0).unsqueeze(0))
            targets.append(y[i].unsqueeze(0))
    return compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)


# ─────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device,
                       prediction_mode: str = 'regression'):
    model.train()
    total_loss, preds, targets = 0.0, [], []
    for x, y, lengths, _ in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        optimizer.zero_grad()
        out  = model(x, lengths)
        # Probabilistic baselines (DeepAR) train on their own NLL objective;
        # point baselines use the shared ForecastLoss (KL/MSE/BCE).
        if hasattr(model, 'nll') and 'alpha' in out:
            loss = model.nll(out, y)
        else:
            loss = criterion(out['pred'], y)
            # MoE baselines (DUET) add a load-balancing aux term (train only;
            # val/test loss stays the shared point loss for fair selection).
            if 'aux_loss' in out:
                loss = loss + out['aux_loss']
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        # apply sigmoid for multilabel so metrics see probabilities
        p = torch.sigmoid(out['pred']) if prediction_mode == 'multilabel'             else out['pred']
        preds.append(p.detach().cpu())
        targets.append(y.detach().cpu())
    m = compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)
    m['loss'] = total_loss / max(len(loader.dataset), 1)
    return m


@torch.no_grad()
def eval_epoch(model, loader, criterion, device,
               prediction_mode: str = 'regression'):
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    for x, y, lengths, _ in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        out  = model(x, lengths)
        # DeepAR: val/test loss is its NLL (model selection on likelihood);
        # shared metrics below are computed on the point prediction as usual.
        if hasattr(model, 'nll') and 'alpha' in out:
            loss = model.nll(out, y)
        else:
            loss = criterion(out['pred'], y)
        total_loss += loss.item() * x.size(0)
        p = torch.sigmoid(out['pred']) if prediction_mode == 'multilabel'             else out['pred']
        preds.append(p.cpu())
        targets.append(y.cpu())
    m = compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)
    m['loss'] = total_loss / max(len(loader.dataset), 1)
    return m


# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────

def plot_training_curves(
        log_path:    str,
        metrics_path: str,
        out_path:    str,
        pers:        dict,
        clim:        dict,
) -> None:
    """
    Save a 4-panel training figure.
    Automatically adapts panels to label_mode:
      regression  (concentration) → loss, RMSE, MAE, bar comparison
      multilabel  (presence)                    → loss, F1,   precision/recall, bar comparison
    """
    if not HAS_MPL:
        print("  [INFO] matplotlib not installed — skipping plot.")
        return

    with open(metrics_path) as f:
        m = json.load(f)
    best_epoch = m['best_epoch']
    best_val   = m['best_val']
    lmode      = m.get('label_mode', 'presence')
    is_ml      = (lmode == 'presence')

    # ── Determine which metric keys to load from log ──────────
    if is_ml:
        metric1_key, metric2_key = 'f1', 'precision'
        metric3_key              = 'recall'
    else:
        metric1_key, metric2_key = 'rmse', 'mae'
        metric3_key              = None

    epochs, train_loss, val_loss = [], [], []
    train_m1, val_m1 = [], []
    train_m2, val_m2 = [], []
    val_m3           = []

    with open(log_path) as f:
        for line in f:
            e = json.loads(line)
            epochs.append(e['epoch'])
            train_loss.append(e['train']['loss'])
            val_loss.append(e['val']['loss'])
            train_m1.append(e['train'].get(metric1_key, 0))
            val_m1.append(e['val'].get(metric1_key, 0))
            train_m2.append(e['train'].get(metric2_key, 0))
            val_m2.append(e['val'].get(metric2_key, 0))
            if metric3_key:
                val_m3.append(e['val'].get(metric3_key, 0))

    # ── Style ─────────────────────────────────────────────────
    BLUE, ORANGE, GRAY, LGRAY = '#378ADD', '#D85A30', '#888780', '#B4B2A9'
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })

    # Suptitle
    if is_ml:
        metric_str = (f"val F1 {best_val.get('f1',0):.4f}  "
                      f"Prec {best_val.get('precision',0):.4f}  "
                      f"Rec {best_val.get('recall',0):.4f}")
    else:
        metric_str = (f"val MAE {best_val.get('mae',0):.4f}  "
                      f"RMSE {best_val.get('rmse',0):.4f}  "
                      f"R2 {best_val.get('r2',0):.4f}")

    fig = plt.figure(figsize=(13, 9))
    fig.suptitle(
        f"LSTM Baseline [{lmode}] — horizon {m['horizon_days']}d  |  "
        f"best epoch {best_epoch}  |  {metric_str}",
        fontsize=10, fontweight='normal', y=0.98,
    )

    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    def best_line(ax):
        ax.axvline(best_epoch, color=GRAY, lw=0.8, ls=':', alpha=0.7,
                   label=f'best (ep {best_epoch})')

    # ── Panel 1: Loss ─────────────────────────────────────────
    ax1.plot(epochs, train_loss, color=BLUE,   lw=1.5, label='train')
    ax1.plot(epochs, val_loss,   color=ORANGE, lw=1.5, label='val')
    best_line(ax1)
    loss_name = 'BCE Loss' if is_ml else f"{m.get('loss_type', 'mse').upper()} Loss"
    ax1.set_title(loss_name, fontsize=10)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.legend(fontsize=9)

    # ── Panel 2: Primary metric (RMSE or F1) ──────────────────
    ax2.plot(epochs, train_m1, color=BLUE,   lw=1.5, label='train')
    ax2.plot(epochs, val_m1,   color=ORANGE, lw=1.5, label='val')
    best_line(ax2)
    p2_title = 'F1' if is_ml else 'RMSE'
    ax2.set_title(p2_title, fontsize=10)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel(p2_title)
    ax2.legend(fontsize=9)

    # ── Panel 3: Secondary metrics ────────────────────────────
    if is_ml:
        # Precision and Recall on same axis
        ax3.plot(epochs, train_m2, color=BLUE,   lw=1.5, label='train precision')
        ax3.plot(epochs, val_m2,   color=ORANGE, lw=1.5, label='val precision')
        ax3.plot(epochs, val_m3,   color=GRAY,   lw=1.5, ls='--', label='val recall')
        best_line(ax3)
        ax3.set_title('Precision & Recall', fontsize=10)
        ax3.set_xlabel('Epoch'); ax3.set_ylabel('Score')
        ax3.legend(fontsize=8)
    else:
        # MAE and RMSE dual axis
        ax3b = ax3.twinx()
        l1, = ax3.plot(epochs,  val_m2, color=BLUE,   lw=1.5, label='val MAE')
        l2, = ax3b.plot(epochs, val_m1, color=ORANGE, lw=1.5, ls='--', label='val RMSE')
        best_line(ax3)
        ax3.set_title('Val MAE & RMSE', fontsize=10)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('MAE', color=BLUE); ax3b.set_ylabel('RMSE', color=ORANGE)
        ax3b.spines['top'].set_visible(False)
        ax3.legend(handles=[l1, l2], fontsize=9, loc='upper right')

    # ── Panel 4: Comparison bar chart ─────────────────────────
    models     = ['Persistence', 'Climatology', 'LSTM']
    bar_colors = [LGRAY, GRAY, BLUE]
    x, width   = range(len(models)), 0.3

    if is_ml:
        v1 = [pers.get('f1',0),        clim.get('f1',0),        best_val.get('f1',0)]
        v2 = [pers.get('precision',0), clim.get('precision',0), best_val.get('precision',0)]
        l1_lbl, l2_lbl = 'F1', 'Precision'
    else:
        v1 = [pers.get('mae',0),  clim.get('mae',0),  best_val.get('mae',0)]
        v2 = [pers.get('rmse',0), clim.get('rmse',0), best_val.get('rmse',0)]
        l1_lbl, l2_lbl = 'MAE', 'RMSE'

    b1 = ax4.bar([i - width/2 for i in x], v1, width, color=bar_colors)
    b2 = ax4.bar([i + width/2 for i in x], v2, width, color=bar_colors, alpha=0.6)
    ax4.set_title('Model comparison (val)', fontsize=10)
    ax4.set_xticks(list(x)); ax4.set_xticklabels(models, fontsize=9)
    ax4.set_ylabel('Score')
    ax4.legend([l1_lbl, l2_lbl], fontsize=8, loc='upper right')
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, h + 0.001,
                     f'{h:.3f}', ha='center', va='bottom', fontsize=7, color=GRAY)

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot saved → {out_path}")



def _print_presence_table(lstm_m: dict, pers_m: dict, clim_m: dict,
                           horizon_days: int, best_epoch: int,
                           split: str = 'test') -> None:
    """
    Per-class F1 / Precision / Recall / Specificity / Support table
    for LSTM, Persistence, and Climatology side-by-side.
    """
    sep = '─' * 90
    print(f"\n{sep}")
    print(f"  BASELINE RESULTS  —  split={split}  presence  horizon={horizon_days}d  "
          f"(best epoch {best_epoch})")
    print(sep)

    print(f"  {'Class':<22}  "
          f"{'LSTM':^22}  {'Persistence':^22}  {'Climatology':^22}  {'Sup':>5}")
    print(f"  {'':<22}  "
          f"{'F1':>6} {'P':>6} {'R':>6} {'Sp':>6}  "
          f"{'F1':>6} {'P':>6} {'R':>6} {'Sp':>6}  "
          f"{'F1':>6} {'P':>6} {'R':>6} {'Sp':>6}  {'Sup':>5}")
    print(f"  {'─'*22}  {'─'*25}  {'─'*25}  {'─'*25}  {'─'*5}")

    def _pc(m, key, i):
        lst = m.get(key, [])
        return lst[i] if i < len(lst) else 0.0

    for i, name in enumerate(CLASS_NAMES):
        row = f"  {name:<22}  "
        for m in [lstm_m, pers_m, clim_m]:
            f  = _pc(m, 'f1_per_class',   i)
            p  = _pc(m, 'prec_per_class', i)
            r  = _pc(m, 'rec_per_class',  i)
            sp = _pc(m, 'spec_per_class', i)
            row += f"{f:>6.3f} {p:>6.3f} {r:>6.3f} {sp:>6.3f}  "
        row += f"{int(_pc(lstm_m, 'sup_per_class', i)):>5d}"
        print(row)

    print(f"  {'─'*22}  {'─'*25}  {'─'*25}  {'─'*25}  {'─'*5}")

    # Macro averages
    row = f"  {'Macro avg':<22}  "
    for m in [lstm_m, pers_m, clim_m]:
        row += (f"{m.get('f1',0):>6.3f} {m.get('precision',0):>6.3f} "
                f"{m.get('recall',0):>6.3f} {m.get('specificity',0):>6.3f}  ")
    print(row)

    # Micro F1
    row = f"  {'Micro F1':<22}  "
    for m in [lstm_m, pers_m, clim_m]:
        row += f"{m.get('micro_f1',0):>6.3f} {'---':>6} {'---':>6} {'---':>6}  "
    print(row)

    # Weighted F1
    row = f"  {'Weighted F1':<22}  "
    for m in [lstm_m, pers_m, clim_m]:
        row += f"{m.get('weighted_f1',0):>6.3f} {'---':>6} {'---':>6} {'---':>6}  "
    print(row)

    print(sep)
    # Sample-level metrics
    def _s(m, k): return f"{m.get(k,0):.4f}"
    print(f"  Exact-match acc  :  LSTM={_s(lstm_m,'exact_acc')}  "
          f"Pers={_s(pers_m,'exact_acc')}  Clim={_s(clim_m,'exact_acc')}")
    print(f"  Hamming loss     :  LSTM={_s(lstm_m,'hamming')}  "
          f"Pers={_s(pers_m,'hamming')}  Clim={_s(clim_m,'hamming')}")
    print(f"  Jaccard (IoU)    :  LSTM={_s(lstm_m,'jaccard')}  "
          f"Pers={_s(pers_m,'jaccard')}  Clim={_s(clim_m,'jaccard')}")
    print(f"  Label cardinality:  "
          f"true={lstm_m.get('true_card',0):.2f}  "
          f"LSTM={lstm_m.get('pred_card',0):.2f}  "
          f"Pers={pers_m.get('pred_card',0):.2f}  "
          f"Clim={clim_m.get('pred_card',0):.2f}")
    print(sep)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def train_one_horizon(config: dict, region_ts: dict,
                       horizon_days: int, run_dir: str,
                       device: torch.device,
                       split_jsons: dict[str, dict] | None = None,
                       use_baked_target: bool = False) -> dict:
    """
    Train the LSTM for a single horizon and return results dict.
    Saves best_model.pt, last_model.pt, metrics.json,
    train_log.jsonl, training_curves.png, config.yaml into run_dir.

    Parameters
    ----------
    split_jsons : if provided, use pre-built train/val/test sample lists
                  from the split JSONs (produced by data.py).  This ensures
                  the baseline uses the exact same spatial/temporal split as
                  the MIL model for a fair comparison.
                  If None, falls back to the original random val_fraction split.
    """
    os.makedirs(run_dir, exist_ok=True)

    paths = {
        'best_model': os.path.join(run_dir, 'best_model.pt'),
        'last_model': os.path.join(run_dir, 'last_model.pt'),
        'metrics':    os.path.join(run_dir, 'metrics.json'),
        'train_log':  os.path.join(run_dir, 'train_log.jsonl'),
        'plot':       os.path.join(run_dir, 'training_curves.png'),
    }

    lmode = config.get('label_mode', 'presence')

    # Per-horizon gap so long horizons (4-8) keep samples instead of being
    # silently filtered to zero by the single base gap; matches the frozen sweep.
    gap_for_h = gap_for_horizon(horizon_days, config.get('max_gap_days'))
    print(f"  max_gap_days = {gap_for_h}  (horizon={horizon_days})")

    # ── Datasets & loaders ────────────────────────────────────
    if split_jsons:
        # ── Split-JSON mode: use pre-assigned train/val/test samples ──────────
        # Samples from the split JSON already encode the correct input windows
        # and target dates, so we don't need to re-build them from scratch.
        # We only use train and val here (test is reserved for final evaluation).
        # NOTE: horizon is interpreted as CHARTS ahead (steps), not days.
        # Charts here are on a fixed cadence (~12d for NIC), so day-based
        # horizons finer than the cadence all collapse onto the same target.
        # Passing horizon_steps re-targets each split sample k charts forward
        # while preserving the temporal train/val/test split.
        shared_kwargs = dict(
            region_timeseries = region_ts,
            label_mode        = lmode,
            max_seq_len       = config['history_len'],
            horizon_steps     = horizon_days,
            max_gap_days      = gap_for_h,
            use_baked_target  = use_baked_target,
        )
        train_ds = SplitSeaIceLabelDataset(
            samples=split_jsons['train']['samples'], **shared_kwargs)
        val_ds   = SplitSeaIceLabelDataset(
            samples=split_jsons['val']['samples'],   **shared_kwargs)
        test_ds  = SplitSeaIceLabelDataset(
            samples=split_jsons.get('test', {}).get('samples', []),
            **shared_kwargs) if 'test' in split_jsons else None

        split_info = (f"split=JSON  "
                      f"train={len(train_ds)}  val={len(val_ds)}"
                      + (f"  test={len(test_ds)}" if test_ds else ""))
        print(f"  {split_info}")
    else:
        # ── Legacy mode: random val_fraction split ─────────────────────────────
        shared = dict(
            region_timeseries = region_ts,
            horizon_days      = horizon_days,
            horizon_mode      = 'steps',
            max_gap_days      = gap_for_h,
            max_seq_len       = config['history_len'],
            val_fraction      = config['val_fraction'],
            label_mode        = lmode,
        )
        train_ds = SeaIceLabelDataset(**shared, split='train')
        val_ds   = SeaIceLabelDataset(**shared, split='val')
        test_ds  = None

    if len(train_ds) == 0:
        print(f"  [SKIP] horizon={horizon_days}d — no training samples.")
        return {}

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'],
                              shuffle=True,  collate_fn=collate_label_sequences)
    val_loader   = DataLoader(val_ds,   batch_size=config['batch_size'],
                              shuffle=False, collate_fn=collate_label_sequences)
    test_loader  = (DataLoader(test_ds, batch_size=config['batch_size'],
                               shuffle=False, collate_fn=collate_label_sequences)
                    if test_ds and len(test_ds) > 0 else None)

    # ── Non-learned references ────────────────────────────────
    mode  = 'multilabel' if lmode == 'presence' else 'regression'
    pers  = persistence_baseline(val_loader, mode)
    clim  = climatology_baseline(val_loader, mode)
    print(f"  Persistence  — {_fmt_metrics(pers)}")
    print(f"  Climatology  — {_fmt_metrics(clim)}\n")

    # ── Model (fresh weights for each horizon) ────────────────
    model     = build_baseline_model(config, label_mode=lmode).to(device)
    loss_type = config.get('loss_type', 'mse')   # flattened from loss.loss_type
    class_w   = None
    cw_scheme = str(config.get('class_weights', 'none')).lower()
    if cw_scheme not in ('none', '') and mode == 'regression':
        class_w = compute_class_weights(train_loader, cw_scheme).to(device)
        print(f"  class_weights [{cw_scheme}]: {[f'{x:.2f}' for x in class_w.tolist()]}")
    criterion = ForecastLoss(prediction_mode=mode, loss_type=loss_type,
                             class_weights=class_w).to(device)
    optimizer = AdamW(model.parameters(),
                      lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=1e-6)

    # ── Training loop ─────────────────────────────────────────
    best_val_loss = float('inf')
    best_metrics  = {}
    no_improve    = 0

    for epoch in range(1, config['epochs'] + 1):
        train_m = train_one_epoch(model, train_loader, optimizer, criterion, device, mode)
        val_m   = eval_epoch(model,   val_loader,   criterion, device, mode)
        scheduler.step()

        _log_skip = {'f1_per_class', 'prec_per_class', 'rec_per_class', 'sup_per_class'}
        with open(paths['train_log'], 'a') as f:
            f.write(json.dumps({
                'epoch': epoch,
                'lr':    round(scheduler.get_last_lr()[0], 8),
                'train': {k: round(float(v), 6) for k, v in train_m.items()
                          if k not in _log_skip and isinstance(v, (int, float))},
                'val':   {k: round(float(v), 6) for k, v in val_m.items()
                          if k not in _log_skip and isinstance(v, (int, float))},
            }) + '\n')

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{config['epochs']}  "
                  f"train loss={train_m['loss']:.4f}  |  "
                  f"val loss={val_m['loss']:.4f}  MAE={val_m.get('mae', float('nan')):.4f}")

        torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'val_metrics': val_m},
                   paths['last_model'])

        if val_m['loss'] < best_val_loss:
            best_val_loss = val_m['loss']
            best_metrics  = {**val_m, 'epoch': epoch}
            no_improve    = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'config': config, 'val_metrics': val_m},
                       paths['best_model'])
            if epoch % 10 == 0 or epoch == 1:
                print(f"    ✓ Best model saved (epoch {epoch}, "
                      f"val_loss={val_m['loss']:.4f})")
        else:
            no_improve += 1
            if no_improve >= config['patience']:
                print(f"  Early stopping at epoch {epoch}")
                break

    # ── Test-set evaluation (if test split was provided) ─────────────────────
    test_metrics = {}
    if test_loader is not None:
        print(f"\n  Evaluating on test split  ({len(test_ds)} samples) ...")
        ckpt = torch.load(paths['best_model'], map_location=device)
        model.load_state_dict(ckpt['model_state'])
        test_m = eval_epoch(model, test_loader, criterion, device, mode)
        test_metrics = test_m
        print(f"  Test  — {_fmt_metrics(test_m)}")
        if mode == 'multilabel':
            _print_presence_table(test_m, pers, clim,
                                  horizon_days, best_metrics.get('epoch', -1),
                                  split='test')
    elif mode == 'multilabel':
        # No test split available — print val metrics as the final summary
        _print_presence_table(best_metrics, pers, clim,
                              horizon_days, best_metrics.get('epoch', -1),
                              split='val (no test split)')

    # ── Save metrics & plot ───────────────────────────────────
    # Make config JSON-serializable: convert set values (e.g. agency_filter) to lists
    serializable_config = {
        k: (sorted(v) if isinstance(v, set) else v)
        for k, v in config.items()
    }
    arch_name = str(config.get('arch', 'lstm')).lower()
    final = {
        'run_name':     f'{arch_name}_baseline_h{horizon_days}',
        'arch':          arch_name,
        'horizon_days':  horizon_days,
        'label_mode':    config.get('label_mode', 'presence'),
        'loss_type':     config.get('loss_type', 'mse'),
        'split_method':  config.get('split_method', 'random_val_fraction'),
        'best_epoch':    best_metrics.get('epoch', -1),
        'best_val':      best_metrics,
        'test':          test_metrics,
        'persistence':   pers,
        'climatology':   clim,
        'config':        serializable_config,
    }
    with open(paths['metrics'], 'w') as f:
        json.dump(final, f, indent=2)

    plot_training_curves(
        log_path     = paths['train_log'],
        metrics_path = paths['metrics'],
        out_path     = paths['plot'],
        pers         = pers,
        clim         = clim,
    )

    print(f"  Artifacts → {run_dir}/")
    return final


def plot_horizon_comparison(all_results: list, out_path: str):
    """
    3-panel plot comparing persistence / climatology / LSTM across all horizons.
    Automatically adapts metric labels to label_mode.
    """
    if not HAS_MPL or not all_results:
        return

    lm     = all_results[0].get('label_mode', 'presence')
    is_ml  = (lm == 'presence')
    horizons = [r['horizon_days'] for r in all_results]

    # Pick the three metrics to plot based on mode
    if is_ml:
        m1, m2, m3 = 'f1', 'precision', 'recall'
        titles = ['F1  (higher is better)',
                  'Precision  (higher is better)',
                  'Recall  (higher is better)']
    else:
        m1, m2, m3 = 'mae', 'rmse', 'r2'
        titles = ['MAE  (lower is better)',
                  'RMSE  (lower is better)',
                  'R²  (higher is better)']

    def get(results_key, metric):
        return [r[results_key].get(metric, 0) for r in all_results]

    BLUE, ORANGE, GRAY = '#378ADD', '#D85A30', '#888780'
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f'Horizon comparison  [label_mode={lm}]', fontsize=11, y=1.02)
    mk = dict(marker='o', markersize=5, lw=1.8)

    for ax, metric, title in zip(axes, [m1, m2, m3], titles):
        ax.plot(horizons, get('persistence', metric), color=GRAY,   ls='--', label='Persistence', **mk)
        ax.plot(horizons, get('climatology', metric), color=ORANGE, ls='--', label='Climatology', **mk)
        ax.plot(horizons, get('best_val',    metric), color=BLUE,             label='LSTM',       **mk)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Horizon (days)')
        ax.set_ylabel(metric.upper())
        ax.set_xticks(horizons)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Horizon comparison plot → {out_path}")


def train(config: dict, config_path: str, from_patches: bool = False):
    seed   = config.get('train_seed', 42)
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    label_mode = config.get('label_mode', 'presence')
    horizons   = config.get('horizons', [config.get('horizon_days', 1)])
    # Ensure horizons is always a list
    if isinstance(horizons, int):
        horizons = [horizons]

    # Split mode: use pre-built split JSONs when patch_dir is available
    patch_dir    = config.get('patch_dir')
    split_method = config.get('split_method', 'region')
    agencies     = config.get('agencies_list')      # list form for split loading
    split_suffix = config.get('split_dir_suffix', '')  # history/horizon sweep tag
    use_split_json = bool(patch_dir and os.path.isdir(patch_dir))

    arch_name  = str(config.get('arch', 'lstm')).lower()
    timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
    parent_dir = os.path.join(
        config.get('output_dir', 'outputs/baseline'),
        f'{arch_name}_baseline_{timestamp}')
    os.makedirs(parent_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(parent_dir, 'config.yaml'))

    print(f"\n{'='*60}")
    print(f"  Sea Ice Forecast — {arch_name.upper()} Baseline")
    print(f"{'='*60}")
    print(f"  Device      : {device}")
    print(f"  Train seed  : {seed}")
    print(f"  Horizons    : {horizons} chart(s) ahead (12-day cadence steps)")
    print(f"  Label mode  : {label_mode}")
    print(f"  Task        : {'multilabel (presence)' if label_mode == 'presence' else 'regression (fractions)'}")
    print(f"  Agencies    : {sorted(config['agency_filter']) if config.get('agency_filter') else 'ALL'}")
    print(f"  Split mode  : {'split JSON (' + split_method + ')' if use_split_json else 'random val_fraction'}")
    patch_dir_available = bool(config.get('patch_dir') and os.path.isdir(config.get('patch_dir','')))
    print(f"  Label source: {'patch label.json (fast)' if patch_dir_available else 'raw NetCDF (slow)'}")
    print(f"  Embed dim   : {config['embed_dim']}")
    print(f"  LSTM layers : {config['num_layers']}")
    history = config.get('history_len')
    print(f"  History len : {history}")
    print(f"  Epochs      : {config['epochs']}")
    print(f"  LR          : {config['lr']}")
    print(f"  Parent dir  : {parent_dir}\n")

    # ── Load label time-series once — shared across all horizons ──
    # Cache filename encodes both label_mode and agencies so a DMI cache and
    # a NIC cache never collide on the same path.
    agency_tag = ('_'.join(sorted(config['agency_filter']))
                  if config.get('agency_filter') else 'all')
    cache_path = os.path.join(
        config.get('output_dir', 'outputs/baseline'),
        f'label_cache_{label_mode}_{agency_tag}.json')

    # Prefer the precomputed patch hierarchy (label.json files) when available
    # — it is orders of magnitude faster than re-opening every NetCDF file.
    # Fall back to NetCDF only if patch_dir is not set or doesn't exist.
    patch_dir_ok = bool(config.get('patch_dir') and
                        os.path.isdir(config['patch_dir']))

    if patch_dir_ok and not from_patches:
        print("  patch_dir found — loading labels from precomputed label.json files")
        print("  (pass --from_patches=false to force NetCDF re-parse)")
        from_patches = True

    if from_patches and patch_dir_ok:
        print("  Loading labels from precomputed patch hierarchy ...")
        region_ts = build_region_timeseries_from_patches(
            config['patch_dir'],
            agency_filter=config.get('agency_filter'))
    else:
        print("  Loading labels from raw NetCDF files ...")
        region_ts = build_region_timeseries(
            config['base_dir'], cache_path=cache_path,
            label_mode=label_mode,
            agency_filter=config.get('agency_filter'))

    if not region_ts:
        print("ERROR: No label data found.")
        return

    # ── Load split JSONs (REQUIRED) ───────────────────────────────────────────
    # The split JSONs are created by the MIL flat config
    # (mil_compositional_TS/train.py — run.mode=make_splits or any training
    # run). The baseline only READS them, so both models are guaranteed to
    # train/evaluate on identical samples. There is intentionally NO fallback
    # to a random val_fraction split any more.
    if not use_split_json:
        raise RuntimeError(
            "patch_dir is not set or does not exist — the baseline requires "
            "the split JSONs created by the MIL pipeline.\n"
            "  1. Set paths.patch_dir in config.yaml to the same patch_dir as "
            "mil_compositional_TS/config_flat.yaml\n"
            "  2. Build the splits once:  cd ../mil_compositional_TS && "
            "python train.py --config config_flat.yaml --mode make_splits")

    # ── Per-horizon split loading (aligned / fair-comparison mode) ────────────
    # FAIR-COMPARISON FIX: for each horizon read the SAME per-horizon split the
    # MIL models read (splits_..._hist{H}_hor{k}) and use its baked target_date
    # verbatim, instead of re-targeting from the base (hor1) split. This scores
    # the LSTM / persistence / climatology rows on the IDENTICAL sample set as
    # CoMILCast-CG / -ST / -ST+Exo at every horizon. Set use_baked_target
    # false to recover the legacy re-target-from-base behaviour.
    use_baked = bool(config.get('use_baked_target', True))
    history   = int(config.get('history_len', 3))

    def _suffix_for(hist, hor):
        # Mirrors make_all_splits.suffix_for: (3,1) → '' (the base split);
        # every other (history, horizon) → 'hist{H}_hor{K}'.
        return '' if (hist == 3 and hor == 1) else f'hist{hist}_hor{hor}'

    def _load_splits(suffix):
        sj, miss = {}, []
        for sp in ('train', 'val', 'test'):
            try:
                sj[sp] = load_baseline_split(
                    patch_dir, sp, agencies=agencies, method=split_method,
                    suffix=suffix)
            except FileNotFoundError:
                miss.append(sp)
        return sj, miss

    # ── Train one model per horizon ───────────────────────────
    all_results = []
    for h in horizons:
        suffix = _suffix_for(history, h) if use_baked else split_suffix
        print(f"\n{'─'*60}")
        print(f"  Horizon = {h} chart(s)  [label_mode={label_mode}]  "
              f"split_method={split_method}  suffix='{suffix or '(base)'}'  "
              f"baked_target={use_baked}")
        print(f"{'─'*60}")
        split_jsons, missing = _load_splits(suffix)
        if missing:
            print(f"  [SKIP] horizon={h}: split(s) {missing} not found for "
                  f"suffix='{suffix}' (agencies={agencies}, "
                  f"method='{split_method}').\n"
                  f"         Build it first:  cd ../CoMILCast-CG "
                  f"&& python make_all_splits.py")
            continue
        for sp in ('train', 'val', 'test'):
            print(f"    {sp:5s}: {split_jsons[sp]['n_samples']} samples  "
                  f"({len(split_jsons[sp].get('regions', []))} regions)")
        run_dir = os.path.join(parent_dir, f'horizon_{h}d')
        result  = train_one_horizon(
            config, region_ts, h, run_dir, device,
            split_jsons=split_jsons, use_baked_target=use_baked,
        )
        if result:
            all_results.append(result)

    # ── Horizon comparison table ──────────────────────────────
    if all_results:
        lm    = all_results[0].get('label_mode', 'presence')
        is_ml = (lm == 'presence')

        if is_ml:
            keys  = ['f1', 'weighted_f1', 'micro_f1', 'exact_acc', 'hamming', 'jaccard']
            hdrs  = ['MACRO-F1', 'WGTD-F1', 'MICRO-F1', 'EXACT-ACC', 'HAMMING', 'JACCARD']
        else:
            keys  = ['mae', 'rmse', 'r2', 'jsd', 'tvd', 'aitchison']
            hdrs  = ['MAE', 'RMSE', 'R2', 'JSD', 'TVD', 'AITCHISON']

        hdr = '  '.join(f'{h:>10}' for h in hdrs)
        print(f"\n{'='*72}")
        print("  HORIZON COMPARISON  (macro avg across 7 classes)")
        print(f"{'='*72}")
        print(f"  {'Horizon':>8}  {'Model':<16}  {hdr}")
        print(f"  {'-'*72}")
        for r in all_results:
            h = r['horizon_days']
            arch_lbl = {'lstm': 'LSTM', 'dlinear': 'DLinear',
                        'patchtst': 'PatchTST', 'deepar': 'DeepAR',
                        'duet': 'DUET'}.get(
                r.get('arch', 'lstm'), r.get('arch', 'lstm').upper())
            for name, m in [('Persistence', r['persistence']),
                             ('Climatology', r['climatology']),
                             (arch_lbl,      r['best_val'])]:
                vals = '  '.join(f'{m.get(k, 0):>10.4f}' for k in keys)
                print(f"  {h:>6}d    {name:<16}  {vals}")
            print()

        # Save comparison JSON
        comp_path = os.path.join(parent_dir, 'horizon_comparison.json')
        with open(comp_path, 'w') as f:
            json.dump(all_results, f, indent=2)

        # Save horizon comparison plot
        plot_horizon_comparison(
            all_results,
            out_path=os.path.join(parent_dir, 'horizon_comparison.png'))

        print(f"  Comparison saved → {comp_path}")
        print(f"  All artifacts    → {parent_dir}/")

    return all_results


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def _str2bool(v: str) -> bool:
    """argparse type for tri-state bool flags (default None = 'use config').

    NOTE: the override dict feeds straight into the flat config, and
    build_baseline_model does bool(config['patchtst_revin']) — a raw string
    'false' would evaluate TRUE there, so the flag must yield a real bool.
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if v.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'expected a boolean, got {v!r}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',        default='config.yaml')
    parser.add_argument('--from_patches',  action='store_true')
    parser.add_argument('--base_dir',      default=None)
    parser.add_argument('--patch_dir',     default=None)
    parser.add_argument('--output_dir',    default=None)
    parser.add_argument('--horizon_days',  type=int,   default=None,
                        help='Single horizon — overrides horizons list in config')
    parser.add_argument('--horizons',      type=int,   nargs='+', default=None,
                        help='Multiple horizons, e.g. --horizons 1 3 5 9')
    parser.add_argument('--label_mode',    default=None,
                        choices=['presence', 'concentration'],
                        help='presence: binary 0/1 per class (default)  |  '
                             'concentration: weighted by CA/CB/CC → float fractions')
    parser.add_argument('--arch',          default=None,
                        choices=['lstm', 'dlinear', 'patchtst', 'deepar',
                                 'duet'],
                        help='Neural baseline architecture: lstm (default) | '
                             'dlinear (Zeng et al. AAAI 2023 — linear trend+'
                             'seasonal forecaster) | patchtst (Nie et al. '
                             'ICLR 2023 — channel-independent patch '
                             'transformer; top TFB-benchmark performer) | '
                             'deepar (Salinas et al. 2020 — probabilistic '
                             'LSTM + Dirichlet NLL; the ProbTS [NeurIPS 2024 '
                             'D&B] representative probabilistic row) | '
                             'duet (Qiu et al. KDD 2025 — dual-clustering '
                             'MoE + channel attention; OpenTS-Bench/TFB '
                             'leaderboard leader).')
    parser.add_argument('--patchtst_revin', type=_str2bool, default=None,
                        help='Override baseline.patchtst_revin. The norm-only '
                             'instance norm standardises EACH class series over '
                             'the (3-step) window, which erases the per-channel '
                             'LEVEL — i.e. the class fraction itself — before '
                             'the cross-channel softmax head. On this '
                             'compositional target that is destructive: use '
                             '--patchtst_revin false.')
    parser.add_argument('--duet_revin',    type=_str2bool, default=None,
                        help='Override baseline.duet_revin. Same level-erasure '
                             'problem as --patchtst_revin (DUET normalises the '
                             'series before the TCM experts, and the head reads '
                             'only from those expert features).')
    parser.add_argument('--embed_dim',     type=int,   default=None)
    parser.add_argument('--num_layers',    type=int,   default=None)
    parser.add_argument('--train_seed',    type=int,   default=None,
                        help='PAPER: override training.train_seed (neural LSTM '
                             'seed sweep). Deterministic baselines ignore it.')
    parser.add_argument('--history_len',   type=int,   default=None,
                        help='PAPER: override data.history_len (H-sweep). In '
                             'aligned mode this also selects the per-sample split '
                             'suffix hist{H}_hor{K}, so pair with --horizons 1 to '
                             'sweep the input window at a fixed horizon.')
    parser.add_argument('--epochs',        type=int,   default=None)
    parser.add_argument('--batch_size',    type=int,   default=None)
    parser.add_argument('--lr',            type=float, default=None)
    parser.add_argument('--agencies',      nargs='+', default=None,
                        help='Override filter.agencies, e.g. --agencies DMI NIC')
    parser.add_argument('--split_method',  default=None,
                        choices=['region', 'temporal', 'spatiotemporal'],
                        help='Which split JSON folder to load for train/val/test. '
                             'Overrides training.split_method in config. '
                             'Requires patch_dir to be set. '
                             'If omitted or folder not found, falls back to '
                             'random val_fraction split.')
    args = parser.parse_args()

    overrides = {k: v for k, v in vars(args).items()
                 if k not in ('config', 'from_patches', 'agencies',
                              'split_method') and v is not None}

    # --horizon_days overrides the horizons list
    if overrides.get('horizon_days'):
        overrides['horizons'] = [overrides.pop('horizon_days')]

    config = load_config(args.config, overrides)

    # --agencies CLI flag overrides filter.agencies from config
    if args.agencies:
        config['agency_filter'] = {a.upper() for a in args.agencies}
        config['agencies_list'] = list(args.agencies)

    # --split_method CLI flag overrides training.split_method from config
    if args.split_method:
        config['split_method'] = args.split_method

    print(f"Config: {args.config}")
    train(config, args.config, from_patches=args.from_patches)