"""
Paper: Experimental Evaluation > Baselines, families (1) and (2): writes the
ALR-drift row plus the persistence and history-mean climatology reference rows.

classical_train.py  —  Classical Compositional Forecasting Family
==================================================================
Evaluates the classical (non-neural) compositional forecasters — VAR or
ARIMA on the ALR-transformed label series — against the SAME split JSONs,
samples and metrics as baseline_compositional_TS, so the numbers drop
straight into the existing comparison tables.

There is NO gradient training: each forecaster fits a fresh classical
model on every sample's input window and forecasts `horizon_steps` ahead
(see classical_model.py).  We therefore just *evaluate* on val and test
and emit the same metrics.json / horizon_comparison.json artefacts as the
LSTM baseline (the 'best_val' slot holds the val-set metrics, 'test' the
test-set metrics).

Usage
-----
  python classical_train.py --config config.yaml
  python classical_train.py --config config.yaml --model_type arima
  python classical_train.py --config config.yaml --horizons 1 3 5
"""

import os
import json
import argparse
import shutil
import yaml
from datetime import datetime

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from data import (SplitSeaIceLabelDataset,
                            collate_label_sequences,
                            build_region_timeseries,
                            build_region_timeseries_from_patches,
                            load_baseline_split,
                            gap_for_horizon)
from classical_model import build_classical_model

CLASS_NAMES = [
    'New/Nilas', 'Young', 'Thin FY', 'Med/Thick FY',
    'Old', 'Glacier', 'Water',
]
NUM_CLASSES = 7


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str, overrides: dict = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    flat = {}
    flat.update(cfg.get('paths',     {}))
    flat.update(cfg.get('data',      {}))
    flat.update(cfg.get('training',  {}))
    flat.update(cfg.get('classical', {}))   # classical block overrides shared keys

    filter_agencies = cfg.get('filter', {}).get('agencies', None)
    flat['agency_filter'] = (
        {a.upper() for a in filter_agencies} if filter_agencies else None)
    flat['agencies_list'] = list(filter_agencies) if filter_agencies else None

    flat['split_method'] = (
        cfg.get('training', {}).get('split_method') or 'region')

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                flat[k] = v

    flat.setdefault('train_seed',   42)
    flat.setdefault('horizon_days',  1)
    flat.setdefault('horizons', [1, 2, 3])
    flat.setdefault('label_mode', 'concentration')
    flat.setdefault('history_len',  3)
    flat.setdefault('batch_size',   8)
    # classical defaults
    flat.setdefault('model_type',  'var')
    flat.setdefault('alr_ref',      NUM_CLASSES - 1)   # water
    flat.setdefault('zero_delta',   1e-4)
    flat.setdefault('var_order',    1)
    flat.setdefault('arima_order', [1, 0, 0])
    flat.setdefault('trend',       'c')
    return flat


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─────────────────────────────────────────────────────────────
# Metrics  (identical definitions to baseline_compositional_TS so the
# classical numbers are directly comparable)
# ─────────────────────────────────────────────────────────────

def compute_metrics(preds: torch.Tensor, targets: torch.Tensor,
                    prediction_mode: str = 'regression',
                    presence_threshold: float = 0.0) -> dict:
    if prediction_mode == 'multilabel':
        binary = (preds >= 0.5).float()
        tp = (binary * targets).sum(0)
        fp = (binary * (1 - targets)).sum(0)
        fn = ((1 - binary) * targets).sum(0)
        tn = ((1 - binary) * (1 - targets)).sum(0)
        prec_pc = tp / (tp + fp + 1e-8)
        rec_pc  = tp / (tp + fn + 1e-8)
        f1_pc   = 2 * prec_pc * rec_pc / (prec_pc + rec_pc + 1e-8)
        sup_pc  = targets.sum(0).int()
        spec_pc = tn / (tn + fp + 1e-8)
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
        hamming = (binary != targets).float().mean().item()
        inter = (binary * targets).sum(1)
        union = ((binary + targets).clamp(max=1)).sum(1)
        jaccard = (inter / (union + 1e-8)).mean().item()
        pred_card = binary.sum(1).mean().item()
        true_card = targets.sum(1).mean().item()
        return {
            'f1': macro_f1, 'precision': macro_prec, 'recall': macro_rec,
            'specificity': macro_spec, 'weighted_f1': weighted_f1,
            'micro_f1': micro_f1, 'exact_acc': exact_acc, 'hamming': hamming,
            'jaccard': jaccard, 'pred_card': pred_card, 'true_card': true_card,
            'f1_per_class': f1_pc.tolist(), 'prec_per_class': prec_pc.tolist(),
            'rec_per_class': rec_pc.tolist(), 'spec_per_class': spec_pc.tolist(),
            'sup_per_class': sup_pc.tolist(),
        }
    else:
        diff   = preds - targets
        mae    = diff.abs().mean().item()
        rmse   = diff.pow(2).mean().sqrt().item()
        ss_res = diff.pow(2).sum().item()
        ss_tot = (targets - targets.mean()).pow(2).sum().item()
        r2     = 1.0 - ss_res / (ss_tot + 1e-8)

        eps = 1e-12
        p = preds.clamp(min=0);  p = p / (p.sum(-1, keepdim=True) + eps)
        q = targets.clamp(min=0); q = q / (q.sum(-1, keepdim=True) + eps)
        kl = F.kl_div(p.clamp(min=eps).log(), q, reduction='batchmean').item()
        pc = p.clamp(min=eps); qc = q.clamp(min=eps)
        m_ = 0.5 * (pc + qc)
        jsd = (0.5 * ((pc * (pc.log() - m_.log())).sum(-1)
                      + (qc * (qc.log() - m_.log())).sum(-1))
               / float(np.log(2.0))).mean().item()
        tvd = (0.5 * (p - q).abs().sum(-1)).mean().item()
        hellinger = ((0.5 * (p.sqrt() - q.sqrt()).pow(2).sum(-1))
                     .sqrt().mean().item())
        ce = 1e-6
        pa = (p + ce); pa = pa / pa.sum(-1, keepdim=True)
        qa = (q + ce); qa = qa / qa.sum(-1, keepdim=True)
        clr_p = pa.log() - pa.log().mean(-1, keepdim=True)
        clr_q = qa.log() - qa.log().mean(-1, keepdim=True)
        aitchison = (clr_p - clr_q).pow(2).sum(-1).sqrt().mean().item()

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
        macro_mae = (per_class_mae / targets.mean(0).clamp(min=1e-6)).mean().item()

        return {'mae': mae, 'macro_mae': round(macro_mae, 6), 'rmse': rmse, 'r2': r2,
                'kl_div': kl, 'jsd': jsd, 'tvd': tvd,
                'hellinger': hellinger, 'aitchison': aitchison,
                'top1_acc': round(top1, 6),
                'presence_threshold': thr,
                'presence_macro_f1': round(macro_f1, 6),
                'presence_micro_f1': round(micro_f1, 6),
                'presence_weighted_f1': round(weighted_f1, 6),
                'per_class_mae': {CLASS_NAMES[i]: round(per_class_mae[i].item(), 6)
                                  for i in range(NUM_CLASSES)},
                'per_class_presence_f1': {CLASS_NAMES[i]: round(f1_pc[i].item(), 6)
                                          for i in range(NUM_CLASSES)},
                'per_class_support': {CLASS_NAMES[i]: int(sup_pc[i].item())
                                      for i in range(NUM_CLASSES)}}


def _fmt_metrics(m: dict) -> str:
    _skip = {'loss', 'f1_per_class', 'prec_per_class', 'rec_per_class',
             'spec_per_class', 'sup_per_class'}
    parts = []
    for k, v in m.items():
        if k in _skip or not isinstance(v, (int, float)):
            continue
        parts.append(f"{k.upper()}={v:.4f}")
    return '  '.join(parts)


# ─────────────────────────────────────────────────────────────
# Non-learned reference baselines  (same as baseline_compositional_TS)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def persistence_baseline(loader, prediction_mode='regression') -> dict:
    preds, targets = [], []
    for x, y, lengths, _ in loader:
        for i in range(x.size(0)):
            preds.append(x[i, lengths[i] - 1].unsqueeze(0))
            targets.append(y[i].unsqueeze(0))
    return compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)


@torch.no_grad()
def climatology_baseline(loader, prediction_mode='regression') -> dict:
    preds, targets = [], []
    for x, y, lengths, _ in loader:
        for i in range(x.size(0)):
            L = lengths[i].item()
            preds.append(x[i, :L].mean(0).unsqueeze(0))
            targets.append(y[i].unsqueeze(0))
    return compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)


# ─────────────────────────────────────────────────────────────
# Classical model evaluation (replaces the gradient training loop)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_classical(model, loader, prediction_mode='regression') -> dict:
    """Run the classical forecaster over every sample window in `loader`."""
    preds, targets = [], []
    for x, y, lengths, _ in loader:
        for i in range(x.size(0)):
            L = int(lengths[i].item())
            window = x[i, :L].cpu().numpy()           # (L, 7) composition
            pred   = model.predict(window)             # (7,)
            preds.append(torch.from_numpy(np.asarray(pred)).float().unsqueeze(0))
            targets.append(y[i].unsqueeze(0))
    return compute_metrics(torch.cat(preds), torch.cat(targets), prediction_mode)


def run_one_horizon(config: dict, region_ts: dict, horizon_days: int,
                    run_dir: str, split_jsons: dict,
                    use_baked_target: bool = False) -> dict:
    """Evaluate the classical forecaster for one horizon and save artefacts."""
    os.makedirs(run_dir, exist_ok=True)
    lmode = config.get('label_mode', 'concentration')
    mode  = 'multilabel' if lmode == 'presence' else 'regression'

    # Per-horizon gap so long horizons (4-8) keep samples instead of being
    # silently filtered to zero by the single base gap; matches the frozen sweep.
    # Ignored in baked-target mode (the per-horizon split already filtered).
    gap_for_h = gap_for_horizon(horizon_days, config.get('max_gap_days'))
    print(f"  max_gap_days = {gap_for_h}  (horizon={horizon_days})  "
          f"baked_target={use_baked_target}")

    shared_kwargs = dict(
        region_timeseries = region_ts,
        label_mode        = lmode,
        max_seq_len       = config['history_len'],
        horizon_steps     = horizon_days,
        max_gap_days      = gap_for_h,
        use_baked_target  = use_baked_target,
    )
    val_ds  = SplitSeaIceLabelDataset(
        samples=split_jsons['val']['samples'], **shared_kwargs)
    test_ds = (SplitSeaIceLabelDataset(
        samples=split_jsons.get('test', {}).get('samples', []), **shared_kwargs)
        if 'test' in split_jsons else None)

    if len(val_ds) == 0:
        print(f"  [SKIP] horizon={horizon_days} — no validation samples.")
        return {}

    val_loader  = DataLoader(val_ds, batch_size=config['batch_size'],
                             shuffle=False, collate_fn=collate_label_sequences)
    test_loader = (DataLoader(test_ds, batch_size=config['batch_size'],
                              shuffle=False, collate_fn=collate_label_sequences)
                   if test_ds and len(test_ds) > 0 else None)

    print(f"  val={len(val_ds)}" + (f"  test={len(test_ds)}" if test_loader else ""))

    # ── Non-learned references ────────────────────────────────
    pers = persistence_baseline(val_loader, mode)
    clim = climatology_baseline(val_loader, mode)
    print(f"  Persistence  — {_fmt_metrics(pers)}")
    print(f"  Climatology  — {_fmt_metrics(clim)}")

    # ── Classical forecaster ──────────────────────────────────
    model   = build_classical_model(config, horizon=horizon_days)
    val_m   = evaluate_classical(model, val_loader, mode)
    print(f"  Classical (val)  — {_fmt_metrics(val_m)}")

    test_m = {}
    pers_test, clim_test = {}, {}
    if test_loader:
        test_model = build_classical_model(config, horizon=horizon_days)
        test_m = evaluate_classical(test_model, test_loader, mode)
        # Reference baselines on the TEST split too, so make_paper_table.py has a
        # single canonical source for the climatology/persistence rows on the
        # same split it reports the learned models on.
        pers_test = persistence_baseline(test_loader, mode)
        clim_test = climatology_baseline(test_loader, mode)
        print(f"  Classical (test) — {_fmt_metrics(test_m)}")

    fb = model.fallback_counts
    print(f"  fallback ladder (val): {fb}")

    final = {
        'horizon_days':  horizon_days,
        'label_mode':    lmode,
        'model_type':    config.get('model_type'),
        'persistence':      pers,
        'climatology':      clim,
        'persistence_test': pers_test,
        'climatology_test': clim_test,
        'best_val':      val_m,        # 'best_val' slot keeps comparison code happy
        'test':          test_m,
        'fallback_counts': fb,
        'config':        {k: v for k, v in config.items()
                          if isinstance(v, (int, float, str, list))},
    }
    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(final, f, indent=2)
    return final


# ─────────────────────────────────────────────────────────────
# Horizon comparison plot (Persistence / Climatology / Classical)
# ─────────────────────────────────────────────────────────────

def plot_horizon_comparison(all_results: list, out_path: str):
    if not HAS_MPL or not all_results:
        return
    lm    = all_results[0].get('label_mode', 'concentration')
    is_ml = (lm == 'presence')
    horizons = [r['horizon_days'] for r in all_results]
    if is_ml:
        m1, m2, m3 = 'f1', 'precision', 'recall'
        titles = ['F1 (↑)', 'Precision (↑)', 'Recall (↑)']
    else:
        m1, m2, m3 = 'mae', 'rmse', 'r2'
        titles = ['MAE (↓)', 'RMSE (↓)', 'R² (↑)']

    def get(key, metric):
        return [r[key].get(metric, 0) for r in all_results]

    BLUE, ORANGE, GRAY = '#378ADD', '#D85A30', '#888780'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': 0.25, 'grid.linestyle': '--'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    model_label = f"Classical ({all_results[0].get('model_type', 'var')})"
    fig.suptitle(f'Horizon comparison  [label_mode={lm}]', fontsize=11, y=1.02)
    mk = dict(marker='o', markersize=5, lw=1.8)
    for ax, metric, title in zip(axes, [m1, m2, m3], titles):
        ax.plot(horizons, get('persistence', metric), color=GRAY,   ls='--', label='Persistence', **mk)
        ax.plot(horizons, get('climatology', metric), color=ORANGE, ls='--', label='Climatology', **mk)
        ax.plot(horizons, get('best_val',    metric), color=BLUE,            label=model_label,   **mk)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Horizon (steps)')
        ax.set_ylabel(metric.upper())
        ax.set_xticks(horizons)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Horizon comparison plot → {out_path}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run(config: dict, config_path: str, from_patches: bool = False):
    set_seed(config.get('train_seed', 42))
    label_mode = config.get('label_mode', 'concentration')
    horizons   = config.get('horizons', [config.get('horizon_days', 1)])
    if isinstance(horizons, int):
        horizons = [horizons]

    patch_dir    = config.get('patch_dir')
    split_method = config.get('split_method', 'region')
    agencies     = config.get('agencies_list')
    split_suffix = config.get('split_dir_suffix', '')
    use_split_json = bool(patch_dir and os.path.isdir(patch_dir))

    timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
    parent_dir = os.path.join(
        config.get('output_dir', 'runs/classical'),
        f"classical_{config.get('model_type','var')}_{timestamp}")
    os.makedirs(parent_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(parent_dir, 'config.yaml'))

    print(f"\n{'='*60}")
    print(f"  Sea Ice Forecast — Classical Compositional Family")
    print(f"{'='*60}")
    print(f"  Model type  : {config.get('model_type')}  (on ALR-transformed series)")
    print(f"  ALR ref     : class {config.get('alr_ref')} ({CLASS_NAMES[config.get('alr_ref')]})")
    if config.get('model_type') == 'var':
        print(f"  VAR order   : {config.get('var_order')}")
    elif config.get('model_type') == 'arima':
        print(f"  ARIMA order : {tuple(config.get('arima_order'))}")
    print(f"  Horizons    : {horizons} chart(s) ahead (12-day cadence steps)")
    print(f"  Label mode  : {label_mode}")
    print(f"  Agencies    : {sorted(config['agency_filter']) if config.get('agency_filter') else 'ALL'}")
    print(f"  History len : {config.get('history_len')}")
    print(f"  Parent dir  : {parent_dir}\n")

    # ── Load label time-series (precomputed patch hierarchy preferred) ──
    patch_dir_ok = bool(patch_dir and os.path.isdir(patch_dir))
    if patch_dir_ok and not from_patches:
        from_patches = True
    agency_tag = ('_'.join(sorted(config['agency_filter']))
                  if config.get('agency_filter') else 'all')
    if from_patches and patch_dir_ok:
        print("  Loading labels from precomputed patch hierarchy ...")
        region_ts = build_region_timeseries_from_patches(
            patch_dir, agency_filter=config.get('agency_filter'))
    else:
        cache_path = os.path.join(
            config.get('output_dir', 'runs/classical'),
            f'label_cache_{label_mode}_{agency_tag}.json')
        print("  Loading labels from raw NetCDF files ...")
        region_ts = build_region_timeseries(
            config['base_dir'], cache_path=cache_path,
            label_mode=label_mode, agency_filter=config.get('agency_filter'))

    if not region_ts:
        print("ERROR: No label data found.")
        return

    if not use_split_json:
        raise RuntimeError(
            "patch_dir is not set or does not exist — the classical models "
            "require the split JSONs created by the MIL pipeline. Build them "
            "with mil_compositional_TS/train.py --mode make_splits.")

    # ── Per-horizon split loading (aligned / fair-comparison mode) ────────────
    # Each horizon reads its OWN per-horizon split (splits_..._hist{H}_hor{k})
    # and uses that split's baked target — the SAME samples the MIL models are
    # scored on. Set use_baked_target false to recover re-target-from-base.
    use_baked = bool(config.get('use_baked_target', True))
    history   = int(config.get('history_len', 3))

    def _suffix_for(hist, hor):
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

    # ── Evaluate one model per horizon ────────────────────────
    all_results = []
    for h in horizons:
        suffix = _suffix_for(history, h) if use_baked else split_suffix
        print(f"\n{'─'*60}")
        print(f"  Horizon = {h} step(s)  [model={config.get('model_type')}, "
              f"label_mode={label_mode}]  suffix='{suffix or '(base)'}'  "
              f"baked_target={use_baked}")
        print(f"{'─'*60}")
        split_jsons, missing = _load_splits(suffix)
        if 'val' in missing or 'test' in missing:
            print(f"  [SKIP] horizon={h}: split(s) {missing} not found for "
                  f"suffix='{suffix}' (agencies={agencies}, method='{split_method}').")
            continue
        for sp in ('train', 'val', 'test'):
            if sp in split_jsons:
                print(f"    {sp:5s}: {split_jsons[sp]['n_samples']} samples")
        run_dir = os.path.join(parent_dir, f'horizon_{h}d')
        result  = run_one_horizon(config, region_ts, h, run_dir, split_jsons,
                                  use_baked_target=use_baked)
        if result:
            all_results.append(result)

    # ── Horizon comparison table ──────────────────────────────
    if all_results:
        is_ml = (all_results[0].get('label_mode') == 'presence')
        if is_ml:
            keys = ['f1', 'weighted_f1', 'micro_f1', 'exact_acc', 'hamming', 'jaccard']
            hdrs = ['MACRO-F1', 'WGTD-F1', 'MICRO-F1', 'EXACT-ACC', 'HAMMING', 'JACCARD']
        else:
            keys = ['mae', 'rmse', 'r2', 'jsd', 'tvd', 'aitchison']
            hdrs = ['MAE', 'RMSE', 'R2', 'JSD', 'TVD', 'AITCHISON']
        hdr = '  '.join(f'{h:>10}' for h in hdrs)
        mtag = f"Classical-{config.get('model_type','var')}"
        print(f"\n{'='*72}")
        print("  HORIZON COMPARISON  (macro avg across 7 classes)")
        print(f"{'='*72}")
        print(f"  {'Horizon':>8}  {'Model':<16}  {hdr}")
        print(f"  {'-'*72}")
        for r in all_results:
            h = r['horizon_days']
            for name, m in [('Persistence', r['persistence']),
                            ('Climatology', r['climatology']),
                            (mtag,          r['best_val'])]:
                vals = '  '.join(f'{m.get(k, 0):>10.4f}' for k in keys)
                print(f"  {h:>6}d    {name:<16}  {vals}")
            print()
        comp_path = os.path.join(parent_dir, 'horizon_comparison.json')
        with open(comp_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        plot_horizon_comparison(
            all_results, out_path=os.path.join(parent_dir, 'horizon_comparison.png'))
        print(f"  Comparison saved → {comp_path}")
        print(f"  All artifacts    → {parent_dir}/")
    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',       default='config.yaml')
    parser.add_argument('--from_patches', action='store_true')
    parser.add_argument('--base_dir',     default=None)
    parser.add_argument('--patch_dir',    default=None)
    parser.add_argument('--output_dir',   default=None)
    parser.add_argument('--horizon_days', type=int, default=None)
    parser.add_argument('--horizons',     type=int, nargs='+', default=None)
    parser.add_argument('--history_len',  type=int, default=None,
                        help='PAPER: override data.history_len (H-sweep). In '
                             'aligned mode this selects the split suffix '
                             'hist{H}_hor{K}; pair with --horizons 1.')
    parser.add_argument('--model_type',   default=None,
                        choices=['var', 'arima', 'drift', 'persistence'])
    parser.add_argument('--var_order',    type=int, default=None)
    parser.add_argument('--label_mode',   default=None,
                        choices=['concentration', 'presence'])
    parser.add_argument('--split_method', default=None,
                        choices=['region', 'temporal', 'spatiotemporal'],
                        help='Overrides training.split_method in config.')
    args = parser.parse_args()

    overrides = {
        'base_dir':     args.base_dir,
        'patch_dir':    args.patch_dir,
        'output_dir':   args.output_dir,
        'horizons':     args.horizons,
        'horizon_days': args.horizon_days,
        'history_len':  args.history_len,
        'model_type':   args.model_type,
        'var_order':    args.var_order,
        'label_mode':   args.label_mode,
        'split_method': args.split_method,
    }
    if args.horizon_days is not None and args.horizons is None:
        overrides['horizons'] = [args.horizon_days]

    config = load_config(args.config, overrides=overrides)
    run(config, args.config, from_patches=args.from_patches)
