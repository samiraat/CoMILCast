#!/usr/bin/env python3
"""
Paper: Experimental Evaluation > Baselines, family (3): the zero-shot Chronos-2
row (Ansari et al. 2025).  Deterministic, so it is run once per split.

chronos_eval.py — Chronos-2 zero-shot foundation-model baseline
================================================================
Evaluates Amazon's Chronos-2 pretrained time-series foundation model
(chronos-forecasting >= 2.0, weights: amazon/chronos-2) ZERO-SHOT on the
same aligned per-horizon splits + baked targets as every other row in this
folder. No training, no seed sweep — like the classical rows, one run is
the result (the direct multi-quantile head is deterministic).

Adaptation to the compositional task:
  * Each sample's observed history (up to history_len=3 steps, 7 ice-class
    proportion channels) is passed as ONE multivariate context — Chronos-2
    forecasts the 7 channels jointly (its native multivariate mode).
  * prediction_length = horizon (charts ahead); the h-th step's mean
    forecast is taken as the point prediction.
  * Chronos-2 knows nothing about the simplex, so the raw per-channel
    forecast is projected onto it: clamp at 0 and renormalise (uniform
    fallback if everything is clamped). Metrics are then the shared
    compositional set, comparable with all other rows.

Caveat (stated in the paper): the model sees a 3-step context vs the 512+
it was pretrained on, and its pretraining corpus contains no ice-chart
compositions — this row measures what a generic pretrained forecaster
delivers out of the box, which is exactly the foundation-model question.

Usage:
    python chronos_eval.py --config config_baseline.yaml --split_method temporal \
        --output_dir runs/temporal/chronos2_seed42
"""

import os
import json
import shutil
import argparse
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (SplitSeaIceLabelDataset,
                  collate_label_sequences,
                  build_region_timeseries,
                  build_region_timeseries_from_patches,
                  load_baseline_split,
                  gap_for_horizon)
from baseline_train import (load_config, set_seed, compute_metrics,
                            _fmt_metrics, persistence_baseline,
                            climatology_baseline)

NUM_CLASSES = 7


# ─────────────────────────────────────────────────────────────
# Zero-shot inference
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def chronos_forecast(pipeline, loader, horizon: int) -> dict:
    """Zero-shot forecast every sample in the loader; shared metrics."""
    preds, targets = [], []
    for x, y, lengths, _ in loader:
        contexts = []
        for i in range(x.size(0)):
            L = max(1, int(lengths[i]))
            # (C, L) multivariate context of observed steps only (no padding)
            contexts.append({'target': x[i, :L].T.contiguous().numpy()})

        _, means = pipeline.predict_quantiles(
            contexts, prediction_length=horizon, quantile_levels=[0.5])

        for m in means:                       # m: (C, horizon)
            p = torch.as_tensor(np.asarray(m[:, -1]), dtype=torch.float32)
            p = p.clamp_min(0.0)              # project onto the simplex
            s = p.sum()
            p = (p / s) if s > 1e-8 else torch.full_like(p, 1.0 / p.numel())
            preds.append(p)
        targets.append(y)

    return compute_metrics(torch.stack(preds), torch.cat(targets), 'regression')


def run_one_horizon(pipeline, config: dict, region_ts: dict,
                    horizon: int, run_dir: str, split_jsons: dict,
                    use_baked_target: bool) -> dict:
    os.makedirs(run_dir, exist_ok=True)
    lmode = config.get('label_mode', 'concentration')
    if lmode == 'presence':
        raise SystemExit("Chronos-2 baseline is regression-only "
                         "(compositional targets); label_mode=presence unsupported.")

    gap_for_h = gap_for_horizon(horizon, config.get('max_gap_days'))
    shared_kwargs = dict(
        region_timeseries = region_ts,
        label_mode        = lmode,
        max_seq_len       = config['history_len'],
        horizon_steps     = horizon,
        max_gap_days      = gap_for_h,
        use_baked_target  = use_baked_target,
    )
    val_ds  = SplitSeaIceLabelDataset(
        samples=split_jsons['val']['samples'], **shared_kwargs)
    test_ds = (SplitSeaIceLabelDataset(
        samples=split_jsons.get('test', {}).get('samples', []), **shared_kwargs)
        if 'test' in split_jsons else None)

    if len(val_ds) == 0:
        print(f"  [SKIP] horizon={horizon} — no validation samples.")
        return {}

    bs = int(config.get('chronos_batch_size', 64))
    val_loader  = DataLoader(val_ds, batch_size=bs, shuffle=False,
                             collate_fn=collate_label_sequences)
    test_loader = (DataLoader(test_ds, batch_size=bs, shuffle=False,
                              collate_fn=collate_label_sequences)
                   if test_ds and len(test_ds) > 0 else None)
    print(f"  val={len(val_ds)}" + (f"  test={len(test_ds)}" if test_loader else ""))

    # References on the same loaders (canonical source for the table rows).
    pers = persistence_baseline(val_loader, 'regression')
    clim = climatology_baseline(val_loader, 'regression')
    print(f"  Persistence  — {_fmt_metrics(pers)}")
    print(f"  Climatology  — {_fmt_metrics(clim)}")

    val_m = chronos_forecast(pipeline, val_loader, horizon)
    print(f"  Chronos-2 (val)  — {_fmt_metrics(val_m)}")

    test_m, pers_test, clim_test = {}, {}, {}
    if test_loader:
        test_m    = chronos_forecast(pipeline, test_loader, horizon)
        pers_test = persistence_baseline(test_loader, 'regression')
        clim_test = climatology_baseline(test_loader, 'regression')
        print(f"  Chronos-2 (test) — {_fmt_metrics(test_m)}")

    final = {
        'horizon_days':     horizon,
        'label_mode':       lmode,
        'model_type':       'chronos2',
        'chronos_model':    config.get('chronos_model', 'amazon/chronos-2'),
        'persistence':      pers,
        'climatology':      clim,
        'persistence_test': pers_test,
        'climatology_test': clim_test,
        'best_val':         val_m,     # zero-shot: 'best_val' == the only val pass
        'test':             test_m,
    }
    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(final, f, indent=2)
    return final


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run(config: dict, config_path: str):
    set_seed(config.get('train_seed', 42))
    horizons = config.get('horizons', [config.get('horizon_days', 1)])
    if isinstance(horizons, int):
        horizons = [horizons]

    patch_dir    = config.get('patch_dir')
    split_method = config.get('split_method', 'region')
    agencies     = config.get('agencies_list')
    use_baked    = bool(config.get('use_baked_target', True))
    history      = int(config.get('history_len', 3))
    model_id     = config.get('chronos_model', 'amazon/chronos-2')

    if not (patch_dir and os.path.isdir(patch_dir)):
        raise RuntimeError("patch_dir is not set or missing — the aligned "
                           "splits require the MIL pipeline's split JSONs.")

    timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
    parent_dir = os.path.join(config.get('output_dir', 'runs/chronos2'),
                              f'chronos2_baseline_{timestamp}')
    os.makedirs(parent_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(parent_dir, 'config.yaml'))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"  Sea Ice Forecast — Chronos-2 Zero-Shot Baseline")
    print(f"{'='*60}")
    print(f"  Model       : {model_id}  (zero-shot, no training)")
    print(f"  Device      : {device}")
    print(f"  Horizons    : {horizons} chart(s) ahead")
    print(f"  Split       : {split_method}  (aligned, baked_target={use_baked})")
    print(f"  Parent dir  : {parent_dir}\n")

    from chronos import BaseChronosPipeline
    pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)

    print("  Loading labels from precomputed patch hierarchy ...")
    region_ts = build_region_timeseries_from_patches(
        patch_dir, agency_filter=config.get('agency_filter'))
    if not region_ts:
        raise RuntimeError("No label data found.")

    def _suffix_for(hist, hor):
        return '' if (hist == 3 and hor == 1) else f'hist{hist}_hor{hor}'

    all_results = []
    for h in horizons:
        suffix = _suffix_for(history, h)
        print(f"\n{'─'*60}")
        print(f"  Horizon = {h} chart(s)  suffix='{suffix or '(base)'}'")
        print(f"{'─'*60}")
        split_jsons, missing = {}, []
        for sp in ('train', 'val', 'test'):
            try:
                split_jsons[sp] = load_baseline_split(
                    patch_dir, sp, agencies=agencies, method=split_method,
                    suffix=suffix)
            except FileNotFoundError:
                missing.append(sp)
        if any(sp in missing for sp in ('val', 'test')):
            print(f"  [SKIP] horizon={h}: split(s) {missing} not found.")
            continue

        result = run_one_horizon(
            pipeline, config, region_ts, h,
            os.path.join(parent_dir, f'horizon_{h}d'),
            split_jsons, use_baked)
        if result:
            all_results.append(result)

    if all_results:
        comp_path = os.path.join(parent_dir, 'horizon_comparison.json')
        with open(comp_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Comparison saved → {comp_path}")

        keys = ['mae', 'rmse', 'r2', 'jsd', 'tvd', 'aitchison']
        print(f"\n  {'Horizon':>8}  {'Model':<14}  "
              + '  '.join(f'{k.upper():>10}' for k in keys))
        for r in all_results:
            for name, block in [('Persistence', r['persistence_test'] or r['persistence']),
                                ('Chronos-2',   r['test'] or r['best_val'])]:
                vals = '  '.join(f"{block.get(k, float('nan')):>10.4f}" for k in keys)
                print(f"  {r['horizon_days']:>6}d    {name:<14}  {vals}")

    return all_results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',       default='config_baseline.yaml')
    ap.add_argument('--output_dir',   default=None)
    ap.add_argument('--horizons',     type=int, nargs='+', default=None)
    ap.add_argument('--split_method', default=None,
                    choices=['region', 'temporal', 'spatiotemporal'])
    ap.add_argument('--chronos_model', default=None,
                    help='HF model id (default amazon/chronos-2)')
    ap.add_argument('--agencies',     nargs='+', default=None)
    args = ap.parse_args()

    overrides = {k: v for k, v in vars(args).items()
                 if k not in ('config', 'agencies', 'split_method')
                 and v is not None}
    config = load_config(args.config, overrides)
    if args.agencies:
        config['agency_filter'] = {a.upper() for a in args.agencies}
        config['agencies_list'] = list(args.agencies)
    if args.split_method:
        config['split_method'] = args.split_method

    run(config, args.config)
