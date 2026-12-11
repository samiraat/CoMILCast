#!/usr/bin/env python3
"""make_paper_table.py — ONE unified per-horizon table for the paper.

Merges the four baseline families that this folder produces into a single table
per horizon, instead of the (redundant) per-script tables where both
classical_train.py and baseline_train.py each re-report persistence/climatology:

    Horizon H
      Climatology        ...
      Persistence        ...
      Classical-VAR      ...
      LSTM (mean±std)    ...   ← averaged over the 5 seed runs

Sources (all read-only; nothing is retrained here):
  * Climatology / Persistence / Classical-VAR  → the classical run's
    horizon_comparison.json  (single canonical source for the reference rows).
  * LSTM  → the 5 seed runs' horizon_comparison.json, averaged per horizon.

The classical run stores split-specific reference metrics:
  split=test → persistence_test / climatology_test  +  the 'test' block
  split=val  → persistence      / climatology       +  the 'best_val' block
so every row in a given table is reported on the SAME split.

Usage:
    python make_paper_table.py                       # test split, VAR classical
    python make_paper_table.py --split val
    python make_paper_table.py --model_type arima
"""
from __future__ import annotations
import os, re, json, glob, csv, argparse, math
from collections import defaultdict

# Metric columns per task (must exist in each method's metric dict).
REG_KEYS  = ['mae', 'rmse', 'r2', 'jsd', 'tvd', 'aitchison']
REG_HDRS  = ['MAE', 'RMSE', 'R2', 'JSD', 'TVD', 'AITCHISON']
ML_KEYS   = ['f1', 'weighted_f1', 'micro_f1', 'exact_acc', 'hamming', 'jaccard']
ML_HDRS   = ['MACRO-F1', 'WGTD-F1', 'MICRO-F1', 'EXACT-ACC', 'HAMMING', 'JACCARD']

# Neural seed-run families: {row name: runs-dir prefix}. Each family's seed
# dirs look like  runs/<split>/<prefix><seed>/<run>/horizon_comparison.json.
NEURAL_FAMILIES = {
    'LSTM':     'baseline_neural_seed',
    'DLinear':  'dlinear_seed',
    'PatchTST': 'patchtst_norevin_seed',
    'DeepAR':   'deepar_seed',
    'DUET':     'duet_norevin_seed',
    # Chronos-2 is zero-shot (no training seed); the single deterministic run
    # lives under chronos2_seed42 so the family scan stays uniform (n=1 row).
    'Chronos-2': 'chronos2_seed',

    # SUPERSEDED — kept only so the misconfigured runs stay auditable.
    # These were trained with norm-only RevIN (`{patchtst,duet}_revin: true`),
    # which standardises each class series over the 3-step window and so erases
    # the per-channel LEVEL — which on a compositional target IS the label.
    # Both collapse to a near-constant uniform 1/7 prediction (see
    # run_norevin_rerun.sh for the forward-pass evidence), so these rows measure
    # a constant predictor, not the published architectures. The PatchTST /
    # DUET rows above now point at the `*_norevin_seed*` re-runs. Do NOT put
    # these two rows in the paper.
    'PatchTST-revin(broken)': 'patchtst_seed',
    'DUET-revin(broken)':     'duet_seed',
}


def _latest(paths: list[str]) -> str | None:
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        return None
    return max(paths, key=os.path.getmtime)


def _load_comparison(path: str) -> dict[int, dict]:
    """horizon_comparison.json (list of per-horizon dicts) → {horizon: dict}."""
    with open(path) as f:
        rows = json.load(f)
    return {int(r['horizon_days']): r for r in rows}


def _find_classical(runs_dir: str, model_type: str) -> dict[int, dict] | None:
    p = _latest(glob.glob(os.path.join(
        runs_dir, 'classical', f'classical_{model_type}_*', 'horizon_comparison.json')))
    if p is None:
        return None
    print(f"  classical ({model_type}) ← {p}")
    return _load_comparison(p)


def _find_seed_family(runs_dir: str, prefix: str,
                      tag: str) -> dict[int, dict[int, dict]]:
    """→ {seed: {horizon: dict}} using the newest run under each seed dir."""
    seed_re = re.compile(re.escape(prefix) + r'(?P<seed>\d+)$')
    out: dict[int, dict[int, dict]] = {}
    for seed_dir in sorted(glob.glob(os.path.join(runs_dir, prefix + '*'))):
        m = seed_re.search(os.path.basename(seed_dir))
        if not m:
            continue
        seed = int(m['seed'])
        p = _latest(glob.glob(os.path.join(seed_dir, '*', 'horizon_comparison.json')))
        if p is None:
            print(f"  [warn] no horizon_comparison.json under {seed_dir}")
            continue
        out[seed] = _load_comparison(p)
        print(f"  {tag} seed {seed} ← {p}")
    return out


def _mean_std(vals: list[float]) -> tuple[float, float, int]:
    n = len(vals)
    if n == 0:
        return float('nan'), 0.0, 0
    mu = sum(vals) / n
    if n < 2:
        return mu, 0.0, n
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    return mu, math.sqrt(var), n


def build_table(classical: dict[int, dict],
                neural_seeds: dict[str, dict[int, dict[int, dict]]],
                split: str,
                keys: list[str]) -> dict[int, dict]:
    """→ {horizon: {'Climatology':{k:(mean,std,n)}, 'Persistence':..., ...}}."""
    # Which metric block within each per-horizon record to read for this split.
    model_block = 'test' if split == 'test' else 'best_val'
    clim_key    = 'climatology_test' if split == 'test' else 'climatology'
    pers_key    = 'persistence_test' if split == 'test' else 'persistence'

    horizons = sorted(classical)
    table: dict[int, dict] = {}
    for h in horizons:
        cr = classical[h]
        row: dict[str, dict] = {}

        # Reference + classical rows are single values (n=1, std=0).
        row['Climatology']   = {k: (cr.get(clim_key, {}).get(k, float('nan')), 0.0, 1) for k in keys}
        row['Persistence']   = {k: (cr.get(pers_key, {}).get(k, float('nan')), 0.0, 1) for k in keys}
        mtag = f"Classical-{cr.get('model_type', 'var').upper()}"
        row[mtag]            = {k: (cr.get(model_block, {}).get(k, float('nan')), 0.0, 1) for k in keys}

        # Neural rows (LSTM, DLinear, …): mean±std across the seed runs
        # that have this horizon. Families with no runs are skipped.
        for tag, seeds in neural_seeds.items():
            if not seeds:
                continue
            vals: dict[str, list[float]] = defaultdict(list)
            for seed, byh in sorted(seeds.items()):
                if h not in byh:
                    continue
                block = byh[h].get(model_block, {})
                for k in keys:
                    if k in block:
                        vals[k].append(float(block[k]))
            row[tag] = {k: _mean_std(vals.get(k, [])) for k in keys}
        table[h] = row
    return table


def print_table(table: dict[int, dict], keys: list[str], hdrs: list[str],
                split: str, n_seeds: int):
    hdr = '  '.join(f'{h:>12}' for h in hdrs)
    print(f"\n{'='*100}")
    print(f"  PAPER BASELINE TABLE  —  split={split}  |  LSTM averaged over {n_seeds} seed(s)")
    print(f"{'='*100}")
    for h in sorted(table):
        print(f"\n  Horizon {h}")
        print(f"    {'Model':<16}  {hdr}")
        print(f"    {'-'*(18 + len(hdr))}")
        for name, metrics in table[h].items():
            cells = []
            for k in keys:
                mu, sd, n = metrics[k]
                cells.append(f'{mu:.4f}±{sd:.4f}' if n > 1 else f'{mu:.4f}')
            row = '  '.join(f'{c:>12}' for c in cells)
            print(f"    {name:<16}  {row}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs_dir',   default='runs')
    ap.add_argument('--split',      default='test', choices=['test', 'val'])
    ap.add_argument('--model_type', default='var',
                    help='which classical family supplies the reference + classical rows')
    args = ap.parse_args()

    classical = _find_classical(args.runs_dir, args.model_type)
    if classical is None:
        print(f"No classical '{args.model_type}' run found under {args.runs_dir}/classical/. "
              f"Run classical_train.py first (see run_all_baselines.sh).")
        return
    neural_seeds = {tag: _find_seed_family(args.runs_dir, prefix, tag)
                    for tag, prefix in NEURAL_FAMILIES.items()}
    if not neural_seeds.get('LSTM'):
        print(f"[warn] no LSTM seed runs found under {args.runs_dir}/baseline_neural_seed*/ — "
              f"the LSTM row will be empty.")

    # Task keys: infer from the classical run's label_mode.
    is_ml = (next(iter(classical.values())).get('label_mode') == 'presence')
    keys, hdrs = (ML_KEYS, ML_HDRS) if is_ml else (REG_KEYS, REG_HDRS)

    table = build_table(classical, neural_seeds, args.split, keys)
    print_table(table, keys, hdrs, args.split,
                n_seeds=len(neural_seeds.get('LSTM', {})))

    # ── Persist: JSON (full mean/std/n) + flat CSV ──────────────────────────
    out_json = {
        'split':      args.split,
        'model_type': args.model_type,
        'lstm_seeds': sorted(neural_seeds.get('LSTM', {})),
        'neural_seeds': {tag: sorted(seeds)
                         for tag, seeds in neural_seeds.items() if seeds},
        'metrics':    keys,
        'table': {str(h): {name: {k: {'mean': m[k][0], 'std': m[k][1], 'n': m[k][2]}
                                  for k in keys}
                           for name, m in row.items()}
                  for h, row in table.items()},
    }
    jpath = os.path.join(args.runs_dir, f'paper_table_{args.split}.json')
    with open(jpath, 'w') as f:
        json.dump(out_json, f, indent=2)

    cpath = os.path.join(args.runs_dir, f'paper_table_{args.split}.csv')
    with open(cpath, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['horizon', 'model'] + [f'{k}_mean' for k in keys]
                   + [f'{k}_std' for k in keys] + ['n_seeds'])
        for h in sorted(table):
            for name, m in table[h].items():
                means = [round(m[k][0], 6) for k in keys]
                stds  = [round(m[k][1], 6) for k in keys]
                n     = max(m[k][2] for k in keys)
                w.writerow([h, name] + means + stds + [n])

    print(f"\n  → {jpath}")
    print(f"  → {cpath}")


if __name__ == '__main__':
    main()
