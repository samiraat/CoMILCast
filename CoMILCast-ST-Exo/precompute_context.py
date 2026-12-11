"""
precompute_context.py — Cache the coarse AMSR2/ERA5 exogenous context per polygon
=================================================================================

Paper: Methodology › "Conditioning on Exogenous Covariates" — the bag-level
context c_t in R^9 (4 AMSR2 brightness temperatures + 5 ERA5 variables),
mean-pooled over the region.  Caches a small per-patch covariate vector:

    <poly_dir>/context_<AGENCY>_<tag>.npz      key 'context'  (N_patches, C_ctx) fp16
    <poly_dir>/context_<AGENCY>_<tag>.npz.meta.json   cache signature

data.py reads this cache and mean-pools it per scene (AMSR2/ERA5 vary far
less within a scene than the SAR texture does, so a single vector per chart is
enough — see InstanceScatterDataset._scene_context). The SAR EfficientNet feature
cache is NOT touched here.

Reuses the split/label authority's poly-dir iteration (the shared data layer
/data.py, imported as `mil_data` exactly like data.py does) so this script
walks the SAME polygon tree the instance dataset trains on.

Usage:
    conda run -n comilcast python precompute_context.py --config <cfg.yaml>
    conda run -n comilcast python precompute_context.py --config <cfg.yaml> --force --limit 20
"""

from __future__ import annotations
import os
import sys
import json
import time
import argparse

import numpy as np
import yaml

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

import splits as mil_data  # the shared split / label + composition-target layer

from data import context_filename  # noqa: E402

AMSR2_FILL = (0.0, 65535.0)


def _is_amsr2(channel: str) -> bool:
    return channel.startswith('btemp')


def pool_context(poly_dir: str, channels: list[str],
                 indices: np.ndarray | None = None) -> np.ndarray | None:
    patches, _ = mil_data.load_patches_rows(poly_dir, indices=indices)
    if patches is None:
        return None
    patches = np.ascontiguousarray(patches, dtype=np.float32)
    ch_names = mil_data.load_channel_names(poly_dir)
    if not ch_names:
        return None
    try:
        idx = [ch_names.index(c) for c in channels]
    except ValueError:
        return None

    sel = patches[:, idx]
    N, C = sel.shape[0], sel.shape[1]
    flat = sel.reshape(N, C, -1)
    out = np.empty((N, C), dtype=np.float32)
    for ci, cname in enumerate(channels):
        x = flat[:, ci]
        if _is_amsr2(cname):
            valid = np.isfinite(x) & (x != AMSR2_FILL[0]) & (x != AMSR2_FILL[1])
            cnt = valid.sum(axis=1)
            ssum = np.where(valid, x, 0.0).sum(axis=1)
            out[:, ci] = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
        else:
            xv = np.where(np.isfinite(x), x, np.nan)
            with np.errstate(invalid='ignore'):
                out[:, ci] = np.nanmean(xv, axis=1)
    return out


def compute_robust_stats(patch_dir, agencies, channels,
                         max_polys=600, max_rows=120000, seed=42):
    rng = np.random.default_rng(seed)
    seen, poly_dirs = set(), []
    for _rk, _stem, _pid, pd in mil_data.iter_poly_dirs(patch_dir, agencies=agencies):
        if pd not in seen:
            seen.add(pd); poly_dirs.append(pd)
    if len(poly_dirs) > max_polys:
        poly_dirs = [poly_dirs[i] for i in
                     rng.choice(len(poly_dirs), max_polys, replace=False)]

    rows = []
    for pd in (tqdm(poly_dirs, desc='  ctx stats') if HAS_TQDM else poly_dirs):
        n = mil_data.fast_patches_shape0(pd)
        idx = (rng.choice(n, 32, replace=False) if n > 32
               else (np.arange(n) if n > 0 else None))
        m = pool_context(pd, channels, indices=idx)
        if m is None or m.shape[0] == 0:
            continue
        rows.append(m)
        if sum(r.shape[0] for r in rows) >= max_rows:
            break
    if not rows:
        raise RuntimeError("No context rows sampled — check context.channels.")
    allm = np.concatenate(rows, axis=0)
    centre = np.nanmedian(allm, axis=0)
    mad = np.nanmedian(np.abs(allm - centre), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-6)
    return centre.astype(np.float32), scale.astype(np.float32)


def make_signature(channels, tag, n_patches, centre, scale):
    return {'version': 1, 'tag': tag, 'channels': list(channels),
            'n_patches': int(n_patches), 'n_context': len(channels),
            'centre': [round(float(c), 6) for c in centre],
            'scale': [round(float(s), 6) for s in scale],
            'dtype': 'float16'}


def signature_matches(meta_path, npz_path, sig) -> bool:
    if not (os.path.exists(meta_path) and os.path.exists(npz_path)):
        return False
    try:
        with open(meta_path) as f:
            old = json.load(f)
    except Exception:
        return False
    keys = ('version', 'tag', 'channels', 'n_patches', 'n_context',
            'centre', 'scale', 'dtype')
    return all(old.get(k) == sig.get(k) for k in keys)


def _stats_path(patch_dir, agencies, tag) -> str:
    a = '_'.join(sorted(x.upper() for x in agencies)) if agencies else 'all'
    return os.path.join(patch_dir, f'context_stats_{a}_{tag}.json')


def main():
    ap = argparse.ArgumentParser(
        description='Cache mean-pooled AMSR2/ERA5 exogenous context per patch')
    ap.add_argument('--config', required=True)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--limit', type=int, default=0,
                    help='Process only the first N polygons (0 = all). Smoke test.')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ctx_cfg = cfg.get('context', {}) or {}
    if not ctx_cfg.get('enabled', False):
        raise ValueError("config.context.enabled must be true to precompute context.")
    channels = ctx_cfg.get('channels', [])
    if not channels:
        raise ValueError("config.context.channels is empty.")
    tag = ctx_cfg.get('tag', 'context')
    patch_dir = cfg['paths']['patch_dir']
    agencies = cfg.get('filter', {}).get('agencies', None)
    fname = context_filename(agencies, tag)

    print(f"{'='*68}")
    print(f"  precompute_context — AMSR2/ERA5 mean-pooled exogenous context")
    print(f"{'='*68}")
    print(f"  patch_dir : {patch_dir}")
    print(f"  agencies  : {agencies}")
    print(f"  tag       : {tag}")
    print(f"  out file  : {fname}")
    print(f"  channels  : {channels}  (n_context={len(channels)})")
    print(f"  force     : {args.force}\n")

    spath = _stats_path(patch_dir, agencies, tag)
    centre = scale = None
    if os.path.exists(spath) and not args.force:
        d = json.load(open(spath))
        if d.get('channels') == channels:
            centre = np.array(d['centre'], np.float32)
            scale = np.array(d['scale'], np.float32)
            print(f"  ctx stats : loaded {spath}")
    if centre is None:
        print(f"  ctx stats : computing robust median/MAD over sampled patches ...")
        centre, scale = compute_robust_stats(patch_dir, agencies, channels)
        json.dump({'channels': channels, 'centre': centre.tolist(),
                   'scale': scale.tolist()}, open(spath, 'w'), indent=2)
        print(f"  ctx stats : centre={centre.round(3).tolist()}")
        print(f"              scale ={scale.round(3).tolist()}  → saved {spath}")

    seen, todo = set(), []
    for _rk, _stem, _pid, pd in mil_data.iter_poly_dirs(patch_dir, agencies=agencies):
        if pd not in seen:
            seen.add(pd); todo.append(pd)
    if args.limit:
        todo = todo[:args.limit]
        print(f"  [--limit {args.limit}] processing first {len(todo)} polygons only")
    print(f"  {len(todo)} polygon dirs found\n")

    n_done = n_skip = n_fail = total = 0
    t0 = time.time()
    bar = tqdm(todo, desc='context', unit='poly') if HAS_TQDM else todo
    for i, pd in enumerate(bar, 1):
        try:
            npz_path = os.path.join(pd, fname)
            meta_path = npz_path + '.meta.json'
            raw = pool_context(pd, channels)
            if raw is None or raw.shape[0] == 0:
                n_fail += 1; continue

            sig = make_signature(channels, tag, raw.shape[0], centre, scale)
            if not args.force and signature_matches(meta_path, npz_path, sig):
                n_skip += 1; continue

            filled = np.where(np.isnan(raw), centre[None, :], raw)
            z = (filled - centre[None, :]) / scale[None, :]
            z = np.clip(z, -5.0, 5.0).astype(np.float16)

            tmp = npz_path + '.tmp.npz'
            np.savez(tmp, context=z)
            os.replace(tmp, npz_path)
            sig['shape'] = list(z.shape)
            json.dump(sig, open(meta_path, 'w'), indent=2)
            n_done += 1; total += z.shape[0]
        except Exception as e:
            n_fail += 1
            print(f"  [FAIL] {pd}: {e}")

        if HAS_TQDM:
            bar.set_postfix_str(f"done={n_done} skip={n_skip} fail={n_fail} "
                                f"patches={total}")
        elif i % 200 == 0 or i == len(todo):
            print(f"  [{i:5d}/{len(todo)}] done={n_done} skip={n_skip} "
                  f"fail={n_fail} patches={total} ({time.time()-t0:.0f}s)",
                  flush=True)

    print(f"\n  Done — computed={n_done} skipped={n_skip} failed={n_fail} "
          f"patches={total} n_context={len(channels)}")
    print(f"  Train with:  conda run -n comilcast python train.py --config {args.config}")


if __name__ == "__main__":
    main()
