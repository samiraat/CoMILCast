"""
precompute_features.py — cache the frozen backbone features of every instance
===============================================================================

Paper: Methodology › "CoMILCast-CG" — each instance x_{t,i} is mapped to a
cached feature vector e_{t,i} = g_backbone(x_{t,i}) by a FROZEN backbone; only
the adapter and the layers after it are trained.  Experimental Evaluation ›
"Experimental Setup": the backbone is an EfficientNet-V2-S (d_feat = 1280)
fine-tuned for sea-ice type classification on AI4Arctic SAR patches;
Supplementary App. D compares it with other SAR encoders.

This script runs that encoder ONCE over every 64x64 SAR patch and caches the
pooled feature vector next to the patches:

    <poly_dir>/features_<AGENCY>_<modality>__<backbone>.npz   key 'features' (N, D) fp16
    <poly_dir>/features_<AGENCY>_<modality>__<backbone>.npz.meta.json   cache signature

All three models (CoMILCast-CG, -ST, -ST-Exo) read this same cache, with
`model.backbone_mode: precomputed` and `model.feat_tag` /
`model.feat_dim` set in their configs, so they compare forecasting components
on identical features.

Supported backbones (precompute.kind):
  * patch_classifier — encoders trained by the patch-classifier training script (not shipped) on
    SAR patches (results_patch_classifier_sar/<arch>/encoder.pth).  arch ∈
    {resnet18, resnet50, resnet101, resnet152, efficientnet_v2_s,
     efficientnet_b0/b2/b4, densenet121, convnext_small, swin_t}.
    Every configuration reported in the paper uses efficientnet_v2_s.

────────────────────────────────────────────────────────────────────────────
SAR NORMALISATION (important)
────────────────────────────────────────────────────────────────────────────
The patch classifiers were trained on NERSC-normalised SAR (nersc_sar_primary /
secondary, ~z-scored) while these forecast patches store RAW grid values
(HH≈-14 dB, HV≈-27 dB, incidence≈40°).  A pixel-exact match is impossible (the
2025 S1 GRD scenes here aren't in the 2018-21 NERSC ready-train set), so we feed
the encoder PER-CHANNEL Z-SCORED forecast SAR.  This is the principled transfer:
the encoder saw inputs ≈ (nersc - cs_mean)/cs_std ≈ N(0,1) per channel, and
z-scoring the forecast SAR to N(0,1) reproduces that distribution (the
classifier's channel_stats offset/scale cancels).  Stats are computed once over
a sample of this agency's SAR patches and cached in the patch_dir (reused for
every backbone, since they're backbone-independent).

Usage:
    conda run -n comilcast python precompute_features.py --config config_satcls_resnet18.yaml
    conda run -n comilcast python precompute_features.py --config config_satcls_resnet18.yaml --force
"""

from __future__ import annotations
import os
import json
import time
import hashlib
import argparse

import numpy as np
import torch
import torch.nn as nn
import yaml

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from data import (
    iter_poly_dirs, find_patches_path, load_patches_rows,
    load_channel_names, get_active_channels, feat_filename, modality_tag,
)


# ═════════════════════════════════════════════════════════════════════════════
# Backbone registry — each builder returns (feature_fn, feat_dim)
#   feature_fn: (N, C, H, W) float tensor on `device` → (N, feat_dim) float
# ═════════════════════════════════════════════════════════════════════════════

# Pooled embedding dim per patch-classifier architecture (= classifier in_features).
_PATCHCLS_DIM = {
    'resnet18': 512, 'resnet50': 2048, 'resnet101': 2048, 'resnet152': 2048,
    'efficientnet_v2_s': 1280, 'efficientnet_b0': 1280,
    'efficientnet_b2': 1408, 'efficientnet_b4': 1792,
    'densenet121': 1024, 'convnext_small': 768, 'swin_t': 768,
}


def _replace_first_conv(model: nn.Module, attr_path: str, in_channels: int):
    """Swap the first Conv2d to accept `in_channels` (mirrors train_patch_classifier.py).

    For in_channels == 3 this is effectively a no-op (same shape) — the trained
    weights are restored by load_state_dict afterwards regardless."""
    parts  = attr_path.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
    last = parts[-1]
    old  = getattr(parent, last) if not last.isdigit() else parent[int(last)]
    new  = nn.Conv2d(in_channels, old.out_channels, old.kernel_size,
                     old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        k = min(3, in_channels)
        new.weight[:, :k] = old.weight[:, :k]
        if in_channels > 3:
            new.weight[:, 3:] = old.weight.mean(1, keepdim=True).expand(
                -1, in_channels - 3, -1, -1)
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def _build_patchcls_encoder(arch: str, in_chans: int) -> tuple[nn.Module, int]:
    """Reconstruct EXACTLY the `model.encoder` nn.Sequential that
    train_patch_classifier.py saved to encoder.pth, so the state_dict loads.
    encode(x) == encoder(x).flatten(1) for every arch (swin already flattens;
    flatten(1) on an (N, D) tensor is a no-op)."""
    import torchvision.models as M

    if arch.startswith('resnet'):
        base = getattr(M, arch)(weights=None)
        _replace_first_conv(base, 'conv1', in_chans)
        base.avgpool = nn.AdaptiveAvgPool2d(1)
        feat_dim = base.fc.in_features
        enc = nn.Sequential(*list(base.children())[:-1])      # drop fc
    elif arch == 'efficientnet_v2_s':
        base = M.efficientnet_v2_s(weights=None)
        _replace_first_conv(base, 'features.0.0', in_chans)
        feat_dim = base.classifier[1].in_features
        enc = nn.Sequential(base.features, base.avgpool)
    elif arch in ('efficientnet_b0', 'efficientnet_b2', 'efficientnet_b4'):
        base = getattr(M, arch)(weights=None)
        _replace_first_conv(base, 'features.0.0', in_chans)
        feat_dim = base.classifier[1].in_features
        enc = nn.Sequential(base.features, base.avgpool)
    elif arch == 'densenet121':
        base = M.densenet121(weights=None)
        old = base.features.conv0
        base.features.conv0 = nn.Conv2d(in_chans, old.out_channels,
                                        old.kernel_size, old.stride,
                                        old.padding, bias=False)
        feat_dim = base.classifier.in_features
        enc = nn.Sequential(base.features, nn.ReLU(inplace=True),
                            nn.AdaptiveAvgPool2d(1))
    elif arch == 'convnext_small':
        base = M.convnext_small(weights=None)
        _replace_first_conv(base, 'features.0.0', in_chans)
        feat_dim = base.classifier[2].in_features
        enc = nn.Sequential(base.features, base.avgpool)
    elif arch == 'swin_t':
        base = M.swin_t(weights=None)
        old = base.features[0][0]
        # train_patch_classifier.py rebuilt this patch-embed conv with bias=False
        # (the original has a bias) — match it exactly so encoder.pth loads.
        base.features[0][0] = nn.Conv2d(in_chans, old.out_channels,
                                        old.kernel_size, old.stride,
                                        old.padding, bias=False)
        feat_dim = base.head.in_features
        enc = nn.Sequential(base.features, base.norm, base.permute,
                            base.avgpool, base.flatten)
    else:
        raise ValueError(f"Unsupported patch_classifier arch: {arch}")
    return enc, feat_dim


def build_patch_classifier(pc: dict, in_chans: int, device):
    arch    = pc['arch']
    weights = pc['weights']
    enc, feat_dim = _build_patchcls_encoder(arch, in_chans)
    sd = torch.load(weights, map_location='cpu')
    sd = sd.get('state_dict', sd)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    if missing or unexpected:
        # The encoder Sequential must match encoder.pth exactly; warn loudly.
        print(f"  [WARN] state_dict mismatch for {arch}: "
              f"{len(missing)} missing, {len(unexpected)} unexpected keys")
        if missing[:3] or unexpected[:3]:
            print(f"         e.g. missing={missing[:3]} unexpected={unexpected[:3]}")
    enc.eval().to(device)
    for p in enc.parameters():
        p.requires_grad = False

    def feature_fn(x):
        return enc(x).flatten(1)
    return feature_fn, feat_dim


BACKBONE_BUILDERS = {
    'patch_classifier': build_patch_classifier,
}


# ═════════════════════════════════════════════════════════════════════════════
# Per-channel z-score stats for the SAR channels (backbone-independent, cached)
# ═════════════════════════════════════════════════════════════════════════════

def _zscore_stats_path(patch_dir: str, agencies, channels) -> str:
    """Per-channel z-score stats cache. Keyed by agency + a hash of the channel
    SET so different modality combos (SAR vs SAR+AMSR2+ERA5) get separate files
    instead of overwriting each other. Mirrored in the ft folder's data.py."""
    tag = '_'.join(sorted(a.upper() for a in agencies)) if agencies else 'all'
    h = hashlib.md5('|'.join(channels).encode()).hexdigest()[:8]
    return os.path.join(patch_dir, f'sar_zscore_{tag}_{h}.json')


def compute_sar_zscore_stats(patch_dir, agencies, active_channels,
                             max_polys=400, max_patches=40000, seed=42):
    """Stream a sample of this agency's patches; return per-channel mean/std
    over the `active_channels` (in that order)."""
    rng = np.random.default_rng(seed)
    seen, poly_dirs = set(), []
    for rkey, _stem, _pid, pd in iter_poly_dirs(patch_dir, agencies=agencies):
        if pd not in seen:
            seen.add(pd); poly_dirs.append(pd)
    if len(poly_dirs) > max_polys:
        poly_dirs = [poly_dirs[i] for i in
                     rng.choice(len(poly_dirs), max_polys, replace=False)]

    C = len(active_channels)
    s1 = np.zeros(C, np.float64); s2 = np.zeros(C, np.float64); n = 0
    for pd in (tqdm(poly_dirs, desc='  zscore stats') if HAS_TQDM else poly_dirs):
        pats = _load_poly_sar(pd, active_channels, stats=None)
        if pats is None or pats.shape[0] == 0:
            continue
        if pats.shape[0] > 64:                      # subsample patches per poly
            pats = pats[rng.choice(pats.shape[0], 64, replace=False)]
        flat = pats.reshape(pats.shape[0], C, -1).astype(np.float64)
        s1 += flat.sum((0, 2)); s2 += (flat ** 2).sum((0, 2))
        n  += flat.shape[0] * flat.shape[2]
        if n >= max_patches * 64 * 64:
            break
    mean = (s1 / max(n, 1))
    std  = np.sqrt(np.maximum(s2 / max(n, 1) - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def _load_poly_sar(poly_dir: str, active_channels, stats=None):
    """Load ALL patches for a polygon, select `active_channels` (by name),
    optionally z-score with stats={'mean','std'} (per active channel)."""
    patches_path, _fmt = find_patches_path(poly_dir)
    if patches_path is None:
        return None
    patches, _ = load_patches_rows(poly_dir, indices=None)
    if patches is None:
        return None
    patches = np.ascontiguousarray(patches, dtype=np.float32)

    ch_names = load_channel_names(poly_dir, patches_path=patches_path)
    if active_channels and ch_names:
        idx = [ch_names.index(c) for c in active_channels if c in ch_names]
        if len(idx) != len(active_channels):
            return None                              # missing a requested channel
        patches = patches[:, idx]

    if stats is not None:
        mean = stats['mean'][:, None, None]
        std  = stats['std'][:, None, None]
        patches = (patches - mean) / (std + 1e-8)
    return patches


# ═════════════════════════════════════════════════════════════════════════════
# Cache signature
# ═════════════════════════════════════════════════════════════════════════════

def make_signature(kind, arch, channels, norm, n_patches, feat_dim):
    return {'version': 2, 'kind': kind, 'arch': arch, 'channels': list(channels),
            'norm': norm, 'n_patches': int(n_patches), 'feat_dim': int(feat_dim),
            'dtype': 'float16'}


def signature_matches(meta_path, npz_path, sig) -> bool:
    if not (os.path.exists(meta_path) and os.path.exists(npz_path)):
        return False
    try:
        with open(meta_path) as f:
            old = json.load(f)
    except Exception:
        return False
    keys = ('version', 'kind', 'arch', 'channels', 'norm', 'n_patches',
            'feat_dim', 'dtype')
    return all(old.get(k) == sig.get(k) for k in keys)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description='Cache pooled features from a swapped (SAR/foundation) backbone')
    ap.add_argument('--config', required=True)
    ap.add_argument('--device', default=None)
    ap.add_argument('--chunk_size', type=int, default=256)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--limit', type=int, default=0,
                    help='Process only the first N polygons (0 = all). Smoke test.')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    patch_dir = cfg['paths']['patch_dir']
    agencies  = cfg.get('filter', {}).get('agencies', None)
    pc        = cfg['precompute']
    kind      = pc.get('kind', 'patch_classifier')
    arch      = pc.get('arch', cfg.get('model', {}).get('patch_encoder', {}).get('backbone'))
    norm      = pc.get('norm', 'zscore')
    feat_tag  = cfg.get('model', {}).get('feat_tag', '')
    if not feat_tag:
        raise ValueError("model.feat_tag must be set so this backbone's feature "
                         "cache doesn't clobber the default features_<AGENCY>.npz")

    modalities_cfg  = cfg.get('modalities', {})
    active_channels = get_active_channels(modalities_cfg)
    if not active_channels:
        raise ValueError("No active channels — check `modalities` in config.")
    mod_tag  = modality_tag(modalities_cfg)        # enabled modalities, e.g. 'sar'
    in_chans = pc.get('in_chans', len(active_channels))

    dev_str = args.device or cfg.get('paths', {}).get(
        'device', 'cuda:0' if torch.cuda.is_available() else 'cpu')
    device  = torch.device(dev_str)
    # filename carries BOTH the modality and the backbone, e.g.
    # features_NIC_sar__satcls_resnet18.npz
    fname   = feat_filename(agencies, mod_tag, feat_tag)

    print(f"{'='*68}")
    print(f"  precompute_features — swapped backbone ({kind}:{arch})")
    print(f"{'='*68}")
    print(f"  patch_dir : {patch_dir}")
    print(f"  agencies  : {agencies}")
    print(f"  modality  : {mod_tag}")
    print(f"  feat_tag  : {feat_tag}")
    print(f"  out file  : {fname}")
    print(f"  channels  : {active_channels}  (in_chans={in_chans})")
    print(f"  norm      : {norm}")
    print(f"  device    : {device}   chunk={args.chunk_size}   force={args.force}\n")

    # ── Build the encoder ──────────────────────────────────────────────────
    builder = BACKBONE_BUILDERS.get(kind)
    if builder is None:
        raise ValueError(f"Unknown precompute.kind '{kind}'. "
                         f"Choose: {list(BACKBONE_BUILDERS)}")
    feature_fn, feat_dim = builder(pc, in_chans, device)
    print(f"  encoder ready — feat_dim={feat_dim}")

    cfg_fd = cfg.get('model', {}).get('feat_dim')
    if cfg_fd and int(cfg_fd) != int(feat_dim):
        print(f"  [WARN] model.feat_dim={cfg_fd} != encoder feat_dim={feat_dim}. "
              f"Set model.feat_dim: {feat_dim} in the YAML.")

    # ── SAR z-score stats (cached, backbone-independent) ───────────────────
    stats = None
    if norm == 'zscore':
        spath = _zscore_stats_path(patch_dir, agencies, active_channels)
        if os.path.exists(spath) and not args.force:
            d = json.load(open(spath))
            if d.get('channels') == active_channels:
                stats = {'mean': np.array(d['mean'], np.float32),
                         'std':  np.array(d['std'],  np.float32)}
                print(f"  zscore stats : loaded {spath}")
        if stats is None:
            print(f"  zscore stats : computing over sampled patches ...")
            mean, std = compute_sar_zscore_stats(patch_dir, agencies, active_channels)
            stats = {'mean': mean, 'std': std}
            json.dump({'channels': active_channels, 'mean': mean.tolist(),
                       'std': std.tolist()}, open(spath, 'w'), indent=2)
            print(f"  zscore stats : mean={mean.round(3).tolist()} "
                  f"std={std.round(3).tolist()} → saved {spath}")

    # ── Iterate polygons ───────────────────────────────────────────────────
    seen, todo = set(), []
    for rkey, _stem, _pid, pd in iter_poly_dirs(patch_dir, agencies=agencies):
        if pd not in seen:
            seen.add(pd); todo.append(pd)
    if args.limit:
        todo = todo[:args.limit]
        print(f"  [--limit {args.limit}] processing first {len(todo)} polygons only")
    print(f"  {len(todo)} polygon dirs found\n")

    n_done = n_skip = n_fail = total = 0
    t0 = time.time()
    bar = tqdm(todo, desc='precompute', unit='poly') if HAS_TQDM else todo
    with torch.no_grad():
        for i, pd in enumerate(bar, 1):
            try:
                npz_path  = os.path.join(pd, fname)
                meta_path = npz_path + '.meta.json'
                patches   = _load_poly_sar(pd, active_channels, stats)
                if patches is None or patches.shape[0] == 0:
                    n_fail += 1; continue

                sig = make_signature(kind, arch, active_channels, norm,
                                     patches.shape[0], feat_dim)
                if not args.force and signature_matches(meta_path, npz_path, sig):
                    n_skip += 1; continue

                feats = []
                cs = max(1, args.chunk_size)
                for s in range(0, patches.shape[0], cs):
                    x = torch.from_numpy(patches[s:s + cs]).to(device)
                    feats.append(feature_fn(x).half().cpu().numpy())
                features = np.concatenate(feats, axis=0)

                tmp = npz_path + '.tmp.npz'
                np.savez(tmp, features=features)
                os.replace(tmp, npz_path)
                sig['shape'] = list(features.shape)
                json.dump(sig, open(meta_path, 'w'), indent=2)
                n_done += 1; total += features.shape[0]
            except Exception as e:
                n_fail += 1
                print(f"  [FAIL] {pd}: {e}")

            if HAS_TQDM:
                bar.set_postfix_str(f"done={n_done} skip={n_skip} fail={n_fail} "
                                    f"patches={total}")
            elif i % 50 == 0 or i == len(todo):
                print(f"  [{i:5d}/{len(todo)}] done={n_done} skip={n_skip} "
                      f"fail={n_fail} patches={total} ({time.time()-t0:.0f}s)",
                      flush=True)

    print(f"\n  Done — computed={n_done} skipped={n_skip} failed={n_fail} "
          f"patches={total} feat_dim={feat_dim}")
    print(f"  Train with:  conda run -n comilcast python train.py --config {args.config}")


if __name__ == '__main__':
    main()
