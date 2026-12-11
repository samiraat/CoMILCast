"""
data_v2.py — Standalone V2 data layer  (NO imports from V1 data.py)
=====================================================================

Provides everything the V2 training pipeline needs:

  - Per-polygon / per-scene label computation (ICE_CODE_TO_CLASS scheme)
  - Directory walking for the 4-level patch layout
    (<patch_dir>/<agency>/<location>/<region>/<scene>/<poly>/)
  - Channel filtering and min-max normalization
  - Three split strategies: region | temporal | spatiotemporal
  - Two datasets:
      SeaIceForecastDataset      — yields precomputed feature vectors
                                    (use with model.backbone_mode = precomputed)
      RawSeaIceForecastDataset   — yields raw, normalized patch tensors
                                    (use with model.backbone_mode = trainable)
  - Two collate functions:
      collate_fn       — for the precomputed dataset
      collate_fn_raw   — for the raw dataset
  - get_collate_fn(mil_mode, backbone_mode)

This file is ~95% the same as the original V1 data.py with three additions
at the bottom: RawSeaIceForecastDataset, collate_fn_raw, and a tweaked
get_collate_fn dispatcher.
"""

from __future__ import annotations
import os, re, json, random, zipfile, math
from datetime import datetime, timedelta
from collections import defaultdict, OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset


# ─────────────────────────────────────────────────────────────────────────────
# Fast .npz shape reader — reads only the .npy header, NOT the array data.
# Loading 450 MB of patches just to read shape[0] is what stalled init for
# 30+ min in V2. Header read is O(KB) instead of O(GB).
# ─────────────────────────────────────────────────────────────────────────────

def fast_npz_shape0(npz_path: str, key: str = 'patches') -> int:
    """Return shape[0] of an array inside an .npz file without loading data."""
    try:
        with zipfile.ZipFile(npz_path) as zf:
            inner = key + '.npy'
            if inner not in zf.namelist():
                return 0
            with zf.open(inner) as f:
                major, minor = np.lib.format.read_magic(f)
                if (major, minor) == (1, 0):
                    shape, _, _ = np.lib.format.read_array_header_1_0(f)
                elif (major, minor) == (2, 0):
                    shape, _, _ = np.lib.format.read_array_header_2_0(f)
                else:
                    # Future / private format — fall back to full load.
                    return int(np.load(npz_path, allow_pickle=True)[key].shape[0])
                return int(shape[0]) if len(shape) > 0 else 0
    except Exception:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Memory-mapped per-row reader for .npz files.
# When the inner .npy was saved uncompressed (default `np.savez`), its bytes
# are at a fixed offset inside the outer .npz and can be mmap'd directly.
# Fancy indexing into the memmap then triggers OS page faults only for the
# rows we actually want — turning an O(file_size) read into O(rows × row_size).
# Compressed inner arrays (`np.savez_compressed`) cannot be sub-read; we fall
# back to a full np.load, identical to the original behavior.
# ─────────────────────────────────────────────────────────────────────────────

def open_npz_array_mmap(npz_path: str, key: str = 'patches'):
    """Memory-map an uncompressed array inside an .npz.

    Returns a numpy memmap on success, or None if the inner array is
    compressed / unreadable (caller should then fall back to np.load)."""
    try:
        with zipfile.ZipFile(npz_path) as zf:
            inner = key + '.npy'
            if inner not in zf.namelist():
                return None
            info = zf.getinfo(inner)
            if info.compress_type != zipfile.ZIP_STORED:
                return None  # compressed → can't slice without decompressing

        with open(npz_path, 'rb') as f:
            f.seek(info.header_offset)
            local = f.read(30)
            if local[:4] != b'PK\x03\x04':
                return None
            fname_len = int.from_bytes(local[26:28], 'little')
            extra_len = int.from_bytes(local[28:30], 'little')
            inner_npy_start = info.header_offset + 30 + fname_len + extra_len

            f.seek(inner_npy_start)
            major, minor = np.lib.format.read_magic(f)
            if (major, minor) == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif (major, minor) == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                return None
            data_offset = f.tell()

        order = 'F' if fortran else 'C'
        return np.memmap(npz_path, dtype=dtype, mode='r',
                         offset=data_offset, shape=tuple(shape), order=order)
    except Exception:
        return None


def load_npz_rows(npz_path: str,
                  key: str = 'patches',
                  indices: np.ndarray | None = None) -> np.ndarray | None:
    """Load (a subset of) rows from an array inside an .npz.

    Fast path (uncompressed .npz):  mmap + fancy index → only the
    requested rows are read from disk.

    Slow path (compressed):  np.load + slice (full file read).

    If `indices` is None, returns the full array.  Returns None if the
    file/key cannot be opened.
    """
    mm = open_npz_array_mmap(npz_path, key)
    if mm is not None:
        try:
            if indices is None:
                return np.array(mm)              # forces a sequential read
            return np.array(mm[np.asarray(indices)])
        except Exception:
            pass  # fall through to full load
    try:
        full = np.load(npz_path, allow_pickle=True)[key]
    except Exception:
        return None
    return full if indices is None else full[np.asarray(indices)]


# ─────────────────────────────────────────────────────────────────────────────
# Fast / row-level readers for the new .npy + label.json + metadata.json
# layout produced by the updated patch_extraction.py.  np.load(mmap_mode='r')
# on a raw .npy is the simplest possible memory-mapped read — the OS pages
# in only the rows we touch via fancy indexing.
# ─────────────────────────────────────────────────────────────────────────────

def fast_npy_shape0(npy_path: str) -> int:
    """Return shape[0] of a .npy file by reading only its header (~KB)."""
    try:
        with open(npy_path, 'rb') as f:
            major, minor = np.lib.format.read_magic(f)
            if (major, minor) == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(f)
            elif (major, minor) == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(f)
            else:
                return int(np.load(npy_path, mmap_mode='r').shape[0])
            return int(shape[0]) if len(shape) > 0 else 0
    except Exception:
        return 0


def load_npy_rows(npy_path: str,
                  indices: np.ndarray | None = None) -> np.ndarray | None:
    """Memory-mapped row read on a .npy file.

    Mirrors load_npz_rows: returns the full array when indices is None,
    otherwise materializes only the requested rows.  Returns None on error.
    """
    try:
        mm = np.load(npy_path, mmap_mode='r')
    except Exception:
        return None
    try:
        if indices is None:
            return np.array(mm)                  # forces a sequential read
        return np.array(mm[np.asarray(indices)])
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Format-aware accessors over a polygon directory.
#
# A polygon directory may have been written by either pipeline:
#   • new layout:  patches.npy  +  metadata.json  +  label.json
#   • old layout:  patches.npz  (carries channel_names internally)
#
# These helpers prefer the new layout when present and silently fall back
# to the old one, so a single training run can mix old and new extractions.
# ─────────────────────────────────────────────────────────────────────────────

def find_patches_path(poly_dir: str) -> tuple[str | None, str | None]:
    """Return (path, fmt) where fmt is 'npy' or 'npz'.

    Prefers patches.npy; falls back to patches.npz.  Returns (None, None)
    if neither exists.
    """
    npy = os.path.join(poly_dir, 'patches.npy')
    if os.path.exists(npy):
        return npy, 'npy'
    npz = os.path.join(poly_dir, 'patches.npz')
    if os.path.exists(npz):
        return npz, 'npz'
    return None, None


def fast_patches_shape0(poly_dir: str) -> int:
    """Header-only patch count for a polygon dir (handles both formats)."""
    path, fmt = find_patches_path(poly_dir)
    if fmt == 'npy':
        return fast_npy_shape0(path)
    if fmt == 'npz':
        return fast_npz_shape0(path, 'patches')
    return 0


def load_patches_rows(poly_dir: str,
                      indices: np.ndarray | None = None
                      ) -> tuple[np.ndarray | None, str | None]:
    """Format-aware row read.  Returns (array, path) or (None, None).

    The returned path is the file actually read — useful for downstream
    channel-name lookup when falling back to the legacy npz format.
    """
    path, fmt = find_patches_path(poly_dir)
    if fmt == 'npy':
        return load_npy_rows(path, indices), path
    if fmt == 'npz':
        return load_npz_rows(path, 'patches', indices), path
    return None, None


def load_channel_names(poly_dir: str,
                       patches_path: str | None = None) -> list[str]:
    """Resolve channel names for a polygon directory.

    Lookup order:
      1. metadata.json next to patches.npy   (new layout)
      2. 'channel_names' key inside patches.npz (legacy layout)

    Returns [] if neither source has them.
    """
    # New layout: metadata.json
    meta_path = os.path.join(poly_dir, 'metadata.json')
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            ch = meta.get('channel_names', None)
            if ch:
                return [str(s) for s in ch]
        except Exception:
            pass

    # Legacy layout: read from inside the npz (which is what patches_path is
    # if find_patches_path returned 'npz').
    if patches_path is None:
        patches_path, fmt = find_patches_path(poly_dir)
        if fmt != 'npz':
            return []
    if patches_path and patches_path.endswith('.npz'):
        try:
            with np.load(patches_path, allow_pickle=True) as npz:
                if 'channel_names' in npz.files:
                    return [str(s) for s in npz['channel_names']]
        except Exception:
            pass
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Class scheme
# ─────────────────────────────────────────────────────────────────────────────

# Paper: Supplementary App. A, Table 2 — WMO SIGRID-3 stage-of-development
# codes grouped into the K = 7 classes (six ice stages + Open Water).
ICE_CODE_TO_CLASS: dict[int, int] = {
    # Class 0 — New / Nilas ice
    81: 0, 82: 0,
    # Class 1 — Young / Grey / White ice
    83: 1, 84: 1, 85: 1,
    # Class 2 — Thin First-Year ice
    87: 2, 88: 2, 89: 2,
    # Class 3 — Medium / Thick First-Year ice
    86: 3, 91: 3, 93: 3,
    # Class 4 — Old / Second / Multi-Year ice
    95: 4, 96: 4, 97: 4,
    # Class 5 — Glacier ice
    98: 5,
}
CLASS_NAMES = [
    'New/Nilas',        # 0
    'Young/Grey/White', # 1
    'Thin First-Year',  # 2
    'Medium/Thick FY',  # 3
    'Old/Multi-Year',   # 4
    'Glacier',          # 5
    'Water',            # 6
]
NUM_ICE_CLASSES    = 6
WATER_CLASS        = 6
N_LABEL_DIMS       = 7
CHANNEL_STATS_FILE = 'channel_stats.json'
SPLITS_DIR         = 'splits'


# ─────────────────────────────────────────────────────────────────────────────
# Split-folder naming
# ─────────────────────────────────────────────────────────────────────────────

def _splits_dir_name(agencies: list[str] | None,
                     method:   str | None = None,
                     suffix:   str = '') -> str:
    parts = ['splits']
    if agencies:
        parts.extend(sorted(a.upper() for a in agencies))
    if method:
        parts.append(method.lower())
    if suffix:
        parts.append(suffix)
    if len(parts) == 1:
        return SPLITS_DIR
    return '_'.join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Region key helpers (composite agency/location/region)
# ─────────────────────────────────────────────────────────────────────────────

def _make_region_key(agency: str, location: str, region: str) -> str:
    return os.path.join(agency, location, region)


def _split_region_key(key: str) -> tuple[str, str, str]:
    parts = key.split(os.sep)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return '', '', key


def _iter_agency_location_region_dirs(
        patch_dir: str,
        agencies: list[str] | None = None,
) -> list[tuple[str, str, str, str]]:
    agency_filter: set[str] | None = (
        {a.upper() for a in agencies} if agencies else None
    )
    results: list[tuple[str, str, str, str]] = []

    if not os.path.isdir(patch_dir):
        return results

    for agency in sorted(os.listdir(patch_dir)):
        if agency.startswith('splits') or agency.endswith('.json'):
            continue
        agency_path = os.path.join(patch_dir, agency)
        if not os.path.isdir(agency_path):
            continue
        if agency_filter and agency.upper() not in agency_filter:
            continue
        for location in sorted(os.listdir(agency_path)):
            loc_path = os.path.join(agency_path, location)
            if not os.path.isdir(loc_path):
                continue
            for region in sorted(os.listdir(loc_path)):
                reg_path = os.path.join(loc_path, region)
                if not os.path.isdir(reg_path):
                    continue
                results.append((agency, location, region, reg_path))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Per-polygon label
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# NIC ice-chart egg-code preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _ct_interval(ct: int) -> tuple[int, int] | None:
    """
    Range (in percent) spanned by a SIGRID-3 total-concentration *interval*
    code, or None when *ct* is already a clean value.

    Interval codes are two digits "AB" whose units digit is non-zero: the tens
    digit is the lower bound and the units digit the upper bound, each in tenths
    (×10 → percent).  A units digit ≤ the tens digit denotes 10/10 (= 100%):

        81 → 8–10/10 → (80, 100)
        68 → 6–8/10  → (60, 80)
        13 → 1–3/10  → (10, 30)
         2 → 0–2/10  → (0, 20)

    Codes already ending in 0 (50, 80, 100, …) or ≤ 0 return None.
    """
    if ct <= 0:
        return None
    tens, units = divmod(ct, 10)
    if units == 0:
        return None
    low  = tens * 10
    high = 100 if units <= tens else units * 10
    return low, high


def preprocess_codes(row: dict) -> dict:
    """
    NIC ice-chart egg-code preprocessing.  Returns a copy of *row* with the
    concentration codes (CT, CA, CB, CC) cleaned by three rules:

      1. A total concentration CT of 91 or 92 (9–10/10 and 10/10) → 100.
      2. An interval CT (units digit ≠ 0, e.g. 81 = 80–100%) is resolved to a
         concrete total: the sum of the partials CA + CB + CC (ignoring -9) when
         that sum lands in the code's range, otherwise the range midpoint
         (81 → 90, 68 → 70, 46 → 50, 24 → 30, 13 → 20, 2 → 10).
      3. Single-ice polygons — CT and a primary stage SA present, but the partial
         CA missing and no second layer (CB == SB == -9) — copy the resolved
         total into CA so the lone ice type carries the full concentration.

    Paper: Supplementary App. A, Listing 1 (`clean_codes`) and the egg-code
    cleaning rules described before Eq. (1).

    After this every CT is a multiple of 10 (or 0/100).  Stage-of-development
    codes (SA/SB/SC) are never modified.  All patch data is NIC, so the rules
    are applied unconditionally.
    """
    def _int(key: str) -> int:
        try:
            return int(row.get(key, -9))
        except (ValueError, TypeError):
            return -9

    ct = _int('CT')
    ca, cb, cc = _int('CA'), _int('CB'), _int('CC')
    sa, sb     = _int('SA'), _int('SB')

    # Rule 1 — near-total / total concentration → 100
    if ct in (91, 92):
        ct = 100

    # A single-ice polygon (total + primary stage SA, but no partial CA and no
    # second layer) has no partials to sum, so its interval CT resolves to the
    # range midpoint; rule 3 then copies that total into the lone partial CA.
    single_ice = (ct != -9 and sa != -9 and ca == -9 and cb == -9 and sb == -9)

    # Rule 2 — resolve an interval CT (e.g. 81 = 80–100%) to a concrete total:
    # the partial sum CA+CB+CC when it lands in the code's range, else the
    # range midpoint (covers single-ice and partials that fall out of range).
    interval = _ct_interval(ct)
    if interval is not None:
        low, high = interval
        parts = [v for v in (ca, cb, cc) if v != -9]
        s = sum(parts)
        if parts and low <= s <= high:
            ct = s
        else:
            ct = (low + high) // 2

    # Rule 3 — single ice type: the lone ice stage carries the total concentration
    if single_ice:
        ca = ct

    out = dict(row)
    out['CT'], out['CA'], out['CB'], out['CC'] = ct, ca, cb, cc
    return out


def _raw_row_to_label(row: dict) -> np.ndarray:
    """One ice-chart polygon -> its 7-class composition pi_{t,m}.

    Paper: Supplementary App. A, Eq. (1) and Listing 1 (`composition`):
        y_k     = sum_j C_j/100 * 1[class(S_j) = k],  j in {A, B, C}
        y_water = max(0, 1 - CT/100)
    followed by renormalisation onto the simplex.  Water polygons (and
    CT <= 0) get the one-hot Open Water label.
    """
    _water = np.zeros(N_LABEL_DIMS, dtype=np.float32)
    _water[WATER_CLASS] = 1.0

    row = preprocess_codes(row)        # NIC egg-code cleanup (rules 1–3)

    try:
        ct = int(row.get('CT', -9))
    except (ValueError, TypeError):
        ct = -9
    if ct <= 0 or ct == -9:
        return _water.copy()

    label = np.zeros(N_LABEL_DIMS, dtype=np.float32)
    for conc_key, stage_key in [('CA', 'SA'), ('CB', 'SB'), ('CC', 'SC')]:
        try:
            c_val = int(row.get(conc_key, -9))
            s_val = int(row.get(stage_key, -9))
        except (ValueError, TypeError):
            continue
        if c_val == -9 or s_val == -9:
            continue
        ice_class = ICE_CODE_TO_CLASS.get(s_val)
        if ice_class is None:
            continue
        label[ice_class] += c_val / 100.0      # CA/CB/CC are percent (0–100)

    label[WATER_CLASS] = max(0.0, 1.0 - ct / 100.0)   # CT is percent (0–100)
    s = label.sum()
    if s > 0:
        label /= s
    else:
        return _water.copy()
    return label


def poly_is_bergy(label_path: str) -> bool:
    """True if this polygon's RAW total concentration is the 'bergy / trace ice'
    egg code CT==02 (resolves to 10% ice under preprocess_codes).  Used by the
    drop-bergy ablation (see SeaIceForecastDataset(drop_bergy=...))."""
    try:
        with open(label_path) as f:
            doc = json.load(f)
        if str(doc.get('poly_type', 'W')).strip().upper() in ('W', 'WATER'):
            return False
        ct = int(doc.get('row_attrs', {}).get('CT', -9))
        return ct == 2
    except Exception:
        return False


def load_poly_label_vector(label_path: str) -> tuple[np.ndarray, int]:
    _water = np.zeros(N_LABEL_DIMS, dtype=np.float32)
    _water[WATER_CLASS] = 1.0
    try:
        with open(label_path) as f:
            doc = json.load(f)
        poly_type = str(doc.get('poly_type', 'W')).strip().upper()
        is_water  = poly_type in ('W', 'WATER') or bool(doc.get('is_water', True))
        if is_water:
            return _water.copy(), 0
        return _raw_row_to_label(doc.get('row_attrs', {})), 0
    except Exception:
        return _water.copy(), 0


# ─────────────────────────────────────────────────────────────────────────────
# Scene-level label aggregation
# ─────────────────────────────────────────────────────────────────────────────

def _read_poly_patch_count(poly_dir: str,
                           feat_filename: str | None = None) -> int:
    """
    Return the number of patches in *poly_dir*.
    Lookup order: feat_filename → features.npz → patches.npy / patches.npz.
    """
    candidates = []
    if feat_filename:
        candidates.append((os.path.join(poly_dir, feat_filename), 'features'))
    candidates.append((os.path.join(poly_dir, 'features.npz'), 'features'))
    for path, key in candidates:
        if os.path.exists(path):
            try:
                return int(np.load(path, allow_pickle=True)[key].shape[0])
            except Exception:
                pass
    # Fall back to raw patches in either the new (.npy) or legacy (.npz) layout.
    n = fast_patches_shape0(poly_dir)
    return n if n > 0 else 1


# Default presence threshold: a class is "present" in the scene if its
# aggregated proportion exceeds this fraction.  Overridable via the
# `loss.presence_threshold` / `run.eval_threshold_presence` config and
# threaded through the dataset (see PRESENCE_THRESHOLD usage below).
#
# PAPER CHANGE: lowered from 0.1 → 0.0 ("any nonzero ice is present").  The NIC
# egg-code preprocessing resolves the lowest concentrations (CT=02, some CT=13)
# to exactly 10% ice, so the old strict `> 0.1` rule silently labeled every
# trace-ice scene as "no ice present".  `> 0.0` counts any nonzero proportion
# as present, which matches the physical meaning of the egg codes.
PRESENCE_THRESHOLD = 0.0


def build_scene_labels(scene_poly_dirs: list[str],
                       feat_filename: str | None = None,
                       patch_counts:  dict[str, int] | None = None,
                       presence_threshold: float = PRESENCE_THRESHOLD,
                       ) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Aggregate per-polygon labels (patch-count weighted) → scene-level
    proportion.  This is the bag label of the paper's Problem Formulation:

        pi_t = sum_m w_{t,m} pi_{t,m},   w_{t,m} = |b_{t,m}| / sum_j |b_{t,j}|

    The polygon area |b_{t,m}| is measured as its number of retained
    64x64 patches (each patch covers the same area), so n / total_w below
    is exactly w_{t,m}.  Returns the scene-level
    proportion + presence vectors of length N_LABEL_DIMS.

    presence is DERIVED FROM proportion: a class counts as present iff its
    aggregated proportion is strictly greater than `presence_threshold`
    (default 0.1).  This keeps presence and proportion mutually consistent
    so the single-head model can imply presence at eval time using the same
    rule the labels were built with.
    """
    accum   = np.zeros(N_LABEL_DIMS, dtype=np.float32)
    total_w = 0.0

    for pd in scene_poly_dirs:
        if patch_counts is not None:
            n = patch_counts.get(pd, 1)
        else:
            n = _read_poly_patch_count(pd, feat_filename)

        label, _ = load_poly_label_vector(os.path.join(pd, 'label.json'))
        accum   += n * label
        total_w += n

    if total_w > 0:
        proportion = accum / total_w
    else:
        proportion = np.zeros(N_LABEL_DIMS, dtype=np.float32)
        proportion[WATER_CLASS] = 1.0

    presence = (proportion > presence_threshold).astype(np.float32)
    return proportion, presence, 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Channel helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_active_channels(modalities_cfg: dict) -> list[str]:
    out: list[str] = []
    for m in modalities_cfg.values():
        if m.get('enabled', False):
            out.extend(m.get('channels', []))
    return out


def load_channel_stats(patch_dir: str) -> dict | None:
    p = os.path.join(patch_dir, CHANNEL_STATS_FILE)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def apply_channel_stats(patches: np.ndarray,
                        channel_names: list[str],
                        stats: dict) -> np.ndarray:
    """Min-max normalize patches per channel using the stats dict."""
    out    = patches.astype(np.float32).copy()
    ch_cfg = stats.get('channels', {})
    for ci, ch in enumerate(channel_names):
        cfg = ch_cfg.get(ch)
        if cfg is None:
            continue
        lo, hi = float(cfg['min']), float(cfg['max'])
        if hi <= lo:
            hi = lo + 1e-6
        out[:, ci] = (np.clip(out[:, ci], lo, hi) - lo) / (hi - lo)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Geo/time scalar conditioning  (PAPER ablation — opt-in, default OFF)
# ─────────────────────────────────────────────────────────────────────────────
#
# Each scene is observed at a known LOCATION and TIME, both available at
# inference (you always know where/when you are forecasting), so conditioning on
# them is NOT leakage — only the target *composition* would be.
#
#   lat/lon : parsed from the region folder name, which IS the cell centre
#             "lat_lon" (e.g. "70_-20" → lat 70, lon −20).
#   doy     : day-of-year of the TARGET chart (seasonality).  The within-window
#             relative spacing is already encoded by TimeDeltaPE; this adds the
#             ABSOLUTE seasonal phase, which deltas cannot express.
#
# Encoded as a fixed 5-vector so the head sees smooth, bounded signals:
#   [ lat/90 , sin(lon) , cos(lon) , sin(2π·doy/365) , cos(2π·doy/365) ]
GEO_TIME_DIM = 5


def _parse_latlon_from_region_key(region_key: str) -> tuple[float, float]:
    """Region key is agency/location/region with region == 'lat_lon'
    (e.g. 'NIC/10013/70_-20').  Returns (lat, lon) in degrees, or (0,0)."""
    region = region_key.split(os.sep)[-1]
    m = re.match(r'^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)$', region)
    if not m:
        return 0.0, 0.0
    try:
        return float(m.group(1)), float(m.group(2))
    except ValueError:
        return 0.0, 0.0


def build_geo_time_vector(region_key: str, target_stem: str) -> np.ndarray:
    """Fixed 5-vector of smooth lat/lon/doy features (see header)."""
    lat, lon = _parse_latlon_from_region_key(region_key)
    lon_rad = math.radians(lon)
    dt = parse_datetime_from_stem(target_stem)
    doy = dt.timetuple().tm_yday if dt is not None else 1
    ang = 2.0 * math.pi * (doy / 365.0)
    return np.array([lat / 90.0,
                     math.sin(lon_rad), math.cos(lon_rad),
                     math.sin(ang),     math.cos(ang)], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Disk layout helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_datetime_from_stem(s: str) -> datetime | None:
    m = re.search(r'(\d{8}T\d{6})', s)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%dT%H%M%S')
    m = re.search(r'(\d{8})', s)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%d')
    return None


def iter_poly_dirs(patch_dir: str,
                   region_keys: list[str] | None = None,
                   agencies: list[str] | None = None):
    """Yield (region_key, scene_stem, poly_id, poly_abs_path) tuples."""
    filter_keys: set[str] | None = (set(region_keys) if region_keys else None)

    for agency, location, region, reg_path in _iter_agency_location_region_dirs(
            patch_dir, agencies=agencies):
        rkey = _make_region_key(agency, location, region)
        if filter_keys is not None and rkey not in filter_keys:
            continue
        for stem in sorted(os.listdir(reg_path)):
            scene_path = os.path.join(reg_path, stem)
            if not os.path.isdir(scene_path):
                continue
            for pid in sorted(os.listdir(scene_path)):
                pp  = os.path.join(scene_path, pid)
                if not os.path.isdir(pp):
                    continue
                # Accept either the new (.npy) or legacy (.npz) layout.
                _, fmt = find_patches_path(pp)
                if fmt is not None:
                    yield rkey, stem, pid, pp


# ─────────────────────────────────────────────────────────────────────────────
# Geographic-cell map (for multi-agency split safety)
# ─────────────────────────────────────────────────────────────────────────────

def _build_geo_cell_map(
        patch_dir: str,
        agencies:  list[str] | None = None,
) -> dict[str, list[str]]:
    alr_dirs = _iter_agency_location_region_dirs(patch_dir, agencies=agencies)
    cell_map: dict[str, list[str]] = defaultdict(list)
    for agency, location, region, _ in alr_dirs:
        cell_key = os.path.join(location, region)
        rkey     = _make_region_key(agency, location, region)
        cell_map[cell_key].append(rkey)
    return {cell: sorted(rkeys) for cell, rkeys in sorted(cell_map.items())}


def _log_multi_agency_cells(cell_map: dict[str, list[str]]) -> None:
    shared = {cell: rkeys for cell, rkeys in cell_map.items() if len(rkeys) > 1}
    if not shared:
        return
    print(f"  [INFO] {len(shared)} geographic cell(s) shared across agencies — "
          f"all agency variants will be placed in the same split partition:")
    for cell, rkeys in sorted(shared.items()):
        print(f"    {cell}  →  {', '.join(rkeys)}")


# ─────────────────────────────────────────────────────────────────────────────
# Split builders
# ─────────────────────────────────────────────────────────────────────────────

# Paper: Experimental Evaluation › Dataset, and Supplementary App. A —
# 70/15/15 REGION split: whole regions (bags) are assigned to train/val/test
# (25/6/6 of the 37 regions) with split seed 42, so test regions are unseen.
def make_split(patch_dir:     str,
               horizon_steps: int   = 1,
               train_frac:    float = 0.70,
               val_frac:      float = 0.15,
               test_frac:     float = 0.15,
               seed:          int   = 42,
               history_len:   int | None = None,
               agencies:      list[str] | None = None,
               max_gap_days:  int | None = None,
               suffix:        str = '') -> dict[str, list]:
    """Region-based split. Shuffles geographic cells for cross-agency safety.

    NOTE on horizons: ice charts arrive on a fixed cadence (~12 days for NIC),
    so both `history_len` and `horizon_steps` count CHARTS, not days.
    history_len = number of past charts in the input window;
    horizon_steps = the k-th chart after the last input chart is the target.
    `max_gap_days` optionally rejects samples whose target falls more than
    that many days after the last input chart (guards against data holes).
    """
    min_scenes = (history_len if history_len is not None else 1) + 1
    cell_map = _build_geo_cell_map(patch_dir, agencies=agencies)

    if not cell_map:
        raise FileNotFoundError(
            f"No agency/location/region folders found in '{patch_dir}'"
            + (f" for agencies={agencies}" if agencies else ""))

    _log_multi_agency_cells(cell_map)

    geo_cells = sorted(cell_map.keys())
    rng = random.Random(seed); rng.shuffle(geo_cells)
    n       = len(geo_cells)
    n_test  = max(1, round(n * test_frac))
    n_val   = max(1, round(n * val_frac))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Only {n} geographic cell(s) — not enough for a 3-way split.")

    split_cells = {'train': geo_cells[:n_train],
                   'val':   geo_cells[n_train:n_train + n_val],
                   'test':  geo_cells[n_train + n_val:]}

    sr: dict[str, list[str]] = {s: [] for s in ('train', 'val', 'test')}
    r2s: dict[str, str] = {}
    for split_name, cells in split_cells.items():
        for cell in cells:
            for rkey in cell_map[cell]:
                sr[split_name].append(rkey)
                r2s[rkey] = split_name
    for s in sr:
        sr[s] = sorted(sr[s])

    scene_dates: dict[str, list] = defaultdict(list)
    seen: set[tuple] = set()
    for rkey, stem, _, _ in iter_poly_dirs(patch_dir, agencies=agencies):
        key = (rkey, stem)
        if key not in seen:
            dt = parse_datetime_from_stem(stem)
            if dt is not None:
                scene_dates[rkey].append((dt, stem))
            seen.add(key)

    out: dict[str, list] = {'train': [], 'val': [], 'test': []}

    for rkey, dated in scene_dates.items():
        split = r2s.get(rkey)
        if split is None:
            continue
        dated = sorted(set(dated), key=lambda x: x[0])
        if len(dated) < min_scenes:
            continue
        start_ei = (history_len if history_len is not None else 1)
        k = max(int(horizon_steps), 1)
        for ei in range(start_ei, len(dated)):
            end_dt  = dated[ei - 1][0]
            # Step-based target: the k-th CHART after the last input chart.
            tgt_idx = (ei - 1) + k
            if tgt_idx >= len(dated):
                continue
            tgt_dt, tgt_stem = dated[tgt_idx]
            if max_gap_days is not None and (tgt_dt - end_dt).days > max_gap_days:
                continue
            input_stems = [s for _, s in dated[:ei]]
            if history_len is not None:
                input_stems = input_stems[-history_len:]
            out[split].append({'region':      rkey,
                                'input_dates': input_stems,
                                'target_date': tgt_stem})

    splits_dir = os.path.join(patch_dir, _splits_dir_name(agencies, method='region', suffix=suffix))
    os.makedirs(splits_dir, exist_ok=True)
    print(f"  Split dir  : {splits_dir}")
    for split, samples in out.items():
        doc = {'split': split, 'split_method': 'region',
               'seed': seed, 'horizon_steps': horizon_steps,
               'max_gap_days': max_gap_days,
               'history_len': history_len, 'regions': sr[split],
               'n_samples': len(samples), 'samples': samples,
               'agencies': agencies}
        path = os.path.join(splits_dir, f'{split}.json')
        with open(path, 'w') as f:
            json.dump(doc, f, indent=2)
        print(f"  [{split:5s}]  {len(samples):6d} samples  "
              f"({len(sr[split])} regions)  → {path}")
    return out


# Paper: Experimental Evaluation › Dataset, and Supplementary App. A —
# 70/15/15 TEMPORAL split by target date; input histories are clipped at the
# split boundaries so no target date leaks into an earlier partition.
def make_temporal_split(
        patch_dir:     str,
        horizon_steps: int   = 1,
        train_frac:    float = 0.70,
        val_frac:      float = 0.15,
        test_frac:     float = 0.15,
        seed:          int   = 42,
        history_len:   int | None = None,
        agencies:      list[str] | None = None,
        max_gap_days:  int | None = None,
        suffix:        str = '',
) -> dict[str, list]:
    """Temporal split by target date.

    history_len / horizon_steps count CHARTS, not days (see make_split)."""
    min_scenes = (history_len if history_len is not None else 1) + 1

    scene_dates: dict[str, list] = defaultdict(list)
    seen: set[tuple] = set()
    for rkey, stem, _, _ in iter_poly_dirs(patch_dir, agencies=agencies):
        key = (rkey, stem)
        if key not in seen:
            dt = parse_datetime_from_stem(stem)
            if dt is not None:
                scene_dates[rkey].append((dt, stem))
            seen.add(key)

    if not scene_dates:
        raise FileNotFoundError(
            f"No scenes found in '{patch_dir}'"
            + (f" for agencies={agencies}" if agencies else ""))

    all_samples: list[dict] = []
    for rkey, dated in scene_dates.items():
        dated = sorted(set(dated), key=lambda x: x[0])
        if len(dated) < min_scenes:
            continue
        start_ei = (history_len if history_len is not None else 1)
        k = max(int(horizon_steps), 1)
        for ei in range(start_ei, len(dated)):
            end_dt  = dated[ei - 1][0]
            # Step-based target: the k-th CHART after the last input chart.
            tgt_idx = (ei - 1) + k
            if tgt_idx >= len(dated):
                continue
            tgt_dt, tgt_stem = dated[tgt_idx]
            if max_gap_days is not None and (tgt_dt - end_dt).days > max_gap_days:
                continue
            input_stems = [s for _, s in dated[:ei]]
            if history_len is not None:
                input_stems = input_stems[-history_len:]
            all_samples.append({'region':      rkey,
                                 'input_dates': input_stems,
                                 'target_date': tgt_stem,
                                 '_target_dt':  tgt_dt,
                                 '_input_dts':  [dt for dt, _ in dated[:ei]][-len(input_stems):]})

    if not all_samples:
        raise ValueError("No samples could be built — check history_len / horizon_steps.")

    all_samples.sort(key=lambda s: s['_target_dt'])
    n        = len(all_samples)
    n_train  = max(1, round(n * train_frac))
    n_val    = max(1, round(n * val_frac))
    n_test   = n - n_train - n_val
    if n_test < 1:
        raise ValueError(f"Only {n} samples — not enough for a temporal 3-way split.")

    train_end_dt = all_samples[n_train - 1]['_target_dt']
    val_end_dt   = all_samples[n_train + n_val - 1]['_target_dt']

    out: dict[str, list] = {'train': [], 'val': [], 'test': []}
    clipped = 0
    for i, s in enumerate(all_samples):
        if i < n_train:
            split_name   = 'train'
            input_cutoff = train_end_dt
        elif i < n_train + n_val:
            split_name   = 'val'
            input_cutoff = val_end_dt
        else:
            split_name   = 'test'
            input_cutoff = None

        input_stems = s['input_dates']
        input_dts   = s['_input_dts']
        if input_cutoff is not None:
            filtered = [(st, dt) for st, dt in zip(input_stems, input_dts)
                        if dt <= input_cutoff]
            if len(filtered) < len(input_stems):
                clipped += 1
            input_stems = [st for st, _ in filtered]

        if not input_stems:
            continue

        sample = {'region':      s['region'],
                  'input_dates': input_stems,
                  'target_date': s['target_date']}
        out[split_name].append(sample)

    if clipped:
        print(f"  [INFO] Input leakage guard clipped inputs in {clipped} samples.")

    splits_dir = os.path.join(patch_dir, _splits_dir_name(agencies, method='temporal', suffix=suffix))
    os.makedirs(splits_dir, exist_ok=True)
    print(f"  Split dir  : {splits_dir}")
    print(f"  Temporal boundaries:")
    print(f"    train  ≤ {train_end_dt.date()}")
    print(f"    val    ≤ {val_end_dt.date()}")
    print(f"    test   > {val_end_dt.date()}")

    for split, samples in out.items():
        split_regions = sorted({s['region'] for s in samples})
        doc = {'split': split, 'split_method': 'temporal',
               'seed': seed, 'horizon_steps': horizon_steps,
               'max_gap_days': max_gap_days,
               'history_len': history_len,
               'train_end_date': str(train_end_dt.date()),
               'val_end_date':   str(val_end_dt.date()),
               'regions':        split_regions,
               'n_samples': len(samples), 'samples': samples,
               'agencies': agencies}
        path = os.path.join(splits_dir, f'{split}.json')
        with open(path, 'w') as f:
            json.dump(doc, f, indent=2, default=str)
        print(f"  [{split:5s}]  {len(samples):6d} samples  "
              f"({len(split_regions)} regions)  → {path}")
    return out


def make_spatiotemporal_split(
        patch_dir:     str,
        horizon_steps: int   = 1,
        train_frac:    float = 0.70,
        val_frac:      float = 0.15,
        test_frac:     float = 0.15,
        seed:          int   = 42,
        history_len:   int | None = None,
        agencies:      list[str] | None = None,
        max_gap_days:  int | None = None,
        suffix:        str = '',
) -> dict[str, list]:
    """Spatiotemporal split — both spatial and temporal leakage prevented.

    history_len / horizon_steps count CHARTS, not days (see make_split)."""
    min_scenes = (history_len if history_len is not None else 1) + 1

    cell_map = _build_geo_cell_map(patch_dir, agencies=agencies)
    if not cell_map:
        raise FileNotFoundError(
            f"No agency/location/region folders found in '{patch_dir}'"
            + (f" for agencies={agencies}" if agencies else ""))

    _log_multi_agency_cells(cell_map)

    geo_cells = sorted(cell_map.keys())
    rng = random.Random(seed); rng.shuffle(geo_cells)
    n       = len(geo_cells)
    n_test  = max(1, round(n * test_frac))
    n_val   = max(1, round(n * val_frac))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Only {n} geographic cell(s) — not enough for a 3-way split.")

    split_cells = {'train': geo_cells[:n_train],
                   'val':   geo_cells[n_train:n_train + n_val],
                   'test':  geo_cells[n_train + n_val:]}

    sr: dict[str, set[str]] = {s: set() for s in ('train', 'val', 'test')}
    r2s: dict[str, str] = {}
    for split_name, cells in split_cells.items():
        for cell in cells:
            for rkey in cell_map[cell]:
                sr[split_name].add(rkey)
                r2s[rkey] = split_name

    scene_dates: dict[str, list] = defaultdict(list)
    seen: set[tuple] = set()
    for rkey, stem, _, _ in iter_poly_dirs(patch_dir, agencies=agencies):
        key = (rkey, stem)
        if key not in seen:
            dt = parse_datetime_from_stem(stem)
            if dt is not None:
                scene_dates[rkey].append((dt, stem))
            seen.add(key)

    all_samples: list[dict] = []
    for rkey, dated in scene_dates.items():
        dated = sorted(set(dated), key=lambda x: x[0])
        if len(dated) < min_scenes:
            continue
        start_ei = (history_len if history_len is not None else 1)
        k = max(int(horizon_steps), 1)
        for ei in range(start_ei, len(dated)):
            end_dt  = dated[ei - 1][0]
            # Step-based target: the k-th CHART after the last input chart.
            tgt_idx = (ei - 1) + k
            if tgt_idx >= len(dated):
                continue
            tgt_dt, tgt_stem = dated[tgt_idx]
            if max_gap_days is not None and (tgt_dt - end_dt).days > max_gap_days:
                continue
            input_stems = [s for _, s in dated[:ei]]
            if history_len is not None:
                input_stems = input_stems[-history_len:]
            all_samples.append({'region':      rkey,
                                 'input_dates': input_stems,
                                 'target_date': tgt_stem,
                                 '_target_dt':  tgt_dt})

    if not all_samples:
        raise ValueError("No samples could be built — check history_len / horizon_steps.")

    all_dts = sorted(s['_target_dt'] for s in all_samples)
    n_all   = len(all_dts)
    train_threshold = all_dts[max(0, round(n_all * train_frac) - 1)]
    val_threshold   = all_dts[max(0, round(n_all * (train_frac + val_frac)) - 1)]

    out: dict[str, list] = {'train': [], 'val': [], 'test': []}
    skipped = 0
    for s in all_samples:
        region = s['region']
        tgt_dt = s['_target_dt']
        split  = r2s.get(region)
        sample = {k: v for k, v in s.items() if k != '_target_dt'}

        if split == 'train' and tgt_dt <= train_threshold:
            out['train'].append(sample)
        elif split == 'val' and tgt_dt <= val_threshold:
            out['val'].append(sample)
        elif split == 'test' and tgt_dt > val_threshold:
            out['test'].append(sample)
        else:
            skipped += 1

    if skipped:
        print(f"  [INFO] Spatiotemporal gate filtered out {skipped} samples.")

    splits_dir = os.path.join(patch_dir, _splits_dir_name(agencies, method='spatiotemporal', suffix=suffix))
    os.makedirs(splits_dir, exist_ok=True)
    print(f"  Split dir  : {splits_dir}")
    print(f"  Spatiotemporal boundaries:")
    print(f"    train  regions={len(sr['train'])}  target ≤ {train_threshold.date()}")
    print(f"    val    regions={len(sr['val'])}    target ≤ {val_threshold.date()}")
    print(f"    test   regions={len(sr['test'])}   target > {val_threshold.date()}")

    for split, samples in out.items():
        doc = {'split': split, 'split_method': 'spatiotemporal',
               'seed': seed, 'horizon_steps': horizon_steps,
               'max_gap_days': max_gap_days,
               'history_len': history_len,
               'regions': sorted(sr[split]),
               'train_threshold_date': str(train_threshold.date()),
               'val_threshold_date':   str(val_threshold.date()),
               'n_samples': len(samples), 'samples': samples,
               'agencies': agencies}
        path = os.path.join(splits_dir, f'{split}.json')
        with open(path, 'w') as f:
            json.dump(doc, f, indent=2, default=str)
        print(f"  [{split:5s}]  {len(samples):6d} samples  "
              f"({len(sr[split])} regions)  → {path}")
    return out


def make_split_by_method(
        method:        str,
        patch_dir:     str,
        horizon_steps: int   = 1,
        train_frac:    float = 0.70,
        val_frac:      float = 0.15,
        test_frac:     float = 0.15,
        seed:          int   = 42,
        history_len:   int | None = None,
        agencies:      list[str] | None = None,
        max_gap_days:  int | None = None,
        suffix:        str = '',
) -> dict[str, list]:
    """Build train/val/test split JSONs. history_len and horizon_steps both
    count ICE CHARTS (timesteps), not calendar days.

    ``suffix`` (e.g. 'hist5_hor1') is appended to the splits dir name so a
    history/horizon sweep keeps each combo's samples in its own folder."""
    method = (method or 'region').lower()
    kwargs = dict(patch_dir=patch_dir, horizon_steps=horizon_steps,
                  train_frac=train_frac,
                  val_frac=val_frac, test_frac=test_frac,
                  seed=seed, history_len=history_len, agencies=agencies,
                  max_gap_days=max_gap_days, suffix=suffix)
    if method == 'region':
        print(f"  Split method   : region (spatial, random)")
        return make_split(**kwargs)
    elif method == 'temporal':
        print(f"  Split method   : temporal (chronological by target date)")
        return make_temporal_split(**kwargs)
    elif method == 'spatiotemporal':
        print(f"  Split method   : spatiotemporal (spatial + temporal)")
        return make_spatiotemporal_split(**kwargs)
    else:
        raise ValueError(
            f"Unknown split_method '{method}'. "
            f"Choose: region | temporal | spatiotemporal")


def load_split(patch_dir: str, split: str,
               agencies: list[str] | None = None,
               method:   str | None = None,
               suffix:   str = '') -> dict:
    """Load a split JSON, with legacy-path fallbacks.

    When ``suffix`` is set (history/horizon sweep) only the exact suffixed
    split dir is honoured — the un-suffixed legacy fallbacks are skipped so a
    hist5/hor2 run can never silently load the hist3/hor1 split.
    """
    primary = os.path.join(
        patch_dir, _splits_dir_name(agencies, method=method, suffix=suffix),
        f'{split}.json')
    if os.path.exists(primary):
        with open(primary) as f:
            return json.load(f)

    if suffix:
        raise FileNotFoundError(
            f"Split not found: '{primary}'. Build it first, e.g. "
            f"`python train.py --config <combo>.yaml --mode make_splits`.")

    if method:
        legacy_agency = os.path.join(
            patch_dir, _splits_dir_name(agencies, method=None), f'{split}.json')
        if os.path.exists(legacy_agency) and legacy_agency != primary:
            print(f"  [WARN] '{os.path.basename(os.path.dirname(primary))}' not found; "
                  f"falling back to '{os.path.basename(os.path.dirname(legacy_agency))}'")
            with open(legacy_agency) as f:
                return json.load(f)

    legacy = os.path.join(patch_dir, SPLITS_DIR, f'{split}.json')
    if os.path.exists(legacy) and legacy != primary:
        print(f"  [WARN] {os.path.basename(os.path.dirname(primary))} not found; "
              f"falling back to splits/{split}.json")
        with open(legacy) as f:
            return json.load(f)

    raise FileNotFoundError(
        f"Split not found: '{primary}'"
        + (f" (also tried legacy paths)" if method or agencies else ""))


# ─────────────────────────────────────────────────────────────────────────────
# Dataset 1 — Precomputed features (used when backbone_mode = precomputed)
# ─────────────────────────────────────────────────────────────────────────────

def modality_tag(modalities_cfg: dict | None) -> str:
    """Short tag from enabled modality group names (sorted, '_'-joined), e.g.
    'sar' or 'amsr2_era5_sar'.  Shared naming convention of all three models."""
    enabled = sorted(k for k, v in (modalities_cfg or {}).items()
                     if v.get('enabled', False))
    return '_'.join(enabled) if enabled else ''


def feat_filename(agencies: list[str] | None, modality: str = '',
                  backbone: str = '') -> str:
    """Canonical precomputed-feature filename:

        features[_<AGENCY...>][_<modality>][__<backbone>].npz
        e.g.  features_NIC_sar__satcls_resnet18.npz

    BOTH the data modality (which input channels were encoded) AND the backbone
    (which encoder produced them) change the cached features, so both go in the
    name: modality joined with '_' (shared convention), backbone after
    a '__' delimiter.  Used by BOTH SeaIceForecastDataset and
    precompute_features.py — keep them in sync.
    """
    name = 'features'
    if agencies:
        name += '_' + '_'.join(sorted(a.upper() for a in agencies))
    if modality:
        name += '_' + modality
    if backbone:
        name += '__' + backbone
    return name + '.npz'


class SeaIceForecastDataset(Dataset):
    """Loads precomputed features per polygon (features_*.npz)."""

    def __init__(self, samples: list[dict], patch_dir: str, feat_dim: int = 2048,
                 agencies: list[str] | None = None,
                 presence_threshold: float = PRESENCE_THRESHOLD,
                 feat_tag: str = '', modality: str = '',
                 drop_bergy: bool = False):
        self.samples   = samples
        self.patch_dir = patch_dir
        self.feat_dim  = feat_dim
        self.presence_threshold = float(presence_threshold)
        self.drop_bergy = bool(drop_bergy)

        # `modality` (enabled channels, e.g. 'sar') and `feat_tag` (backbone,
        # e.g. 'satcls_resnet18') both go in the feature filename so a swapped
        # backbone / different modality writes & reads its OWN cache instead of
        # clobbering the default ImageNet `features_<AGENCY>.npz`.
        # precompute_features.py builds the same name.  MUST match feat_filename().
        self.feat_filename = feat_filename(agencies, modality, feat_tag)

        self._scene_index: dict[tuple, list[str]] = defaultdict(list)
        for rkey, stem, pid, poly_dir in iter_poly_dirs(patch_dir, agencies=agencies):
            self._scene_index[(rkey, stem)].append(poly_dir)

        # ── Drop-bergy ablation ────────────────────────────────────────────────
        # Exclude any sample whose TARGET scene contains a bergy/trace-ice polygon
        # (raw CT==02).  Keeps train+eval consistent under the ablation; the main
        # table keeps these scenes (ct==02 → 10% ice).  Splits are shared/unchanged
        # — we only filter the in-memory sample list here.
        if self.drop_bergy and samples:
            def _target_is_bergy(s: dict) -> bool:
                pds = self._scene_index.get((s['region'], s['target_date']), [])
                return any(poly_is_bergy(os.path.join(pd, 'label.json')) for pd in pds)
            n0 = len(samples)
            samples = [s for s in samples if not _target_is_bergy(s)]
            self.samples = samples
            print(f"  [drop_bergy] removed {n0 - len(samples)} bergy-target samples "
                  f"({n0} → {len(samples)})")

        if samples:
            s0  = samples[0]
            pds = self._scene_index.get((s0['region'], s0['input_dates'][0]), [])
            if not any(os.path.exists(os.path.join(pd, self.feat_filename)) for pd in pds):
                print(f"\n  [ERROR] {self.feat_filename} not found! Run first:")
                print("    python precompute.py --config config.yaml\n")

        self._patch_counts: dict[str, int] = {}
        for poly_dirs in self._scene_index.values():
            for pd in poly_dirs:
                if pd not in self._patch_counts:
                    self._patch_counts[pd] = _read_poly_patch_count(
                        pd, self.feat_filename)

        print(f"SeaIceForecastDataset: {len(samples)} samples | "
              f"{len(self._scene_index)} (region,scene) pairs | "
              f"feat_dim={feat_dim} | feat_file={self.feat_filename} | "
              f"N_LABEL_DIMS={N_LABEL_DIMS}")

    def __len__(self):
        return len(self.samples)

    def _load_scene(self, region_key: str, stem: str
                    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        poly_dirs = sorted(self._scene_index.get((region_key, stem), []))
        feat_list: list[np.ndarray] = []
        for pd in poly_dirs:
            fp = os.path.join(pd, self.feat_filename)
            if not os.path.exists(fp):
                continue
            try:
                feat_list.append(
                    np.load(fp, allow_pickle=True)['features'].astype(np.float32))
            except Exception:
                continue
        if not feat_list:
            feat_list = [np.zeros((1, self.feat_dim), dtype=np.float32)]
        proportion, presence, _ = build_scene_labels(
            poly_dirs, self.feat_filename, self._patch_counts,
            presence_threshold=self.presence_threshold)
        return feat_list, proportion, presence

    def __getitem__(self, idx: int) -> dict:
        s      = self.samples[idx]
        region = s['region']

        tgt_poly_dirs = sorted(
            self._scene_index.get((region, s['target_date']), []))
        proportion, presence, _ = build_scene_labels(
            tgt_poly_dirs, self.feat_filename, self._patch_counts,
            presence_threshold=self.presence_threshold)

        features_list: list[list[np.ndarray]] = []
        label_hist:    list[np.ndarray]       = []
        for stem in s['input_dates']:
            fl, prop_t, _ = self._load_scene(region, stem)
            features_list.append(fl)
            # label-as-history: the OBSERVED scene composition of each input
            # chart (known at inference; the target chart is never included).
            label_hist.append(prop_t)

        return {
            'features_list':  features_list,
            'proportion':     proportion,
            'presence':       presence,
            'label_hist':     np.stack(label_hist).astype(np.float32),  # (T, 7)
            'geo_time':       build_geo_time_vector(region, s['target_date']),
            'input_stems':    s['input_dates'],
            'target_stem':    s['target_date'],
            'region':         region,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset 2 — Raw patches (used when backbone_mode = trainable)
# ─────────────────────────────────────────────────────────────────────────────

def _build_stats_cache(patch_dir: str,
                       agencies:  list[str] | None,
                       norm_mode: str = 'agency') -> dict:
    """Returns dict mapping agency_upper → stats (or '__global__' for global)."""
    cache: dict[str, dict | None] = {}
    if norm_mode == 'global':
        # Try a few global filenames in order of preference.
        for path in (
                os.path.join(patch_dir, CHANNEL_STATS_FILE),       # channel_stats.json
                os.path.join(patch_dir, 'channel_stats_global.json'),
        ):
            stats = _safe_load_json(path)
            if stats is not None:
                cache['__global__'] = stats
                print(f"[data_v2] Loaded global channel stats from {path}")
                return cache
        cache['__global__'] = None
        print(f"[data_v2] WARN: no global channel_stats found in {patch_dir}")
        return cache

    candidates = agencies or []
    if not candidates:
        try:
            candidates = [d for d in os.listdir(patch_dir)
                          if os.path.isdir(os.path.join(patch_dir, d))
                          and not d.startswith('splits')]
        except FileNotFoundError:
            candidates = []

    for a in candidates:
        a_up = a.upper()
        # Five lookup conventions, in order:
        #   1. <patch_dir>/channel_stats_<AGENCY>.json   ← user's layout
        #   2. <patch_dir>/channel_stats_<agency>.json   (lowercase variant)
        #   3. <patch_dir>/<AGENCY>/channel_stats.json   (per-agency folder, upper)
        #   4. <patch_dir>/<agency>/channel_stats.json   (per-agency folder, lower)
        #   5. <patch_dir>/<agency-as-given>/channel_stats.json
        lookup_paths = [
            os.path.join(patch_dir, f'channel_stats_{a_up}.json'),
            os.path.join(patch_dir, f'channel_stats_{a.lower()}.json'),
            os.path.join(patch_dir, a_up,      CHANNEL_STATS_FILE),
            os.path.join(patch_dir, a.lower(), CHANNEL_STATS_FILE),
            os.path.join(patch_dir, a,         CHANNEL_STATS_FILE),
        ]
        stats = None
        found = None
        for path in lookup_paths:
            stats = _safe_load_json(path)
            if stats is not None:
                found = path
                break
        cache[a_up] = stats
        if stats is None:
            tried = '\n    '.join(lookup_paths)
            print(f"[data_v2] WARN: no channel_stats found for agency {a}. Tried:\n    {tried}")
        else:
            print(f"[data_v2] Loaded channel stats for {a} from {found}")
    return cache


def _safe_load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


# Cached-stem files written by precompute_layer3.py next to patches.npy
FEAT3_FILE = 'feat3.npy'    # (N, C3, h, w) fp16 layer3 activations
FEAT3_META = 'feat3.json'   # cache signature (backbone/channels/norm/...)


class RawSeaIceForecastDataset(Dataset):
    """
    Loads raw patches (patches.npy or legacy patches.npz), applies channel
    filter + min-max normalization, returns torch tensors so they can flow
    through a trainable backbone.

    feature_mode
    ------------
      'raw'   (default) — load raw patches, filter channels, normalize.
      'feat3'           — load the frozen-stem layer3 maps cached by
                          precompute_layer3.py (feat3.npy, fp16). Channel
                          selection + normalization were already applied at
                          precompute time, so both are skipped here. Used
                          with model `backbone_mode: cached_stem`.

    scene_cache_size
    ----------------
    Per-worker LRU cache of final processed scene tensors. Sliding-window
    samples share scenes (history_len=3 → each scene serves several samples
    per epoch), so caching the processed tensors avoids re-reading and
    re-normalizing the same scene repeatedly. The cache lives inside the
    dataset object, which each DataLoader worker owns a copy of — so RAM is
    roughly num_workers × scene_cache_size × scene_size. 0 disables.
    """

    def __init__(self,
                 samples: list[dict],
                 patch_dir: str,
                 active_channels: list[str],
                 agencies: list[str] | None = None,
                 norm_mode: str = 'agency',
                 default_patch_hw: int = 64,
                 max_patches_per_poly: int | None = None,
                 patch_sample_seed: int = 0,
                 presence_threshold: float = PRESENCE_THRESHOLD,
                 feature_mode: str = 'raw',
                 scene_cache_size: int = 8):
        self.samples              = samples
        self.patch_dir            = patch_dir
        self.active_channels      = list(active_channels)
        self.agencies             = agencies
        self.norm_mode            = norm_mode
        self.default_hw           = default_patch_hw
        self.max_patches_per_poly = max_patches_per_poly
        self.patch_sample_seed    = int(patch_sample_seed)
        self.presence_threshold   = float(presence_threshold)
        self.feature_mode         = str(feature_mode).lower()
        if self.feature_mode not in ('raw', 'feat3'):
            raise ValueError(f"feature_mode must be 'raw' or 'feat3', "
                             f"got '{feature_mode}'")
        self.scene_cache_size     = max(0, int(scene_cache_size))
        self._scene_cache: OrderedDict[tuple, list] = OrderedDict()
        self._feat3_chw: tuple | None = None   # discovered from first load
        self._feat3_missing = 0

        # Only keep scene_index entries that the samples actually reference.
        # Without this filter we pull in every (region, stem) in the agency
        # tree, including the test split.
        needed: set[tuple[str, str]] = set()
        for s in samples:
            for stem in s['input_dates']:
                needed.add((s['region'], stem))
            needed.add((s['region'], s['target_date']))

        self._scene_index: dict[tuple, list[str]] = defaultdict(list)
        for rkey, stem, pid, poly_dir in iter_poly_dirs(patch_dir, agencies=agencies):
            if (rkey, stem) in needed:
                self._scene_index[(rkey, stem)].append(poly_dir)

        # feat3 mode: normalization already baked in at precompute time.
        self._stats_cache = ({} if self.feature_mode == 'feat3'
                             else _build_stats_cache(patch_dir, agencies,
                                                     norm_mode))

        # Patch counts are only used for label aggregation in __getitem__,
        # which only touches TARGET-scene polygons. Computing them only for
        # those (and via header-only read) drops init from 30+ min to <1 s.
        target_pairs = {(s['region'], s['target_date']) for s in samples}
        self._patch_counts: dict[str, int] = {}
        for key in target_pairs:
            for pd in self._scene_index.get(key, []):
                if pd not in self._patch_counts:
                    self._patch_counts[pd] = self._read_patch_count(pd)

        print(f"[RawSeaIceForecastDataset] {len(samples)} samples | "
              f"{len(self._scene_index)} (region,scene) pairs (filtered) | "
              f"{len(self._patch_counts)} target poly counts | "
              f"mode={self.feature_mode} | "
              f"scene_cache={self.scene_cache_size} | "
              f"channels={self.active_channels} | norm={norm_mode}")

    def _read_patch_count(self, poly_dir: str) -> int:
        # Header-only read; O(KB) instead of materializing the full ~450 MB
        # patches array.  Handles both .npy (new) and .npz (legacy) layouts.
        return fast_patches_shape0(poly_dir)

    def _stats_for_region(self, region_key: str) -> dict | None:
        if self.norm_mode == 'agency':
            agency = region_key.split(os.sep)[0].upper()
            return self._stats_cache.get(agency)
        return self._stats_cache.get('__global__')

    def _load_poly_feat3(self, poly_dir: str) -> torch.Tensor | None:
        """Load cached frozen-stem layer3 maps (feat3.npy, fp16) for one
        polygon. Channel filtering + normalization were applied by
        precompute_layer3.py, so the array is used as-is."""
        path = os.path.join(poly_dir, FEAT3_FILE)
        if not os.path.exists(path):
            self._feat3_missing += 1
            if self._feat3_missing <= 10:
                print(f"[RawSeaIceForecastDataset] WARN: missing {FEAT3_FILE} "
                      f"in {poly_dir} — run precompute_layer3.py "
                      f"({'further misses muted' if self._feat3_missing == 10 else ''})")
            return None

        arr = np.load(path, mmap_mode='r')
        max_n = self.max_patches_per_poly
        if max_n is not None and max_n > 0 and arr.shape[0] > max_n:
            rng = np.random.default_rng(
                abs(hash((self.patch_sample_seed, poly_dir))) % (2**32))
            sel = rng.choice(arr.shape[0], size=max_n, replace=False)
            sel.sort()
            arr = arr[sel]
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if self._feat3_chw is None and t.ndim == 4:
            self._feat3_chw = tuple(t.shape[1:])
        return t

    def _load_poly_patches(self, poly_dir: str,
                           region_key: str) -> torch.Tensor | None:
        if self.feature_mode == 'feat3':
            return self._load_poly_feat3(poly_dir)

        # Resolve which patches file is present (.npy preferred, .npz legacy).
        patches_path, fmt = find_patches_path(poly_dir)
        if patches_path is None:
            return None

        # Decide which rows to read BEFORE touching the array data.
        max_n = self.max_patches_per_poly
        sel_idx: np.ndarray | None = None
        if max_n is not None and max_n > 0:
            n_total = fast_patches_shape0(poly_dir)
            if n_total > max_n:
                # Reproducible per-poly RNG — same patches selected each epoch
                # so the worker shuffle is the only source of stochasticity.
                rng = np.random.default_rng(
                    abs(hash((self.patch_sample_seed, poly_dir))) % (2**32))
                sel_idx = rng.choice(n_total, size=max_n, replace=False)
                sel_idx.sort()    # in-order indexing minimises page faults

        # Row-level read.  For .npy this mmaps and pages in only the requested
        # rows; for uncompressed .npz this mmaps the inner array; for compressed
        # .npz it silently falls back to np.load.
        patches, _ = load_patches_rows(
            poly_dir, indices=sel_idx if sel_idx is not None else None)
        if patches is None:
            return None
        patches = np.ascontiguousarray(patches, dtype=np.float32)

        # Channel names: metadata.json (new layout) → npz internal (legacy).
        ch_names = load_channel_names(poly_dir, patches_path=patches_path)

        if self.active_channels and ch_names:
            idx = [ch_names.index(c) for c in self.active_channels
                   if c in ch_names]
            if not idx:
                return None
            patches = patches[:, idx]
            ch_used = [ch_names[i] for i in idx]
        else:
            ch_used = ch_names

        stats = self._stats_for_region(region_key)
        if stats is not None and ch_used:
            patches = apply_channel_stats(patches, ch_used, stats)

        return torch.from_numpy(patches).float()

    def _load_scene(self, region_key: str, stem: str) -> list[torch.Tensor]:
        # ── Per-worker LRU cache ─────────────────────────────────────────────
        # Sliding-window samples share scenes (history_len=3 → each scene
        # serves several samples per epoch). Each DataLoader worker owns its
        # copy of this dataset, so the cache is naturally per-worker. Use
        # persistent_workers=True on the DataLoader so it survives epochs.
        key = (region_key, stem)
        if self.scene_cache_size > 0:
            cached = self._scene_cache.get(key)
            if cached is not None:
                self._scene_cache.move_to_end(key)
                return cached

        poly_dirs = sorted(self._scene_index.get((region_key, stem), []))
        out = []
        for pd in poly_dirs:
            t = self._load_poly_patches(pd, region_key)
            if t is not None and t.shape[0] > 0:
                out.append(t)
        if not out:
            if self.feature_mode == 'feat3':
                # layer3 map shape — discovered from the first loaded cache
                # file, else the resnet50@64px default (1024, 4, 4).
                C3, h, w = self._feat3_chw or (1024, 4, 4)
                out = [torch.zeros(1, C3, h, w)]
            else:
                C = max(1, len(self.active_channels))
                out = [torch.zeros(1, C, self.default_hw, self.default_hw)]

        if self.scene_cache_size > 0:
            self._scene_cache[key] = out
            self._scene_cache.move_to_end(key)
            while len(self._scene_cache) > self.scene_cache_size:
                self._scene_cache.popitem(last=False)
        return out

    def _scene_proportion(self, region_key: str, stem: str) -> np.ndarray:
        """Observed scene composition of one input chart (label-as-history).

        Patch counts for input-scene polygons are computed lazily (header-only)
        and memoized in self._patch_counts alongside the target-scene counts."""
        dirs = sorted(self._scene_index.get((region_key, stem), []))
        for pd in dirs:
            if pd not in self._patch_counts:
                self._patch_counts[pd] = self._read_patch_count(pd)
        prop, _, _ = build_scene_labels(
            dirs, None, self._patch_counts,
            presence_threshold=self.presence_threshold)
        return prop.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        region = s['region']

        tgt_poly_dirs = sorted(
            self._scene_index.get((region, s['target_date']), []))
        proportion, presence, _ = build_scene_labels(
            tgt_poly_dirs, None, self._patch_counts,
            presence_threshold=self.presence_threshold)

        patches_list = []
        label_hist   = []
        for stem in s['input_dates']:
            patches_list.append(self._load_scene(region, stem))
            label_hist.append(self._scene_proportion(region, stem))

        return {
            'patches_list': patches_list,
            'proportion':   proportion,
            'presence':     presence,
            'label_hist':   np.stack(label_hist).astype(np.float32),  # (T, 7)
            'input_stems':  s['input_dates'],
            'target_stem':  s['target_date'],
            'region':       region,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate functions
# ─────────────────────────────────────────────────────────────────────────────

def _pad_label_hist(batch: list[dict], T_max: int) -> torch.Tensor | None:
    """Stack per-sample (T, L) label histories into (B, T_max, L), zero-padded.

    Padded timesteps beyond each sample's length are ignored downstream via the
    temporal pad-mask, so the zero fill never reaches a loss. Returns None when
    the dataset did not emit 'label_hist' (so the base collate stays unchanged)."""
    if 'label_hist' not in batch[0]:
        return None
    L = batch[0]['label_hist'].shape[-1]
    out = torch.zeros(len(batch), T_max, L, dtype=torch.float32)
    for b, s in enumerate(batch):
        lh = s['label_hist']
        out[b, :lh.shape[0]] = torch.from_numpy(lh)
    return out


def collate_fn(batch: list[dict]) -> dict:
    """Collate for SeaIceForecastDataset (precomputed features)."""
    B     = len(batch)
    T_max = max(len(s['features_list']) for s in batch)
    deltas  = torch.zeros(B, T_max, dtype=torch.float32)
    lengths: list[int]       = []
    n_polys: list[list[int]] = []
    fl:      list            = []

    for b, s in enumerate(batch):
        f = s['features_list']; T = len(f)
        lengths.append(T)
        n_polys.append([len(sc) for sc in f])
        fl.append(f)
        dates = [parse_datetime_from_stem(st) for st in s['input_stems']]
        t0    = dates[0] if dates else None
        for t, dt in enumerate(dates):
            if t0 and dt:
                deltas[b, t] = float((dt - t0).days)

    out = {
        'features_list': fl,
        'lengths':       lengths,
        'n_polys':       n_polys,
        'deltas':        deltas,
        'proportion': torch.from_numpy(
            np.stack([s['proportion'] for s in batch])),
        'presence':   torch.from_numpy(
            np.stack([s['presence']   for s in batch])),
    }
    if 'geo_time' in batch[0]:
        out['geo_time'] = torch.from_numpy(
            np.stack([s['geo_time'] for s in batch]))   # (B, GEO_TIME_DIM)
    lh = _pad_label_hist(batch, T_max)
    if lh is not None:
        out['label_hist'] = lh
    return out


def collate_fn_raw(batch: list[dict]) -> dict:
    """Collate for RawSeaIceForecastDataset.

    Note on pinning: we deliberately do NOT call .pin_memory() on the patch
    tensors here.  This collate runs inside DataLoader worker processes,
    which are forked before CUDA init; calling pin_memory() (or even
    is_pinned()) from a worker triggers CUDA initialization in the worker
    and raises `cudaErrorInitializationError`.  The DataLoader's own
    `pin_memory=True` machinery handles pinning safely in a dedicated
    thread in the MAIN process, after collation, but it does not recurse
    into the nested `patches_list`.  RawPatchAdapter therefore performs
    plain (blocking) H2D copies; the chunked forward is still the dominant
    speedup, and the H2D copies are small relative to ResNet compute.
    """
    B     = len(batch)
    T_max = max(len(s['patches_list']) for s in batch)

    patches_list = []
    lengths      = []
    n_polys      = []

    for s in batch:
        T = len(s['patches_list'])
        lengths.append(T)
        scenes = list(s['patches_list'])
        n_polys.append([len(sc) for sc in scenes])
        while len(scenes) < T_max:
            scenes.append([])
        patches_list.append(scenes)

    deltas = torch.zeros(B, T_max, dtype=torch.float32)
    for i, s in enumerate(batch):
        stems = s['input_stems']
        dts = [parse_datetime_from_stem(stem) for stem in stems]
        if dts and all(d is not None for d in dts):
            base = dts[0]
            for j, d in enumerate(dts):
                deltas[i, j] = float((d - base).total_seconds() / 86400.)

    out = {
        'patches_list': patches_list,
        'lengths':      lengths,
        'deltas':       deltas,
        'n_polys':      n_polys,
        'proportion':   torch.from_numpy(
            np.stack([s['proportion'] for s in batch])),
        'presence':     torch.from_numpy(
            np.stack([s['presence']   for s in batch])),
    }
    lh = _pad_label_hist(batch, T_max)
    if lh is not None:
        out['label_hist'] = lh
    return out


def get_collate_fn(mil_mode: str = 'flat',
                   backbone_mode: str = 'precomputed'):
    """
    Pick the right collate based on mode.
      backbone_mode = trainable   → collate_fn_raw   (yields patches_list)
      backbone_mode = cached_stem → collate_fn_raw   (patches_list holds
                                                      cached layer3 maps)
      backbone_mode = precomputed → collate_fn      (yields features_list)
    The mil_mode argument is accepted for API compatibility; the V2 collate
    is the same across mil_modes (flat/hierarchical/spatiotemporal).
    """
    if backbone_mode in ('trainable', 'cached_stem'):
        return collate_fn_raw
    return collate_fn
