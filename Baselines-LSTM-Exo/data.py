"""
Paper: same data layer as ../Baselines/data.py, plus the region-level
AMSR2/ERA5 covariate series built from the CoMILCast-ST-Exo context caches.

baseline_data.py  —  Sea Ice Forecast Baseline
================================================
Reads per-region ice-chart NetCDF files and builds label time-series
for LSTM training.

Supported folder structures (both handled automatically):

  Flat (old):
    base_dir/
      70_-15/
        DMI_1302_20230101_70_-15.nc
        ...

  Nested (current — matches patch_extraction.py output layout):
    base_dir/
      DMI_1302/
        70_-15/
          DMI_1302_20230101_70_-15.nc
          ...
      NIC_10013/
        ...
      CIS_2208/
        ...

In the nested layout region keys become '<AGENCY_LOC>/<region>'
(e.g. 'DMI_1302/70_-15') so they stay consistent with patch_extraction.py.
Sequences NEVER cross region boundaries.

Label extraction (per .nc file):
  - Parse the ice_chart_polygon_code attribute → rows with SA, SB, SC per polygon
  - For each polygon:
      * If poly_type == 'W'           →  water  (class 6)  [primary check]
      * Otherwise map valid SA/SB/SC WMO codes → ice classes 0–5
  - Area-weight by polygon pixel count → 7-class soft distribution summing to 1

Output per sample:
  x      : (T, 7)   sequence of T historical label vectors
  y      : (7,)     target label vector at next timestep (horizon_days ahead)
  length : int      actual sequence length (for LSTM packing)
  meta   : dict     {region, input_dates, target_date}
"""

import os
import re
import glob
import json
import argparse
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

NUM_CLASSES      = 7   # classes 0–5 = ice types,  class 6 = water
WATER_CLASS      = 6
FORECAST_HORIZON = 1   # default: predict 1 step ahead

# WMO ice stage-of-development codes → class index (0–5)
ICE_CODE_TO_CLASS = {
    81: 0, 82: 0,           # New ice / Nilas
    83: 1, 84: 1, 85: 1,   # Young ice / Grey / Grey-white
    87: 2, 88: 2, 89: 2,   # Thin First-Year ice
    86: 3, 91: 3, 93: 3,   # Medium / Thick First-Year ice
    95: 4, 96: 4, 97: 4,   # Old ice / Multi-year
    98: 5, 99: 5,           # Glacier ice
}


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def parse_datetime_from_filename(path: str) -> Optional[datetime]:
    """
    Extract datetime from filenames like:
      DMI_1305_20250109_66_-58.nc        → 2025-01-09
      DMI_1305_20250109T102547_66_-58.nc → 2025-01-09 10:25:47
    """
    basename = os.path.basename(path)
    m = re.search(r'(\d{8}T\d{6})', basename)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%dT%H%M%S')
    m = re.search(r'(\d{8})', basename)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%d')
    return None


def _parse_polygon_table(ds) -> list:
    """
    Parse the 'ice_chart_polygon_code' global attribute of a NetCDF dataset
    into a list of row dicts, e.g.:
      [{'poly_id': '3', 'CT': '-9', 'SA': '-9', 'SB': '-9', 'SC': '-9', ...}, ...]
    Returns [] if the attribute is missing or malformed.
    """
    raw = ds.attrs.get('ice_chart_polygon_code', None)
    if raw is None:
        return []

    if isinstance(raw, str):
        lines = raw.strip().split('\n')
    elif isinstance(raw, (list, np.ndarray)):
        lines = [str(s) for s in raw]
    else:
        return []

    if len(lines) < 2:
        return []

    columns = lines[0].split(';')
    rows = []
    for line in lines[1:]:
        vals = line.split(';')
        if len(vals) != len(columns):
            continue
        rows.append({col.strip(): val.strip()
                     for col, val in zip(columns, vals)})
    return rows


# ─────────────────────────────────────────────────────────────
# NIC ice-chart egg-code preprocessing
# ─────────────────────────────────────────────────────────────

def _ct_interval(ct: int) -> Optional[tuple]:
    """
    Range (in percent) spanned by a SIGRID-3 total-concentration *interval*
    code, or None when *ct* is already a clean value.

    Interval codes are two digits "AB" whose units digit is non-zero: the tens
    digit is the lower bound and the units digit the upper bound, each in tenths
    (x10 -> percent).  A units digit <= the tens digit denotes 10/10 (= 100%):

        81 -> 8-10/10 -> (80, 100)
        68 -> 6-8/10  -> (60, 80)
        13 -> 1-3/10  -> (10, 30)
         2 -> 0-2/10  -> (0, 20)

    Codes already ending in 0 (50, 80, 100, ...) or <= 0 return None.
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

      1. A total concentration CT of 91 or 92 (9-10/10 and 10/10) -> 100.
      2. An interval CT (units digit != 0, e.g. 81 = 80-100%) is resolved to a
         concrete total: the sum of the partials CA + CB + CC (ignoring -9) when
         that sum lands in the code's range, otherwise the range midpoint
         (81 -> 90, 68 -> 70, 46 -> 50, 24 -> 30, 13 -> 20, 2 -> 10).
      3. Single-ice polygons - CT and a primary stage SA present, but the partial
         CA missing and no second layer (CB == SB == -9) - copy the resolved
         total into CA so the lone ice type carries the full concentration.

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

    # Rule 1 - near-total / total concentration -> 100
    if ct in (91, 92):
        ct = 100

    # A single-ice polygon (total + primary stage SA, but no partial CA and no
    # second layer) has no partials to sum, so its interval CT resolves to the
    # range midpoint; rule 2 then copies that total into the lone partial CA.
    single_ice = (ct != -9 and sa != -9 and ca == -9 and cb == -9 and sb == -9)

    # Rule 3 - resolve an interval CT (e.g. 81 = 80-100%) to a concrete total:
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

    # Rule 2 - single ice type: the lone ice stage carries the total concentration
    if single_ice:
        ca = ct

    out = dict(row)
    out['CT'], out['CA'], out['CB'], out['CC'] = ct, ca, cb, cc
    return out


def _polygon_to_weighted_classes(row: dict) -> list:
    """
    Map one polygon's ice codes to a list of (class, concentration) pairs
    using CA, CB, CC as the actual concentration of each ice type, and
    CT to derive the water fraction.

    NOTE: poly_type == 'W' (water) is checked upstream in extract_label_from_nc
    before this function is called. This function only receives non-water polygons.

    WMO egg-code fields used:
      CT          = total ice concentration  (tenths, 0-10, or -9 = unknown)
      CA, CB, CC  = partial concentrations of each ice layer (tenths)
      SA, SB, SC  = stage of development code for each layer

    Returns list of (class_index, weight) where weights are in concentration
    units (tenths) and will be normalised by the caller across all polygons.

    Examples
    --------
    CT=30, CA=20, SA=83, CB=10, SB=82, CC=-9, SC=-9
      → Young(83) gets weight 20, Young(82) gets weight 10,
        water gets weight 70  (= 100 - CT=30, scaled: 100-30=70)

    CT=-9, CA=-9, SA=-9, CB=-9, SB=-9, CC=-9, SC=-9
      → pure water, weight 100
    """
    row = preprocess_codes(row)        # NIC egg-code cleanup (rules 1–3)
    ct = int(row.get('CT', -9))

    # All -9 → open water polygon
    if ct == -9:
        return [(WATER_CLASS, 100)]

    pairs = []

    for stage_key, conc_key in [('SA', 'CA'), ('SB', 'CB'), ('SC', 'CC')]:
        s_val = int(row.get(stage_key, -9))
        c_val = int(row.get(conc_key,  -9))

        if s_val == -9:
            continue   # this layer not reported

        cls = ICE_CODE_TO_CLASS.get(s_val)
        if cls is None:
            continue   # unknown code — skip

        # If CA/CB/CC is reported use it; otherwise fall back to equal split
        # of CT across however many valid layers are present (handled below)
        if c_val != -9 and c_val > 0:
            pairs.append((cls, c_val))
        else:
            pairs.append((cls, None))   # concentration unknown, fill later

    if not pairs:
        # CT reported but no valid SA/SB/SC → treat whole polygon as water
        return [(WATER_CLASS, 100)]

    # Fill in missing concentrations: split CT equally among layers with None
    known_total = sum(w for _, w in pairs if w is not None)
    none_count  = sum(1 for _, w in pairs if w is None)
    if none_count > 0:
        remaining = max(ct - known_total, 0)
        fill      = remaining / none_count if none_count else 0
        pairs     = [(cls, w if w is not None else fill) for cls, w in pairs]

    # Water fraction = 100 - CT  (CT is in tenths, scale to 0-100)
    water_frac = max(100 - ct, 0)
    if water_frac > 0:
        pairs.append((WATER_CLASS, water_frac))

    return pairs


# ─────────────────────────────────────────────────────────────
# Label extraction from a single .nc file
# ─────────────────────────────────────────────────────────────

def extract_label_from_nc(nc_path: str,
                          label_mode: str = 'presence') -> Optional[np.ndarray]:
    """
    Open one NetCDF file and compute the 7-class label vector.

    label_mode
    ----------
    'presence'     : (default) binary 0/1 per class — is this ice type present
                     anywhere in the scene?  Checks SA/SB/SC codes across all
                     polygons. poly_type=='W' → water class present.
                     Use with prediction_task='multilabel'.

    'concentration': SA/SB/SC weighted by CA/CB/CC concentrations and CT water
                     fraction → float fractions summing to 1.0. Physically
                     correct. Use with prediction_task='regression'.

    All modes check poly_type first: if poly_type == 'W' the polygon is treated
    as water (class 6) regardless of any SA/SB/SC/CT values.

    Returns
    -------
    float32 array of shape (NUM_CLASSES,) or None if the file cannot be parsed.
    For 'presence': values are 0.0 or 1.0.
    For 'concentration': values sum to 1.0.
    """
    try:
        import xarray as xr
    except ImportError:
        raise ImportError("xarray is required:  pip install xarray netcdf4")

    try:
        ds = xr.open_dataset(nc_path, engine='netcdf4')
    except Exception:
        try:
            ds = xr.open_dataset(nc_path)
        except Exception as e:
            print(f"  [WARN] Cannot open {os.path.basename(nc_path)}: {e}")
            return None

    rows = _parse_polygon_table(ds)
    if not rows:
        ds.close()
        return None

    poly_var = next(
        (v for v in ds.data_vars
         if any(k in v.lower() for k in ['polygon', 'icechart', 'ice_chart'])),
        None
    )
    if poly_var is not None:
        raw = ds[poly_var].values
        poly_grid = np.where(np.isfinite(raw), raw, -1).astype(np.int32)
    else:
        poly_grid = None

    ds.close()

    if label_mode == 'presence':
        # Binary: just track which classes appear — no weighting needed
        present = np.zeros(NUM_CLASSES, dtype=np.float32)
        for row in rows:
            if row.get('poly_type', '').strip().upper() == 'W':
                present[WATER_CLASS] = 1.0
                continue
            for key in ['SA', 'SB', 'SC']:
                try:
                    val = int(row.get(key, -9))
                except (ValueError, TypeError):
                    continue
                if val == -9:
                    continue
                cls = ICE_CODE_TO_CLASS.get(val)
                if cls is not None:
                    present[cls] = 1.0
        # If no ice classes were found at all, mark as water
        if present.sum() == 0:
            present[WATER_CLASS] = 1.0
        return present

    else:  # 'concentration'
        label_vec    = np.zeros(NUM_CLASSES, dtype=np.float32)
        total_weight = 0.0
        for row in rows:
            pid = int(row.get('poly_id', -1))
            pixel_count = (int(np.sum(poly_grid == pid))
                           if poly_grid is not None else 1)
            if pixel_count == 0:
                continue
            if row.get('poly_type', '').strip().upper() == 'W':
                label_vec[WATER_CLASS] += pixel_count
                total_weight           += pixel_count
                continue
            sub_pairs  = _polygon_to_weighted_classes(row)
            conc_total = sum(w for _, w in sub_pairs)
            if conc_total <= 0:
                label_vec[WATER_CLASS] += pixel_count
                total_weight           += pixel_count
                continue
            for cls, conc in sub_pairs:
                label_vec[cls] += pixel_count * (conc / conc_total)
            total_weight += pixel_count
        if total_weight > 0:
            label_vec /= total_weight
        else:
            label_vec[WATER_CLASS] = 1.0
        return label_vec


# ─────────────────────────────────────────────────────────────
# Region time-series builder
# ─────────────────────────────────────────────────────────────

def _discover_region_nc_files(base_dir: str,
                              agency_filter: set[str] | None = None,
                              ) -> list[tuple[str, str]]:
    """
    Return (region_key, nc_path) pairs by walking base_dir.

    Supports two layouts:
      Flat   (old): base_dir/<region>/*.nc
                    e.g. base_dir/70_-15/DMI_1302_20230101_70_-15.nc
      Nested (new): base_dir/<AGENCY_LOC>/<region>/*.nc
                    e.g. base_dir/DMI_1302/70_-15/DMI_1302_20230101_70_-15.nc

    In the nested layout the region key is '<AGENCY_LOC>/<region>'
    (e.g. 'DMI_1302/70_-15') so it stays consistent with patch_extraction.py.
    Both layouts may coexist; flat folders that contain no .nc files are
    probed for sub-folders automatically.

    agency_filter : set of uppercase agency names to include, e.g. {'DMI', 'NIC'}.
                    Applied to the prefix before the first underscore in the
                    folder name (DMI_1302 → DMI).  None = include everything.
    """
    pairs: list[tuple[str, str]] = []
    skipped: list[str] = []

    for entry in sorted(os.listdir(base_dir)):
        entry_path = os.path.join(base_dir, entry)
        if not os.path.isdir(entry_path):
            continue

        # Derive agency from folder name prefix (before first underscore)
        agency = entry.split('_')[0].upper()

        # Apply agency filter for nested layout entries
        if agency_filter and agency not in agency_filter:
            skipped.append(entry)
            continue

        # Try flat first: .nc files directly inside entry/
        nc_flat = sorted(glob.glob(os.path.join(entry_path, '*.nc')))
        if nc_flat:
            for p in nc_flat:
                pairs.append((entry, p))
            continue

        # Nested: entry is AGENCY_LOC, subdirs are regions
        for sub in sorted(os.listdir(entry_path)):
            sub_path = os.path.join(entry_path, sub)
            if not os.path.isdir(sub_path):
                continue
            nc_nested = sorted(glob.glob(os.path.join(sub_path, '*.nc')))
            region_key = f'{entry}/{sub}'
            for p in nc_nested:
                pairs.append((region_key, p))

    if skipped:
        print(f"  Skipping (not in agency filter {sorted(agency_filter)}): "
              f"{sorted(skipped)}")

    return pairs


def build_region_timeseries(
        base_dir:      str,
        cache_path:    Optional[str]       = None,
        label_mode:    str                 = 'presence',
        agency_filter: set[str] | None     = None,
) -> dict:
    """
    Walk base_dir and collect a label time-series for each spatial region.

    Handles both directory layouts automatically (see _discover_region_nc_files):
      Flat  : base_dir/<region>/*.nc          → key = '<region>'
      Nested: base_dir/<AGENCY_LOC>/<region>/ → key = '<AGENCY_LOC>/<region>'

    Parameters
    ----------
    base_dir      : root directory (e.g. ${DATA_ROOT}/TS/NetCDF)
    cache_path    : optional JSON path; loaded instead of re-parsing if present
    label_mode    : 'presence' (default) | 'concentration'
    agency_filter : set of uppercase agency names to include (e.g. {'DMI', 'NIC'}).
                    Derived from filter.agencies in config.  None = all agencies.

    Returns
    -------
    {
      'DMI_1302/70_-15': {
          datetime(2023,1,1):  np.ndarray(7,),
          ...
      },
      ...
    }
    Each region is completely independent — sequences never cross regions.
    """
    # ── Load cache if available ─────────────────────────────────
    if cache_path and not os.path.exists(cache_path):
        old_cache = os.path.join(os.path.dirname(cache_path), 'label_cache.json')
        if os.path.exists(old_cache):
            import shutil as _shutil
            _shutil.copy(old_cache, cache_path)
            print(f"  Reusing existing cache: {old_cache} → {cache_path}")

    if cache_path and os.path.exists(cache_path):
        print(f"  Loading label cache from {cache_path}")
        with open(cache_path) as f:
            raw = json.load(f)

        # Show what agencies are actually stored in the cache so mismatches
        # are immediately obvious
        cached_agencies = sorted({
            k.split('/')[0].split('_')[0].upper() for k in raw.keys()
        })
        print(f"  Cache contains agencies: {cached_agencies}")

        result = {}
        for region, ts in raw.items():
            # Apply agency filter even when loading from cache
            if agency_filter:
                agency = region.split('/')[0].split('_')[0].upper()
                if agency not in agency_filter:
                    continue
            result[region] = {
                datetime.strptime(k, '%Y%m%d'): np.array(v, dtype=np.float32)
                for k, v in ts.items()
            }
        total = sum(len(v) for v in result.values())
        af_str = f'  [agency filter: {sorted(agency_filter)}]' if agency_filter else ''

        if len(result) == 0 and agency_filter:
            print(f"  [WARN] Cache filtered to 0 regions with {af_str}.")
            print(f"  [WARN] The cache was built for agencies {cached_agencies}, "
                  f"but you are requesting {sorted(agency_filter)}.")
            print(f"  [WARN] Deleting stale cache and rebuilding from NetCDF files ...")
            os.remove(cache_path)
            # Fall through to the full scan below
        else:
            print(f"  Loaded {len(result)} regions, {total} timesteps total{af_str}\n")
            return result

    # ── Discover all (region_key, nc_path) pairs ──────────────
    all_pairs = _discover_region_nc_files(base_dir, agency_filter=agency_filter)
    if not all_pairs:
        print(f"  [ERROR] No .nc files found under {base_dir}"
              + (f" for agencies {sorted(agency_filter)}" if agency_filter else ""))
        return {}

    # Group by region key
    from collections import defaultdict as _dd
    by_region: dict[str, list[str]] = _dd(list)
    for rkey, nc_path in all_pairs:
        by_region[rkey].append(nc_path)

    af_str = f'  agencies={sorted(agency_filter)}' if agency_filter else ''
    print(f"\n  Scanning {len(by_region)} region(s) in {base_dir}"
          f"  [label_mode={label_mode}{af_str}]")
    col_w = max(len(k) for k in by_region) + 2
    print(f"  {'Region':<{col_w}}  {'Files':>6}  {'Parsed':>7}  Date range")
    print(f"  {'-'*max(55, col_w+30)}")

    result = {}
    for region_key in sorted(by_region):
        nc_files = sorted(by_region[region_key])
        region_ts: dict = {}
        n_total = len(nc_files)

        for fi, nc_path in enumerate(nc_files):
            print(f"  {region_key:<{col_w}}  parsing {fi+1}/{n_total} ...",
                  end='\r', flush=True)
            dt = parse_datetime_from_filename(nc_path)
            if dt is None:
                continue
            label = extract_label_from_nc(nc_path, label_mode=label_mode)
            if label is None:
                continue
            region_ts[dt] = label

        if not region_ts:
            print()
            continue

        result[region_key] = region_ts
        dates = sorted(region_ts)
        print(f"  {region_key:<{col_w}}  {n_total:>6}  {len(region_ts):>7}  "
              f"{dates[0]:%Y-%m-%d} → {dates[-1]:%Y-%m-%d}")

    print(f"\n  Total regions with data : {len(result)}")

    # ── Save cache  (cache is mode-specific) ─────────────────
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        serializable = {
            region: {k.strftime('%Y%m%d'): v.tolist()
                     for k, v in ts.items()}
            for region, ts in result.items()
        }
        with open(cache_path, 'w') as f:
            json.dump(serializable, f)
        print(f"  Label cache saved → {cache_path}")

    return result


def build_region_timeseries_from_patches(patch_dir: str,
                                          agency_filter: set[str] | None = None,
                                          ) -> dict:
    """
    Build a label time-series from precomputed patches produced by data.py /
    patch_extraction.py, instead of re-opening raw .nc files.

    Supports the 4-level hierarchy written by patch_extraction.py:

        <patch_dir>/
          <agency>/              e.g. NIC/
            <location>/          e.g. 10013/
              <region>/          e.g. 70_-15/
                <scene_stem>/    e.g. NIC_10013_20250110T120000_70_-15/
                  <poly_id>/
                    label.json   ← label read from here

    The region key returned is '<agency>/<location>/<region>'
    (e.g. 'NIC/10013/70_-15'), which is the same format used by
    data.py's split JSONs.  SplitSeaIceLabelDataset._normalise_key()
    then converts this to 'NIC_10013/70_-15' to match build_region_timeseries.

    Returns same format as build_region_timeseries():
        { '<agency>/<location>/<region>': {datetime: np.ndarray(7,)}, ... }

    agency_filter : set of uppercase agency names to include (e.g. {'NIC'}).
                    None = include all agencies.
    """
    import json as _json

    # WMO egg-code → class index  (mirrors ICE_CODE_TO_CLASS in data.py)
    _ice_to_class = {
        81: 0, 82: 0,
        83: 1, 84: 1, 85: 1,
        87: 2, 88: 2, 89: 2,
        86: 3, 91: 3, 93: 3,
        95: 4, 96: 4, 97: 4,
        98: 5,
    }
    NUM_C    = 7
    WATER_C  = 6

    def _label_from_json(lj: dict) -> Optional[np.ndarray]:
        """
        Read a label.json written by patch_extraction.py and return a
        7-d proportion vector (same semantics as data.py's label logic).
        """
        poly_type = str(lj.get('poly_type', 'W')).strip().upper()
        if poly_type in ('W', 'WATER') or lj.get('is_water', True):
            vec = np.zeros(NUM_C, dtype=np.float32)
            vec[WATER_C] = 1.0
            return vec
        row = preprocess_codes(lj.get('row_attrs', {}))   # NIC egg-code cleanup (rules 1–3)
        try:
            ct = int(row.get('CT', -9))
        except (ValueError, TypeError):
            ct = -9
        if ct <= 0 or ct == -9:
            vec = np.zeros(NUM_C, dtype=np.float32)
            vec[WATER_C] = 1.0
            return vec
        vec = np.zeros(NUM_C, dtype=np.float32)
        for conc_key, stage_key in [('CA', 'SA'), ('CB', 'SB'), ('CC', 'SC')]:
            try:
                c_val = int(row.get(conc_key, -9))
                s_val = int(row.get(stage_key, -9))
            except (ValueError, TypeError):
                continue
            if c_val == -9 or s_val == -9:
                continue
            ice_cls = _ice_to_class.get(s_val)
            if ice_cls is None:
                continue
            vec[ice_cls] += c_val / 100.0      # CA/CB/CC are percent (0–100)
        vec[WATER_C] = max(0.0, 1.0 - ct / 100.0)   # CT is percent (0–100)
        s = vec.sum()
        if s > 0:
            vec /= s
        else:
            vec = np.zeros(NUM_C, dtype=np.float32)
            vec[WATER_C] = 1.0
        return vec

    agency_filter_up = {a.upper() for a in agency_filter} if agency_filter else None
    result: dict = {}

    if not os.path.isdir(patch_dir):
        print(f"  [ERROR] patch_dir not found: {patch_dir}")
        return result

    for agency in sorted(os.listdir(patch_dir)):
        if agency.startswith('splits') or agency.endswith('.json'):
            continue
        agency_path = os.path.join(patch_dir, agency)
        if not os.path.isdir(agency_path):
            continue
        if agency_filter_up and agency.upper() not in agency_filter_up:
            continue

        for location in sorted(os.listdir(agency_path)):
            loc_path = os.path.join(agency_path, location)
            if not os.path.isdir(loc_path):
                continue

            for region in sorted(os.listdir(loc_path)):
                reg_path = os.path.join(loc_path, region)
                if not os.path.isdir(reg_path):
                    continue

                rkey = f'{agency}/{location}/{region}'
                region_ts: dict = {}

                # Walk scene stems (each is a dated directory)
                for scene_stem in sorted(os.listdir(reg_path)):
                    scene_path = os.path.join(reg_path, scene_stem)
                    if not os.path.isdir(scene_path):
                        continue

                    # Parse date from scene stem — always strip to date-only
                    # (midnight) so keys match split JSON dates which have no time.
                    m = re.search(r'(\d{8}T\d{6})', scene_stem)
                    if m:
                        dt = datetime.strptime(m.group(1), '%Y%m%dT%H%M%S').replace(
                            hour=0, minute=0, second=0, microsecond=0)
                    else:
                        m = re.search(r'(\d{8})', scene_stem)
                        if not m:
                            continue
                        dt = datetime.strptime(m.group(1), '%Y%m%d')

                    # Aggregate all polygon labels patch-count-weighted
                    accum   = np.zeros(NUM_C, dtype=np.float32)
                    total_w = 0.0
                    for poly_id in sorted(os.listdir(scene_path)):
                        poly_path  = os.path.join(scene_path, poly_id)
                        label_path = os.path.join(poly_path, 'label.json')
                        if not os.path.isfile(label_path):
                            continue
                        # Determine patch count for weighting.
                        # Read N from the SMALLEST array that encodes it
                        # ('positions', a few KB) instead of decompressing the
                        # full patches/features tensor (~60 MB per polygon) —
                        # the latter dominated load time. np.load on an .npz is
                        # lazy, so indexing only 'positions' never touches the
                        # big array.
                        n = 1
                        for npz_name in ('features.npz', 'patches.npz'):
                            npz_p = os.path.join(poly_path, npz_name)
                            if os.path.exists(npz_p):
                                try:
                                    arr = np.load(npz_p, allow_pickle=True)
                                    key = next((k for k in ('positions',
                                                            'features', 'patches')
                                                if k in arr), None)
                                    if key is not None:
                                        n = int(arr[key].shape[0])
                                except Exception:
                                    n = 1
                                break
                        try:
                            with open(label_path) as lf:
                                lj = _json.load(lf)
                            lv = _label_from_json(lj)
                        except Exception:
                            continue
                        if lv is not None:
                            accum   += n * lv
                            total_w += n

                    if total_w > 0:
                        scene_label = accum / total_w
                        region_ts[dt] = scene_label

                if region_ts:
                    result[rkey] = region_ts

    total = sum(len(v) for v in result.values())
    af_str = f'  [agencies: {sorted(agency_filter_up)}]' if agency_filter_up else ''
    print(f"  Loaded {len(result)} regions, {total} timesteps  "
          f"(from precomputed patches in {patch_dir}){af_str}")
    return result


# ─────────────────────────────────────────────────────────────
# Weather context (AMSR2/ERA5) — LSTM+Exo baseline
# ─────────────────────────────────────────────────────────────
# The weather-forcing MIL model (CoMILCast-ST+Exo) reads a per-patch, mean-pooled
# AMSR2/ERA5 vector cached by precompute_context.py inside every polygon dir as
#   <poly_dir>/context_<AGENCY...>_<tag>.npz   key 'context'  (N_patches, C_ctx)
# and aggregates it to a SCENE-level vector by a patch-count-weighted mean over
# all patches of all polygons of the scene (data.py::_load_scene_context).
#
# For a fair LSTM+Exo baseline we build the *identical* scene-level context here,
# keyed by (region, date) exactly like build_region_timeseries_from_patches, so
# the LSTM sees the same weather the MIL model sees — no more, no less.

def context_filename(agencies: list[str] | None, tag: str = '') -> str:
    """Canonical weather-context cache filename written by precompute_context.py.
    Must stay identical to the weather-forcing folder's data.context_filename:
        context[_<AGENCY...>][_<tag>].npz   e.g.  context_NIC_amsr2_era5.npz
    """
    name = 'context'
    if agencies:
        name += '_' + '_'.join(sorted(a.upper() for a in agencies))
    if tag:
        name += '_' + tag
    return name + '.npz'


def build_region_context_timeseries(patch_dir: str,
                                     tag: str = 'amsr2_era5',
                                     n_context: int = 9,
                                     agencies: list[str] | None = None,
                                     ) -> dict:
    """Scene-level AMSR2/ERA5 weather context per (region, date).

    Walks the same 4-level patch hierarchy as
    build_region_timeseries_from_patches() and, for each scene, concatenates the
    per-polygon context rows (context_<...>.npz['context'], shape (N_patches,
    C_ctx)) and takes their mean → a single (C_ctx,) scene vector.  Concatenating
    rows before the mean makes it patch-count-weighted, matching the MIL model's
    _load_scene_context so the LSTM and CoMILCast-ST+Exo are conditioned on the SAME
    scene weather.

    Returns
    -------
    { '<agency>/<location>/<region>': {datetime(midnight): np.ndarray(C_ctx,)} }
    Region-key + date convention are identical to
    build_region_timeseries_from_patches(), so the two dicts align 1:1 and can be
    resolved against the same split JSON samples.
    """
    fname = context_filename(agencies, tag)
    agency_filter_up = {a.upper() for a in agencies} if agencies else None
    result: dict = {}

    if not os.path.isdir(patch_dir):
        print(f"  [ERROR] patch_dir not found for context: {patch_dir}")
        return result

    n_scenes = n_missing = 0
    for agency in sorted(os.listdir(patch_dir)):
        if agency.startswith('splits') or agency.endswith('.json'):
            continue
        agency_path = os.path.join(patch_dir, agency)
        if not os.path.isdir(agency_path):
            continue
        if agency_filter_up and agency.upper() not in agency_filter_up:
            continue

        for location in sorted(os.listdir(agency_path)):
            loc_path = os.path.join(agency_path, location)
            if not os.path.isdir(loc_path):
                continue
            for region in sorted(os.listdir(loc_path)):
                reg_path = os.path.join(loc_path, region)
                if not os.path.isdir(reg_path):
                    continue

                rkey = f'{agency}/{location}/{region}'
                region_ctx: dict = {}

                for scene_stem in sorted(os.listdir(reg_path)):
                    scene_path = os.path.join(reg_path, scene_stem)
                    if not os.path.isdir(scene_path):
                        continue

                    m = re.search(r'(\d{8}T\d{6})', scene_stem)
                    if m:
                        dt = datetime.strptime(m.group(1), '%Y%m%dT%H%M%S').replace(
                            hour=0, minute=0, second=0, microsecond=0)
                    else:
                        m = re.search(r'(\d{8})', scene_stem)
                        if not m:
                            continue
                        dt = datetime.strptime(m.group(1), '%Y%m%d')

                    rows = []
                    for poly_id in sorted(os.listdir(scene_path)):
                        ctx_path = os.path.join(scene_path, poly_id, fname)
                        if not os.path.isfile(ctx_path):
                            continue
                        try:
                            arr = np.load(ctx_path, allow_pickle=True)['context']
                            rows.append(np.asarray(arr, dtype=np.float32))
                        except Exception:
                            continue

                    if rows:
                        region_ctx[dt] = np.concatenate(rows, axis=0).mean(axis=0)
                        n_scenes += 1
                    else:
                        n_missing += 1

                if region_ctx:
                    result[rkey] = region_ctx

    af_str = f'  [agencies: {sorted(agency_filter_up)}]' if agency_filter_up else ''
    print(f"  Loaded weather context for {len(result)} regions, {n_scenes} scenes "
          f"(cache '{fname}', n_context={n_context}){af_str}")
    if n_missing:
        print(f"  [WARN] {n_missing} scene(s) had no context cache → zero-filled "
              f"(run precompute_context.py in the weather-forcing folder first).")
    return result


# ─────────────────────────────────────────────────────────────
# Split-aware loading  (mirrors data.py naming conventions)
# ─────────────────────────────────────────────────────────────

SPLITS_DIR = 'splits'


def _splits_dir_name(agencies: list[str] | None,
                     method:   str | None = None,
                     suffix:   str = '') -> str:
    """
    Compute the split folder name from agency list + split method.
    Must stay in sync with data.py / analyze_split.py.

    Examples
    --------
      agencies=None,          method=None             -> 'splits'
      agencies=['NIC'],       method='region'         -> 'splits_NIC_region'
      agencies=['NIC','DMI'], method='temporal'       -> 'splits_DMI_NIC_temporal'
      agencies=['NIC'],       method='spatiotemporal' -> 'splits_NIC_spatiotemporal'
    """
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


def load_baseline_split(
        patch_dir:  str,
        split:      str,
        agencies:   list[str] | None = None,
        method:     str | None       = 'region',
        suffix:     str = '',
) -> dict:
    """
    Load one split JSON (train / val / test) from the correct splits folder.

    Parameters
    ----------
    patch_dir : root patch directory (same as config patch_dir)
    split     : 'train' | 'val' | 'test'
    agencies  : list of agency names used when the split was built
                e.g. ['NIC'] or ['DMI', 'NIC']
    method    : split strategy — 'region' | 'temporal' | 'spatiotemporal'

    Returns the parsed JSON dict, or raises FileNotFoundError with a
    helpful message listing the paths that were tried.

    Fallback chain
    --------------
    1. splits_<AGENCIES>_<METHOD>/   (exact match)
    2. splits_<AGENCIES>/            (pre-method legacy runs)
    3. splits/                       (original legacy)
    """
    primary = os.path.join(
        patch_dir,
        _splits_dir_name(agencies, method=method, suffix=suffix),
        f'{split}.json',
    )
    if os.path.exists(primary):
        with open(primary) as f:
            return json.load(f)

    # In sweep mode the exact suffixed split is required — never fall back to
    # the un-suffixed (different history/horizon) split.
    if suffix:
        raise FileNotFoundError(
            f"Split file not found: {primary}\n"
            f"  Build it first: cd ../mil_compositional_TS && python train.py "
            f"--config <combo>.yaml --mode make_splits")

    # Fallback 1: same agencies, no method suffix
    if method:
        fb1 = os.path.join(
            patch_dir,
            _splits_dir_name(agencies, method=None),
            f'{split}.json',
        )
        if os.path.exists(fb1) and fb1 != primary:
            print(f"  [WARN] '{os.path.basename(os.path.dirname(primary))}' "
                  f"not found — falling back to "
                  f"'{os.path.basename(os.path.dirname(fb1))}'")
            with open(fb1) as f:
                return json.load(f)

    # Fallback 2: bare 'splits/'
    fb2 = os.path.join(patch_dir, SPLITS_DIR, f'{split}.json')
    if os.path.exists(fb2) and fb2 != primary:
        print(f"  [WARN] '{os.path.basename(os.path.dirname(primary))}' "
              f"not found — falling back to '{SPLITS_DIR}'")
        with open(fb2) as f:
            return json.load(f)

    raise FileNotFoundError(
        f"Split file not found for split='{split}', "
        f"agencies={agencies}, method='{method}'.\n"
        f"  Tried: {primary}\n"
        f"  Run make_split_by_method() in data.py first, or check "
        f"filter.agencies and training.split_method in your config.")


def gap_for_horizon(horizon_steps: int, base_gap):
    """Per-horizon max_gap_days, matching make_all_splits.py::max_gap_for
    in CoMILCast-CG.

    NIC charts arrive on a ~12-day cadence, so a k-step target sits ~12k days
    out. A single scalar gap (40) silently drops every sample beyond ~horizon 3.
    Each horizon gets the same gap its frozen-model split was built with so the
    baselines and the main model filter identically at every horizon
    (rule = 12*max_horizon_in_batch + 4-day buffer):
        hor<=3 → base gap (40)    hor4-6 → 76    hor7-8 → 112

    base_gap is the config's max_gap_days (used verbatim for hor<=3). If it is
    None the guard is disabled and stays disabled for every horizon.
    """
    if base_gap is None:
        return None
    if horizon_steps <= 3:
        return base_gap
    if horizon_steps <= 6:
        return 76
    return 112


class SplitSeaIceLabelDataset(Dataset):
    """
    Split-aware label dataset for the baseline LSTM.

    Unlike SeaIceLabelDataset (which builds its own random train/val split
    from all regions), this class takes samples DIRECTLY from a pre-built
    split JSON produced by data.py's make_split_by_method().

    Each sample in the split JSON looks like::

        {
          "region":      "NIC/10013/70_-15",
          "input_dates": ["20250110", "20250122", "20250203"],
          "target_date": "20250215"
        }

    The dataset resolves each sample against region_ts (the in-memory
    label time-series dict built by build_region_timeseries) so that
    the exact same (input_sequence, target) pairs are used as in the
    MIL model — guaranteeing a fair comparison.

    Key difference from SeaIceLabelDataset
    ----------------------------------------
    - No internal shuffling / re-splitting — the split boundary is fixed
      by the JSON, not by val_fraction.
    - region keys in the split JSON use the patch_dir layout
      ('<agency>/<location>/<region>', e.g. 'NIC/10013/70_-15'), while
      region_ts keys from build_region_timeseries use the NetCDF layout
      ('<AGENCY_LOC>/<region>', e.g. 'NIC_10013/70_-15').
      The dataset normalises both sides to a canonical form for matching.
    - Samples whose region or dates are absent from region_ts are skipped
      with a warning (e.g. if NetCDF coverage differs from patch coverage).
    """

    # ── Key normalisation ──────────────────────────────────────────────────
    # patch layout : NIC/10013/70_-15   (agency / location / region)
    # NetCDF layout: NIC_10013/70_-15   (AGENCY_LOC / region)
    # Canonical    : NIC_10013/70_-15   (we convert patch → NetCDF style)

    @staticmethod
    def _normalise_key(key: str) -> str:
        """
        Convert 'NIC/10013/70_-15'  →  'NIC_10013/70_-15'
        Leave  'NIC_10013/70_-15'   unchanged.
        """
        parts = key.replace('\\', '/').split('/')
        if len(parts) == 3:
            # agency / location / region  →  AGENCY_LOCATION / region
            return f'{parts[0]}_{parts[1]}/{parts[2]}'
        return key   # already in NetCDF layout or unknown format

    def __init__(
        self,
        samples:           list[dict],
        region_timeseries: dict,
        label_mode:        str   = 'presence',
        max_seq_len:       int   = 16,
        horizon_steps:     int   = 1,
        max_gap_days:      int   = None,
        region_context:    dict | None = None,
        n_context:         int   = 0,
        use_baked_target:  bool  = False,
    ):
        """
        Parameters
        ----------
        samples           : list of sample dicts loaded from a split JSON
                            (each has 'region', 'input_dates', 'target_date')
        region_timeseries : output of build_region_timeseries() or
                            build_region_timeseries_from_patches()
        use_baked_target  : if True, use the split JSON's own `target_date`
                            verbatim instead of re-stepping `horizon_steps` charts.
                            Point the loader at the per-horizon split
                            (splits_..._hist3_hor<k>) the MIL models read so the
                            LSTM+Exo is scored on the IDENTICAL samples as
                            CoMILCast-ST+Exo. horizon_steps/max_gap_days are then
                            ignored (the split's build-time filter already applied).
        region_context    : optional {region: {date: (n_context,)}} weather
                            context from build_region_context_timeseries().  When
                            given, each sample also carries a per-input-step
                            context_hist (T, n_context) and a target-time
                            context_target (n_context,) — the SAME scene weather
                            the CoMILCast-ST+Exo model is forced with (per-step +
                            horizon).  Missing dates are zero-filled.
        n_context         : context dimensionality (channels), used for zero-fill.
        label_mode        : 'presence' (default) | 'concentration'
        max_seq_len       : cap on input window — oldest steps are dropped
                            if the split JSON lists more than max_seq_len inputs
        horizon_steps     : forecast horizon in CHARTS ahead. The split JSON's
                            input_dates are kept (so the temporal train/val/test
                            split is preserved), but the target is re-selected as
                            the k-th chart after the last input step, looked up in
                            region_timeseries. horizon_steps=1 reproduces the
                            JSON's original next-chart target. Values >1 give
                            genuinely longer-lead targets — without this, every
                            horizon reuses the SAME baked-in target and all
                            metrics come out identical.
        max_gap_days      : optional guard — reject a sample if its re-targeted
                            target is more than this many days after the last
                            input (prevents jumping a large data hole). None = off.
        """
        self.label_mode       = label_mode
        self.max_seq_len      = max_seq_len
        self.horizon_steps    = max(int(horizon_steps), 1)
        self.max_gap_days     = max_gap_days
        self.n_context        = int(n_context)
        self.use_baked_target = bool(use_baked_target)

        # Build a normalised lookup of region_ts so both key formats resolve
        self._ts: dict[str, dict] = {
            self._normalise_key(k): v for k, v in region_timeseries.items()
        }
        # Parallel normalised lookup of the weather context (same key convention)
        self._ctx: dict[str, dict] | None = (
            {self._normalise_key(k): v for k, v in region_context.items()}
            if region_context else None
        )
        # Per-region sorted timeline + position index, for k-step re-targeting
        self._sorted_dates: dict[str, list] = {
            k: sorted(v.keys()) for k, v in self._ts.items()
        }
        self._date_pos: dict[str, dict] = {
            k: {d: i for i, d in enumerate(dates)}
            for k, dates in self._sorted_dates.items()
        }

        self._samples: list[tuple] = []
        n_skipped = 0

        for s in samples:
            norm_key = self._normalise_key(s['region'])
            ts = self._ts.get(norm_key)
            if ts is None:
                n_skipped += 1
                continue

            # Parse input dates.
            # split JSON stores full SAR scene stems like:
            #   'S1A_EW_GRDM_1SDH_20250110T074836_20250110T074936_...'
            # or plain date strings like '20250110' or '2025-01-10'.
            # Use regex to extract the date from whatever format is stored,
            # then strip to date-only (midnight) to match region_ts keys.
            def _stem_to_date(stem: str) -> datetime | None:
                m = re.search(r'(\d{8}T\d{6})', stem)
                if m:
                    return datetime.strptime(m.group(1), '%Y%m%dT%H%M%S').replace(
                        hour=0, minute=0, second=0, microsecond=0)
                m = re.search(r'(\d{8})', stem.replace('-', ''))
                if m:
                    return datetime.strptime(m.group(1), '%Y%m%d')
                return None

            input_dates = []
            for ds in s['input_dates']:
                dt = _stem_to_date(ds)
                if dt is not None:
                    input_dates.append(dt)

            if not input_dates:
                n_skipped += 1
                continue

            # Enforce max_seq_len (keep most recent)
            if len(input_dates) > max_seq_len:
                input_dates = input_dates[-max_seq_len:]

            last_input = input_dates[-1]

            if self.use_baked_target:
                # ── Baked-target mode (fair comparison) ───────────────────────
                # Use the split JSON's own target_date, exactly as CoMILCast-ST+Exo
                # does. The per-horizon split (splits_..._hist3_hor<k>) already
                # fixed the k-step target and applied the build-time gap filter.
                target_dt = _stem_to_date(s.get('target_date', ''))
                if target_dt is None:
                    n_skipped += 1
                    continue
                gap_days = (target_dt - last_input).days
            else:
                # ── Re-target: k charts ahead of the last input step ──────────
                # The base split fixes a single (1-step) target; reusing it makes
                # every horizon identical. Instead, locate the last input date in
                # the region timeline and step `horizon_steps` charts forward.
                sorted_dates = self._sorted_dates.get(norm_key, [])
                date_pos     = self._date_pos.get(norm_key, {})

                last_pos = date_pos.get(last_input)
                if last_pos is None:
                    n_skipped += 1
                    continue
                target_pos = last_pos + self.horizon_steps
                if target_pos >= len(sorted_dates):
                    n_skipped += 1
                    continue
                target_dt = sorted_dates[target_pos]

                # Optional guard against jumping a large data hole
                gap_days = (target_dt - last_input).days
                if self.max_gap_days is not None and gap_days > self.max_gap_days:
                    n_skipped += 1
                    continue

            # Resolve dates against region_ts — skip if any date is missing
            input_labels = []
            for dt in input_dates:
                lbl = ts.get(dt)
                if lbl is None:
                    break
                input_labels.append(lbl)
            else:
                # All input dates resolved — now check target
                target_label = ts.get(target_dt)
                if target_label is not None and len(input_labels) > 0:
                    # ── Weather context (per-step + target-time) ──────────────
                    # Aligned 1:1 with input_labels / target_label so the LSTM is
                    # forced with the SAME scene weather as CoMILCast-ST+Exo. Missing
                    # scene → zero vector (== the MIL model's own fallback).
                    ctx_hist = ctx_target = None
                    if self._ctx is not None:
                        region_ctx = self._ctx.get(norm_key, {})
                        zc = np.zeros(self.n_context, dtype=np.float32)
                        ctx_hist = np.stack([
                            np.asarray(region_ctx.get(dt, zc), dtype=np.float32)
                            for dt in input_dates
                        ])                                            # (T, n_ctx)
                        ctx_target = np.asarray(
                            region_ctx.get(target_dt, zc), dtype=np.float32)  # (n_ctx,)
                    self._samples.append((
                        np.stack(input_labels),   # (T, 7)
                        target_label,              # (7,)
                        {
                            'region':      s['region'],
                            'input_dates': [d.strftime('%Y-%m-%d')
                                            for d in input_dates],
                            'target_date': target_dt.strftime('%Y-%m-%d'),
                            'actual_gap':  gap_days,
                        },
                        ctx_hist,
                        ctx_target,
                    ))
                    continue

            n_skipped += 1

        print(f"  SplitSeaIceLabelDataset: {len(self._samples)} samples loaded  "
              f"({n_skipped} skipped — region/date not in timeseries)")
        if len(self._samples) == 0:
            print(f"  [WARN] 0 samples resolved.  Check that patch_dir agencies "
                  f"match base_dir layout and that dates overlap.")

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx: int):
        input_labels, target_label, meta, ctx_hist, ctx_target = self._samples[idx]
        x = torch.from_numpy(input_labels).float()   # (T, NUM_CLASSES)
        y = torch.from_numpy(target_label).float()   # (NUM_CLASSES,)
        if self.label_mode == 'presence':
            y = (y > 0).float()
        ch = torch.from_numpy(ctx_hist).float()   if ctx_hist   is not None else None
        ct = torch.from_numpy(ctx_target).float() if ctx_target is not None else None
        return x, y, len(input_labels), meta, ch, ct


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────

class SeaIceLabelDataset(Dataset):
    """
    Temporal label-only dataset.  Sequences stay within one region.

    For each region independently:
      - Sort timesteps chronologically
      - Slide a window: use timesteps [0..t-1] as input, timestep t as target
        (target must be at least horizon_days after the last input step)
      - All resulting (input_seq, target) pairs are pooled for training

    Each item:
      x      : (T, NUM_CLASSES)   input label sequence
      y      : (NUM_CLASSES,)     target label vector
      length : int                actual sequence length
      meta   : dict               region name + dates (for inspection)
    """

    def __init__(
        self,
        region_timeseries: dict,
        horizon_days:      int   = FORECAST_HORIZON,
        min_seq_len:       int   = 2,
        max_seq_len:       int   = 16,
        val_fraction:      float = 0.2,
        split:             str   = 'train',
        seed:              int   = 42,
        label_mode:        str   = 'presence',     # 'presence' | 'concentration'
        horizon_mode:      str   = 'steps',        # 'steps' | 'days'
        max_gap_days:      int   = None,
    ):
        """
        Parameters
        ----------
        region_timeseries : output of build_region_timeseries()
        horizon_days      : forecast horizon. Interpreted per `horizon_mode`:
                            'steps' → number of CHARTS ahead (k-th next timestep)
                            'days'  → minimum gap in days (legacy behaviour)
        horizon_mode      : 'steps' (default, robust) | 'days' (legacy)
                            With irregular cadence (e.g. NIC's strict 12-day
                            charts), 'days' makes every horizon < cadence resolve
                            to the SAME next chart → identical metrics across
                            horizons. 'steps' counts charts, so horizon k always
                            lands on a genuinely different target.
        max_gap_days      : optional guard. If set, reject any sample whose
                            target is more than this many days after the last
                            input step (prevents a horizon silently jumping a
                            large data hole, e.g. the 96–120d gaps in some
                            regions). None = no guard.
        min_seq_len       : minimum number of input steps required
        max_seq_len       : cap on input window (oldest steps are dropped)
        val_fraction      : fraction of samples held out for validation
        split             : 'train' | 'val' | 'all'
        seed              : random seed for reproducible train/val split
        label_mode        : 'presence'      → binary 0/1 per class (default)
                            'concentration' → float fractions (weighted by CA/CB/CC)
        """
        self.horizon_days = horizon_days
        self.max_seq_len  = max_seq_len
        self.label_mode   = label_mode
        self.horizon_mode = horizon_mode
        self.max_gap_days = max_gap_days

        all_samples = []

        for region, ts in region_timeseries.items():
            sorted_dates = sorted(ts.keys())
            n            = len(sorted_dates)

            # Need at least min_seq_len inputs + 1 target
            if n < min_seq_len + 1:
                continue

            for end_idx in range(min_seq_len, n):
                # Last input timestep
                last_input_dt = sorted_dates[end_idx - 1]

                if horizon_mode == 'steps':
                    # Target = the k-th chart AFTER the last input step.
                    # horizon_days is reused as the step count k (>=1).
                    k = max(int(horizon_days), 1)
                    target_idx = (end_idx - 1) + k
                    if target_idx >= n:
                        continue
                    target_dt = sorted_dates[target_idx]
                else:
                    # Legacy 'days' mode: first timestep at least horizon_days later.
                    # NOTE: collapses across horizons when cadence > horizon.
                    min_target_dt = last_input_dt + timedelta(days=horizon_days)
                    future_dates  = [d for d in sorted_dates[end_idx:]
                                     if d >= min_target_dt]
                    if not future_dates:
                        continue
                    target_dt = future_dates[0]

                gap_days = (target_dt - last_input_dt).days

                # Optional guard: skip samples that jump a large data hole.
                if self.max_gap_days is not None and gap_days > self.max_gap_days:
                    continue

                input_dates  = sorted_dates[:end_idx]

                # Enforce max window (keep the most recent steps)
                if len(input_dates) > max_seq_len:
                    input_dates = input_dates[-max_seq_len:]

                input_labels = np.stack([ts[d] for d in input_dates])  # (T, 7)
                target_label = ts[target_dt]                            # (7,)

                all_samples.append((input_labels, target_label, {
                    'region':      region,
                    'input_dates': [d.strftime('%Y-%m-%d') for d in input_dates],
                    'target_date': target_dt.strftime('%Y-%m-%d'),
                    'actual_gap':  gap_days,
                }))

        # Reproducible train / val split
        rng = np.random.default_rng(seed)
        idx = np.arange(len(all_samples))
        rng.shuffle(idx)
        n_val   = max(1, int(len(idx) * val_fraction))
        n_train = len(idx) - n_val

        if split == 'train':
            selected = idx[:n_train]
        elif split == 'val':
            selected = idx[n_train:]
        else:
            selected = idx   # 'all'

        self.samples = [all_samples[i] for i in selected]

        print(f"  SeaIceLabelDataset [{split:5s}]: {len(self.samples)} samples  "
              f"(horizon≥{horizon_days}d, max_seq={max_seq_len})")

        if len(self.samples) == 0:
            print(f"  [WARN] No samples for split='{split}'. "
                  f"Try reducing horizon_days or min_seq_len.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_labels, target_label, meta = self.samples[idx]
        x = torch.from_numpy(input_labels).float()   # (T, NUM_CLASSES)
        y = torch.from_numpy(target_label).float()   # (NUM_CLASSES,)
        if self.label_mode == 'presence':
            # Binary: 1 if the class is present at all, 0 otherwise
            y = (y > 0).float()
        # This legacy (random-split) dataset carries no weather context.
        return x, y, len(input_labels), meta, None, None


def collate_label_sequences(batch):
    """
    Pad variable-length sequences to the longest in the batch.

    Returns
    -------
    x           : (B, T_max, NUM_CLASSES)  zero-padded input sequences
    y           : (B, NUM_CLASSES)         targets
    lengths     : (B,)  LongTensor         actual (unpadded) lengths
    metas       : list of meta dicts
    ctx_hist    : (B, T_max, n_ctx) zero-padded weather context, or None
    ctx_target  : (B, n_ctx) target-time weather context, or None

    The last two are None when the dataset carries no weather context
    (backward-compatible with the plain SAR-only LSTM baseline).
    """
    xs, ys, lengths, metas, chs, cts = zip(*batch)
    T_max   = max(lengths)
    B, C    = len(xs), xs[0].shape[-1]

    x_pad = torch.zeros(B, T_max, C)
    for i, (x, L) in enumerate(zip(xs, lengths)):
        x_pad[i, :L] = x

    ctx_hist = ctx_target = None
    if chs[0] is not None:
        n_ctx = chs[0].shape[-1]
        ctx_hist = torch.zeros(B, T_max, n_ctx)
        for i, (ch, L) in enumerate(zip(chs, lengths)):
            ctx_hist[i, :L] = ch
        ctx_target = torch.stack(cts)   # (B, n_ctx)

    return (x_pad, torch.stack(ys), torch.tensor(lengths, dtype=torch.long),
            list(metas), ctx_hist, ctx_target)


# ─────────────────────────────────────────────────────────────
# CLI — build and inspect label cache
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build / inspect label time-series cache from raw .nc files')
    parser.add_argument('--base_dir',    required=True)
    parser.add_argument('--out_dir',     default='outputs/baseline')
    parser.add_argument('--patch_dir',   default=None,
                        help='If given, read bag_label from existing .npz files')
    parser.add_argument('--horizon_days', type=int, default=1)
    parser.add_argument('--agencies',    nargs='+', default=None,
                        help='Only include these agencies, e.g. --agencies DMI NIC')
    parser.add_argument('--inspect',     action='store_true',
                        help='Print label distribution stats after loading')
    args = parser.parse_args()

    agency_filter = ({a.upper() for a in args.agencies} if args.agencies else None)

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, 'label_cache.json')

    if args.patch_dir:
        ts = build_region_timeseries_from_patches(args.patch_dir)
    else:
        ts = build_region_timeseries(args.base_dir, cache_path=cache_path,
                                     agency_filter=agency_filter)

    if args.inspect:
        CLASS_NAMES = ['New/Nilas', 'Young', 'Thin FY', 'Med/Thick FY',
                       'Old/MY', 'Glacier', 'Water']
        print(f"\n{'='*60}")
        print("  Label distribution per region (mean across all timesteps)")
        print(f"{'='*60}")
        for region, region_ts in sorted(ts.items()):
            labels = np.stack(list(region_ts.values()))   # (T, 7)
            mean   = labels.mean(axis=0)
            print(f"\n  {region}  ({len(region_ts)} timesteps)")
            for i, (name, frac) in enumerate(zip(CLASS_NAMES, mean)):
                bar = '█' * int(frac * 40)
                print(f"    class {i} {name:<14} {frac:.3f}  {bar}")

    # Build dataset to verify sample counts
    print(f"\n  Building dataset (horizon={args.horizon_days}d) ...")
    for split in ['train', 'val']:
        SeaIceLabelDataset(ts, horizon_days=args.horizon_days, split=split)