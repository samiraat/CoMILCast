"""
patch_extraction.py  —  MIL Sea Ice Forecast  |  Standalone Patch Extractor
===========================================================================

Input layout
------------
<base_dir>/
  <AGENCY>_<LOCATION_ID>/           e.g.  NIC_10013/   DMI_1301/
    <region>/                       e.g.  70_-15/   73_-135/
      *.nc

The agency name is everything before the first underscore (NIC, DMI, CIS, …).
The location ID is everything after (10013, 1301, …).

Output layout
-------------
<patch_dir>/
  <agency>/                         e.g.  NIC/
    <location>/                     e.g.  10013/
      <region>/                     e.g.  70_-15/
        <scene_stem>/               e.g.  S1A_EW_GRDM_…_9817/
          <poly_id>/                e.g.  0003/
            patches.npy             (N, C, P, P) float32  raw (un-normalised)
            positions.npy           (N, 2)       int32    (row, col) top-left
            label.json              ice-chart annotation (poly_type, codes, …)
            metadata.json           provenance + array format (channels, date…)
          scene_aggregate.json      per-scene aggregate over ALL polygons
        channel_stats.json          per-region min/max channel stats
    channel_stats_<AGENCY>.json     per-agency min/max stats
  channel_stats_<A1>_<A2>_….json   global min/max stats (agencies sorted)

label.json keys              (ice-chart annotation content)
---------------
  poly_id         : int
  poly_type       : str | null
  is_water        : bool
  poly_area_ratio : float   fraction of total valid pixels this polygon covers
  raw_codes       : {       raw ice-chart attribute values (-9 = missing)
    CT, CA, CB, CC, CN,
    SA, SB, SC, SD,
    FA, FB, FC
  }
  row_attrs       : {col: val, ...}   full ice-chart attribute row

metadata.json keys           (provenance + array format)
------------------
  n_patches     : int            number of patches in patches.npy (== N)
  patch_shape   : [C, P, P]
  channel_names : [str, ...]     length C; matches axis 1 of patches.npy
  date          : str            YYYYMMDD
  agency        : str            e.g. 'NIC'
  location      : str            e.g. '10013'
  region        : str            e.g. '70_-15'
  scene_stem    : str
  downsample    : int            1 = no downsample

scene_aggregate.json keys  (one file per scene, regardless of polygon count)
------------------------------
  date          : str  YYYYMMDD
  agency        : str  e.g. 'NIC'
  location      : str  e.g. '10013'
  region        : str  e.g. '70_-15'
  scene_stem    : str
  n_ice_polys   : int
  n_water_polys : int
  sa_counts     : {"81": N, "83": N, ...}
  sb_counts     : {...}
  sc_counts     : {...}
  ca_mean       : float
  cb_mean       : float
  cc_mean       : float
  ct_mean       : float
  dominant_class: int  (0-5 ice class, 6 = water)

channel_stats.json keys
-----------------------
  scope         : 'region' | 'agency' | 'global'
  agency        : str        (region- and agency-scope only)
  agencies      : [str, ...] (global-scope only — sorted list of all agencies)
  location      : str        (region-scope only)
  region        : str        (region-scope only)
  channel_names : [str, ...]
  channels      : { channel_name: { min: float, max: float }, ... }

Usage
-----
  python patch_extraction.py --config config.yaml

  # Only recompute channel stats from already-extracted .npy files:
  python patch_extraction.py --config config.yaml --compute_stats

  # Process only specific agencies (overrides config filter):
  python patch_extraction.py --config config.yaml --agencies DMI NIC
"""

from __future__ import annotations

import os
import re
import glob
import json
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────
# Constants (shared with data.py / train.py)
# ─────────────────────────────────────────────────────────────────

ICE_CODE_TO_CLASS: dict[int, int] = {
    81: 0, 82: 0,
    83: 1, 84: 1, 85: 1,
    87: 2, 88: 2, 89: 2,
    91: 3, 93: 3,
    95: 4, 96: 4, 97: 4,
    98: 5, 99: 5,
}
NUM_CLASSES        = 6
WATER_CLASS        = 6
N_LABEL_DIMS       = 7   # 6 ice classes + 1 water

CHANNEL_STATS_FILE = 'channel_stats.json'

# Raw ice-chart code columns saved verbatim in label.json.
# -9 is the conventional "missing / not applicable" sentinel.
RAW_CODE_COLS = ['CT', 'CA', 'CB', 'CC', 'CN',
                 'SA', 'SB', 'SC', 'SD',
                 'FA', 'FB', 'FC']


# ─────────────────────────────────────────────────────────────────
# Helpers — parsing
# ─────────────────────────────────────────────────────────────────

def parse_datetime_from_filename(path: str) -> datetime | None:
    bn = os.path.basename(path)
    m  = re.search(r'(\d{8}T\d{6})', bn)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%dT%H%M%S')
    m = re.search(r'(\d{8})', bn)
    if m:
        return datetime.strptime(m.group(1), '%Y%m%d')
    return None


def scene_stem(nc_path: str) -> str:
    """Return the .nc filename without extension — used as the scene folder name."""
    return os.path.splitext(os.path.basename(nc_path))[0]


# ─────────────────────────────────────────────────────────────────
# Helpers — variable detection
# ─────────────────────────────────────────────────────────────────

def find_variables(ds: xr.Dataset) -> dict:
    var_map: dict[str, str] = {}
    for var in ds.data_vars:
        vl  = var.lower()
        shp = ds[var].shape
        is_large = len(shp) == 2 and min(shp) >= 512

        if is_large:
            if any(k in vl for k in ['sar_primary', 'nersc_sar_primary',
                                      'sar_grid_hh', 'sigma0_hh']):
                var_map.setdefault('sar_hh', var)
            elif vl in ('hh',):
                var_map.setdefault('sar_hh', var)
            elif any(k in vl for k in ['sar_secondary', 'nersc_sar_secondary',
                                        'sar_grid_hv', 'sigma0_hv']):
                var_map.setdefault('sar_hv', var)
            elif vl in ('hv',):
                var_map.setdefault('sar_hv', var)
            elif any(k in vl for k in ['incidence', 'incidenceangle']):
                var_map.setdefault('sar_incidence', var)
            elif any(k in vl for k in ['polygon', 'icechart', 'ice_chart']):
                var_map['ice_chart'] = var

    for var in ds.data_vars:
        vl  = var.lower()
        shp = ds[var].shape
        if len(shp) != 2:
            continue
        if 'btemp' in vl:
            var_map[var] = var
        if any(k in vl for k in ['u10m', 'v10m', 't2m', 'tcwv', 'tclw',
                                  'era', 'wind']):
            var_map[var] = var

    large_vars = sorted(
        [v for v in ds.data_vars if len(ds[v].shape) == 2 and min(ds[v].shape) >= 512],
        key=lambda v: v.lower())
    for v in large_vars:
        if v not in var_map.values():
            if 'sar_hh' not in var_map:
                var_map['sar_hh'] = v
            elif 'ice_chart' not in var_map:
                var_map['ice_chart'] = v

    return var_map


# ─────────────────────────────────────────────────────────────────
# Helpers — low-res upsampling (AMSR2 / ERA5 -> SAR grid)
# ─────────────────────────────────────────────────────────────────

def upsample_to_sar(arr: np.ndarray, sar_shape: tuple,
                    mode: str = 'bilinear') -> np.ndarray:
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[np.newaxis]
    t   = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
    t   = F.interpolate(t, size=sar_shape, mode=mode,
                        align_corners=False if mode != 'nearest' else None)
    out = t.squeeze(0).numpy()
    return out[0] if squeeze else out


# ─────────────────────────────────────────────────────────────────
# Ice-chart polygon table parsing
# ─────────────────────────────────────────────────────────────────

def parse_ice_chart_polygon_code(ds):
    """
    Return (columns, rows) from the 'ice_chart_polygon_code' global attribute.
    Injects canonical 'poly_id' and 'poly_type' keys so downstream code works
    regardless of column name truncation (POLY_TYP vs POLY_TYPE etc.).
    """
    raw = ds.attrs.get('ice_chart_polygon_code', None)
    if raw is None:
        return [], []
    if isinstance(raw, str):
        lines = raw.strip().split('\n')
    elif isinstance(raw, (list, np.ndarray)):
        lines = [str(s) for s in raw]
    else:
        return [], []
    if len(lines) < 2:
        return [], []

    columns = [c.strip() for c in lines[0].split(';')]

    # Find polygon-ID column (varies: poly_id / ID / POLY_ID ...)
    poly_id_col = None
    for c in columns:
        if c.lower() in ('poly_id', 'id', 'polygon_id', 'polyid'):
            poly_id_col = c
            break

    # Find polygon-type column (may be truncated: POLY_TYP vs POLY_TYPE)
    poly_type_col = None
    for c in columns:
        if c.upper().startswith('POLY_TY') or c.lower() == 'poly_type':
            poly_type_col = c
            break

    rows = []
    for line in lines[1:]:
        vals = line.split(';')
        if len(vals) != len(columns):
            continue
        row = {col: val.strip() for col, val in zip(columns, vals)}
        if 'poly_id' not in row and poly_id_col:
            row['poly_id'] = row[poly_id_col]
        if 'poly_type' not in row and poly_type_col:
            row['poly_type'] = row[poly_type_col]
        rows.append(row)

    return columns, rows


def is_water_polygon(row, water_col):
    """
    Return True when the polygon type is 'W' (water).
    Checks canonical 'poly_type' key first, then falls back to configured
    water_col and common truncated variants.
    """
    if not water_col:
        return False
    for key in ('poly_type', water_col, water_col.upper(),
                water_col.lower(), 'POLY_TYP', 'POLY_TYPE'):
        val = row.get(key, '')
        if val:
            return val.strip().upper() == 'W'
    return False


def extract_raw_codes(row: dict) -> dict:
    """
    Pull the standard ice-chart code columns out of an attribute row.
    Returns a dict with integer values; -9 means missing / not applicable.
    Covers: CT, CA, CB, CC, CN, SA, SB, SC, SD, FA, FB, FC.
    """
    codes: dict[str, int] = {}
    for col in RAW_CODE_COLS:
        raw_val = row.get(col, row.get(col.lower(), None))
        if raw_val is None:
            codes[col] = -9
        else:
            try:
                codes[col] = int(raw_val)
            except (ValueError, TypeError):
                codes[col] = -9
    return codes


def polygon_row_to_label_vector(row: dict, force_water: bool = False) -> np.ndarray:
    """
    Build a (N_LABEL_DIMS,) concentration-distribution label vector.

    If force_water is True (poly_type == 'W') the vector is all-water.
    Otherwise CT / CA / CB / CC and SA / SB / SC are used.
    """
    label = np.zeros(N_LABEL_DIMS, dtype=np.float32)

    if force_water:
        label[WATER_CLASS] = 1.0
        return label

    ct = int(row.get('CT', -9))
    if ct <= 0 or ct == -9:
        label[WATER_CLASS] = 1.0
        return label

    slots = [('CA', 'SA'), ('CB', 'SB'), ('CC', 'SC')]
    for conc_key, stage_key in slots:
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
        label[ice_class] += c_val / 10.0

    water_frac = max(0.0, 1.0 - ct / 10.0)
    label[WATER_CLASS] = water_frac

    s = label.sum()
    if s > 0:
        label /= s
    else:
        label[WATER_CLASS] = 1.0
    return label


# ─────────────────────────────────────────────────────────────────
# Scene-level aggregate  (SA/SB/SC counts + CA/CB/CC means)
# ─────────────────────────────────────────────────────────────────

def compute_scene_aggregate(rows: list[dict],
                             water_col: str | None,
                             agency: str,
                             location: str,
                             region: str,
                             stem: str,
                             date_str: str) -> dict:
    """
    Aggregate SA/SB/SC code counts and CA/CB/CC means over all ice polygons
    in a single scene.  Water polygons are counted but excluded from ice stats.
    """
    sa_counts: dict[str, int] = {}
    sb_counts: dict[str, int] = {}
    sc_counts: dict[str, int] = {}
    ca_vals, cb_vals, cc_vals, ct_vals = [], [], [], []
    class_votes: list[int] = []
    n_ice = n_water = 0

    for row in rows:
        if is_water_polygon(row, water_col):
            n_water += 1
            class_votes.append(WATER_CLASS)
            continue

        n_ice += 1

        for code_key, counts_dict in [('SA', sa_counts),
                                       ('SB', sb_counts),
                                       ('SC', sc_counts)]:
            try:
                val = int(row.get(code_key, -9))
            except (ValueError, TypeError):
                val = -9
            if val != -9:
                counts_dict[str(val)] = counts_dict.get(str(val), 0) + 1
                if code_key == 'SA':
                    ice_class = ICE_CODE_TO_CLASS.get(val)
                    if ice_class is not None:
                        class_votes.append(ice_class)

        for conc_key, store in [('CA', ca_vals), ('CB', cb_vals),
                                 ('CC', cc_vals), ('CT', ct_vals)]:
            try:
                v = int(row.get(conc_key, -9))
            except (ValueError, TypeError):
                v = -9
            if v != -9:
                store.append(v)

    dominant = int(np.bincount(class_votes).argmax()) if class_votes else WATER_CLASS

    return {
        'date':           date_str,
        'agency':         agency,
        'location':       location,
        'region':         region,
        'scene_stem':     stem,
        'n_ice_polys':    n_ice,
        'n_water_polys':  n_water,
        'sa_counts':      sa_counts,
        'sb_counts':      sb_counts,
        'sc_counts':      sc_counts,
        'ca_mean':        float(np.mean(ca_vals)) if ca_vals else None,
        'cb_mean':        float(np.mean(cb_vals)) if cb_vals else None,
        'cc_mean':        float(np.mean(cc_vals)) if cc_vals else None,
        'ct_mean':        float(np.mean(ct_vals)) if ct_vals else None,
        'dominant_class': dominant,
    }


# ─────────────────────────────────────────────────────────────────
# Load multimodal arrays from one .nc file
# ─────────────────────────────────────────────────────────────────

def _row_poly_id(row: dict) -> int:
    """Return the integer poly_id from an attribute row, or -1 on failure."""
    try:
        return int(row.get('poly_id', -1))
    except (ValueError, TypeError):
        return -1


def load_tile_arrays(nc_path: str, modalities_cfg: dict) -> dict:
    """
    Load raw (un-normalised) multimodal arrays from one .nc file.

    Returns
    -------
    channels        : (C, H, W)  float32
    channel_names   : list[str]
    poly_mask       : (H, W)     int32   -- polygon id per pixel
    valid_mask      : (H, W)     bool    -- True where SAR finite AND ice chart > 0
    rows            : list[dict]         -- polygon attribute rows
    poly_pixel_area : dict[int, int]     -- valid pixel count per polygon id
    total_valid_px  : int                -- total valid pixels in the scene
    """
    ds       = xr.open_dataset(nc_path)
    var_map  = find_variables(ds)
    _, rows  = parse_ice_chart_polygon_code(ds)

    # ── Polygon mask ─────────────────────────────────────────────
    if 'ice_chart' in var_map:
        poly_mask = ds[var_map['ice_chart']].values.astype(np.int32)
    else:
        first_large = next(
            (v for v in var_map.values() if len(ds[v].shape) == 2), None)
        shape     = ds[first_large].shape if first_large else (256, 256)
        poly_mask = np.zeros(shape, dtype=np.int32)
        rows      = []

    H, W = poly_mask.shape

    # ── Filter attribute rows to only polygons present in this raster ──
    raster_ids = set(int(v) for v in np.unique(poly_mask) if v > 0)
    rows = [r for r in rows if _row_poly_id(r) in raster_ids]

    # ── Valid mask: SAR finite AND ice-chart pixel assigned ───────
    sar_valid = np.ones((H, W), dtype=bool)
    if 'sar_hh' in var_map:
        sar_valid &= np.isfinite(ds[var_map['sar_hh']].values)
    if 'sar_hv' in var_map:
        sar_valid &= np.isfinite(ds[var_map['sar_hv']].values)

    ice_valid  = poly_mask > 0
    valid_mask = sar_valid & ice_valid

    # ── Per-polygon pixel area (valid pixels only) ────────────────
    valid_poly_mask = poly_mask * valid_mask        # 0 outside valid area
    total_valid_px  = int(valid_mask.sum())
    poly_pixel_area: dict[int, int] = {}
    if total_valid_px > 0:
        unique_ids, counts = np.unique(valid_poly_mask, return_counts=True)
        for uid, cnt in zip(unique_ids, counts):
            if uid > 0:
                poly_pixel_area[int(uid)] = int(cnt)

    # ── Build stacked channel array ───────────────────────────────
    channel_arrays: list[np.ndarray] = []
    channel_names:  list[str]         = []

    _alias_to_nc = {alias: nc_var for alias, nc_var in var_map.items()}

    def _load_channel(ch_name: str, target_shape: tuple,
                      silent: bool = False) -> np.ndarray:
        """
        Resolve ch_name to an actual nc variable and return its array as (H, W).
        Resolution order:
          1. ch_name is a direct nc variable name (exact match)
          2. ch_name is a var_map alias key (e.g. 'sar_hh')
          3. ch_name matches a var_map value via partial string (fallback)
        Leading non-spatial dims (e.g. time) are collapsed by taking the
        last frame, matching the multi-resolution extraction reference.
        Returns zeros if the channel cannot be found; warnings are
        suppressed when `silent=True` (used for optional channels like
        distance_map).
        """
        arr = None
        if ch_name in ds.data_vars:
            arr = ds[ch_name].values.astype(np.float32)
        elif ch_name in _alias_to_nc:
            nc_var = _alias_to_nc[ch_name]
            if nc_var in ds.data_vars:
                arr = ds[nc_var].values.astype(np.float32)

        if arr is None:
            for nc_var in ds.data_vars:
                if (ch_name.lower() in nc_var.lower()
                        or nc_var.lower() in ch_name.lower()):
                    if not silent:
                        print(f"      [WARN] '{ch_name}' not found directly; "
                              f"using '{nc_var}' (partial match)")
                    arr = ds[nc_var].values.astype(np.float32)
                    break

        if arr is None:
            if not silent:
                print(f"      [WARN] channel '{ch_name}' not found in this .nc file — "
                      f"available large vars: "
                      f"{[v for v in ds.data_vars if len(ds[v].shape)==2 and min(ds[v].shape)>=512]}")
            return np.zeros(target_shape, dtype=np.float32)

        arr = np.nan_to_num(arr, nan=0.0)
        # Collapse any leading non-spatial dims (e.g. time): prefer last frame
        while arr.ndim > 2:
            arr = arr[-1] if arr.shape[0] > 1 else arr[0]
        return arr

    # ─────────────────────────────────────────────────────────────
    # Channel order (must match the multi-resolution reference impl):
    #   1. sar          (3 ch)  primary, secondary, incidenceangle
    #   2. distance_map (1 ch)  zeros if missing (silent fallback)
    #   3. amsr2        (N ch)  brightness temps; upsampled if low-res
    #   4. era5         (M ch)  reanalysis; upsampled if low-res
    #   5. latlon       (2 ch)  per-pixel sar_latitude, sar_longitude
    #   6. month        (1 ch)  derived from filename, broadcast to (H, W)
    # ─────────────────────────────────────────────────────────────

    # 1. SAR
    sar_cfg = modalities_cfg.get('sar', {})
    if sar_cfg.get('enabled', True):
        for ch_name in sar_cfg.get('channels',
                                    ['nersc_sar_primary',
                                     'nersc_sar_secondary',
                                     'sar_incidenceangle']):
            arr = _load_channel(ch_name, (H, W))
            if arr.shape != (H, W):
                arr = upsample_to_sar(arr, (H, W))
            channel_arrays.append(arr)
            channel_names.append(ch_name)

    # 2. Distance map  (silent zero-fallback when not present in .nc)
    dm_cfg = modalities_cfg.get('distance_map', {})
    if dm_cfg.get('enabled', False):
        for ch_name in dm_cfg.get('channels', ['distance_map']):
            arr = _load_channel(ch_name, (H, W), silent=True)
            if arr.shape != (H, W):
                arr = upsample_to_sar(arr, (H, W))
            channel_arrays.append(arr)
            channel_names.append(ch_name)

    # 3. AMSR2
    amsr_cfg = modalities_cfg.get('amsr2', {})
    if amsr_cfg.get('enabled', False):
        for ch_name in amsr_cfg.get('channels', []):
            arr = _load_channel(ch_name, (H, W))
            if arr.shape != (H, W):
                arr = upsample_to_sar(arr, (H, W))
            channel_arrays.append(arr)
            channel_names.append(ch_name)

    # 4. ERA5
    era_cfg = modalities_cfg.get('era5', {})
    if era_cfg.get('enabled', False):
        for ch_name in era_cfg.get('channels', []):
            arr = _load_channel(ch_name, (H, W))
            if arr.shape != (H, W):
                arr = upsample_to_sar(arr, (H, W))
            channel_arrays.append(arr)
            channel_names.append(ch_name)

    # 5. Lat / Lon  (per-pixel geolocation; usually already at SAR shape)
    ll_cfg = modalities_cfg.get('latlon', {})
    if ll_cfg.get('enabled', False):
        for ch_name in ll_cfg.get('channels',
                                   ['sar_latitude', 'sar_longitude']):
            arr = _load_channel(ch_name, (H, W))
            if arr.shape != (H, W):
                arr = upsample_to_sar(arr, (H, W))
            channel_arrays.append(arr)
            channel_names.append(ch_name)

    # 6. Month  (derived from filename — not an .nc variable)
    #    Encoding matches the reference impl:  (month - 6.5) / 3.5
    #    so Jan→-1.571, Jul→+0.143, Dec→+1.571.  Missing date → 0.
    month_cfg = modalities_cfg.get('month', {})
    if month_cfg.get('enabled', False):
        dt = parse_datetime_from_filename(nc_path)
        m_norm = (dt.month - 6.5) / 3.5 if dt is not None else 0.0
        arr = np.full((H, W), m_norm, dtype=np.float32)
        channel_arrays.append(arr)
        channel_names.append('month')

    # Fallback: at least SAR HH
    if not channel_arrays and 'sar_hh' in var_map:
        arr = np.nan_to_num(ds[var_map['sar_hh']].values.astype(np.float32), nan=0.0)
        channel_arrays.append(arr)
        channel_names.append('sar_hh')

    ds.close()

    channels = (np.stack(channel_arrays, axis=0) if channel_arrays
                else np.zeros((1, H, W), np.float32))

    return {
        'channels':        channels,
        'channel_names':   channel_names,
        'poly_mask':       poly_mask,
        'valid_mask':      valid_mask,
        'rows':            rows,
        'poly_pixel_area': poly_pixel_area,
        'total_valid_px':  total_valid_px,
    }


# ─────────────────────────────────────────────────────────────────
# Scene downsampling  (applied BEFORE patch extraction)
# ─────────────────────────────────────────────────────────────────

def downsample_tile(tile_data: dict, ds_factor: int) -> dict:
    """
    Downsample the entire scene by an integer factor BEFORE patch extraction.

    Per-modality strategy:
      * channels   (continuous)  -> avg_pool2d  (anti-aliased 5x5 box filter
                                   when ds_factor=5, then subsample)
      * poly_mask  (categorical) -> center-of-block sampling
                                   ([half::ds, half::ds])
      * valid_mask (boolean)     -> majority vote (avg_pool > 0.5)

    The scene is first cropped to an integer multiple of `ds_factor` so the
    three downsampled grids share an identical (H_ds, W_ds) shape.

    `total_valid_px` and `poly_pixel_area` are recomputed on the downsampled
    grid, so the `poly_area_ratio` written into label.json reflects the
    actual (downsampled) pixel counts used for extraction.

    `ds_factor <= 1` is a no-op and returns `tile_data` unchanged.
    """
    if ds_factor is None or ds_factor <= 1:
        return tile_data

    channels   = tile_data['channels']        # (C, H, W)  float32
    poly_mask  = tile_data['poly_mask']       # (H, W)     int32
    valid_mask = tile_data['valid_mask']      # (H, W)     bool

    C, H, W = channels.shape

    # Crop to an integer multiple of ds_factor so all three grids align.
    H_crop = (H // ds_factor) * ds_factor
    W_crop = (W // ds_factor) * ds_factor
    if H_crop == 0 or W_crop == 0:
        # Scene smaller than one downsampled cell along some axis — bail.
        return tile_data

    channels   = channels[:, :H_crop, :W_crop]
    poly_mask  = poly_mask[:H_crop, :W_crop]
    valid_mask = valid_mask[:H_crop, :W_crop]

    # 1. Channels: avg_pool2d  ->  (C, H_ds, W_ds)
    t_ch        = torch.from_numpy(channels).unsqueeze(0)          # (1, C, H, W)
    t_ch        = F.avg_pool2d(t_ch, kernel_size=ds_factor, stride=ds_factor)
    channels_ds = t_ch.squeeze(0).numpy().astype(np.float32)

    # 2. poly_mask: center pixel of each ds_factor x ds_factor block
    half         = ds_factor // 2
    poly_mask_ds = poly_mask[half::ds_factor, half::ds_factor].astype(np.int32)

    # 3. valid_mask: majority vote (>50% of source pixels valid)
    t_v           = torch.from_numpy(valid_mask.astype(np.float32))
    t_v           = t_v.unsqueeze(0).unsqueeze(0)                  # (1, 1, H, W)
    t_v           = F.avg_pool2d(t_v, kernel_size=ds_factor, stride=ds_factor)
    valid_mask_ds = (t_v.squeeze(0).squeeze(0).numpy() > 0.5)

    # Sanity check — all three should share the same (H_ds, W_ds)
    assert channels_ds.shape[1:] == poly_mask_ds.shape == valid_mask_ds.shape, (
        f"downsample shape mismatch: channels={channels_ds.shape[1:]} "
        f"poly_mask={poly_mask_ds.shape} valid_mask={valid_mask_ds.shape}"
    )

    # Recompute per-polygon pixel areas on the downsampled grid
    valid_poly_mask_ds = poly_mask_ds * valid_mask_ds
    total_valid_px_ds  = int(valid_mask_ds.sum())
    poly_pixel_area_ds: dict[int, int] = {}
    if total_valid_px_ds > 0:
        unique_ids, counts = np.unique(valid_poly_mask_ds, return_counts=True)
        for uid, cnt in zip(unique_ids, counts):
            if uid > 0:
                poly_pixel_area_ds[int(uid)] = int(cnt)

    out = dict(tile_data)                     # shallow copy preserves rows etc.
    out['channels']        = channels_ds
    out['poly_mask']       = poly_mask_ds
    out['valid_mask']      = valid_mask_ds
    out['poly_pixel_area'] = poly_pixel_area_ds
    out['total_valid_px']  = total_valid_px_ds
    out['downsample']      = int(ds_factor)
    return out


# ─────────────────────────────────────────────────────────────────
# Sliding-window patch extraction (scene-wide, majority-vote assign)
# ─────────────────────────────────────────────────────────────────

def extract_scene_patches(
        tile_data: dict,
        rows: list[dict],
        patch_size: int,
        stride: int,
        min_valid_ratio: float,
        water_col: str | None,
) -> tuple[dict[int, dict], int, int]:
    """
    Slide a window across the ENTIRE scene.  Each patch that meets the
    min_valid_ratio threshold is assigned to the polygon owning the most
    pixels (plurality vote).  Patches where no polygon can be identified
    are discarded.

    Returns
    -------
    (poly_results, n_total_candidates, n_invalid)
      poly_results : dict  poly_id -> {patches, positions, row, is_water}
      n_total      : int   total patch positions visited
      n_invalid    : int   patches rejected because valid_ratio < min_valid_ratio
    """
    channels   = tile_data['channels']
    poly_mask  = tile_data['poly_mask']
    valid_mask = tile_data['valid_mask']
    C, H, W    = channels.shape

    row_by_id: dict[int, dict] = {}
    for row in rows:
        try:
            pid = int(row.get('poly_id', row.get('ID', row.get('id', -1))))
        except (ValueError, TypeError):
            continue
        if pid >= 0:
            row_by_id[pid] = row

    poly_patches:   dict[int, list] = defaultdict(list)
    poly_positions: dict[int, list] = defaultdict(list)

    n_total   = 0
    n_invalid = 0

    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            n_total += 1

            vp_patch    = valid_mask[r:r + patch_size, c:c + patch_size]
            valid_ratio = np.mean(vp_patch)
            if valid_ratio < min_valid_ratio:
                n_invalid += 1
                continue

            pm_patch = poly_mask[r:r + patch_size, c:c + patch_size]
            flat     = pm_patch.ravel()
            flat     = flat[flat > 0]
            if len(flat) == 0:
                n_invalid += 1
                continue

            counts = np.bincount(flat)
            maj_id = int(counts.argmax())

            if maj_id not in row_by_id:
                continue

            patch_data = channels[:, r:r + patch_size, c:c + patch_size].astype(np.float32)
            poly_patches[maj_id].append(patch_data)
            poly_positions[maj_id].append((r, c))

    result: dict[int, dict] = {}
    for pid, patches in poly_patches.items():
        row      = row_by_id[pid]
        is_water = is_water_polygon(row, water_col)
        result[pid] = {
            'patches':   np.stack(patches),
            'positions': np.array(poly_positions[pid], np.int32),
            'row':       row,
            'is_water':  is_water,
        }

    return result, n_total, n_invalid


# ─────────────────────────────────────────────────────────────────
# Channel stats  (true min/max per channel across all saved patches)
# ─────────────────────────────────────────────────────────────────

def _accumulate_stats(npy_paths: list[str],
                      ch_names: list[str]) -> tuple[dict, dict]:
    """Walk patches.npy paths and accumulate per-channel min/max."""
    ch_min = {c: np.inf  for c in ch_names}
    ch_max = {c: -np.inf for c in ch_names}

    for npy_path in npy_paths:
        patches = np.load(npy_path).astype(np.float32)
        if patches.ndim == 3:
            patches = patches[:, np.newaxis]

        for ci, ch_name in enumerate(ch_names):
            if ci >= patches.shape[1]:
                continue
            ch_data = patches[:, ci]
            finite  = ch_data[np.isfinite(ch_data)]
            if len(finite) == 0:
                continue
            ch_min[ch_name] = min(ch_min[ch_name], float(finite.min()))
            ch_max[ch_name] = max(ch_max[ch_name], float(finite.max()))

    return ch_min, ch_max


def _build_stats_doc(ch_names: list[str],
                     ch_min: dict, ch_max: dict,
                     scope: str,
                     agency: str | None = None,
                     location: str | None = None,
                     region: str | None = None,
                     agencies: list[str] | None = None):
    """Convert accumulated min/max into the canonical stats document."""
    stats: dict = {
        'scope':         scope,
        'channel_names': ch_names,
        'channels':      {},
    }
    if agency is not None:
        stats['agency'] = agency
    if agencies is not None:
        stats['agencies'] = sorted(agencies)
    if location is not None:
        stats['location'] = location
    if region is not None:
        stats['region'] = region

    has_zero = False
    for ch_name in ch_names:
        lo = ch_min[ch_name] if np.isfinite(ch_min[ch_name]) else 0.0
        hi = ch_max[ch_name] if np.isfinite(ch_max[ch_name]) else 1.0
        if hi <= lo:
            hi = lo + 1e-6
        stats['channels'][ch_name] = {'min': lo, 'max': hi}
        if lo == 0.0 and hi <= 1e-5:
            has_zero = True

    return stats, has_zero


def _print_stats(stats: dict, has_zero: bool) -> None:
    ch_names = stats['channel_names']
    print(f"\n  {'Channel':<30}  {'Min':>12}  {'Max':>12}  Status")
    print(f"  {'-'*72}")
    for ch_name in ch_names:
        lo   = stats['channels'][ch_name]['min']
        hi   = stats['channels'][ch_name]['max']
        flag = "  *** ALL ZEROS — name mismatch? ***" if (lo == 0.0 and hi <= 1e-5) else ""
        print(f"  {ch_name:<30}  {lo:>12.4f}  {hi:>12.4f}{flag}")
    if has_zero:
        print()
        print("  WARNING: one or more channels are all-zero.")
        print("  The channel names in the config probably do not match .nc variable names.")
        print("  Run: ncdump -h <your_file.nc> to see real names.")


def compute_and_save_channel_stats(patch_dir: str) -> dict:
    """
    Compute per-region, per-agency, AND global channel stats from all patches.npy files.

    Per-region:  <patch_dir>/<agency>/<location>/<region>/channel_stats.json
    Per-agency:  <patch_dir>/<agency>/channel_stats_{AGENCY}.json
    Global:      <patch_dir>/channel_stats_{AGENCY1}_{AGENCY2}_....json
                   (agencies sorted alphabetically; 'agencies' key lists them)

    All files use the canonical format; 'scope' field distinguishes them.
    """
    print("\n" + "=" * 60)
    print("  Computing per-channel min / max stats …")
    print("=" * 60)

    all_npy = sorted(glob.glob(
        os.path.join(patch_dir, '**', 'patches.npy'), recursive=True))

    if not all_npy:
        raise FileNotFoundError(
            f"No patches.npy files found under '{patch_dir}'.")

    print(f"  Found {len(all_npy)} patch file(s) total")

    # Determine channel names from the first file's sibling metadata.json,
    # falling back to generic names if missing.
    first_patches = np.load(all_npy[0])
    if first_patches.ndim == 3:
        first_patches = first_patches[:, np.newaxis]
    C = first_patches.shape[1]

    first_meta_path = os.path.join(os.path.dirname(all_npy[0]), 'metadata.json')
    ch_names: list[str] = [f'channel_{i}' for i in range(C)]
    if os.path.exists(first_meta_path):
        with open(first_meta_path) as f:
            first_meta = json.load(f)
        if 'channel_names' in first_meta and first_meta['channel_names']:
            ch_names = [str(s) for s in first_meta['channel_names']]

    # Group npy paths by (agency, location, region).
    # Output layout: patch_dir/<agency>/<location>/<region>/<scene>/<poly>/patches.npy
    region_groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for p in all_npy:
        rel   = os.path.relpath(p, patch_dir)
        parts = rel.split(os.sep)
        if len(parts) >= 5:
            region_groups[(parts[0], parts[1], parts[2])].append(p)
        else:
            region_groups[('unknown', 'unknown', 'unknown')].append(p)

    print(f"  Found {len(region_groups)} region group(s)\n")

    global_ch_min = {c: np.inf  for c in ch_names}
    global_ch_max = {c: -np.inf for c in ch_names}

    # Per-agency accumulators: agency -> {ch: min/max}
    agency_ch_min: dict[str, dict] = defaultdict(lambda: {c: np.inf  for c in ch_names})
    agency_ch_max: dict[str, dict] = defaultdict(lambda: {c: -np.inf for c in ch_names})

    for (agency_name, location_name, region_name), npy_paths in sorted(region_groups.items()):
        print(f"  [{agency_name} / {location_name} / {region_name}]  {len(npy_paths)} file(s)")
        loc_min, loc_max = _accumulate_stats(npy_paths, ch_names)

        loc_stats, loc_zero = _build_stats_doc(
            ch_names, loc_min, loc_max,
            scope    = 'region',
            agency   = agency_name,
            location = location_name,
            region   = region_name,
        )
        _print_stats(loc_stats, loc_zero)

        region_dir = os.path.join(patch_dir, agency_name, location_name, region_name)
        save_path  = os.path.join(region_dir, CHANNEL_STATS_FILE)
        os.makedirs(region_dir, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(loc_stats, f, indent=2)
        print(f"  -> {save_path}\n")

        # Merge into per-agency accumulators
        for ch in ch_names:
            agency_ch_min[agency_name][ch] = min(agency_ch_min[agency_name][ch], loc_min[ch])
            agency_ch_max[agency_name][ch] = max(agency_ch_max[agency_name][ch], loc_max[ch])

        # Merge into global accumulators
        for ch in ch_names:
            global_ch_min[ch] = min(global_ch_min[ch], loc_min[ch])
            global_ch_max[ch] = max(global_ch_max[ch], loc_max[ch])

    # Per-agency stats
    for agency_name in sorted(agency_ch_min.keys()):
        print(f"  [AGENCY — {agency_name}]")
        a_stats, a_zero = _build_stats_doc(
            ch_names,
            agency_ch_min[agency_name],
            agency_ch_max[agency_name],
            scope  = 'agency',
            agency = agency_name,
        )
        _print_stats(a_stats, a_zero)

        agency_dir  = os.path.join(patch_dir, agency_name)
        agency_file = f'channel_stats_{agency_name}.json'
        agency_path = os.path.join(agency_dir, agency_file)
        os.makedirs(agency_dir, exist_ok=True)
        with open(agency_path, 'w') as f:
            json.dump(a_stats, f, indent=2)
        print(f"  -> {agency_path}\n")

    # Global stats
    all_agencies = sorted(agency_ch_min.keys())
    print(f"  [GLOBAL — {' + '.join(all_agencies)}]")
    g_stats, g_zero = _build_stats_doc(
        ch_names, global_ch_min, global_ch_max,
        scope    = 'global',
        agencies = all_agencies,
    )
    _print_stats(g_stats, g_zero)

    global_file = 'channel_stats_' + '_'.join(all_agencies) + '.json'
    global_path = os.path.join(patch_dir, global_file)
    with open(global_path, 'w') as f:
        json.dump(g_stats, f, indent=2)
    print(f"  -> {global_path}\n")

    return g_stats


# ─────────────────────────────────────────────────────────────────
# Main extraction pipeline
# ─────────────────────────────────────────────────────────────────

def extract_and_save_patches(
        base_dir: str,
        patch_dir: str,
        patch_size: int,
        stride: int,
        min_valid_ratio: float,
        water_col: str | None,
        modalities_cfg: dict,
        allowed_agencies: list[str] | None = None,
        downsample: int = 1,
) -> None:
    """
    Walk base_dir/<AGENCY>_<LOCATION>/<region>/*.nc and extract patches.

    The agency name is the prefix before the first underscore in the top-level
    folder name (e.g. 'NIC' from 'NIC_10013', 'DMI' from 'DMI_1301').
    The location ID is the suffix after the first underscore.

    Output layout:
        patch_dir/<agency>/<location>/<region>/<scene_stem>/<poly_id>/

    Parameters
    ----------
    allowed_agencies : if given, only process folders whose parsed agency name
                       (case-insensitive) is in this list.  None = all.
    """
    os.makedirs(patch_dir, exist_ok=True)

    agency_filter: set[str] | None = (
        {a.upper() for a in allowed_agencies} if allowed_agencies else None
    )

    # Discover top-level AGENCY_LOCATION folders
    try:
        all_entries = os.listdir(base_dir)
    except FileNotFoundError:
        print(f"[ERROR] base_dir not found: {base_dir}")
        return

    # Parse each folder into (agency, location_id, full_folder_name)
    agency_loc_folders: list[tuple[str, str, str]] = []
    for entry in sorted(all_entries):
        if entry == 'old':
            continue
        if not os.path.isdir(os.path.join(base_dir, entry)):
            continue
        # Split on the FIRST underscore only
        parts = entry.split('_', 1)
        if len(parts) == 2:
            agency_name, location_id = parts[0], parts[1]
        else:
            # No underscore — treat the whole name as agency, empty location
            agency_name, location_id = entry, ''
        agency_loc_folders.append((agency_name, location_id, entry))

    if not agency_loc_folders:
        print(f"[ERROR] No sub-directories found under base_dir: {base_dir}")
        return

    # Apply agency filter
    if agency_filter:
        kept    = [(a, l, f) for a, l, f in agency_loc_folders
                   if a.upper() in agency_filter]
        skipped = [f for a, l, f in agency_loc_folders
                   if a.upper() not in agency_filter]
        if skipped:
            print(f"  Skipping (agency not in filter): {sorted(skipped)}")
        agency_loc_folders = kept

    if not agency_loc_folders:
        print(f"[ERROR] No folders remain after agency filtering. "
              f"Check 'filter.agencies' in config vs folder names in {base_dir}")
        return

    agencies_present = sorted({a for a, _, _ in agency_loc_folders})
    print(f"\nAgencies to process : {agencies_present}")
    print(f"Folders to process  : {[f for _, _, f in agency_loc_folders]}")

    for agency_name, location_id, folder_name in agency_loc_folders:
        folder_path = os.path.join(base_dir, folder_name)

        # Discover lat/lon region sub-folders
        region_dirs = sorted([
            d for d in os.listdir(folder_path)
            if d != 'old' and os.path.isdir(os.path.join(folder_path, d))
        ])

        if not region_dirs:
            print(f"\n[{folder_name}] No region sub-folders found — skipping")
            continue

        print(f"\n{'#'*60}")
        print(f"Folder   : {folder_name}  "
              f"(agency={agency_name}, location={location_id})")
        print(f"Regions  : {region_dirs}")

        for region_name in region_dirs:
            region_path = os.path.join(folder_path, region_name)
            nc_files    = sorted(glob.glob(os.path.join(region_path, '*.nc')))

            if not nc_files:
                print(f"\n  [{folder_name}/{region_name}] No .nc files — skipping")
                continue

            # Skip regions whose data spans 1 year or less
            file_years = [
                dt.year
                for p in nc_files
                for dt in (parse_datetime_from_filename(p),)
                if dt is not None
            ]
            if file_years:
                year_span = max(file_years) - min(file_years)
                if year_span <= 1:
                    print(f"\n  [{folder_name}/{region_name}] "
                          f"Year span = {year_span} ({min(file_years)}–{max(file_years)}) "
                          f"≤ 1 — skipping")
                    continue

            print(f"\n  {'='*56}")
            print(f"  Region: {region_name}  |  {len(nc_files)} scene(s)")

            region_patch_dir = os.path.join(
                patch_dir, agency_name, location_id, region_name)
            os.makedirs(region_patch_dir, exist_ok=True)

            for nc_path in nc_files:
                stem     = scene_stem(nc_path)
                dt       = parse_datetime_from_filename(nc_path)
                date_str = dt.strftime('%Y%m%d') if dt else stem

                scene_dir = os.path.join(region_patch_dir, stem)
                agg_path  = os.path.join(scene_dir, 'scene_aggregate.json')

                if os.path.exists(agg_path):
                    print(f"    [SKIP] {stem} — already extracted")
                    continue

                print(f"    Processing {stem} …")
                try:
                    tile_data       = load_tile_arrays(nc_path, modalities_cfg)

                    # Optional downsampling — applied BEFORE patch extraction
                    if downsample and downsample > 1:
                        H0, W0 = tile_data['poly_mask'].shape
                        tile_data = downsample_tile(tile_data, downsample)
                        H1, W1 = tile_data['poly_mask'].shape
                        print(f"      Downsample x{downsample}: "
                              f"({H0}, {W0}) -> ({H1}, {W1})")

                    rows            = tile_data['rows']
                    total_valid_px  = tile_data['total_valid_px']
                    poly_pixel_area = tile_data['poly_pixel_area']

                    if not rows:
                        print("      no polygon rows — skipping")
                        continue

                    agg = compute_scene_aggregate(
                        rows, water_col,
                        agency_name, location_id, region_name,
                        stem, date_str)

                    poly_results, n_total, n_invalid = extract_scene_patches(
                        tile_data       = tile_data,
                        rows            = rows,
                        patch_size      = patch_size,
                        stride          = stride,
                        min_valid_ratio = min_valid_ratio,
                        water_col       = water_col,
                    )

                    n_valid = n_total - n_invalid
                    print(f"      Patch positions: {n_total} total  |  "
                          f"{n_valid} valid  |  "
                          f"{n_invalid} rejected (valid_ratio < {min_valid_ratio:.0%})")

                    os.makedirs(scene_dir, exist_ok=True)
                    with open(agg_path, 'w') as f:
                        json.dump(agg, f, indent=2)

                    n_saved             = 0
                    total_patches_saved = 0
                    per_poly_log: list[str] = []

                    for pid, res in poly_results.items():
                        row      = res['row']
                        is_water = res['is_water']

                        poly_dir = os.path.join(scene_dir, f'{pid:04d}')
                        os.makedirs(poly_dir, exist_ok=True)

                        # Save patches and positions as separate .npy files
                        np.save(os.path.join(poly_dir, 'patches.npy'),
                                res['patches'].astype(np.float32))
                        np.save(os.path.join(poly_dir, 'positions.npy'),
                                res['positions'].astype(np.int32))

                        # Polygon area as fraction of total valid scene pixels
                        poly_px    = poly_pixel_area.get(pid, 0)
                        area_ratio = (poly_px / total_valid_px
                                      if total_valid_px > 0 else 0.0)

                        # label.json — ice-chart annotation content for this polygon
                        label_doc = {
                            'poly_id':         pid,
                            'poly_type':       row.get(water_col or 'poly_type', None),
                            'is_water':        bool(is_water),
                            'poly_area_ratio': round(float(area_ratio), 6),
                            'raw_codes':       extract_raw_codes(row),
                            'row_attrs':       row,
                        }
                        with open(os.path.join(poly_dir, 'label.json'), 'w') as f:
                            json.dump(label_doc, f, indent=2)

                        # metadata.json — provenance + array format for patches.npy
                        metadata_doc = {
                            'n_patches':     int(len(res['patches'])),
                            'patch_shape':   list(res['patches'].shape[1:]),  # (C, P, P)
                            'channel_names': list(tile_data['channel_names']),
                            'date':          date_str,
                            'agency':        agency_name,
                            'location':      location_id,
                            'region':        region_name,
                            'scene_stem':    stem,
                            'downsample':    int(downsample if downsample else 1),
                        }
                        with open(os.path.join(poly_dir, 'metadata.json'), 'w') as f:
                            json.dump(metadata_doc, f, indent=2)

                        n_patches = len(res['patches'])
                        ptype     = 'W' if is_water else 'I'
                        per_poly_log.append(
                            f"poly {pid:>4d} [{ptype}]  "
                            f"{n_patches:>5d} patches  "
                            f"area={area_ratio:.3%}  ✔")
                        total_patches_saved += n_patches
                        n_saved += 1

                    # Log polygons that got zero patches
                    all_row_ids = {
                        int(r.get('poly_id', -1))
                        for r in rows
                        if str(r.get('poly_id', '')).lstrip('-').isdigit()
                    }
                    missing_ids = all_row_ids - set(poly_results.keys()) - {-1}
                    for pid in sorted(missing_ids):
                        per_poly_log.append(
                            f"poly {pid:>4d} [?]  "
                            f"     0 patches  SKIP (too small — never wins plurality)")

                    all_ok = (n_saved == len(rows))
                    tick   = 'ALL OK' if all_ok else f'{len(missing_ids)} polygon(s) got 0 patches'

                    print(f"      Polygons saved : {n_saved}/{len(rows)}  "
                          f"(scene has {agg['n_ice_polys']} ice / "
                          f"{agg['n_water_polys']} water polygons)  [{tick}]")
                    print(f"      Total patches  : {total_patches_saved}")
                    for line in sorted(per_poly_log):
                        print(f"        {line}")

                except Exception as exc:
                    print(f"      ERROR: {exc}")
                    import traceback; traceback.print_exc()


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import yaml

    parser = argparse.ArgumentParser(
        description='MIL Sea Ice — scene-wide patch extractor')
    parser.add_argument('--config',           default='config.yaml')
    parser.add_argument('--base_dir',         default=None,
                        help='Override paths.base_dir')
    parser.add_argument('--patch_dir',        default=None,
                        help='Override paths.patch_dir')
    parser.add_argument('--patch_size',       type=int,   default=None)
    parser.add_argument('--stride',           type=int,   default=None)
    parser.add_argument('--min_valid_ratio',  type=float, default=None)
    parser.add_argument('--downsample',       type=int,   default=None,
                        help='Integer factor to downsample the scene BEFORE '
                             'patch extraction (1 = no downsample). Override '
                             'extraction.downsample from config.')
    parser.add_argument('--agencies',         nargs='+',  default=None,
                        help='Override filter.agencies from config '
                             '(e.g. --agencies DMI NIC)')
    parser.add_argument('--compute_stats',    action='store_true',
                        help='Only recompute channel stats from existing patches')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths_cfg  = cfg.get('paths', {})
    ext_cfg    = cfg.get('extraction', {})
    mods_cfg   = cfg.get('modalities', {})
    filter_cfg = cfg.get('filter', {})

    base_dir        = args.base_dir       or paths_cfg.get('base_dir',  'time_series')
    patch_dir       = args.patch_dir      or paths_cfg.get('patch_dir', 'outputs/patches')
    patch_size      = args.patch_size     or ext_cfg.get('patch_size',  64)
    stride          = args.stride         or ext_cfg.get('stride',      64)
    min_valid_ratio = (args.min_valid_ratio if args.min_valid_ratio is not None
                       else ext_cfg.get('min_valid_ratio', 0.6))
    downsample      = (args.downsample if args.downsample is not None
                       else ext_cfg.get('downsample', 1))
    water_col       = ext_cfg.get('water_poly_type_col', 'poly_type')

    # Agency filter: CLI flag > config filter.agencies > None (= process all)
    allowed_agencies = args.agencies or filter_cfg.get('agencies', None)

    print(f"Config          : {args.config}")
    print(f"Base dir        : {base_dir}")
    print(f"Patch dir       : {patch_dir}")
    print(f"Patch size      : {patch_size}  stride={stride}")
    print(f"Downsample      : {'x' + str(downsample) if downsample and downsample > 1 else 'off'}")
    print(f"Min valid ratio : {min_valid_ratio:.0%}")
    print(f"Water col       : {water_col}")
    print(f"Agency filter   : {allowed_agencies if allowed_agencies else 'ALL'}")

    if args.compute_stats:
        compute_and_save_channel_stats(patch_dir)
    else:
        extract_and_save_patches(
            base_dir         = base_dir,
            patch_dir        = patch_dir,
            patch_size       = patch_size,
            stride           = stride,
            min_valid_ratio  = min_valid_ratio,
            water_col        = water_col,
            modalities_cfg   = mods_cfg,
            allowed_agencies = allowed_agencies,
            downsample       = downsample,
        )
        compute_and_save_channel_stats(patch_dir)
        print("\nDone.  The model configs' `patch_dir` should point at this archive.")