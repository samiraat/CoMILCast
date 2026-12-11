"""
data.py — Instance-tensor scatter dataset for the space-time forecaster.
============================================================================

Paper: Methodology › "CoMILCast-ST" — builds the instance tensor
H in R^{L x R x C x d_feat} (instances indexed by their spatial position
(r, c), the same index meaning the same instance at every input step) and
the observation mask M in {0,1}^{L x R x C}: the REQUIRE line of Alg. 2.

Turns the per-polygon MIL bags into a *space-time cube of instances*, so that
**each instance (tile) is a time series** and **instances in a scene are
spatially related** — the two properties the spatio-temporal model needs.
An instance keeps its identity across time: the instance at slot (i, j) is
the same place on Earth in every frame.

Key fact (verified on the NIC patches): within a region cell every SAR scene is
extracted on the **identical** stride-64 lattice, so a patch's ``positions.npy``
(row, col) is the same geographic tile at every timestep.  That gives temporal
identity "for free":

    tile (i, j) at time t  ==  tile (i, j) at time t+1  ==  same place on Earth

We scatter the per-tile **precomputed** feature vectors (``features_<AGENCY>.npz``,
2048-d, already on disk) back onto a dense (T, H', W', F) tensor, with a boolean
mask marking observed tiles.  Cells never observed (land / swath gap) stay masked
and the model fills them with a learned mask token.

Split / label authority
-----------------------
Like the convlstm_spatiotemporal_TS / factorized_spacetime_TS siblings, this
folder is self-contained except that it imports the split/label primitives from
a MIL folder so it trains on the EXACT same train/val/test JSONs as the MIL
baselines.  Here that authority is ``data.py`` (the shared V2
data layer) — i.e. the same ``splits_<AGENCY>_<method>/{train,val,test}.json``
the fast MIL runs use.

What each sample yields
-----------------------
    feats        FloatTensor (T, H', W', F)   per-tile features, history window
    mask         BoolTensor  (T, H', W')      True where a tile was observed
    deltas       FloatTensor (T,)             cumulative days since first frame
    target_prop  FloatTensor (C,)             scene composition of the target chart
    tgt_feats    FloatTensor (H', W', F)      target-chart per-tile features  ← dense SSL target
    tgt_mask     BoolTensor  (H', W')         observed mask of the target chart
    region/stems metadata

PAPER ablation: breaking instance identity (``data.unregister.mode``)
---------------------------------------------------------------
The whole point of this loader is the instance-identity property quoted above
— instance (i, j) is the same place on Earth at every t, so the model's
temporal attention learns *per-instance* dynamics.  ``data.unregister.mode`` destroys
exactly that property and nothing else, turning each tile history into an
incoherent sequence of random locations:

    'off'      (default) instance identity intact — the main model, and
               bit-identical to every run trained before this switch existed.
    'shuffle'  each HISTORY frame gets its own random permutation of the H·W
               tile slots.
    'roll'     each HISTORY frame gets its own random cyclic (dr, dc) shift.
               Weaker destruction but it PRESERVES within-frame spatial
               coherence (neighbours stay neighbours, rows stay rows), so a
               'shuffle' regression cannot be dismissed as "you also broke the
               spatial structure the row/col attention reads".

Both modes deliberately **anchor the last input frame and the target chart**
(they are never permuted).  That keeps three things identical to the reference
run so the ONLY measured difference is instance identity over time:
  * the readout reads ``x[:, -1]`` on its true spatial layout;
  * the recon SSL (last-frame tile → target-chart tile, same slot) stays
    perfectly aligned instead of degenerating into a noise gradient at
    aux_weight=1.0;
  * ``label_hist`` is scene-level (T, C), so it is untouched by construction.

The permutation is drawn from a per-sample deterministic RNG seeded on
(``unregister_seed``, sample index), so it is identical across epochs, workers,
resumes and the val/test passes.  It is applied to train, val AND test — the
ablated model never sees time-aligned instances at any point.
"""

from __future__ import annotations
import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset

# ── Split / label authority: the shared V2 data layer, vendored as data.py
import splits as mil_data  # the shared split / label + composition-target layer

N_LABEL_DIMS = mil_data.N_LABEL_DIMS          # 7  (6 ice classes + water)
CLASS_NAMES = mil_data.CLASS_NAMES


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _feat_filename(agencies: list[str] | None, modality_tag: str = '') -> str:
    name = 'features'
    if agencies:
        name += '_' + '_'.join(sorted(a.upper() for a in agencies))
    if modality_tag:
        name += '_' + modality_tag
    return name + '.npz'


def context_filename(agencies: list[str] | None, tag: str = '') -> str:
    """Canonical exogenous-context cache filename: context[_<AGENCY...>][_<tag>].npz

    Parallel to _feat_filename() but for the coarse AMSR2/ERA5 channels
    precomputed by precompute_context.py (one mean-pooled vector per scene)."""
    name = 'context'
    if agencies:
        name += '_' + '_'.join(sorted(a.upper() for a in agencies))
    if tag:
        name += '_' + tag
    return name + '.npz'


_UNREGISTER_MODES = ('off', 'shuffle', 'roll')


def _norm_unregister_mode(mode) -> str:
    """Normalise the `data.unregister.mode` knob to one of _UNREGISTER_MODES.

    Defensive about YAML 1.1: an unquoted ``mode: off`` is parsed by PyYAML as
    the *boolean* False, and ``mode: on`` as True — so accept bools (and None)
    as the off/shuffle spellings rather than raising on a config that looks
    perfectly correct in the file."""
    if mode is None or mode is False:
        return 'off'
    if mode is True:                       # unquoted `mode: on` → default attack
        return 'shuffle'
    m = str(mode).strip().lower()
    if m in ('', 'none', 'false', 'no'):
        m = 'off'
    if m not in _UNREGISTER_MODES:
        raise ValueError(f"data.unregister.mode must be one of "
                         f"{list(_UNREGISTER_MODES)}, got '{mode}'")
    return m


def _load_poly_feats_pos(poly_dir: str, feat_file: str
                         ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (features (n,F), positions (n,2)) for one polygon, or (None,None)."""
    fp = os.path.join(poly_dir, feat_file)
    pp = os.path.join(poly_dir, "positions.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        return None, None
    try:
        feats = np.load(fp, allow_pickle=True)["features"].astype(np.float32)
        pos = np.load(pp).astype(np.int64)
    except Exception:
        return None, None
    if feats.shape[0] != pos.shape[0] or feats.shape[0] == 0:
        return None, None
    return feats, pos


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class InstanceScatterDataset(Dataset):
    """Scatters per-instance features onto a (T, H', W', F) space-time cube."""

    def __init__(self,
                 samples: list[dict],
                 patch_dir: str,
                 agencies: list[str] | None = None,
                 presence_threshold: float = 0.1,
                 with_aux_target: bool = True,
                 feat_suffix: str = '',
                 context_enabled: bool = False,
                 context_tag: str = '',
                 n_context: int = 9,
                 unregister_mode: str = 'off',
                 unregister_seed: int = 42):
        self.samples = samples
        self.patch_dir = patch_dir
        self.agencies = agencies
        self.presence_threshold = float(presence_threshold)
        self.with_aux_target = with_aux_target
        self.feat_file = _feat_filename(agencies, feat_suffix)
        self.context_enabled = bool(context_enabled)
        self.context_file = context_filename(agencies, context_tag) if self.context_enabled else None
        self.n_context = int(n_context)
        self.unregister_mode = _norm_unregister_mode(unregister_mode)
        self.unregister_seed = int(unregister_seed)

        # Build a {(region, stem): [poly_dir, ...]} index, restricted to the
        # regions that actually appear in this split (keeps init fast).
        region_keys = sorted({s["region"] for s in samples})
        self._scene_index: dict[tuple[str, str], list[str]] = {}
        for rkey, stem, _pid, pdir in mil_data.iter_poly_dirs(
                patch_dir, region_keys=region_keys, agencies=agencies):
            self._scene_index.setdefault((rkey, stem), []).append(pdir)

        # Cache of patch counts for label weighting.
        self._count_cache: dict[str, int] = {}

        # Infer feature dim from the first available polygon.
        self.feat_dim = self._infer_feat_dim()

        unreg = ('' if self.unregister_mode == 'off' else
                 f" | UNREGISTERED={self.unregister_mode}"
                 f"(seed={self.unregister_seed})")
        print(f"InstanceScatterDataset: {len(samples)} samples | "
              f"{len(self._scene_index)} (region,scene) pairs | "
              f"F={self.feat_dim} | feat_file={self.feat_file} | "
              f"aux_target={with_aux_target}{unreg}")

    # ── init helpers ─────────────────────────────────────────────────────────
    def _infer_feat_dim(self) -> int:
        for pdirs in self._scene_index.values():
            for pd in pdirs:
                f, _ = _load_poly_feats_pos(pd, self.feat_file)
                if f is not None:
                    return int(f.shape[1])
        return 2048

    def _patch_count(self, poly_dir: str) -> int:
        n = self._count_cache.get(poly_dir)
        if n is None:
            n = mil_data._read_poly_patch_count(poly_dir, self.feat_file)
            self._count_cache[poly_dir] = n
        return n

    # ── scene loading ──────────────────────────────────────────────────────--
    def _scene_feats_pos(self, region: str, stem: str
                         ) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate all polygons' (features, positions) for one scene."""
        feats, pos = [], []
        for pd in sorted(self._scene_index.get((region, stem), [])):
            f, p = _load_poly_feats_pos(pd, self.feat_file)
            if f is not None:
                feats.append(f)
                pos.append(p)
        if not feats:
            return (np.zeros((0, self.feat_dim), np.float32),
                    np.zeros((0, 2), np.int64))
        return np.concatenate(feats, 0), np.concatenate(pos, 0)

    def _scene_proportion(self, region: str, stem: str) -> np.ndarray:
        """Observed (patch-count-weighted) scene composition of one chart.

        Used for both the target chart and — for label-as-history — each input
        chart's past composition. Leakage-free for inputs: input charts are
        observed at inference time."""
        dirs = sorted(self._scene_index.get((region, stem), []))
        counts = {pd: self._patch_count(pd) for pd in dirs}
        prop, _pres, _ = mil_data.build_scene_labels(
            dirs, self.feat_file, counts,
            presence_threshold=self.presence_threshold)
        return prop.astype(np.float32)

    def _scene_context(self, region: str, stem: str) -> np.ndarray:
        """Scene-level mean of the coarse AMSR2/ERA5 context (precompute_context.py
        cache), averaged over every patch in the scene — AMSR2/ERA5 vary far less
        within a scene than the SAR texture does, so a single vector per chart is
        the same level of detail the polygon-MIL covariate-fusion folders use.
        Returns zeros if context is disabled or the cache is missing (identity)."""
        if not self.context_enabled:
            return np.zeros(self.n_context, dtype=np.float32)
        rows = []
        for pd in sorted(self._scene_index.get((region, stem), [])):
            fp = os.path.join(pd, self.context_file)
            if not os.path.exists(fp):
                continue
            try:
                rows.append(np.load(fp, allow_pickle=True)["context"].astype(np.float32))
            except Exception:
                continue
        if not rows:
            return np.zeros(self.n_context, dtype=np.float32)
        return np.concatenate(rows, axis=0).mean(axis=0)

    # ── instance-tensor construction ─────────────────────────────────────────
    @staticmethod
    def _build_slot_mapping(pos_frames: list[np.ndarray]
                            ) -> tuple[dict, dict, int, int]:
        """Map the union of (row, col) lattice nodes to dense (i, j) indices.

        Uses sorted unique row/col values, so it is agnostic to the actual
        stride and to any downsample factor.
        """
        all_rows, all_cols = [], []
        for p in pos_frames:
            if p.shape[0]:
                all_rows.append(p[:, 0])
                all_cols.append(p[:, 1])
        if not all_rows:
            return {}, {}, 0, 0
        rows = np.unique(np.concatenate(all_rows))
        cols = np.unique(np.concatenate(all_cols))
        row_map = {int(r): i for i, r in enumerate(rows)}
        col_map = {int(c): j for j, c in enumerate(cols)}
        return row_map, col_map, len(rows), len(cols)

    @staticmethod
    def _scatter(feats: np.ndarray, pos: np.ndarray,
                 row_map: dict, col_map: dict, H: int, W: int, F: int
                 ) -> tuple[np.ndarray, np.ndarray]:
        slots = np.zeros((H, W, F), np.float32)
        mask = np.zeros((H, W), np.bool_)
        for k in range(pos.shape[0]):
            i = row_map.get(int(pos[k, 0]))
            j = col_map.get(int(pos[k, 1]))
            if i is None or j is None:
                continue
            slots[i, j] = feats[k]
            mask[i, j] = True
        return slots, mask

    # ── instance-identity ablation ───────────────────────────────────────────
    def _deregister(self, feats: np.ndarray, mask: np.ndarray, idx: int
                    ) -> tuple[np.ndarray, np.ndarray]:
        """Break tile↔tile temporal correspondence on the HISTORY frames.

        `feats` (T,H,W,F) and `mask` (T,H,W) are permuted **together** — a tile
        carries its observed/unobserved status with it, so the number of
        observed tiles per frame (and hence every mask-weighted quantity) is
        exactly preserved; only *where* each tile sits changes.  Frame T-1 (the
        frame the readout and the recon SSL both act on) is left alone — see the
        module docstring for why.  See also: the RNG is per-sample, so the same
        sample gets the same scramble in every epoch and in val/test.
        """
        T, H, W, _ = feats.shape
        if T < 2 or H * W < 2:               # no identity to break
            return feats, mask
        rng = np.random.default_rng([self.unregister_seed, idx])
        for t in range(T - 1):               # anchor the last input frame
            if self.unregister_mode == 'roll':
                dr, dc = 0, 0
                while dr == 0 and dc == 0:   # never draw the identity shift
                    dr = int(rng.integers(0, H))
                    dc = int(rng.integers(0, W))
                feats[t] = np.roll(feats[t], (dr, dc), axis=(0, 1))
                mask[t] = np.roll(mask[t], (dr, dc), axis=(0, 1))
            else:                            # 'shuffle'
                perm = rng.permutation(H * W)
                feats[t] = feats[t].reshape(H * W, -1)[perm].reshape(H, W, -1)
                mask[t] = mask[t].reshape(H * W)[perm].reshape(H, W)
        return feats, mask

    # ── Dataset protocol ──────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        region = s["region"]
        in_stems = s["input_dates"]
        tgt_stem = s["target_date"]

        # Load all frames (inputs + target) so the instance tensor spans every
        # observed tile across the whole window.  NOTE: only INPUT features are
        # scattered into `feats`; the target chart's features are kept apart as
        # the recon SSL target (`tgt_feats`), so the forecast never sees them.
        in_fp = [self._scene_feats_pos(region, st) for st in in_stems]
        tgt_feats, tgt_pos = self._scene_feats_pos(region, tgt_stem)

        pos_frames = [p for _f, p in in_fp]
        if self.with_aux_target:
            pos_frames = pos_frames + [tgt_pos]
        row_map, col_map, H, W = self._build_slot_mapping(pos_frames)
        F = self.feat_dim
        T = len(in_stems)

        feats = np.zeros((T, H, W, F), np.float32)
        mask = np.zeros((T, H, W), np.bool_)
        for t, (f, p) in enumerate(in_fp):
            g, m = self._scatter(f, p, row_map, col_map, H, W, F)
            feats[t], mask[t] = g, m

        # PAPER ablation: optionally destroy instance identity (no-op when off).
        if self.unregister_mode != 'off':
            feats, mask = self._deregister(feats, mask, idx)

        # Cumulative days since the first input frame (for the temporal PE).
        dts = [mil_data.parse_datetime_from_stem(st) for st in in_stems]
        t0 = dts[0]
        deltas = np.array(
            [0.0 if (d is None or t0 is None) else (d - t0).total_seconds() / 86400.0
             for d in dts], np.float32)

        # label-as-history: the observed composition of each INPUT chart.
        label_hist = np.stack(
            [self._scene_proportion(region, st) for st in in_stems], axis=0)  # (T,C)

        # exogenous context history: per-input-chart mean-pooled AMSR2/ERA5 vector.
        context_hist = np.stack(
            [self._scene_context(region, st) for st in in_stems], axis=0)  # (T,n_context)

        out = {
            "feats": torch.from_numpy(feats),
            "mask": torch.from_numpy(mask),
            "deltas": torch.from_numpy(deltas),
            "target_prop": torch.from_numpy(self._scene_proportion(region, tgt_stem)),
            "label_hist": torch.from_numpy(label_hist.astype(np.float32)),
            "context_hist": torch.from_numpy(context_hist.astype(np.float32)),
            "region": region,
            "input_stems": in_stems,
            "target_stem": tgt_stem,
        }

        if self.with_aux_target:
            tg, tm = self._scatter(tgt_feats, tgt_pos, row_map, col_map, H, W, F)
            out["tgt_feats"] = torch.from_numpy(tg)
            out["tgt_mask"] = torch.from_numpy(tm)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Collate — pads variable (H, W) layouts to the batch max and stacks.
# ─────────────────────────────────────────────────────────────────────────────

def collate_instances(batch: list[dict]) -> dict:
    B = len(batch)
    T = batch[0]["feats"].shape[0]
    F = batch[0]["feats"].shape[3]
    Hm = max(b["feats"].shape[1] for b in batch)
    Wm = max(b["feats"].shape[2] for b in batch)
    has_aux = "tgt_feats" in batch[0]

    C = batch[0]["label_hist"].shape[-1]
    Nctx = batch[0]["context_hist"].shape[-1]
    feats = torch.zeros(B, T, Hm, Wm, F)
    mask = torch.zeros(B, T, Hm, Wm, dtype=torch.bool)
    deltas = torch.zeros(B, T)
    target_prop = torch.zeros(B, batch[0]["target_prop"].shape[0])
    label_hist = torch.zeros(B, T, C)
    context_hist = torch.zeros(B, T, Nctx)
    tgt_feats = torch.zeros(B, Hm, Wm, F) if has_aux else None
    tgt_mask = torch.zeros(B, Hm, Wm, dtype=torch.bool) if has_aux else None

    regions, in_stems, tgt_stems = [], [], []
    for b, s in enumerate(batch):
        h, w = s["feats"].shape[1], s["feats"].shape[2]
        feats[b, :, :h, :w] = s["feats"]
        mask[b, :, :h, :w] = s["mask"]
        deltas[b] = s["deltas"]
        target_prop[b] = s["target_prop"]
        label_hist[b] = s["label_hist"]
        context_hist[b] = s["context_hist"]
        if has_aux:
            tgt_feats[b, :h, :w] = s["tgt_feats"]
            tgt_mask[b, :h, :w] = s["tgt_mask"]
        regions.append(s["region"])
        in_stems.append(s["input_stems"])
        tgt_stems.append(s["target_stem"])

    out = {
        "feats": feats, "mask": mask, "deltas": deltas,
        "target_prop": target_prop, "label_hist": label_hist,
        "context_hist": context_hist,
        "region": regions, "input_stems": in_stems, "target_stem": tgt_stems,
    }
    if has_aux:
        out["tgt_feats"] = tgt_feats
        out["tgt_mask"] = tgt_mask
    return out


def load_samples(patch_dir: str, split: str,
                 agencies: list[str] | None, method: str | None,
                 suffix: str = "") -> list[dict]:
    """Thin wrapper over the fast MIL project's split loader (data.load_split).

    ``suffix`` selects the history/horizon-sweep split dir
    (``splits_<AGENCY>_<method>_<suffix>``); empty = the legacy hist3/hor1 split.
    """
    blob = mil_data.load_split(patch_dir, split, agencies=agencies,
                               method=method, suffix=suffix)
    return blob["samples"]
