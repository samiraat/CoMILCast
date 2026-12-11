#!/usr/bin/env python3
"""make_all_splits.py — generate ALL paper splits in one shot.

This folder is the single SOURCE OF TRUTH for splits.  Every other paper folder
(CoMILCast-ST, CoMILCast-ST-Exo) only READ the JSONs written
here — they never regenerate them, so all models train and evaluate on
byte-identical partitions.

For each split STRATEGY × (history, horizon) combo we call the matching builder
in data.py and write `<patch_dir>/splits_<AGENCY>_<method>[_<suffix>]/`.

Key design points
------------------
* Paper: Experimental Evaluation › Dataset and Supplementary App. A.  The paper
  reports the region and temporal splits; spatiotemporal is also generated:
    region          — spatial   (disjoint geographic cells; tests spatial generalization)
    temporal        — temporal  (train past / test future by target date)
    spatiotemporal  — both      (disjoint cells AND disjoint time)
* The SPLIT seed is FIXED (42).  Multiple TRAINING seeds (model init / shuffling)
  reuse the SAME split so seed variance measures the model, not the partition.
* Suffix convention matches the existing on-disk splits: the canonical
  (history=3, horizon=1) combo uses an EMPTY suffix (→ `splits_NIC_region`,
  `splits_NIC_temporal`, `splits_NIC_spatiotemporal`); every other combo uses
  `hist{H}_hor{K}` so it lands in its own directory.

Run (torch is imported transitively by data.py, so use the GPU env):
    conda run -n comilcast python make_all_splits.py
    conda run -n comilcast python make_all_splits.py --force        # rebuild existing
    conda run -n comilcast python make_all_splits.py --methods temporal spatiotemporal
"""
from __future__ import annotations
import os, argparse

from data import make_split_by_method, _splits_dir_name

# ── The full data set (must match every paper config) ────────────────────────
# New 2018-2025 (8-year) re-extraction.  Override with --patch_dir if relocated.
PATCH_DIR = ("${DATA_ROOT}/patch_extraction/"
             "outputs/patches_64_multimodal_downsample_1")
AGENCIES  = ["NIC"]
SPLIT_SEED = 42
FRACS = dict(train_frac=0.70, val_frac=0.15, test_frac=0.15)

# max_gap_days rejects a sample whose TARGET falls more than this many days after
# the last input chart (guards against data holes).  Because history/horizon
# count CHARTS (~12-day NIC cadence), a horizon-k target is ~12·k days out — so a
# FIXED cap (the old 40) silently truncated the grid at ~hor3 (hor4≈48d > 40).
# Scale it with the horizon: allow the normal cadence × horizon plus 50% slack,
# so the filter still rejects pathological gaps but never the horizon itself.
NIC_CADENCE_DAYS = 12
GAP_SLACK = 1.5
def max_gap_for(horizon: int) -> int:
    return int(round(NIC_CADENCE_DAYS * horizon * GAP_SLACK))   # hor8 → 144d

METHODS = ["region", "temporal", "spatiotemporal"]

# (history, horizon) matrix.
#   horizon sweep  : history fixed = 3, horizon 1..9  (hor1 is the MAIN TABLE)
#   history sweep  : history 1,3,5,7, horizon fixed = 1
#   history sweep@3: history 1,2,4,5,7, horizon fixed = 3  (H-sensitivity at a
#                    longer, forecast-relevant lead time; (3,3) already in the
#                    horizon sweep, so only (1,2,4,5,7)@3 are new here)
# hor9 (~108d target, ~4 months out) is still well inside the 8-year 2018-2025
# record; for region/temporal it stays in the thousands of samples.  Only the
# spatiotemporal split degenerates past ~hor3 (handled gracefully below).
HORIZON_SWEEP    = [(3, k) for k in range(1, 10)]
HISTORY_SWEEP    = [(h, 1) for h in (1, 5, 7)]           # (3,1) already in horizon sweep
HISTORY_SWEEP_H3 = [(h, 3) for h in (1, 2, 4, 5, 7)]     # (3,3) already in horizon sweep
COMBOS = HORIZON_SWEEP + HISTORY_SWEEP + HISTORY_SWEEP_H3


def suffix_for(history: int, horizon: int) -> str:
    """Canonical (3,1) → '' (matches the pre-existing splits_NIC_region);
    everything else → 'hist{H}_hor{K}'."""
    if history == 3 and horizon == 1:
        return ""
    return f"hist{history}_hor{horizon}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch_dir", default=PATCH_DIR)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if the split directory already exists")
    args = ap.parse_args()

    built, skipped = 0, 0
    degenerate: list[tuple] = []
    for method in args.methods:
        for history, horizon in COMBOS:
            suffix = suffix_for(history, horizon)
            sdir = os.path.join(
                args.patch_dir,
                _splits_dir_name(AGENCIES, method=method, suffix=suffix))
            tag = f"{method:14s} hist={history} hor={horizon}"
            if os.path.isdir(sdir) and not args.force:
                print(f"  SKIP  {tag}  (exists: {os.path.basename(sdir)})")
                skipped += 1
                continue
            print(f"\n=== BUILD {tag} → {os.path.basename(sdir)} ===")
            try:
                make_split_by_method(
                    method        = method,
                    patch_dir     = args.patch_dir,
                    horizon_steps = horizon,
                    history_len   = history,
                    seed          = SPLIT_SEED,
                    agencies      = AGENCIES,
                    max_gap_days  = max_gap_for(horizon),
                    suffix        = suffix,
                    **FRACS,
                )
                built += 1
            except (ValueError, FileNotFoundError) as e:
                # Long horizons under the temporal/spatiotemporal split leave too
                # few samples (the NIC record is short + ~12-day cadence).  Skip
                # the degenerate combo rather than aborting the whole sweep.
                print(f"  !! DEGENERATE {tag}: {e}")
                degenerate.append((method, history, horizon, str(e)))

    print(f"\nDone. built={built}  skipped={skipped}  "
          f"degenerate={len(degenerate)}  "
          f"(methods={args.methods}, {len(COMBOS)} combos each)")
    if degenerate:
        print("\nDEGENERATE combos (too few samples — excluded from the paper grid):")
        for method, h, k, e in degenerate:
            print(f"  {method:14s} hist={h} hor={k}  — {e}")


if __name__ == "__main__":
    main()
