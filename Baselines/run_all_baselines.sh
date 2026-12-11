#!/usr/bin/env bash
# run_all_baselines.sh — every label-only baseline row of the paper, one split.
#
# Paper: Experimental Evaluation > Baselines, Table 1 (h = 3, 5, 7) and
# Table 2 (temporal horizon sweep, h = 1..8).  All rows read the SAME split
# JSONs as the CoMILCast models (written once by ../CoMILCast-CG/make_all_splits.py)
# and use each split's baked target, so every row is scored on the identical
# samples at every horizon.
#
#   (1) naive          persistence, history-mean climatology   (computed inside
#                      every baseline_train.py / classical_train.py run)
#   (2) classical      ALR-drift                                (classical_train.py)
#   (3) label-only     LSTM, DLinear, PatchTST, DeepAR, DUET    (baseline_train.py, 5 seeds)
#                      Chronos-2 zero-shot                      (chronos_eval.py, deterministic)
#   (4) +Exo           LSTM+Exo lives in ../Baselines-LSTM-Exo
#
# Usage:  ./run_all_baselines.sh region      |  ./run_all_baselines.sh temporal
set -e
SPLIT=${1:-region}
RUNS=runs/$SPLIT
PY="python -u"
SEEDS="42 43 44 45 46"

echo "=== (2) ALR-drift + naive reference rows  [split=$SPLIT] ==="
# Run as model_type var, exactly as for the paper: with an L = 3 history no VAR
# lag can be estimated, so every sample falls back to the ALR random-walk-with-
# drift forecast (fallback_counts.drift_fallback = all samples) -- this is the
# paper's "ALR-drift" row.  The same run also writes the persistence and
# history-mean climatology rows.
$PY classical_train.py --config config_classical.yaml --model_type var \
    --split_method $SPLIT --output_dir $RUNS/classical

echo "=== (3) label-only neural baselines, 5 seeds  [split=$SPLIT] ==="
for seed in $SEEDS; do
  $PY baseline_train.py --config config_baseline.yaml --arch lstm \
      --split_method $SPLIT --train_seed $seed --output_dir $RUNS/baseline_neural_seed${seed}
  $PY baseline_train.py --config config_baseline.yaml --arch dlinear \
      --split_method $SPLIT --train_seed $seed --output_dir $RUNS/dlinear_seed${seed}
  $PY baseline_train.py --config config_baseline.yaml --arch deepar \
      --split_method $SPLIT --train_seed $seed --output_dir $RUNS/deepar_seed${seed}
  # PatchTST and DUET: RevIN disabled, as in the paper.
  $PY baseline_train.py --config config_baseline.yaml --arch patchtst --patchtst_revin false \
      --split_method $SPLIT --train_seed $seed --output_dir $RUNS/patchtst_norevin_seed${seed}
  $PY baseline_train.py --config config_baseline.yaml --arch duet --duet_revin false \
      --split_method $SPLIT --train_seed $seed --output_dir $RUNS/duet_norevin_seed${seed}
done

echo "=== Chronos-2 zero-shot (deterministic, one run)  [split=$SPLIT] ==="
# needs: pip install "chronos-forecasting>=2.0"  (weights download on first use)
$PY chronos_eval.py --config config_baseline.yaml \
    --split_method $SPLIT --output_dir $RUNS/chronos2_seed42

echo "=== per-horizon table (5-seed mean +- std for the neural rows) ==="
$PY make_paper_table.py --runs_dir $RUNS --split test --model_type var
echo "Done. Tables written to $RUNS/."
