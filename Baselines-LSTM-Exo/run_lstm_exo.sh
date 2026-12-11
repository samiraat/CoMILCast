#!/usr/bin/env bash
# run_lstm_exo.sh — the LSTM+Exo row of the paper (Table 1 and Table 2).
#
# Paper: Experimental Evaluation > Baselines, family (4).  The label-only LSTM
# of ../Baselines given the SAME AMSR2/ERA5 covariates as CoMILCast-ST+Exo,
# through the same two pathways:
#   per_step : each input chart's 9-d covariate vector is concatenated to that
#              step's composition before the LSTM;
#   horizon  : the target-time ERA5 vector is concatenated to the final hidden
#              state before the head.
# Everything else (splits, history, horizons, width, loss, seeds) is identical
# to the LSTM row, so LSTM vs LSTM+Exo isolates the covariates.
#
# Needs the covariate cache:  cd ../CoMILCast-ST-Exo && python precompute_context.py --config <cfg>
# Usage:  ./run_lstm_exo.sh region  |  ./run_lstm_exo.sh temporal
set -e
SPLIT=${1:-region}
RUNS=runs/$SPLIT
for seed in 42 43 44 45 46; do
  python -u baseline_train.py --config config_baseline.yaml \
      --split_method $SPLIT --train_seed $seed \
      --output_dir $RUNS/baseline_neural_seed${seed}
done

# Per-horizon table (5-seed mean +- std).  The table script needs the reference
# run (persistence / climatology / ALR-drift are covariate-free, so they come
# from ../Baselines); in this table the row labelled "LSTM" is LSTM+Exo.
HERE=$(pwd)
(cd ../Baselines && python -u classical_train.py --config config_classical.yaml \
    --model_type var --split_method $SPLIT --output_dir "$HERE/$RUNS/classical")
python -u ../Baselines/make_paper_table.py --runs_dir $RUNS --split test --model_type var
echo "Done. Tables written to $RUNS/."
