# Paper tables and the configs that produce them

This file maps each result in the paper to the experiment configs (or scripts)
that produce it. Config names are relative to each model's `configs/` folder;
`{a,b}` expands to one config per value, and every cell is run for the five
training seeds `seed42`–`seed46` (the paper reports mean ± std). See
[Config naming](README.md#config-naming) in the README for what each part of a
name means.

## CoMILCast models

| Paper result | CoMILCast-CG | CoMILCast-ST | CoMILCast-ST+Exo |
|---|---|---|---|
| Table 1 (L = 3, h ∈ {3, 5, 7}, both splits) | `seedhor_{region,temporal}_hist3_hor{3,5,7}` | `abl_{region,temporal}_hist3_hor{3,5,7}` | `abl_{region,temporal}_hist3_hor{3,5,7}_exo` |
| Table 2 (temporal horizon sweep, h = 1…8) | `main_temporal` (h = 1), `seedhor_temporal_hist3_hor{2..8}` | `abl_temporal_hist3_hor{1..8}` | `abl_main_temporal` (h = 1), `abl_temporal_hist3_hor{2..8}` |
| Table 3, attention ablation | — | `abl_arch_divided_temporal_hist3_hor5` | — |
| Table 3, exogenous ablations | — | — | `abl_exoabl_{pathway_horizon,pathway_perstep,source_era5}_temporal_hist3_hor5` |
| App. E, Table 9 (per-class MAE) | the Table 1 temporal runs (`per_class_mae` in `results.json`) | same | same |
| App. F, Table 10 (history length, h = 3) | — | `abl_temporal_hist{1,2,3,4,5}_hor3` | `abl_temporal_hist{1,2,3,4}_hor3` |

## Baselines (Tables 1 and 2)

| Rows | Script |
|---|---|
| Persistence, Climatology, ALR-drift, LSTM, DLinear, PatchTST, DeepAR, DUET, Chronos-2 | `Baselines/run_all_baselines.sh <split>` |
| LSTM+Exo | `Baselines-LSTM-Exo/run_lstm_exo.sh <split>` |

Both scripts run every horizon h = 1…8, so a single run per split
(`region`, `temporal`) covers Tables 1 and 2.
