# CoMILCast — Compositional Multiple-Instance Forecasting

Official code for the paper **"Compositional Multiple-Instance Forecasting"**,
accepted at **AAAI 2027** (the 41st AAAI Conference on Artificial Intelligence).

**Samira Alkaee Taleghan**<sup>1</sup>, **Younghyun Koo**<sup>2</sup>,
**Andrew P. Barrett**<sup>2</sup>, **Farnoush Banaei-Kashani**<sup>1</sup>

<sup>1</sup> University of Colorado Denver, Denver, Colorado, USA<br>
<sup>2</sup> National Snow and Ice Data Center (NSIDC), CIRES, University of Colorado Boulder, Boulder, Colorado, USA

Contact: {samira.alkaeetaleghan, farnoush.banaei-kashani}@ucdenver.edu,
{younghyun.koo, andrew.barrett}@colorado.edu

The paper defines C-MIF: forecasting the future class composition of a bag whose
history is a sequence of weakly labelled states. Each state is a set of
instances that carries only a bag-level proportion label. It proposes two models:

- **CoMILCast-CG** (class-gated). This model uses class-specific gated-attention
  MIL pooling of each bag state, then an LSTM over the history.
- **CoMILCast-ST** (spatial and temporal). This model applies factorized
  temporal, row and column attention over instances that keep their identity
  across states. It reads out with the same class-gated pooling as CG.
  **CoMILCast-ST+Exo** is CoMILCast-ST conditioned on exogenous covariates.

The application is operational sea-ice chart forecasting. Each bag is a fixed
Arctic region. Its instances are 64×64 Sentinel-1 SAR patches, and its label is
the 7-class ice-type composition from U.S. National Ice Center charts.

---

## Repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── set_paths.py                  fills ${DATA_ROOT} / ${CKPT_ROOT} into every config
│
├── download_data/                data acquisition (ice charts, Sentinel-1, AMSR2, ERA5 → NetCDF)
├── patch_extraction/             NetCDF scenes → per-polygon 64×64 patch archive
│
├── CoMILCast-CG/                 CoMILCast-CG
│   ├── model.py                  architecture (FlatMILForecastV2)
│   ├── train.py                  training / evaluation entry point
│   ├── data.py                   labels, splits, bag dataset
│   ├── make_all_splits.py        writes the train/val/test splits used by ALL models
│   ├── precompute_features.py    caches the frozen-backbone features used by ALL models
│   ├── config_effv2s_paper.yaml  reference configuration
│   └── configs/                  55 experiment configs (11 cells × 5 seeds)
│
├── CoMILCast-ST/                 CoMILCast-ST
│   ├── model.py                  architecture (FactorizedSpaceTimeForecast)
│   ├── train.py                  training / evaluation entry point
│   ├── data.py                   builds the space-time instance tensor + mask
│   ├── splits.py                 labels and split loading (shared logic)
│   ├── metrics.py                MAE, JSD and the other compositional metrics
│   ├── precompute_context.py     caches AMSR2/ERA5 covariates (only used by ST-Exo)
│   ├── config_paper.yaml
│   └── configs/                  80 experiment configs (16 cells × 5 seeds)
│
├── CoMILCast-ST-Exo/             CoMILCast-ST + exogenous covariates
│   ├── (same files as CoMILCast-ST; model.py adds ExoContextEncoder / ExoConditioning)
│   └── configs/                  85 experiment configs (17 cells × 5 seeds)
│
├── Baselines/                    every label-only baseline row of Tables 1–2
│   ├── baseline_model.py         LSTM, DLinear, PatchTST, DeepAR, DUET
│   ├── baseline_train.py         trains them; also computes persistence + climatology
│   ├── classical_model.py        ALR-drift (and VAR / ARIMA, which fall back to it at L = 3)
│   ├── classical_train.py
│   ├── chronos_eval.py           Chronos-2 zero-shot
│   ├── data.py                   reads the same split JSONs as the CoMILCast models
│   ├── config_baseline.yaml, config_classical.yaml
│   ├── make_paper_table.py       per-horizon table, 5-seed mean ± std
│   └── run_all_baselines.sh      runs every row for one split
│
└── Baselines-LSTM-Exo/           LSTM+Exo (the LSTM given the AMSR2/ERA5 covariates)
    ├── baseline_model.py, baseline_train.py, data.py, config_baseline.yaml
    └── run_lstm_exo.sh
```

## Where each part of the paper is implemented

Every new method in the code has comments that cite the part of the paper it
implements. The model files also anchor each line of the paper's pseudocode with
a `# [Alg. N, line M]` comment, so you can read Algorithms 1 and 2 side by side
with the code.

| Paper | Code |
|---|---|
| Problem Formulation: area-weighted bag label π_t = Σ_m w_{t,m} π_{t,m} | `build_scene_labels` in `CoMILCast-CG/data.py`, `CoMILCast-ST/splits.py` |
| App. A, Eq. (1), Listing 1, Table 2: egg-code cleaning and the 7-class composition | `preprocess_codes`, `_raw_row_to_label`, `ICE_CODE_TO_CLASS` (same files) |
| Experimental Evaluation › Dataset, App. A: 70/15/15 region and temporal splits, split seed 42 | `make_split`, `make_temporal_split` (same files); `CoMILCast-CG/make_all_splits.py` |
| Methodology › CoMILCast-CG; App. C, Algorithm 1 | `CoMILCast-CG/model.py` (`FeatureHead`, `ClassGatedAttention`, `LabelHistoryEncoder`, `PerClassTemporal`, `PerClassHead`, `FlatMILForecastV2`) |
| Frozen backbone e = g_backbone(x) (EfficientNet-V2-S, d_feat = 1280); App. D | `CoMILCast-CG/precompute_features.py` |
| Methodology › CoMILCast-ST; App. C, Algorithm 2 | `CoMILCast-ST/model.py` (`FactorizedBlock`, `AxisAttention`, `LabelSeqEncoder`, `FactorizedSpaceTimeForecast`); instance tensor H and mask M in `CoMILCast-ST/data.py` |
| Methodology › Conditioning on Exogenous Covariates (per-step g_in, horizon FiLM g_hor); Alg. 2 lines 4 and 12 | `CoMILCast-ST-Exo/model.py` (`ExoContextEncoder`, `ExoConditioning`); `precompute_context.py` |
| Training Objective: L_prop = D_KL(π_{t+h} ‖ π̂_{t+h}) | `proportion_loss` (ST `train.py`); proportion branch of `IceForecastLossV2` (CG `train.py`) |
| Evaluation: MAE and JSD | `deterministic_metrics`, `jsd` in `CoMILCast-ST/metrics.py`; the CG metrics in `CoMILCast-CG/train.py` use the same definitions |
| Experimental Evaluation › Baselines, families (1)–(3): persistence, climatology, ALR-drift, LSTM, DeepAR, DLinear, PatchTST, DUET, Chronos-2 | `Baselines/` |
| Baselines, family (4): LSTM+Exo | `Baselines-LSTM-Exo/` |

## Setup

```bash
conda create -n comilcast python=3.10 && conda activate comilcast
pip install -r requirements.txt
```

The tested versions are listed under [Computing infrastructure](#computing-infrastructure).

The baselines need two more packages: `statsmodels` (ALR-drift; tested 0.14.6)
and `chronos-forecasting` (Chronos-2; tested 2.3.1, weights `amazon/chronos-2`
download on first use).

`download_data/` needs more packages for data acquisition (`earthengine-api`,
`asf_search`, `cdsapi`, `rasterio`, `geopandas`, `netCDF4`, `xarray`). It also
needs credentials for Google Earth Engine, NASA Earthdata and the Copernicus
Climate Data Store.

### Paths

All configs use placeholders instead of absolute paths:

| Placeholder | Points at |
|---|---|
| `${DATA_ROOT}/Ice_chart` | downloaded ice-chart archives (`download_data`, `chart_dir`) |
| `${DATA_ROOT}/Supplement` | supplementary chart metadata (`download_data`, `supp_dir`) |
| `${DATA_ROOT}/TS` | the per-region NetCDF time series written by `download_data` (`times_dir`) |
| `${DATA_ROOT}/time_series` | the ice-chart time series consumed by the models (`base_dir`) |
| `${DATA_ROOT}/patch_extraction/outputs/patches_64_multimodal_downsample_1` | the 64×64 patch archive written by `patch_extraction/` |
| `${CKPT_ROOT}/results_patch_classifier_sar/efficientnet_v2_s/encoder.pth` | the frozen EfficientNet-V2-S SAR patch-classifier encoder (the backbone) |

YAML does not expand shell variables, so fill in the placeholders once:

```bash
python set_paths.py --data-root /my/data --ckpt-root /my/checkpoints
```

`python set_paths.py --list` shows which placeholders are still unresolved.
`--dry-run` previews the rewrite without changing anything.

## Data

### 1. Acquire

Run the notebooks in `download_data/` in order. They all read
`download_data/config.yaml`, which fixes the agency, projection, pixel size,
region radius and date range.

1. `DATA01_Download_chart.ipynb` fetches the operational NIC ice charts.
2. `DATA02_Download_data.ipynb` fetches, for each chart, the co-located
   Sentinel-1 EW GRD scene and the AMSR2 and ERA5 fields. It reprojects
   everything to EPSG:3413 and writes one NetCDF per scene.
   `DATA02_Download_data.py` is the same pipeline as a plain Python script.
3. `DATA03_Compare_chart.ipynb` runs the cross-agency chart comparison and
   consistency checks.

### 2. Extract patches

```bash
cd patch_extraction && python patch_extraction.py --config config.yaml
```

The script tiles each scene into non-overlapping 64×64 patches on a fixed grid.
A patch is kept only if at least 60% of its pixels are valid, and it is
assigned to the polygon that covers most of its pixels. For each polygon the
script writes `patches.npy`, `positions.npy`, `label.json` (the raw egg code),
`metadata.json`, scene aggregates and channel statistics.

## Running an experiment

### Step 0: shared artifacts (once, for all three models)

`CoMILCast-CG/` writes both the splits and the frozen backbone features. The
two ST folders only read them, so every model trains on identical partitions
and features.

```bash
cd CoMILCast-CG
python make_all_splits.py
python precompute_features.py --config config_effv2s_paper.yaml
```

CoMILCast-ST-Exo also needs its covariate cache. Run this once per
history/horizon combination, not once per seed:

```bash
cd CoMILCast-ST-Exo
python precompute_context.py --config configs/abl_temporal_hist3_hor5_seed42_exo.yaml
```

### Step 1: train and evaluate

```bash
cd CoMILCast-CG     && python train.py --config configs/seedhor_temporal_hist3_hor5_seed42.yaml
cd CoMILCast-ST     && python train.py --config configs/abl_temporal_hist3_hor5_seed42.yaml
cd CoMILCast-ST-Exo && python train.py --config configs/abl_temporal_hist3_hor5_seed42_exo.yaml
```

Each run writes `runs/<name>/` containing `config.yaml`, `best_model.pt`,
`results.json` and the training log. Test metrics come from the checkpoint with
the lowest validation MAE. Each table cell in the paper is the mean ± standard
deviation of the five `seed42`–`seed46` runs of that cell.

### Config naming

- `hist<L>_hor<h>`: history length L and forecast horizon h, both counted in
  charts (about 12 days each).
- `region` / `temporal`: the split protocol.
- `seed<S>`: seeds 42–46 make up the five-seed families. The split seed is
  always 42.
- `abl_*`: in the two ST folders this prefix is historical. It marks the α = 0
  (no reconstruction loss) runs, which are exactly the runs the paper reports,
  main-table cells included.
- `main_temporal`: h = 1, L = 3.
- `_exo`: the exogenous-covariate runs. `exoabl_*` are the ablations of the
  conditioning pathway and source.

### Baselines

The baselines read the same split JSONs (Step 0) and use each split's baked
target, so every row is scored on exactly the same samples as the CoMILCast
models. They default to horizons 1–8, which covers Tables 1 and 2.

```bash
cd Baselines          && ./run_all_baselines.sh region && ./run_all_baselines.sh temporal
cd Baselines-LSTM-Exo && ./run_lstm_exo.sh region      && ./run_lstm_exo.sh temporal
```

`run_all_baselines.sh` trains LSTM, DLinear, PatchTST, DeepAR and DUET over
five seeds, runs Chronos-2 once (it is deterministic), and runs the classical
script for ALR-drift, persistence and climatology. It then writes the
per-horizon table to `runs/<split>/`. PatchTST and DUET run with
`--patchtst_revin false` / `--duet_revin false`, as in the paper. The configs
keep `revin: true`, so pass those flags if you run either model by hand.

### Paper tables and the configs that produce them

| Paper result | CoMILCast-CG | CoMILCast-ST | CoMILCast-ST+Exo |
|---|---|---|---|
| Table 1 (L=3, h∈{3,5,7}, both splits) | `seedhor_{region,temporal}_hist3_hor{3,5,7}` | `abl_{region,temporal}_hist3_hor{3,5,7}` | `abl_{region,temporal}_hist3_hor{3,5,7}_exo` |
| Table 2 (temporal horizon sweep, h = 1…8) | `main_temporal` (h=1), `seedhor_temporal_hist3_hor{2..8}` | `abl_temporal_hist3_hor{1..8}` | `abl_main_temporal` (h=1), `abl_temporal_hist3_hor{2..8}` |
| Table 3, attention ablation | — | `abl_arch_divided_temporal_hist3_hor5` | — |
| Table 3, exogenous ablations | — | — | `abl_exoabl_{pathway_horizon,pathway_perstep,source_era5}_temporal_hist3_hor5` |
| App. E, Table 9 (per-class MAE) | the Table 1 temporal runs (`per_class_mae` in `results.json`) | same | same |
| App. F, Table 10 (history length, h = 3) | not included | `abl_temporal_hist{1,2,3,4,5}_hor3` | `abl_temporal_hist{1,2,3,4}_hor3` |
| Tables 1–2, baseline rows | `Baselines/run_all_baselines.sh` (persistence, climatology, ALR-drift, LSTM, DLinear, PatchTST, DeepAR, DUET, Chronos-2); `Baselines-LSTM-Exo/run_lstm_exo.sh` (LSTM+Exo) | | |

## Computing infrastructure

The experiments in the paper ran on one workstation (Supplementary App. B):

| | |
|---|---|
| GPU | 2 × NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB each (each run uses one GPU) |
| GPU driver / CUDA / cuDNN | 595.71.05 / 12.8 / 9.10 |
| CPU | 2 × Intel Xeon Silver 4310 @ 2.10 GHz (24 physical cores, 48 threads) |
| System memory | 384 GB |
| OS | Ubuntu 25.10, Linux kernel 6.17 |
| Python | 3.10.19 |
| Libraries | PyTorch 2.9.1 (+cu128), torchvision 0.24.1, NumPy 2.2.6, SciPy 1.15.3, PyYAML 6.0.3, tqdm 4.67.1, Matplotlib 3.10.8 |

Cost per run (App. B, Table 7; L = 3, frozen EfficientNet-V2-S features cached):

| Model | Trainable params | Epoch (median) | GPU memory | Host RAM |
|---|---|---|---|---|
| CoMILCast-CG | 2.03 M | ~16 min | 2.7 GB | 15.5 GB |
| CoMILCast-ST | 2.48 M | ~12 min | 3.4 GB | 7.0 GB |
| CoMILCast-ST+Exo | 2.50 M | ~12 min | 3.4 GB | 7.7 GB |
| LSTM / LSTM+Exo (label-only baselines) | 0.28 M | ~6 s | 0.8 GB | 1.3 GB |

A full run (at most 100 epochs, with early stopping) takes about 7–12 hours.
Loading the cached features dominates the time, not GPU compute. GPU memory is
the peak per-process `nvidia-smi` usage. Host RAM is the peak proportional set
size (PSS), summed over the trainer and its 8 DataLoader workers. You can check
the parameter counts without any data by building the models from their configs.

## Hyperparameters

### Final settings (App. B, Table 5)

The shipped configs contain exactly these values.

**Shared by all models**

| | |
|---|---|
| Instance (patch) encoder | EfficientNet-V2-S, frozen, features cached; d_feat = 1280 |
| Patch size / stride | 64 × 64 / 64 (no overlap); keep a patch if ≥ 60% of its pixels are valid |
| Embedding dim D | 128 |
| Optimizer | AdamW, weight decay 1e-4 |
| Epochs / early-stopping patience | at most 100 / 20, monitoring validation MAE |
| Precision | fp16 mixed precision |
| Loss | KL(π_{t+h} ‖ π̂_{t+h}) only |
| History L / horizon h | 3 / per experiment (h ∈ {1,…,8}) |
| Data-hole guard | drop a sample if its target is more than 1.5 × 12 × h days after the last input chart (`make_all_splits.py`) |
| Splits | 70/15/15 region (25/6/6 regions) and temporal (by target date), split seed 42 |
| Training seeds | 42, 43, 44, 45, 46 |

**CoMILCast-CG**

| | |
|---|---|
| Adapter g_θ | 2-layer MLP, hidden 512, dropout 0.1 |
| Pooling | class-gated attention over all instances of the state, attention hidden 128 |
| Label history | MLP 7 → 64 → K·D, then LayerNorm, added to the per-class embeddings |
| Temporal model | 2-layer LSTM shared across classes, dropout 0.1 |
| Learning rate | 1e-3, cosine decay to 1e-6 |
| Batch size | 8 |

**CoMILCast-ST**

| | |
|---|---|
| Input projection | Linear → LayerNorm → GELU, 1280 → 128 |
| Transformer | factorized temporal → row → column attention, 3 layers, 4 heads, dropout 0.1 |
| Temporal positions | sinusoidal on nominal state times (12-day spacing); real time gaps not used |
| Readout | class-gated attention over the observed last-state instances, hidden 128 |
| Label history | GRU, hidden 128, added to every last-state instance |
| Reconstruction loss weight α | 0 |
| Learning rate | 5e-4, constant |
| Batch size | 2 × gradient accumulation 4 (effective 8) |

**Label-only LSTM baseline** (Table 5): 2-layer LSTM, hidden 128, learning rate
1e-3, batch 8, KL loss. The other baselines use the settings in
`Baselines/config_baseline.yaml` (for example DLinear kernel 3; PatchTST
patch 2, stride 1, d_model 64, 4 heads; DUET 4 experts, top-2, d_model 64; DeepAR
Dirichlet head, boundary ε = 1e-3). Persistence, climatology, ALR-drift and
Chronos-2 have no trained parameters.

**CoMILCast-ST+Exo** (in addition to CoMILCast-ST)

| | |
|---|---|
| Covariates c_τ | 9 per state: 4 AMSR2 brightness temperatures (18.7/36.5 GHz, H/V) + 5 ERA5 (10 m u/v wind, 2 m temperature, total-column water vapour, total-column cloud liquid water), averaged over the region |
| Per-step conditioning g_in | MLP, hidden 64; output added to every instance of the state |
| Horizon conditioning g_hor | FiLM from the target-time ERA5 channels, hidden 64 |
| Initialisation | both branches start at zero, so at initialisation the model equals CoMILCast-ST |

### Search ranges and selection criterion

**Optimisation hyperparameters (CoMILCast-ST, App. B, Table 6).** We varied five
hyperparameters one at a time around the default configuration: temporal split,
L = 3, h = 5, seed 42. That is 10 non-default runs in total. Selection used
**validation MAE**. Test MAE is reported for transparency and was not used.

| Hyperparameter | Values tried (default in bold) | Val MAE | Test MAE |
|---|---|---|---|
| Learning rate | 2e-4 / **5e-4** / 1e-3 | .0544 / **.0540** / .0572 | .0579 / **.0573** / .0596 |
| Weight decay | 0 / **1e-4** / 1e-3 | .0551 / **.0540** / .0543 | .0584 / **.0573** / .0567 |
| Dropout | 0.0 / **0.1** / 0.3 | .0543 / **.0540** / .0568 | .0587 / **.0573** / .0632 |
| Embedding dim D | 64 / **128** / 256 | .0565 / **.0540** / .0537 | .0631 / **.0573** / .0638 |
| Transformer layers | 2 / **3** / 4 | .0553 / **.0540** / .0538 | .0608 / **.0573** / .0632 |

Across the ten settings, validation MAE varies by only 0.0035. The three best
settings are within 0.0003 of each other, which is less than the variation
between seeds. D = 256 and four layers have slightly lower validation MAE, but
they are among the worst on test. The defaults were kept.

The paper reports this sweep for CoMILCast-ST. CoMILCast-CG uses the defaults
in Table 5.

**Design choices** (each studied with the five training seeds unless noted):

| Choice | Values tried | Criterion / outcome | Paper |
|---|---|---|---|
| History length L | 1, 2, 3, 4, 5 (at h = 3) | No length is best for every model. L = 3 was chosen as a mid-range setting that balances context against sequence length and compute. | App. F, Table 10 |
| Forecast horizon h | 1 … 8 | Not tuned. All horizons are reported. | Table 2 |
| SAR backbone | EfficientNet-V2-S, ResNet-18, Swin-T, MAE (SAR) | Forecasting MAE/JSD of CoMILCast-CG on the region split (L = 3, h = 1, seed 42). EfficientNet-V2-S was best on both metrics. | App. D, Table 8 |
| CG loss | KL, Aitchison, Dirichlet, ordinal | KL gives the best trade-off. | Table 3 |
| CG pooling | gated attention, mean+std, NetVLAD | Differences ≤ .0013 MAE. Gated attention kept. | Table 3 |
| ST attention | factorized temporal–row–column, divided, spatial-only, temporal-only | The factorized design is the best accuracy for its cost. | Table 3 |
| ST+Exo conditioning | per-step + horizon, horizon only, per-step only, ERA5-only source | Per-step + horizon kept. | Table 3 |
| Sparse-output threshold ε | ε swept on validation (App. G, Figure 1) | Chosen so the predicted support matches the validation mean of 2.55 classes: ε = 0.025 (CG), 0.03 (ST). Applied after training. | Table 4, App. G |

## Not included in this repository

- **Backbone training code.** `encoder.pth`, the EfficientNet-V2-S SAR patch
  classifier, is an input artifact.
- **Configs for some ablations and sweeps:** the CG loss and pooling ablations,
  ST spatial-only/temporal-only attention, the CG history-length sweep, the
  SAR-backbone study, the sparse-output threshold evaluation and entmax runs
  (Table 4), and the hyperparameter sweep runs.
- **Analysis and plotting scripts**, plus the scripts that aggregate seeds.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{alkaeetaleghan2027comilcast,
  title     = {Compositional Multiple-Instance Forecasting},
  author    = {Alkaee Taleghan, Samira and Koo, Younghyun and Barrett, Andrew P. and Banaei-Kashani, Farnoush},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the MIT License (see `LICENSE`).

The data sources have their own terms. Sentinel-1 data is from the Copernicus
programme. ERA5 is from the Copernicus Climate Change Service. AMSR2 is from
JAXA. The ice charts are from the U.S. National Ice Center.
