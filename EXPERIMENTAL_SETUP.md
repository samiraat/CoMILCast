# Experimental setup

Computing infrastructure, final hyperparameters, and the values tried during
development for the models in "Compositional Multiple-Instance Forecasting"
(AAAI 2027). See the [README](README.md) for how to run the code and
[PAPER_TABLES.md](PAPER_TABLES.md) for the configs behind each table.

## Computing infrastructure

The experiments in the paper ran on one workstation:

| | |
|---|---|
| GPU | 2 × NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB each (each run uses one GPU) |
| GPU driver / CUDA / cuDNN | 595.71.05 / 12.8 / 9.10 |
| CPU | 2 × Intel Xeon Silver 4310 @ 2.10 GHz (24 physical cores, 48 threads) |
| System memory | 384 GB |
| OS | Ubuntu 25.10, Linux kernel 6.17 |
| Python | 3.10.19 |
| Libraries | PyTorch 2.9.1 (+cu128), torchvision 0.24.1, NumPy 2.2.6, SciPy 1.15.3, PyYAML 6.0.3, tqdm 4.67.1, Matplotlib 3.10.8 |

Cost per run (L = 3, frozen EfficientNet-V2-S features cached):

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

### Final settings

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

**Label-only LSTM baseline**: 2-layer LSTM, hidden 128, learning rate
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

**Optimisation hyperparameters (CoMILCast-ST).** We varied five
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
listed above.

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
