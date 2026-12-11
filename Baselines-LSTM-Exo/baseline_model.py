"""
Paper: Experimental Evaluation > Baselines, family (4) "Exogenous-conditioned
variants": LSTM+Exo receives the same AMSR2/ERA5 covariates as
CoMILCast-ST+Exo, through the same two pathways (per-step: concatenated to each
input step; horizon: target-time ERA5 concatenated to the final hidden state).
The config section is still called `weather:`; it is the exogenous covariates.

baseline_model.py  —  Sea Ice Forecast Baseline
=================================================
LSTM temporal model operating on per-region ice-class label sequences.

Two prediction modes (set via config prediction_mode):

  'regression'  : predict 7 continuous proportions (how much of each ice type)
                  Output head → softmax → values in [0,1] that sum to 1
                  Loss: MSE   Metrics: MAE, RMSE, R²

  'multilabel'  : predict presence/absence of each ice type  (0 or 1 per class)
                  Output head → raw logits  (sigmoid applied outside in loss/metrics)
                  Loss: Binary cross-entropy   Metrics: F1, Precision, Recall

Interface:
  forward(x, lengths) → {'pred': (B, NUM_CLASSES)}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 7   # must match baseline_data.py


def _horizon_indices(horizon_use: str, n_context: int,
                     amsr2_dim: int, era5_dim: int) -> list[int]:
    """Which context channels are exposed as target-time (horizon) forcing.
    Mirrors the weather-forcing model's attach_weather_forcing: the context
    layout is `amsr2_dim` AMSR2 channels followed by `era5_dim` ERA5 channels.
      'era5' (default, exogenous forecast) | 'amsr2' | 'all'
    """
    hu = str(horizon_use).lower()
    if hu == 'era5':
        return list(range(amsr2_dim, amsr2_dim + era5_dim))
    if hu == 'amsr2':
        return list(range(0, amsr2_dim))
    if hu == 'all':
        return list(range(n_context))
    raise ValueError(f"horizon_use must be 'era5'|'amsr2'|'all', got '{horizon_use}'")


class LSTMIceForecast(nn.Module):
    """
    Stacked LSTM for sea-ice forecasting, with optional AMSR2/ERA5 weather
    forcing so it can be compared fairly against the CoMILCast-ST+Exo model.

    Architecture:
      1. Linear input projection  (NUM_CLASSES [+ n_context] → embed_dim)
      2. Stacked LSTM             (processes sequence step-by-step)
      3. Output head              (embed_dim [+ n_horizon] → NUM_CLASSES)
         - regression  → softmax activation  (proportions summing to 1)
         - multilabel  → raw logits          (BCE loss handles sigmoid)

    Weather forcing (two pathways, matching the weather-forcing MIL model):
      * per_step : the observed weather context of each input chart is
                   concatenated to that step's label vector before the LSTM —
                   the LSTM sees a weather-forced input sequence.
      * horizon  : the TARGET-time (forecast-gap) weather is concatenated to the
                   final hidden state before the head — conditioning the forecast
                   on the exogenous weather over the prediction gap. `horizon_use`
                   picks the channels (ERA5 by default, as in CoMILCast-ST+Exo).
    Both are no-ops (identical to the plain SAR-only LSTM) when disabled.
    """

    def __init__(
        self,
        num_classes:     int   = NUM_CLASSES,
        embed_dim:       int   = 64,
        num_layers:      int   = 2,
        dropout:         float = 0.1,
        prediction_mode: str   = 'regression',
        n_context:       int   = 0,
        per_step:        bool  = False,
        horizon:         bool  = False,
        horizon_idx:     list[int] | None = None,
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.n_context = int(n_context)
        self.per_step  = bool(per_step) and self.n_context > 0
        self.horizon   = bool(horizon)  and self.n_context > 0
        self.register_buffer(
            'horizon_idx',
            torch.tensor(horizon_idx if horizon_idx else [], dtype=torch.long),
            persistent=False)
        n_horizon = int(self.horizon_idx.numel()) if self.horizon else 0

        in_dim  = num_classes + (self.n_context if self.per_step else 0)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = embed_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim + n_horizon, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor,
                context_hist: torch.Tensor | None = None,
                context_target: torch.Tensor | None = None) -> dict:
        """
        x              : (B, T, NUM_CLASSES)  padded input sequences
        lengths        : (B,)                 actual sequence lengths
        context_hist   : (B, T, n_context)    per-step weather context (or None)
        context_target : (B, n_context)       target-time weather context (or None)

        Returns
        -------
        {'pred': (B, NUM_CLASSES)}
          regression : softmax-activated fractions summing to 1
          multilabel : raw logits (apply sigmoid externally for metrics)
        """
        # ── Per-step forcing: concat observed weather to each input step ──────
        if self.per_step and context_hist is not None:
            x = torch.cat([x, context_hist.to(x.dtype)], dim=-1)

        emb    = self.input_proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)

        h_last = h_n[-1]           # (B, embed_dim)

        # ── Horizon forcing: concat target-time (forecast-gap) weather ────────
        if self.horizon and context_target is not None:
            ctx = context_target.to(h_last.dtype).index_select(-1, self.horizon_idx)
            h_last = torch.cat([h_last, ctx], dim=-1)

        logits = self.head(h_last) # (B, NUM_CLASSES)

        if self.prediction_mode == 'regression':
            # Proportion forecasting: softmax gives a valid simplex
            # (all classes in [0,1] AND summing to 1) — matches the
            # concentration targets, which also sum to 1.
            pred = torch.softmax(logits, dim=-1)
        else:
            pred = logits                  # raw logits for BCE

        return {'pred': pred}


def build_baseline_model(config: dict,
                         label_mode: str = None) -> LSTMIceForecast:
    """
    Build the LSTM model from config.

    label_mode : 'presence'      →  multilabel (BCE loss, logit head)
                 'concentration' →  regression (MSE loss, sigmoid head)

    Weather forcing is read from config['weather'] (flattened) / config['context']:
      context.enabled, context.channels        → n_context
      weather.per_step / weather.horizon        → which pathways are active
      weather.horizon_use ('era5'|'amsr2'|'all')→ which channels feed the horizon
      context.amsr2_dim / context.era5_dim      → channel layout for horizon_use
    """
    embed_dim  = config.get('embed_dim',  64)
    num_layers = config.get('num_layers',  2)
    dropout    = config.get('dropout',   0.1)
    lm         = label_mode or config.get('label_mode', 'presence')
    mode       = 'multilabel' if lm == 'presence' else 'regression'

    # Weather-forcing settings (flattened from the config's context/weather blocks
    # by baseline_train.load_config).
    wx_enabled = bool(config.get('context_enabled', False))
    n_context  = int(config.get('n_context', 0)) if wx_enabled else 0
    per_step   = bool(config.get('weather_per_step', True))  and wx_enabled
    horizon    = bool(config.get('weather_horizon',  True))  and wx_enabled
    amsr2_dim  = int(config.get('context_amsr2_dim', 4))
    era5_dim   = int(config.get('context_era5_dim',  5))
    horizon_use = str(config.get('weather_horizon_use', 'era5'))
    horizon_idx = (_horizon_indices(horizon_use, n_context, amsr2_dim, era5_dim)
                   if horizon else None)

    model = LSTMIceForecast(
        num_classes     = NUM_CLASSES,
        embed_dim       = embed_dim,
        num_layers      = num_layers,
        dropout         = dropout,
        prediction_mode = mode,
        n_context       = n_context,
        per_step        = per_step,
        horizon         = horizon,
        horizon_idx     = horizon_idx,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    wx_str = (f"wx[per_step={model.per_step}, horizon={model.horizon}"
              f"{f'/{horizon_use}({horizon_idx})' if model.horizon else ''}, "
              f"n_context={n_context}]" if wx_enabled else "wx[off]")
    print(f"  Built LSTM+Exo baseline  "
          f"(label_mode={lm}, task={mode}, "
          f"embed_dim={embed_dim}, layers={num_layers}, {wx_str}, "
          f"params={n_params:,})")
    return model