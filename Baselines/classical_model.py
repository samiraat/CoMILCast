"""
Paper: Experimental Evaluation > Baselines, family (2) "Classical compositional
forecasting": ALR-drift extrapolates linear drift in additive-log-ratio
coordinates (Aitchison 1986).  VAR / ARIMA are implemented too, but with an
L = 3 history no lag can be estimated, so they fall back to the same drift
forecast (see fallback_counts) — the reason the paper reports ALR-drift only.

classical_model.py  —  Classical Compositional Forecasting Family
==================================================================
Non-neural, statistics-based forecasters that operate on the same
per-sample input windows as baseline_compositional_TS, but model the
*composition* directly through the Aitchison (log-ratio) geometry of the
simplex.

Pipeline for every forecast
---------------------------
  composition window  z_1 … z_T   (each a 7-vector on the simplex)
        │  zero-replacement (multiplicative, keeps it on the simplex)
        ▼
  ALR transform  y_t = log(z_t[i] / z_t[ref])   for i ≠ ref  →  R^6
        │  fit a classical time-series model on y_1 … y_T
        │  forecast h steps ahead in ALR space
        ▼
  ŷ_{T+h} ∈ R^6
        │  inverse-ALR (softmax with the reference logit pinned to 0)
        ▼
  ẑ_{T+h} ∈ Δ^6   (7-vector, non-negative, sums to 1)

Members of the family  (config classical.model_type)
-----------------------------------------------------
  'var'    : Vector AutoRegression  (statsmodels VAR) on the multivariate
             ALR series — captures cross-class dynamics (e.g. young-ice
             melting into water) in one joint model.
  'arima'  : per-ALR-component ARIMA(p,d,q)  (statsmodels ARIMA) — each
             log-ratio coordinate is an independent univariate ARIMA.
  'drift'  : deterministic linear (Theil-style) drift extrapolation in
             ALR space — the classical "random-walk-with-drift" forecast.
  'persistence' : last ALR vector repeated (≡ simplex persistence) — the
             degenerate member, useful as a sanity reference.

Short-window robustness
-----------------------
The input windows are short (history_len is typically 3).  A full
6-dimensional VAR/ARIMA is over-parameterised at T=3, so each forecaster
adaptively lowers its order to what the window can support and, on any
numerical failure (singular design, non-convergence, non-finite output),
falls back down a ladder:  requested model → lower order → ALR drift →
ALR persistence.  Every fall-back is counted so a run reports how often
the heavyweight model was actually estimable.

Interface
---------
  model = build_classical_model(config)
  pred  = model.predict(window)        # window: (T, 7) float; pred: (7,)
  model.fallback_counts                 # dict[str,int] diagnostics
"""

from __future__ import annotations
import warnings
import numpy as np

NUM_CLASSES = 7
WATER_CLASS = 6   # water is the most reliably-present component → default ALR reference


# ─────────────────────────────────────────────────────────────
# Aitchison / log-ratio geometry
# ─────────────────────────────────────────────────────────────

def multiplicative_replacement(Z: np.ndarray, delta: float = 1e-4) -> np.ndarray:
    """
    Replace zeros in compositional rows with a small value `delta` and
    down-scale the non-zeros so each row stays on the simplex.

    Z : (T, D) non-negative rows (each ≈ sums to 1, but renormalised here).
    Returns a strictly-positive (T, D) composition.
    """
    Z = np.asarray(Z, dtype=np.float64)
    Z = np.clip(Z, 0.0, None)
    # Renormalise defensively (windows already sum to 1, but be safe).
    rs = Z.sum(axis=1, keepdims=True)
    Z = np.where(rs > 0, Z / np.clip(rs, 1e-12, None), 1.0 / Z.shape[1])

    out = Z.copy()
    for t in range(Z.shape[0]):
        row = Z[t]
        zero = row <= 0
        n_zero = int(zero.sum())
        if n_zero == 0:
            continue
        # add delta to zeros, remove the mass proportionally from non-zeros
        row = row.copy()
        row[zero] = delta
        nonzero_mass = 1.0 - n_zero * delta
        if nonzero_mass <= 0:           # all-but-one zero → uniform tiny floor
            row[~zero] = delta
        else:
            row[~zero] = row[~zero] * nonzero_mass
        out[t] = row / row.sum()
    return out


def alr(Z: np.ndarray, ref: int = WATER_CLASS, delta: float = 1e-4) -> np.ndarray:
    """Additive log-ratio.  (T, D) composition → (T, D-1) real coordinates."""
    Zp = multiplicative_replacement(Z, delta=delta)
    logZ = np.log(Zp)
    log_ref = logZ[:, ref:ref + 1]
    keep = [i for i in range(Z.shape[1]) if i != ref]
    return logZ[:, keep] - log_ref          # (T, D-1)


def alr_inv(y: np.ndarray, ref: int = WATER_CLASS, D: int = NUM_CLASSES) -> np.ndarray:
    """
    Inverse ALR.  y is (D-1,) — the reference logit is pinned to 0, so this
    is a numerically-stable softmax over the full D-vector.
    """
    keep = [i for i in range(D) if i != ref]
    logits = np.zeros(D, dtype=np.float64)
    logits[keep] = y
    logits = logits - logits.max()          # stabilise
    e = np.exp(logits)
    z = e / e.sum()
    return z.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Classical forecasters on the ALR series
# ─────────────────────────────────────────────────────────────

class ClassicalCompositionalForecaster:
    """
    Per-sample classical forecaster.  No global training: each call to
    predict() fits a fresh model on that sample's ALR-transformed input
    window and forecasts `horizon` steps ahead — exactly mirroring how the
    baseline consumes one window at a time.
    """

    def __init__(
        self,
        model_type:   str   = 'var',
        horizon:      int   = 1,
        ref:          int   = WATER_CLASS,
        delta:        float = 1e-4,
        var_order:    int   = 1,
        arima_order:  tuple = (1, 0, 0),
        trend:        str   = 'c',     # VAR/drift trend: 'c'=const, 'n'=none, 'ct'
        num_classes:  int   = NUM_CLASSES,
    ):
        self.model_type  = str(model_type).lower()
        self.horizon     = max(int(horizon), 1)
        self.ref         = int(ref)
        self.delta       = float(delta)
        self.var_order   = max(int(var_order), 1)
        self.arima_order = tuple(arima_order)
        self.trend       = trend
        self.D           = int(num_classes)
        self.fallback_counts = {
            'requested': 0, 'order_reduced': 0,
            'drift_fallback': 0, 'persistence_fallback': 0, 'ok': 0,
        }
        if self.model_type not in ('var', 'arima', 'drift', 'persistence'):
            raise ValueError(f"unknown classical model_type '{model_type}'")

    # -- public API ------------------------------------------------------
    def predict(self, window: np.ndarray) -> np.ndarray:
        """
        window : (T, D) composition rows (most recent last).
        Returns a (D,) composition forecast `horizon` steps after the window.
        """
        window = np.asarray(window, dtype=np.float64)
        if window.ndim != 2 or window.shape[1] != self.D:
            raise ValueError(f"window must be (T, {self.D}), got {window.shape}")
        T = window.shape[0]
        if T == 0:
            out = np.zeros(self.D, np.float32); out[self.ref] = 1.0; return out

        Y = alr(window, ref=self.ref, delta=self.delta)   # (T, D-1)
        self.fallback_counts['requested'] += 1

        if self.model_type == 'persistence' or T == 1:
            y_hat = Y[-1]
            self.fallback_counts['ok' if self.model_type == 'persistence'
                                 else 'persistence_fallback'] += 1
        elif self.model_type == 'drift':
            y_hat = self._drift_forecast(Y)
            self.fallback_counts['ok'] += 1
        elif self.model_type == 'var':
            y_hat = self._var_forecast(Y)
        else:  # arima
            y_hat = self._arima_forecast(Y)

        if not np.all(np.isfinite(y_hat)):
            y_hat = Y[-1]
            self.fallback_counts['persistence_fallback'] += 1
        return alr_inv(y_hat, ref=self.ref, D=self.D)

    # -- ladder members --------------------------------------------------
    def _drift_forecast(self, Y: np.ndarray) -> np.ndarray:
        """Random-walk-with-drift: last value + horizon · mean per-step change."""
        T = Y.shape[0]
        if T < 2:
            return Y[-1]
        step = (Y[-1] - Y[0]) / (T - 1)          # average ALR velocity
        return Y[-1] + self.horizon * step

    def _var_forecast(self, Y: np.ndarray) -> np.ndarray:
        """statsmodels VAR with adaptive lag + drift/persistence fall-back."""
        from statsmodels.tsa.api import VAR
        T, k = Y.shape
        # VAR(p) needs more observations than free parameters: T - p > k*p + const
        max_p = self.var_order
        feasible_p = max_p
        while feasible_p >= 1 and (T - feasible_p) <= (k * feasible_p + 1):
            feasible_p -= 1
        if feasible_p < 1:
            # window too short to estimate any lag → drift
            self.fallback_counts['drift_fallback'] += 1
            return self._drift_forecast(Y)
        if feasible_p < max_p:
            self.fallback_counts['order_reduced'] += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = VAR(Y).fit(maxlags=feasible_p, trend=self.trend, verbose=False)
                fc = res.forecast(Y[-res.k_ar:], steps=self.horizon)
            y_hat = fc[-1]
            if not np.all(np.isfinite(y_hat)):
                raise ValueError('non-finite VAR forecast')
            self.fallback_counts['ok'] += 1
            return y_hat
        except Exception:
            self.fallback_counts['drift_fallback'] += 1
            return self._drift_forecast(Y)

    def _arima_forecast(self, Y: np.ndarray) -> np.ndarray:
        """Independent ARIMA(p,d,q) per ALR coordinate, with fall-back."""
        from statsmodels.tsa.arima.model import ARIMA
        T, k = Y.shape
        p, d, q = self.arima_order
        # Need at least p+d+q+2 points for a meaningful fit; otherwise drift.
        if T < (p + d + q + 2):
            self.fallback_counts['drift_fallback'] += 1
            return self._drift_forecast(Y)
        y_hat = np.empty(k, dtype=np.float64)
        any_fail = False
        for j in range(k):
            series = Y[:, j]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    res = ARIMA(series, order=self.arima_order,
                                trend='t' if d == 0 else None,
                                enforce_stationarity=False,
                                enforce_invertibility=False).fit()
                    f = res.forecast(steps=self.horizon)
                val = float(np.asarray(f)[-1])
                if not np.isfinite(val):
                    raise ValueError('non-finite ARIMA forecast')
                y_hat[j] = val
            except Exception:
                any_fail = True
                # per-coordinate drift fall-back
                if T >= 2:
                    y_hat[j] = series[-1] + self.horizon * (series[-1] - series[0]) / (T - 1)
                else:
                    y_hat[j] = series[-1]
        self.fallback_counts['drift_fallback' if any_fail else 'ok'] += 1
        return y_hat


def build_classical_model(config: dict, horizon: int = 1) -> ClassicalCompositionalForecaster:
    """Construct the forecaster from a flattened config dict."""
    model = ClassicalCompositionalForecaster(
        model_type  = config.get('model_type', 'var'),
        horizon     = horizon,
        ref         = config.get('alr_ref', WATER_CLASS),
        delta       = config.get('zero_delta', 1e-4),
        var_order   = config.get('var_order', 1),
        arima_order = tuple(config.get('arima_order', (1, 0, 0))),
        trend       = config.get('trend', 'c'),
    )
    print(f"  Built classical forecaster  "
          f"(model_type={model.model_type}, horizon={horizon}, "
          f"ALR ref=class {model.ref}, "
          + (f"var_order={model.var_order}" if model.model_type == 'var'
             else f"arima_order={model.arima_order}" if model.model_type == 'arima'
             else "deterministic")
          + ")")
    return model
