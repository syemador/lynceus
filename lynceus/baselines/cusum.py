"""Two-sided CUSUM per sensor on the residuals of `process_batadal.ResidualModel`.

The residual model is the one LYNCEUS uses: one gradient-boosted regressor per level, flow and
pressure that predicts the reading from every other reading and the hour of day, with its
residual scale from a held-back quarter of the training data. This baseline turns each signed
residual into a standardized residual z = (reading - prediction) / scale and runs Page's
two-sided CUSUM (Page, Biometrika 41, 1954) on it:

    S+(t) = max(0, S+(t-1) + z(t) - k)        S-(t) = max(0, S-(t-1) - z(t) - k)

with the reference value k = 0.5, the value that targets a shift of one residual scale. The
hourly score is the largest of S+ and S- over all sensors, so an alarm on any sensor is an
alarm of the detector, and the threshold is set on held-out normal data the way
redteam/blue.py sets its own (highest score times 1.15). As in Urbina et al. (CCS 2016), whose
test restarts from S = 0 after an alert, a sensor whose statistic exceeds the threshold raises
the alarm for that hour and starts again from zero. Without the restart, one large
residual keeps the statistic above the threshold for as many hours as the excess divided by k,
long after the event that caused it. On held-out normal data no statistic exceeds the threshold,
so the restart does not change the threshold. As redteam/blue.py does, `score` leaves out the
first 12 hours of a frame, and the sums start at zero after them.

Differences from the CUSUM detectors of the ICS literature that a reviewer may notice: Cárdenas
et al. (AsiaCCS 2011) and Urbina et al. (CCS 2016) use a one-sided nonparametric CUSUM on the
absolute residual, S(t) = max(0, S(t-1) + |r(t)| - b), and Cárdenas et al. choose the bias b
and the threshold per sensor. This baseline follows the build plan instead: two-sided on the
signed residual, with one reference value and one threshold for every sensor, because the
standardized residuals share one scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..detect.process_batadal import ResidualModel
from . import after_warmup, held_out_threshold, split_normal

K_REFERENCE = 0.5


@dataclass
class Model:
    residual: ResidualModel
    k: float = K_REFERENCE
    threshold: float = float("nan")


def statistic(z: np.ndarray, k: float = K_REFERENCE, threshold: float = np.inf) -> np.ndarray:
    """Two-sided CUSUM of standardized residuals (hours, or hours x sensors): max(S+, S-).

    Where max(S+, S-) of a sensor exceeds `threshold`, that hour keeps the value and both sums
    of the sensor restart from zero at the next hour."""
    z = np.asarray(z, dtype=float)
    hi = np.zeros(z.shape[1:])
    lo = np.zeros(z.shape[1:])
    out = np.empty_like(z)
    for t in range(len(z)):
        hi = np.maximum(0.0, hi + z[t] - k)
        lo = np.maximum(0.0, lo - z[t] - k)
        out[t] = np.maximum(hi, lo)
        alarm = out[t] > threshold
        hi = np.where(alarm, 0.0, hi)
        lo = np.where(alarm, 0.0, lo)
    return out


def residuals(model: ResidualModel, df: pd.DataFrame) -> pd.DataFrame:
    """Signed residuals of every target of the residual model, in units of its scale."""
    return pd.DataFrame(
        {t: (df[t].to_numpy(dtype=float) - model.models[t].predict(model._X(df, t)))
         / model.sigma[t] for t in model.targets}, index=df.index)


def fit(normal: list[pd.DataFrame], seed: int, holdout: list[pd.DataFrame] | None = None,
        residual_model: ResidualModel | None = None, k: float = K_REFERENCE) -> Model:
    """Fit the residual model on the training frames (or reuse `residual_model`, for instance
    the one redteam/blue.py already fitted on the same weeks), then set the threshold on the
    held-out frames. `seed` seeds the gradient-boosted regressors."""
    train, held = split_normal(normal, holdout)
    if residual_model is None:
        data = pd.concat(train)
        data["label"] = 0
        residual_model = ResidualModel(seed=seed).fit(data)
    model = Model(residual_model, k)  # threshold NaN: no restart while the threshold is set
    model.threshold = held_out_threshold(lambda f: score(model, f), held)
    return model


def score(model: Model, df: pd.DataFrame) -> pd.Series:
    """Largest CUSUM statistic over the sensors, each restarting after it exceeds the model's
    threshold; the sums start at zero after the warm-up hours."""
    return after_warmup(lambda d: _score(model, d), df)


def _score(model: Model, df: pd.DataFrame) -> pd.Series:
    z = residuals(model.residual, df)
    restart = model.threshold if np.isfinite(model.threshold) else np.inf
    return pd.Series(statistic(z.to_numpy(), model.k, restart).max(axis=1), index=df.index)
