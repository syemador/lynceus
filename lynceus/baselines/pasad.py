"""PASAD, the process-aware stealthy-attack detector of Aoudi, Iturbe and Almgren ("Truth Will
Out: Departure-Based Process-Level Detection of Stealthy Attacks on Control Systems", CCS 2018).

Reimplemented from `Matlab code/pasad.m` of github.com/mikeliturbe/pasad at commit
82a2b41045266c3b2994997799201239c556842f. One monitor per sensor:

1. Training. The lagged vectors of length L (the last L readings) form the columns of the
   L x K trajectory (Hankel) matrix X. Its singular value decomposition gives the signal
   subspace: the first r left singular vectors U, r being the statistical dimension. The
   monitor keeps the projected centroid U'c of the training vectors (c, the mean column of X)
   and the weights sqrt(s_i / sum(s_1..s_r)) of pasad.m, s_i being the singular values.
2. Detection. For each new reading, the departure score of the lagged vector x that ends there
   is the weighted squared distance between U'c and U'x in the signal subspace, exactly as in
   pasad.m: d = sum_i w_i^2 (U'c - U'x)_i^2.
3. Alarm. The paper sets a monitor's threshold to the largest departure score that normal data
   reach, over the training vectors and a validation stretch of normal readings (as EPASAD,
   arXiv 2204.04154, restates PASAD's rule). This module divides each monitor's score by the
   largest departure of its training vectors, and the detector's hourly score is the largest
   normalized departure over all monitors. `published_flags` applies the paper's rule, with the
   held-out frames as the validation stretch: an hour is flagged when any monitor exceeds
   `Monitor.theta_paper`.

Differences from the paper that a reviewer may notice:

- Threshold: `Model.threshold` is set the way redteam/blue.py sets its own, the highest hourly
  score on held-out normal data times 1.15, one threshold for the largest normalized departure
  over all monitors, as the build plan requires for every baseline. The paper's rule keeps one
  threshold per monitor without a margin (`published_flags`); `baselines.batadal_benchmark`
  reports both.
- Warm-up: as redteam/blue.py does, `score` leaves out the first 12 hours of a frame, so the
  first score comes 12 + L - 1 hours into it.
- Statistical dimension: the paper reads r off the scree plot by eye. `statistical_dimension`
  automates that reading: it takes the elbow of the scree plot of pasad.m (singular values from
  the second on) as the point farthest below the chord joining the plot's first and last
  points, and r counts the singular values before that point.
- Lag: L = 24 hours. The paper sets L to half the training length (for instance N = 10000 and
  L = 5000 in its parameter table), but a case of the LYNCEUS sets lasts 168 hours and a
  monitor scores nothing before it has seen L readings, so L must stay well below a week; one
  day spans the demand cycle of the water network.
- Training series: the paper trains on the first N readings of one run. With several normal
  frames (the simulated weeks are separate runs), the trajectory matrix holds the lagged
  vectors of every frame, and no vector spans two frames.
- Sensors: one monitor per level, flow and pressure reading (columns L_, F_, P_ and any other
  reading that is not an actuator state). Actuator state columns (S_) are switching commands,
  not process measurements, and readings that are constant in training have no subspace, so
  neither gets a monitor.

PASAD needs no random draws; `seed` is accepted for the common interface and not used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import after_warmup, held_out_threshold, split_normal

LAG = 24


@dataclass
class Monitor:
    sensor: str
    lag: int
    r: int
    U: np.ndarray          # lag x r basis of the signal subspace
    utc: np.ndarray        # projected centroid of the training lagged vectors
    weights: np.ndarray    # sqrt(s_i / sum s_1..s_r), as nev in pasad.m
    theta: float = float("nan")  # largest departure score of the training vectors
    theta_paper: float = float("nan")  # largest departure of the training and held-out vectors


@dataclass
class Model:
    lag: int
    monitors: dict[str, Monitor] = field(default_factory=dict)
    threshold: float = float("nan")


def statistical_dimension(singular_values: np.ndarray) -> int:
    """r from the elbow of the scree plot of pasad.m, which shows the singular values from the
    second on. The elbow is the point farthest below the chord from the plot's first to its
    last point; r counts the singular values before it (the first singular value included)."""
    y = np.asarray(singular_values, dtype=float)[1:]
    if len(y) < 3:
        return 1
    x = np.arange(len(y), dtype=float)
    chord = y[0] + (y[-1] - y[0]) * x / x[-1]
    return int(np.argmax(chord - y)) + 1


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """Lagged vectors as rows: row j holds x[j], ..., x[j + lag - 1]."""
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), lag)


def departure(mon: Monitor, x: np.ndarray) -> np.ndarray:
    """Departure score of the lagged vector ending at every reading of x (NaN for the first
    lag - 1 readings, which end no full vector)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < mon.lag:
        return out
    y = (mon.utc[None, :] - _lagged(x, mon.lag) @ mon.U) * mon.weights[None, :]
    out[mon.lag - 1:] = (y ** 2).sum(axis=1)
    return out


def train_monitor(series: list[np.ndarray], lag: int, r: int | None = None,
                  sensor: str = "") -> Monitor:
    """Train one monitor on the lagged vectors of every series (none spans two series)."""
    X = np.vstack([_lagged(s, lag) for s in series if len(s) >= lag]).T
    U_full, sv, _ = np.linalg.svd(X, full_matrices=False)
    r = int(r) if r is not None else statistical_dimension(sv)
    U = U_full[:, :r]
    mon = Monitor(sensor, lag, r, U, U.T @ X.mean(axis=1), np.sqrt(sv[:r] / sv[:r].sum()))
    y = (mon.utc[:, None] - U.T @ X) * mon.weights[:, None]
    mon.theta = float((y ** 2).sum(axis=0).max())
    return mon


def fit(normal: list[pd.DataFrame], seed: int, holdout: list[pd.DataFrame] | None = None,
        lag: int = LAG) -> Model:
    """One monitor per measurement on the training frames, then the threshold on the held-out
    frames (see `baselines.split_normal`)."""
    train, held = split_normal(normal, holdout)
    model = Model(lag)
    for c in train[0].columns:
        if c.startswith("S_"):
            continue
        series = [f[c].to_numpy(dtype=float) for f in train]
        if np.concatenate(series).std() <= 1e-9:
            continue
        mon = train_monitor(series, lag, sensor=c)
        if mon.theta > 0:
            highest = [mon.theta]
            for f in held:
                d = after_warmup(_departures(mon, c), f).to_numpy()
                if not np.isnan(d).all():
                    highest.append(float(np.nanmax(d)))
            mon.theta_paper = max(highest)
            model.monitors[c] = mon
    model.threshold = held_out_threshold(lambda f: score(model, f), held)
    return model


def _departures(mon: Monitor, column: str):
    return lambda d: pd.Series(departure(mon, d[column].to_numpy(dtype=float)), index=d.index)


def published_flags(model: Model, df: pd.DataFrame) -> pd.Series:
    """The paper's alarm: any monitor's departure above the largest departure of its training
    and held-out normal vectors (`Monitor.theta_paper`), after the warm-up hours."""
    flags = pd.Series(False, index=df.index)
    for c, mon in model.monitors.items():
        flags |= after_warmup(_departures(mon, c), df).to_numpy() > mon.theta_paper
    return flags


def score(model: Model, df: pd.DataFrame) -> pd.Series:
    """Largest departure score over the monitors, each divided by its training maximum, from
    the first full lagged vector after the warm-up hours on."""
    return after_warmup(lambda d: _score(model, d), df)


def _score(model: Model, df: pd.DataFrame) -> pd.Series:
    d = np.column_stack([departure(m, df[c].to_numpy(dtype=float)) / m.theta
                         for c, m in model.monitors.items()])
    s = np.full(len(df), np.nan)
    ok = ~np.isnan(d).all(axis=1)
    s[ok] = np.nanmax(d[ok], axis=1)
    return pd.Series(s, index=df.index)
