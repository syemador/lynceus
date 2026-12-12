"""Process-layer detectors for BATADAL (C-Town water distribution).

Four detectors, all fitted on attack-free training set 1 only:

1. residual      Predict each level, flow and pressure from every other sensor and the
                 hour of day; a sustained prediction error means the readings no longer
                 agree with each other (manipulated actuators, spoofed or replayed readings).
2. control_rule  The reported pump or valve state contradicts the tank-level thresholds in
                 the controller logic (CTOWN.INP [CONTROLS]).
3. novel_state   An actuator runs although it never ran in the baseline year.
4. replay_corr   A zone's tank level and at least one other reading track their own values
                 of 24 or 48 hours earlier more closely than they ever did in the baseline year:
                 the signature of a looped replay that hides the actual process state
                 (`replay_corr_flags`). The older exact-repeat rule (`replay_flags`) stays for
                 comparison.

Thresholds and smoothing for the residual detector are tuned on training set 2, never on test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..assets import CONTROL_RULES, ZONES, zone_of, zone_sensors
from ..schema import Alert


def _time_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    h = idx.hour.values
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * h / 24),
                         "hour_cos": np.cos(2 * np.pi * h / 24)}, index=idx)


@dataclass
class ResidualConfig:
    smooth_hours: int = 12
    top_k: int = 2
    threshold: float = 3.0
    min_hours: int = 2


class ResidualModel:
    """One gradient-boosted regressor per continuous sensor."""

    def __init__(self, cfg: ResidualConfig | None = None, seed: int = 0):
        self.cfg = cfg or ResidualConfig()
        self.seed = seed
        self.models: dict[str, HistGradientBoostingRegressor] = {}
        self.sigma: dict[str, float] = {}
        self.sensors: list[str] = []
        self.targets: list[str] = []

    def fit(self, train: pd.DataFrame, calib_frac: float = 0.25) -> "ResidualModel":
        self.sensors = [c for c in train.columns if c != "label"]
        self.targets = [c for c in self.sensors if not c.startswith("S_")
                        and train[c].std() > 1e-6]
        n_fit = int(len(train) * (1 - calib_frac))
        fit, cal = train.iloc[:n_fit], train.iloc[n_fit:]
        for t in self.targets:
            Xf, Xc = self._X(fit, t), self._X(cal, t)
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08,
                                              random_state=self.seed)
            m.fit(Xf, fit[t].values)
            r = cal[t].values - m.predict(Xc)
            # floor the error scale at the data resolution (0.01) and at 2% of the
            # sensor's spread, so near-constant signals do not produce huge z-scores
            self.sigma[t] = max(float(np.std(r)), 0.01, 0.02 * float(train[t].std()))
            # refit on the full baseline year once the error scale is known
            m.fit(self._X(train, t), train[t].values)
            self.models[t] = m
        return self

    def _X(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        cols = [c for c in self.sensors if c != target]
        return pd.concat([df[cols], _time_features(df.index)], axis=1)

    def zscores(self, df: pd.DataFrame) -> pd.DataFrame:
        z = {t: np.abs(df[t].values - self.models[t].predict(self._X(df, t))) / self.sigma[t]
             for t in self.targets}
        return pd.DataFrame(z, index=df.index)

    def hourly_score(self, z: pd.DataFrame) -> pd.Series:
        top = np.sort(z.values, axis=1)[:, -self.cfg.top_k:].mean(axis=1)
        s = pd.Series(top, index=z.index)
        return s.rolling(self.cfg.smooth_hours, min_periods=1).mean()

    def flags(self, score: pd.Series) -> pd.Series:
        raw = score > self.cfg.threshold
        # keep runs of at least min_hours consecutive flagged hours
        run_id = (raw != raw.shift()).cumsum()
        run_len = raw.groupby(run_id).transform("size")
        return raw & (run_len >= self.cfg.min_hours)


def control_rule_flags(df: pd.DataFrame, margin: float = 0.0) -> pd.DataFrame:
    """`margin` (metres) ignores readings within that distance of a threshold, where hourly
    sampling can catch a pump between the level crossing and the switch."""
    out = {}
    for act, (tank, lo, hi) in CONTROL_RULES.items():
        s, level = df[f"S_{act}"], df[tank]
        out[act] = ((level < lo - margin) & (s == 0)) | ((level > hi + margin) & (s == 1))
    return pd.DataFrame(out, index=df.index)


def novel_state_flags(df: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for c in [c for c in df.columns if c.startswith("S_")]:
        if baseline[c].max() == 0:
            out[c[2:]] = df[c] == 1
    return pd.DataFrame(out, index=df.index)


def replay_flags(df: pd.DataFrame, history: pd.DataFrame | None = None,
                 window: int = 12, min_gap: int = 24) -> pd.DataFrame:
    """Flag the last hour of every `window`-hour block that repeats an earlier block.

    Returns per-zone booleans and, in `.attrs["source"]`, the start time of the
    earlier block each flagged hour copies.
    """
    hist = history if history is not None else df.iloc[:0]
    flags, sources = {}, {}
    for zone in ZONES:
        cols = zone_sensors(zone)
        if len(cols) < 3:  # a single slowly varying signal repeats by chance
            continue
        both = pd.concat([hist[cols], df[cols]])
        X = np.round(both.values, 2)
        idx = both.index
        seen: dict[bytes, int] = {}
        f = np.zeros(len(X), bool)
        src = [None] * len(X)
        for i in range(window, len(X) + 1):
            blk = X[i - window:i]
            key = blk.tobytes()
            j = seen.get(key)
            if j is not None and i - j >= min_gap and blk.std(axis=0).max() > 0:
                f[i - 1] = True
                src[i - 1] = str(idx[j - window])
            seen.setdefault(key, i)
        n = len(hist)
        flags[zone] = f[n:]
        sources[zone] = src[n:]
    out = pd.DataFrame(flags, index=df.index)
    out.attrs["source"] = sources
    return out


def _lag_stats(X: np.ndarray, lag: int, window: int, min_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Correlation and RMS difference between the `window` hours ending at each hour and the
    `window` hours ending `lag` hours earlier, per column of X (hours x sensors).

    Both are NaN where either window is shorter than `window` hours or has a standard deviation
    of at most `min_std`, because a correlation is undefined on a constant window.
    """
    n, m = X.shape
    corr = np.full((n, m), np.nan)
    rms = np.full((n, m), np.nan)
    if n < lag + window:
        return corr, rms
    A = np.lib.stride_tricks.sliding_window_view(X[lag:], window, axis=0)
    B = np.lib.stride_tricks.sliding_window_view(X[:n - lag], window, axis=0)
    da, db = A - A.mean(-1, keepdims=True), B - B.mean(-1, keepdims=True)
    va, vb = (da ** 2).mean(-1), (db ** 2).mean(-1)
    ok = (np.sqrt(va) > min_std) & (np.sqrt(vb) > min_std)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (da * db).mean(-1) / np.sqrt(va * vb)
    d = np.sqrt(((A - B) ** 2).mean(-1))
    corr[lag + window - 1:] = np.where(ok, r, np.nan)
    rms[lag + window - 1:] = np.where(ok, d, np.nan)
    return corr, rms


REPLAY_MARGIN = 1.15  # the margin redteam/blue.py puts on its own threshold


def replay_corr_flags(df: pd.DataFrame, lags=(24, 48), window: int = 12, min_corr: float = 0.98,
                      min_std: float = 1e-6, *, baseline: pd.DataFrame) -> pd.DataFrame:
    """Flag the hours in which a zone's readings repeat their own history, with or without
    added noise: the signature of a replay that hides the actual process state.

    For every reading and each lag, the detector correlates the `window` hours that end at an
    hour with the `window` hours that end `lag` hours earlier. A reading repeats its history at
    that lag when the correlation exceeds `min_corr` and the root mean square difference between
    the two windows is below the smallest difference the same reading showed at the same lag,
    with a correlation above `min_corr`, anywhere in `baseline`, divided by 1.15. A zone is
    flagged when, at one lag, its tank level and at least one other of its readings repeat.
    Zones with fewer than three readings in `df` are not checked, as in `replay_flags`.

    `baseline` holds normal operation of the same plant: the training weeks of
    `redteam/blue.Blue.baseline` for the simulator, training set 1 for BATADAL. The detector
    needs it because C-Town repeats itself from day to day: on 16 normal simulated weeks, a
    correlation above 0.98 on at least half of a zone's readings, the rule sketched in the build
    plan, occurred in every zone this function checks, so a correlation threshold alone cannot
    separate a replay from normal operation. The difference test learns how closely each
    reading comes back to its own history in normal operation. A replay copies recorded
    values, so the copy stays closer to them than normal operation does, and for most tank
    levels the added noise of `replay_noisy` does not close that gap. The tank of zone T3
    repeats its own history almost as closely as a noisy replay, so noisy replays there are
    flagged in fewer hours. Requiring the tank level follows from the threat model: every
    concealment level in `redteam/sim.py` replays the tank level.

    Returns one boolean column per checked zone. `.attrs["lag"]` maps each zone to the lag that
    matched at every hour (None when not flagged) and `.attrs["sensors"]` to the readings that
    repeated at that hour.
    """
    lags = tuple(int(k) for k in lags)
    flags, lag_at, sensors_at = {}, {}, {}
    for zone, spec in ZONES.items():
        cols = [c for c in zone_sensors(zone) if c in df.columns and c in baseline.columns]
        if len(cols) < 3 or spec["tank"] not in cols:
            continue
        level = cols.index(spec["tank"])
        X = df[cols].to_numpy(dtype=float)
        Xb = baseline[cols].to_numpy(dtype=float)
        hit = np.zeros(len(df), bool)
        best_lag: list[int | None] = [None] * len(df)
        best_sensors: list[list[str]] = [[] for _ in range(len(df))]
        for lag in lags:
            corr_b, rms_b = _lag_stats(Xb, lag, window, min_std)
            floor = np.where(corr_b > min_corr, rms_b, np.inf).min(axis=0, initial=np.inf)
            corr, rms = _lag_stats(X, lag, window, min_std)
            with np.errstate(invalid="ignore"):
                rep = (corr > min_corr) & (rms < floor / REPLAY_MARGIN)
            now = rep[:, level] & (rep.sum(axis=1) >= 2) & ~hit
            for i in np.flatnonzero(now):
                best_lag[i] = lag
                best_sensors[i] = [c for c, r in zip(cols, rep[i]) if r]
            hit |= now
        flags[zone] = hit
        lag_at[zone] = best_lag
        sensors_at[zone] = best_sensors
    out = pd.DataFrame(flags, index=df.index)
    out.attrs["lag"] = lag_at
    out.attrs["sensors"] = sensors_at
    return out


def _runs(mask: pd.Series):
    """Yield (start, end) timestamps of consecutive True runs."""
    run_id = (mask != mask.shift()).cumsum()
    for _, grp in mask[mask].groupby(run_id[mask]):
        yield grp.index[0], grp.index[-1]


def _ev(split: str, t0, t1) -> list[str]:
    return [f"batadal:{split}:{t.isoformat()}" for t in pd.date_range(t0, t1, freq="h")]


def detect(df: pd.DataFrame, split: str, model: ResidualModel,
           baseline: pd.DataFrame) -> tuple[list[Alert], pd.DataFrame]:
    """Run all four detectors; return alerts and the per-hour flag table."""
    alerts: list[Alert] = []
    z = model.zscores(df)
    score = model.hourly_score(z)
    res = model.flags(score)

    for t0, t1 in _runs(res):
        zz = z.loc[t0:t1].mean().sort_values(ascending=False)
        top = list(zz.index[:4])
        zone_votes = pd.Series([zone_of(s) for s in top]).value_counts()
        zone = zone_votes.index[0] if len(zone_votes) else "unknown"
        alerts.append(Alert("batadal", "process", "residual", zone, t0.isoformat(),
                            t1.isoformat(), float(score.loc[t0:t1].max()),
                            _ev(split, t0, t1), top,
                            "Readings disagree with what the other sensors predict: "
                            + ", ".join(f"{s} z={zz[s]:.1f}" for s in top)))

    cr = control_rule_flags(df)
    for act in cr.columns:
        tank, lo, hi = CONTROL_RULES[act]
        for t0, t1 in _runs(cr[act]):
            alerts.append(Alert("batadal", "process", "control_rule", zone_of(f"S_{act}") or act,
                                t0.isoformat(), t1.isoformat(), 10.0, _ev(split, t0, t1),
                                [f"S_{act}", tank],
                                f"{act} state contradicts controller logic: opens below "
                                f"{tank}={lo}, closes above {tank}={hi}."))

    ns = novel_state_flags(df, baseline)
    for act in ns.columns:
        for t0, t1 in _runs(ns[act]):
            alerts.append(Alert("batadal", "process", "novel_state", zone_of(f"S_{act}") or act,
                                t0.isoformat(), t1.isoformat(), 10.0, _ev(split, t0, t1),
                                [f"S_{act}", f"F_{act}"],
                                f"{act} is running; it never ran during the baseline year."))

    # the lag-correlation check replaces the exact-repeat rule as the reported replay detector;
    # it is calibrated on the baseline year, like the never-seen-state check
    readings = df.drop(columns=["label"], errors="ignore")
    rp = replay_corr_flags(readings, baseline=baseline.drop(columns=["label"], errors="ignore"))
    for zone in rp.columns:
        for t0, t1 in _runs(rp[zone]):
            lag = rp.attrs.get("lag", {}).get(zone)
            lag_h = lag[df.index.get_loc(t0)] if lag is not None else None
            alerts.append(Alert("batadal", "process", "replay_corr", zone, t0.isoformat(),
                                t1.isoformat(), 10.0, _ev(split, t0, t1), zone_sensors(zone),
                                f"Readings of zone {zone} track their own values of "
                                + (f"{int(lag_h)} hours" if lag_h else "24 or 48 hours")
                                + " earlier more closely than they ever did in the baseline year."))

    table = pd.DataFrame({"score": score, "residual": res,
                          "control_rule": cr.any(axis=1), "novel_state": ns.any(axis=1)
                          if len(ns.columns) else False,
                          "replay": rp.any(axis=1) if len(rp.columns) else False})
    table["any"] = table[["residual", "control_rule", "novel_state", "replay"]].any(axis=1)
    return alerts, table
