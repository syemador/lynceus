"""Process-layer detectors for BATADAL (C-Town water distribution).

Four detectors, all fitted on attack-free training set 1 only:

1. residual      Predict each level, flow and pressure from every other sensor and the
                 hour of day; a sustained prediction error means the readings no longer
                 agree with each other (manipulated actuators, spoofed or replayed readings).
2. control_rule  The reported pump or valve state contradicts the tank-level thresholds in
                 the controller logic (CTOWN.INP [CONTROLS]).
3. novel_state   An actuator runs although it never ran in the baseline year.
4. replay        A 12-hour block of a zone's readings repeats an earlier block exactly:
                 the signature of a replay attack that hides the actual process state.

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

    rp = replay_flags(df)
    for zone in rp.columns:
        for t0, t1 in _runs(rp[zone]):
            first_src = rp.attrs["source"][zone][df.index.get_loc(t0)]
            blk0 = max(t0 - pd.Timedelta(hours=11), df.index[0])
            alerts.append(Alert("batadal", "process", "replay", zone, blk0.isoformat(),
                                t1.isoformat(), 10.0, _ev(split, blk0, t1),
                                zone_sensors(zone),
                                f"Readings of zone {zone} repeat an earlier block exactly "
                                f"(first copy starts {first_src})."))

    table = pd.DataFrame({"score": score, "residual": res,
                          "control_rule": cr.any(axis=1), "novel_state": ns.any(axis=1)
                          if len(ns.columns) else False,
                          "replay": rp.any(axis=1) if len(rp.columns) else False})
    table["any"] = table[["residual", "control_rule", "novel_state", "replay"]].any(axis=1)
    return alerts, table
