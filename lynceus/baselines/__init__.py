"""Detector baselines for the LYNCEUS paper, and their BATADAL benchmark.

Three detectors share one interface, `fit(normal, seed, holdout=None) -> Model` and
`score(model, df) -> pd.Series` (one score per hour, higher means more anomalous):

    pasad    PASAD, departure-based detection (Aoudi, Iturbe and Almgren, CCS 2018)
    erba_ae  the reconstruction autoencoder that Erba et al. (ACSAC 2020) attacked
    cusum    a two-sided CUSUM per sensor on the residuals of process_batadal.ResidualModel

Every detector sets `Model.threshold` the way redteam/blue.py sets its own: the highest score
on held-out normal data times 1.15, so the held-out data raise no alarm by construction. An
hour is flagged when its score exceeds the threshold. Like blue.py, which skips the first 12
hours of each held-out week and masks its residual flags there, every `score` leaves the first
12 hours of a frame out (NaN) and computes the detector from hour 12 on: a simulated run can
start with a transient, for instance PU1 reported stopped in its first hour.

`hydrojev` adapts the HydroJEV screen and its frozen LLM question; it has its own interface.

`batadal_benchmark(method, seed)` scores a method on the BATADAL test set with the fields of
`lynceus.metrics.batadal_score`.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

MARGIN = 1.15  # redteam/blue.py: threshold = highest held-out normal score times 1.15
WARMUP_HOURS = 12  # redteam/blue.py skips and masks the first 12 hours of a run
DETECTORS = ("pasad", "erba_ae", "cusum")
METHODS = ("lynceus", "pasad", "erba_ae", "cusum", "lag_correlation")
# smoke runs score one week of training set 2 that holds its first attack (attack 1, September
# 13 to 16), so the development phases never read the test set
SMOKE_SCORED = ("2016-09-11 00:00", "2016-09-17 23:00")
SMOKE_HOURS = 672  # four weeks of training set 1 in smoke runs
SPLITS = ("test", "train2")
# each baseline's own alarm rule from its publication, reported next to the rule of blue.py, as
# (description, function of module, model and frame that returns hourly flags). CUSUM has no
# single publication that fixes its rule here.
PUBLISHED_RULES = {
    "pasad": ("a monitor's departure exceeds the largest departure of its training and held-out "
              "normal vectors (Aoudi et al., CCS 2018)",
              lambda mod, model, df: mod.published_flags(model, df)),
    "erba_ae": ("the three-hour mean reconstruction error exceeds theta, the 99.5th percentile of "
                "the per-hour validation errors (Erba et al., ACSAC 2020)",
                lambda mod, model, df: mod.score(model, df) > model.theta_upstream),
}


def sensor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The readings of a frame, without the `label` column that `data.batadal.load` adds."""
    return df.drop(columns=["label"], errors="ignore")


def split_normal(normal: list[pd.DataFrame], holdout: list[pd.DataFrame] | None
                 ) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Training frames and held-out frames. Without an explicit `holdout`, the last quarter of
    `normal` (rounded up) is held out, which reproduces redteam/blue.py's split of 16 training
    weeks and 6 held-out weeks when `normal` lists those 22 weeks in that order."""
    frames = [sensor_frame(f) for f in normal]
    if holdout is not None:
        return frames, [sensor_frame(f) for f in holdout]
    if len(frames) < 2:
        raise ValueError("fit needs held-out normal data to set the threshold: pass at least "
                         "two normal frames or holdout=[...]")
    k = math.ceil(len(frames) / 4)
    return frames[:-k], frames[-k:]


def after_warmup(raw: Callable[[pd.DataFrame], pd.Series], df: pd.DataFrame) -> pd.Series:
    """`raw` computed on the frame without its first WARMUP_HOURS rows, NaN for those rows."""
    return raw(df.iloc[WARMUP_HOURS:]).reindex(df.index)


def held_out_threshold(score: Callable[[pd.DataFrame], pd.Series],
                       holdout: list[pd.DataFrame]) -> float:
    """The highest score on the held-out frames times MARGIN. Hours whose score is undefined
    (a detector's warm-up) are skipped."""
    worst = [float(np.nanmax(s.to_numpy(dtype=float))) for s in map(score, holdout)
             if s.notna().any()]
    if not worst:
        raise ValueError("no held-out hour has a score; the held-out frames are shorter than "
                         "the detector's warm-up")
    return max(worst) * MARGIN


def simulator_weeks(n_train: int = 16, n_holdout: int = 6
                    ) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """The normal weeks of the C-Town simulation that redteam/blue.py trains on and holds out,
    simulated with its seeds, so the baselines see the same normal data as LYNCEUS. The
    held-out weeks are the weeks of the `ct:baseline` dataset."""
    from ..redteam import blue
    return blue._normal_runs(n_train, 100), blue._normal_runs(n_holdout, 900)


def _attack_free_segments(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Contiguous runs of hours outside the published attack windows."""
    free = (df["label"].to_numpy() == 0)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(int), [0]])))
    return [sensor_frame(df.iloc[a:b]) for a, b in zip(edges[::2], edges[1::2])]


def batadal_benchmark(method: str, seed: int, smoke: bool = False, split: str = "test") -> dict:
    """Score one method on the BATADAL test set (split "test", the evaluation protocol) or on
    training set 2 (split "train2", the development protocol, which never reads the test set).

    For the test set, each method trains on training set 1 (dataset03, one year of normal
    operation) and sets its threshold on the attack-free hours of training set 2 (dataset04),
    split into contiguous runs between the published attack windows, so that no lagged vector,
    smoothing window or CUSUM sum carries an attack into a run; the first 12 hours of each run are
    not scored. For training set 2, each method trains on the first three quarters of training
    set 1 and sets its threshold on the last quarter. Methods:

        pasad, erba_ae, cusum  the baselines of this package, flagged where score > threshold
        lag_correlation        process_batadal.replay_corr_flags alone, calibrated on dataset03
        lynceus                the residual, control-rule and novel-state detectors of
                               process_batadal.detect, with replay_corr_flags as the replay
                               detector in place of the exact-repeat rule

    Returns the fields of `lynceus.metrics.batadal_score` plus `method`, `seed`, `smoke`,
    `hours` and, where a score threshold applies, `threshold`. For pasad and erba_ae,
    `published_rule` holds a description of the alarm rule of the baseline's own publication
    (PUBLISHED_RULES) and the same score fields under that rule, because the build plan's rule
    of redteam/blue.py sets a different operating point. With `smoke=True` the method trains on
    four weeks of dataset03, calibrates on the two weeks after them, and is scored on the week
    SMOKE_SCORED of training set 2, which holds its attack 1 only; smoke runs ignore `split`.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known methods: {', '.join(METHODS)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; the splits are {', '.join(SPLITS)}")
    from ..data import batadal as B
    from ..detect import process_batadal as PB
    from ..metrics import batadal_score

    year = B.load("train1")
    if smoke:
        split = "train2"
        train, calib_frames = year.iloc[:SMOKE_HOURS], [sensor_frame(year.iloc[SMOKE_HOURS:SMOKE_HOURS + 336])]
        test = B.load("train2").loc[SMOKE_SCORED[0]:SMOKE_SCORED[1]]
    elif split == "train2":
        cut = len(year) * 3 // 4
        train, calib_frames, test = year.iloc[:cut], [sensor_frame(year.iloc[cut:])], B.load("train2")
    else:
        train, calib_frames, test = year, _attack_free_segments(B.load("train2")), B.load("test")
    attacks = [a for a in B.attacks(split)
               if a.t_start >= test.index[0] and a.t_end <= test.index[-1]]
    x_train, x_test = sensor_frame(train), sensor_frame(test)
    extra: dict = {}
    if method in DETECTORS:
        import importlib
        mod = importlib.import_module(f".{method}", __name__)
        model = mod.fit([x_train], seed, holdout=calib_frames)
        score = mod.score(model, x_test)
        pred = score > model.threshold  # an undefined score is no flag
        extra["threshold"] = float(model.threshold)
        if method in PUBLISHED_RULES:
            rule, flags = PUBLISHED_RULES[method]
            extra["published_rule"] = {"rule": rule,
                                       **batadal_score(flags(mod, model, x_test), attacks)}
    elif method == "lag_correlation":
        pred = PB.replay_corr_flags(x_test, baseline=x_train).any(axis=1)
    else:
        model = PB.ResidualModel(seed=seed).fit(train)
        _, table = PB.detect(test, split, model, train)
        replay = PB.replay_corr_flags(x_test, baseline=x_train).any(axis=1)
        parts = {"residual": table["residual"], "control_rule": table["control_rule"],
                 "novel_state": table["novel_state"], "replay_corr": replay}
        pred = pd.concat(parts, axis=1).any(axis=1)
        extra["S_by_detector_alone"] = {k: batadal_score(v.astype(bool), attacks)["S"]
                                        for k, v in parts.items()}
    out = batadal_score(pred.astype(bool), attacks)
    out.update(method=method, seed=int(seed), smoke=bool(smoke), split=split, hours=int(len(test)),
               **extra)
    return out
