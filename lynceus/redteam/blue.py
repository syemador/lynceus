"""LYNCEUS detectors, fitted on attack-free simulations of the same plant.

The residual model and the alert threshold are both set on normal runs only: the threshold
is the highest smoothed score seen on held-out normal weeks plus a margin, so normal
operation raises no alarm by construction.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provenance
from ..detect import process_batadal as PB
from .sim import simulate

MODEL = Path(__file__).resolve().parents[2] / "data" / "processed" / "models" / "sim_blue.pkl"


@dataclass
class Blue:
    model: PB.ResidualModel
    baseline: pd.DataFrame
    threshold: float


def _normal_runs(n: int, seed0: int) -> list[pd.DataFrame]:
    rng = np.random.default_rng(seed0)
    runs = []
    for k in range(n):
        df, _ = simulate(None, days=7, demand_mult=float(rng.uniform(0.85, 1.15)), seed=seed0 + k,
                         start=str(pd.Timestamp("2030-01-01") + pd.Timedelta(weeks=k)))
        runs.append(df)
    return runs


def train(n_train: int = 16, n_holdout: int = 6, path: Path = MODEL) -> Blue:
    train = pd.concat(_normal_runs(n_train, 100))
    train["label"] = 0
    model = PB.ResidualModel().fit(train)
    held = _normal_runs(n_holdout, 900)
    worst = max(float(model.hourly_score(model.zscores(h)).iloc[12:].max()) for h in held)
    model.cfg.threshold = round(worst * 1.15, 2)
    blue = Blue(model, train.drop(columns=["label"]), model.cfg.threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(blue, open(path, "wb"))
    provenance.stamp(path, "blue")
    return blue


def require(path: Path = MODEL) -> None:
    """Raise unless the blue team at `path` exists and was fitted by the current simulation and
    detectors: a run reads it but never fits it, because fitting writes outside the run's folder."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"the simulation blue team is missing at {path}; fit it with "
                                "python -m lynceus setup")
    if not provenance.fresh(path, "blue"):
        raise RuntimeError(f"the simulation blue team at {path} was fitted by another version of "
                           "the simulation or its detectors; fit it again with python -m lynceus setup")


def load(path: Path = MODEL) -> Blue:
    require(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def detect(blue: Blue, reported: pd.DataFrame) -> pd.DataFrame:
    """Per-hour flags of every detector on the telemetry SCADA reports."""
    z = blue.model.zscores(reported)
    score = blue.model.hourly_score(z)
    res = blue.model.flags(score)
    res.iloc[:12] = False  # smoothing window still filling at the start of a run
    cr = PB.control_rule_flags(reported, margin=0.15).any(axis=1)
    cr = cr & cr.shift(1, fill_value=False)  # two consecutive hours
    ns = PB.novel_state_flags(reported, blue.baseline)
    ns = ns.any(axis=1) if len(ns.columns) else pd.Series(False, index=reported.index)
    rp = PB.replay_flags(reported)
    rp = rp.any(axis=1) if len(rp.columns) else pd.Series(False, index=reported.index)
    top = z.apply(lambda r: list(r.sort_values(ascending=False).index[:3]), axis=1)
    return pd.DataFrame({"score": score.round(2), "residual": res, "control_rule": cr,
                         "novel_state": ns, "replay": rp, "top": top})
