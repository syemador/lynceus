"""Join alerts on the same asset and overlapping time into incidents.

Alerts from one dataset whose assets match and whose windows overlap or sit within the
dataset's gap tolerance form one incident. An incident that holds both network and
process alerts gets a higher rank than a single-layer incident of the same score.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from .schema import Alert, Incident

# hourly datasets merge alerts up to six hours apart
GAP = {"batadal": pd.Timedelta(hours=6), "ct": pd.Timedelta(hours=6), "dh": pd.Timedelta(hours=6)}
DEFAULT_GAP = pd.Timedelta(seconds=60)
CROSS_LAYER_BONUS = 1.5


def _gap(dataset: str) -> pd.Timedelta:
    return GAP.get(dataset.split(":")[0], DEFAULT_GAP)


def fuse(alerts: list[Alert]) -> list[Incident]:
    incidents: list[Incident] = []
    key = lambda a: (a.dataset, a.asset)
    groups: dict = {}
    for a in alerts:
        groups.setdefault(key(a), []).append(a)
    for (dataset, asset), group in groups.items():
        group.sort(key=lambda a: a.t_start)
        gap = _gap(dataset)
        cur: list[Alert] = []
        cur_end = None
        for a in group:
            s, e = pd.Timestamp(a.t_start), pd.Timestamp(a.t_end)
            if cur and s > cur_end + gap:
                incidents.append(_make(dataset, asset, cur))
                cur, cur_end = [], None
            cur.append(a)
            cur_end = e if cur_end is None else max(cur_end, e)
        if cur:
            incidents.append(_make(dataset, asset, cur))
    incidents.sort(key=lambda i: i.score, reverse=True)
    return incidents


def _make(dataset: str, asset: str, alerts: list[Alert]) -> Incident:
    layers = sorted({a.layer for a in alerts})
    score = max(a.score for a in alerts) * (CROSS_LAYER_BONUS if len(layers) > 1 else 1.0)
    score *= 1 + 0.1 * (len({a.detector for a in alerts}) - 1)  # independent detectors agree
    t0 = min(a.t_start for a in alerts)
    t1 = max(a.t_end for a in alerts)
    iid = "I-" + hashlib.sha1(f"{dataset}|{asset}|{t0}".encode()).hexdigest()[:10]
    return Incident(iid, dataset, asset, t0, t1, layers, round(score, 3), alerts)
