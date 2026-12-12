"""Detectors for DHALSIM cases, over DHALSIM tag names, producing alerts in the shared format.

residual        process_batadal.ResidualModel fitted on the hourly historian of the split's
                normal batches, with its threshold set the way redteam/blue.py sets its own: the
                highest smoothed score on held-out normal batches times 1.15. Actuator states
                enter as inputs only (renamed with the S_ prefix the model reads).
historian_wire  for 2 consecutive hours a reading on the historian differs, beyond the tag's
                tolerance, from every value its PLC sent on the wire in that hour, as captured at
                the PLC. Hours in which polls of that PLC went unanswered are left out, because
                the historian then holds an older value.
ip_mac_change   at one capture point an IP address appears with a second MAC address.

The historian logs one row per 300-second iteration, after the SCADA server's last poll of that
iteration. A reply captured just after the log time can still land in the row while the plant
clock has not moved on, so the historian-wire check also accepts the first reply of the next
iteration as a match.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..detect.process_batadal import ResidualModel
from ..schema import Alert
from . import plant as P

WARMUP_HOURS = 1      # the SCADA server logs zeros at iteration 0, before its first poll
SMOOTH_SKIP = 12      # hours the smoothing window needs to fill, as in redteam/blue.py
THRESHOLD_MARGIN = 1.15
RULE_SCORE = 10.0
MAX_EVIDENCE = 50
IGNORED_MACS = {"ff:ff:ff:ff:ff:ff", "00:00:00:00:00:00", None, ""}


def to_model_frame(hist: pd.DataFrame) -> pd.DataFrame:
    return hist.rename(columns={s: "S_" + s for s in P.STATES})


def _tag_name(col: str) -> str:
    return col[2:] if col.startswith("S_") else col


@dataclass
class Detectors:
    model: ResidualModel
    threshold: float
    targets: list[str] = field(default_factory=list)


_FITTED: dict[str, Detectors] = {}


def _key(train: list[pd.DataFrame], holdout: list[pd.DataFrame], seed: int) -> str:
    h = hashlib.sha256(str(seed).encode())
    for group in (train, holdout):
        h.update(b"|")
        for frame in group:
            h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
            h.update(",".join(frame.columns).encode())
    return h.hexdigest()


def fit(train: list[pd.DataFrame], holdout: list[pd.DataFrame], seed: int = 0) -> Detectors:
    """Fit the residual model on the training batches and set its threshold on the held-out
    batches (on the training batches when the split leaves none for holding out). A second call
    with the same frames and seed in one process returns the same fitted detectors."""
    key = _key(train, holdout, seed)
    if key not in _FITTED:
        if len(_FITTED) >= 4:
            _FITTED.pop(next(iter(_FITTED)))
        _FITTED[key] = _fit(train, holdout, seed)
    return _FITTED[key]


def _fit(train: list[pd.DataFrame], holdout: list[pd.DataFrame], seed: int) -> Detectors:
    X = pd.concat([to_model_frame(h).iloc[WARMUP_HOURS:] for h in train])
    X["label"] = 0
    model = ResidualModel(seed=seed).fit(X)
    worst = max(float(model.hourly_score(model.zscores(to_model_frame(h))).iloc[SMOOTH_SKIP:].max())
                for h in (holdout or train))
    model.cfg.threshold = round(worst * THRESHOLD_MARGIN, 2)
    return Detectors(model, model.cfg.threshold, [_tag_name(t) for t in model.targets])


def _hours(index: pd.DatetimeIndex) -> np.ndarray:
    return ((index - P.EPOCH) // pd.Timedelta(hours=1)).astype(int)


def _runs(mask: np.ndarray):
    """(first, last) positions of every run of True values."""
    start = None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            yield start, i - 1
            start = None


def residual_alerts(det: Detectors, hist: pd.DataFrame, dataset: str) -> tuple[list[Alert], pd.Series]:
    """Residual alerts on one case's hourly historian, and the smoothed score per hour."""
    z = det.model.zscores(to_model_frame(hist))
    score = det.model.hourly_score(z)
    flags = det.model.flags(score).to_numpy().copy()
    flags[:SMOOTH_SKIP] = False
    hours = _hours(hist.index)
    alerts = []
    for a, b in _runs(flags):
        zz = z.iloc[a:b + 1].mean().sort_values(ascending=False)
        top = [_tag_name(c) for c in zz.index[:4]]
        votes = pd.Series([P.zone_of(t) or "unknown" for t in top]).value_counts()
        zone = votes.index[0]
        alerts.append(Alert(
            dataset, "process", "residual", zone, P.hour_time(hours[a]), P.hour_time(hours[b]),
            round(float(score.iloc[a:b + 1].max()), 3),
            [f"{dataset}:h{h:03d}" for h in hours[a:b + 1]], top,
            "Readings disagree with what the other sensors predict: "
            + ", ".join(f"{t} z={zz['S_' + t if t in P.STATES else t]:.1f}" for t in top)))
    return alerts, score


def historian_wire_alerts(hist: pd.DataFrame, plc_values: pd.DataFrame,
                          gap_hours: dict[str, set[int]], dataset: str,
                          wire_ids: dict[tuple[str, str, int], list[str]] | None = None) -> list[Alert]:
    """`plc_values` holds every value a PLC sent, as captured at the PLC: columns plc, tag,
    hour (the hour whose historian row the value can reach) and, when known, iteration."""
    if plc_values is None or plc_values.empty:
        return []
    pv = plc_values[plc_values["tag"].isin(hist.columns)]
    if "iteration" not in pv.columns:
        pv = pv.assign(iteration=pv["hour"] * P.PER_HOUR)
    hours = _hours(hist.index)
    pos = np.full(int(hours.max()) + 2, -1)
    pos[hours] = np.arange(len(hours))
    late = pv[pv["iteration"] % P.PER_HOUR == 1].assign(hour=lambda d: d["hour"] - 1)
    cand = pd.concat([pv, late], ignore_index=True)
    cand = cand[(cand["hour"] >= 0) & (cand["hour"] < len(pos))]
    row = pos[cand["hour"].to_numpy()]
    cand = cand[row >= 0]
    row = row[row >= 0]
    col = hist.columns.get_indexer(cand["tag"])
    cand = cand.assign(diff=np.abs(hist.to_numpy(dtype=float)[row, col] - cand["value"].to_numpy(dtype=float)))
    best = cand.groupby(["plc", "tag", "hour"], sort=True)["diff"].min()
    wire_ids = wire_ids or {}
    alerts = []
    for (plc, tag), d in best.groupby(level=[0, 1], sort=True):
        tol = P.TOLERANCE[P.kind_of(tag)]
        gaps = gap_hours.get(plc, set())
        diff = np.full(len(hours), np.nan)
        for h, v in zip(d.index.get_level_values(2), d.to_numpy()):
            if h not in gaps:
                diff[pos[h]] = v
        mismatch = np.nan_to_num(diff, nan=0.0) > tol + 1e-9
        for a, b in _runs(mismatch):
            if b - a + 1 < 2:
                continue
            run = hours[a:b + 1]
            ev = [f"{dataset}:h{h:03d}" for h in run]
            for h in run:
                ev += wire_ids.get((plc, tag, int(h)), [])
            asset, t0, t1 = P.zone_of(tag) or plc, P.hour_time(run[0]), P.hour_time(run[-1])
            alerts.append(Alert(
                dataset, "network", "historian_wire", asset, t0, t1, RULE_SCORE, ev[:MAX_EVIDENCE],
                [tag], f"{tag} on the historian differs from every value {plc} sent on the wire for "
                f"{len(run)} consecutive hours, by up to {np.nanmax(diff[a:b + 1]):.3g}",
                _alert_id(dataset, "historian_wire", asset, tag, t0, t1)))
    return alerts


def _alert_id(*parts) -> str:
    """Alert IDs that also name the tag or capture point, so two alerts on one zone and window
    keep separate records."""
    return "A-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def ip_mac_alerts(records: pd.DataFrame, dataset: str) -> list[Alert]:
    """`records` are wire records with columns id, t, capture, kind, plc, src, dst, src_mac and
    dst_mac. One alert per capture point that shows an IP address with a second MAC address."""
    if records is None or records.empty:
        return []
    rows = []
    for r in records.itertuples(index=False):
        point = r.plc if r.capture == "plc" else None
        rows.append((r.capture, point, r.src, r.src_mac, r.t, r.id))
        if r.kind != "arp":
            rows.append((r.capture, point, r.dst, r.dst_mac, r.t, r.id))
    obs = pd.DataFrame(rows, columns=["capture", "point", "ip", "mac", "t", "id"])
    obs = obs[obs.ip.notna() & ~obs.mac.isin(IGNORED_MACS)].sort_values(["t", "id"], kind="stable")
    alerts = []
    for (capture, point), g in obs.groupby(["capture", obs.point.fillna("")], sort=True):
        lines, first_ids, changed = [], [], []
        for ip, h in g.groupby("ip", sort=True):
            first = h.mac.iloc[0]
            later = h[h.mac != first]
            if later.empty:
                continue
            lines.append(f"{ip} appears with {first} and then with {', '.join(sorted(set(later.mac)))}")
            first_ids.append(h.id.iloc[0])
            changed.append(later)
        if not lines:
            continue
        ch = pd.concat(changed).sort_values(["t", "id"], kind="stable")
        where = f"the {point} capture point" if point else "the SCADA capture point"
        asset, t0, t1 = P.plc_zone(point) if point else "SCADA", str(ch.t.iloc[0]), str(ch.t.iloc[-1])
        alerts.append(Alert(
            dataset, "network", "ip_mac_change", asset, t0, t1, RULE_SCORE,
            list(dict.fromkeys(first_ids + list(ch.id)))[:MAX_EVIDENCE], ["src", "src_mac"],
            f"At {where}, " + "; ".join(lines),
            _alert_id(dataset, "ip_mac_change", asset, capture, point, t0, t1)))
    return alerts
