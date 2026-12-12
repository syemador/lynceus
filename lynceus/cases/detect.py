"""Detectors of the case builder: process detectors on the historian, network detectors on the
wire records of the two captures.

Process detectors run on the historian with the simulation blue team of `redteam/blue.py`, as
`blue.detect` does: the residual model with its alert threshold (the first 12 hours, while the
smoothing window fills, raise nothing), the control-rule check (outside a 0.15 m margin, two
consecutive hours), the never-seen-state check against the blue team's normal weeks, and a replay
check. The replay check is `process_batadal.replay_corr_flags` (lag correlation) when that function
exists, and the exact-repeat rule `process_batadal.replay_flags` otherwise; the choice is made when
this module is imported and recorded in REPLAY_DETECTOR. Replay flags given per sensor are
gathered per zone.

Network detectors:
  historian_wire  a historian reading differs from the PLC-side capture's reading of the same hour
                  beyond the tag tolerance (levels 0.05 m, flows 1.0 L/s, pressures 0.5 m, states
                  any difference) in at least two consecutive hours. An hour with a gap record for
                  the reading's PLC, in either capture, is not compared, because the historian
                  holds an older value when a poll is lost. One alert per zone and run of hours.
  modbus_write    a write whose (source, destination, register address) never appears in the
                  baseline weeks. One alert per zone of the written register and burst of writes.
  ip_mac_change   an IP address seen with a MAC address other than its baseline binding, or, for
                  an address the baseline lacks, other than the first one the case shows. Bindings
                  come from the Ethernet source and destination of every Modbus record and the
                  sender of every ARP record. One alert per zone of the PLC involved and burst of
                  sightings; a PLC that serves several zones raises an alert in each of them.
A burst ends where the next record lies more than an hour later. Each network alert scores 12,
above the fixed 10 of the rule-based process detectors: every one reports either a contradiction
between two records of the same reading or a host behavior the normal weeks never show, and none
of them fires on a benign case, so an incident built on one outranks a marginal residual alarm.

Every alert's dataset is the case's historian dataset and its asset is a zone (T1 to T7), so
network and process alerts on the same zone and time fuse into one incident. Evidence lists cite
historian records `<dataset>:h<HHH>` and wire records, at most 100 IDs per alert.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES, ZONES, zone_of, zone_sensors
from ..ctnet.registers import HOST_OF_IP, REGISTERS, zone_of_tag, zones_of_plc
from ..detect import process_batadal as PB
from ..schema import Alert

try:  # the noise-robust replay detector, when the detector module provides it
    from ..detect.process_batadal import replay_corr_flags as _replay_corr
except ImportError:
    _replay_corr = None
REPLAY_DETECTOR = "replay" if _replay_corr is None else "replay_corr"
PROCESS_DETECTORS = ("residual", "control_rule", "novel_state", REPLAY_DETECTOR)
NETWORK_DETECTORS = ("historian_wire", "modbus_write", "ip_mac_change")
TOLERANCE = {"L_": 0.05, "F_": 1.0, "P_": 0.5, "S_": 0.0}
UNITS = {"L_": " m", "F_": " L/s", "P_": " m", "S_": ""}
SCORES = {"historian_wire": 12.0, "modbus_write": 12.0, "ip_mac_change": 12.0}
MAX_EVIDENCE = 100
BURST_GAP_S = 3600.0


@dataclass(frozen=True)
class NetBaseline:
    """What the normal weeks show on the wire: the (source, destination, register address) of
    every write, and the MAC address bound to each IP address."""
    writes: frozenset = frozenset()
    ip_mac: dict = field(default_factory=dict)

    @classmethod
    def learn(cls, records: Iterable[dict]) -> "NetBaseline":
        writes, ip_mac = set(), {}
        for r in records:
            if r["kind"] == "write":
                writes.add((r["src"], r["dst"], r["address"]))
            for ip, mac in _bindings(r):
                ip_mac.setdefault(ip, mac)
        return cls(frozenset(writes), ip_mac)


@dataclass
class CaseDetection:
    alerts: list[Alert]
    score: pd.Series         # smoothed residual score per hour
    z: pd.DataFrame          # residual z-scores per hour and sensor


def _bindings(r: dict) -> list[tuple[str, str]]:
    if r["kind"] == "arp":
        return [(r["src"], r["src_mac"])] if r.get("src_mac") else []
    out = []
    if r.get("src_mac"):
        out.append((r["src"], r["src_mac"]))
    if r.get("dst_mac"):
        out.append((r["dst"], r["dst_mac"]))
    return out


def _iso(t) -> str:
    return pd.Timestamp(t).isoformat()


def _runs(mask) -> list[tuple[int, int]]:
    """(first, last) positions of every run of True values."""
    m = np.asarray(mask, dtype=bool)
    out, start = [], None
    for i, v in enumerate(m):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(m) - 1))
    return out


def _hour_ids(dataset: str, first: int, last: int) -> list[str]:
    return [f"{dataset}:h{i:03d}" for i in range(first, last + 1)]


# ---------- process detectors ----------

def process_alerts(blue, hist: pd.DataFrame, dataset: str):
    """Alerts of the four process detectors, the smoothed residual score and the z-scores."""
    idx = hist.index
    z = blue.model.zscores(hist)
    score = blue.model.hourly_score(z)
    res = blue.model.flags(score).to_numpy().copy()
    res[:12] = False
    alerts = []
    for a, b in _runs(res):
        zz = z.iloc[a:b + 1].mean().sort_values(ascending=False)
        top = list(zz.index[:4])
        votes = pd.Series([zone_of(s) for s in top]).value_counts()
        zone = votes.index[0] if len(votes) else "plant"
        alerts.append(Alert(dataset, "process", "residual", zone, _iso(idx[a]), _iso(idx[b]),
                            float(score.iloc[a:b + 1].max()), _hour_ids(dataset, a, b), top,
                            "Readings disagree with what the other sensors predict: "
                            + ", ".join(f"{s} z={zz[s]:.1f}" for s in top)))
    cr = PB.control_rule_flags(hist, margin=0.15)
    for act in cr.columns:
        f = cr[act].to_numpy()
        f = f & np.concatenate([[False], f[:-1]])  # two consecutive hours
        tank, lo, hi = CONTROL_RULES[act]
        for a, b in _runs(f):
            alerts.append(Alert(dataset, "process", "control_rule", zone_of(f"S_{act}") or act,
                                _iso(idx[a]), _iso(idx[b]), 10.0, _hour_ids(dataset, a, b),
                                [f"S_{act}", tank],
                                f"{act} state contradicts controller logic: opens below "
                                f"{tank}={lo}, closes above {tank}={hi}."))
    ns = PB.novel_state_flags(hist, blue.baseline)
    for act in ns.columns:
        for a, b in _runs(ns[act].to_numpy()):
            alerts.append(Alert(dataset, "process", "novel_state", zone_of(f"S_{act}") or act,
                                _iso(idx[a]), _iso(idx[b]), 10.0, _hour_ids(dataset, a, b),
                                [f"S_{act}", f"F_{act}"],
                                f"{act} is running; it never ran in the normal weeks."))
    alerts += _replay_alerts(hist, dataset, blue.baseline)
    return alerts, score, z


def _replay_alerts(hist: pd.DataFrame, dataset: str, baseline: pd.DataFrame) -> list[Alert]:
    idx, alerts = hist.index, []
    if _replay_corr is not None:
        rp = _replay_corr(hist, baseline=baseline)  # calibrated on the blue team's normal weeks
        flags: dict[str, np.ndarray] = {}
        for col in rp.columns:
            zone = col if col in ZONES else zone_of(col)
            if zone is not None:
                f = rp[col].to_numpy(dtype=bool)
                flags[zone] = flags[zone] | f if zone in flags else f
        for zone in [z for z in ZONES if z in flags]:
            for a, b in _runs(flags[zone]):
                alerts.append(Alert(dataset, "process", REPLAY_DETECTOR, zone, _iso(idx[a]),
                                    _iso(idx[b]), 10.0, _hour_ids(dataset, a, b),
                                    zone_sensors(zone),
                                    f"Readings of zone {zone} track their own values of 24 or "
                                    f"48 hours earlier."))
        return alerts
    rp = PB.replay_flags(hist)
    for zone in rp.columns:
        for a, b in _runs(rp[zone].to_numpy()):
            first = max(a - 11, 0)
            src = rp.attrs["source"][zone][a]
            alerts.append(Alert(dataset, "process", "replay", zone, _iso(idx[first]),
                                _iso(idx[b]), 10.0, _hour_ids(dataset, first, b),
                                zone_sensors(zone),
                                f"Readings of zone {zone} repeat an earlier block exactly "
                                f"(first copy starts {src})."))
    return alerts


# ---------- network detectors ----------

def _hour(t: str, start: datetime) -> int:
    return int((datetime.fromisoformat(t) - start).total_seconds() // 3600)


def _bursts(items: list[tuple[datetime, dict]]) -> list[list[tuple[datetime, dict]]]:
    out: list[list] = []
    for item in sorted(items, key=lambda x: (x[0], x[1]["id"])):
        if out and (item[0] - out[-1][-1][0]).total_seconds() <= BURST_GAP_S:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def _ids(records: Iterable[dict]) -> list[str]:
    seen, out = set(), []
    for r in records:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r["id"])
    return out[:MAX_EVIDENCE]


def _historian_wire(hist: pd.DataFrame, records: list[dict], dataset: str) -> list[Alert]:
    n, start = len(hist), hist.index[0].to_pydatetime()
    wire: dict[str, np.ndarray] = {}
    ids: dict[tuple[str, int], str] = {}
    gaps: dict[str, set[int]] = {}
    for r in records:
        if r["kind"] == "gap" and r.get("plc"):
            gaps.setdefault(r["plc"], set()).add(_hour(r["t"], start))
        elif r["kind"] == "read" and r["capture"] == "plc" and r.get("tag") in REGISTERS:
            h = _hour(r["t"], start)
            if 0 <= h < n:
                wire.setdefault(r["tag"], np.full(n, np.nan))[h] = r["value"]
                ids[(r["tag"], h)] = r["id"]
    flagged: dict[str, np.ndarray] = {}
    diffs: dict[str, np.ndarray] = {}
    for tag in hist.columns:
        if tag not in wire:
            continue
        d = np.abs(hist[tag].to_numpy(dtype=float) - wire[tag])
        mis = ~np.isnan(d) & (np.nan_to_num(d) > TOLERANCE.get(tag[:2], 0.0) + 1e-9)
        for h in gaps.get(REGISTERS[tag][0], ()):
            if 0 <= h < n:
                mis[h] = False
        keep = np.zeros(n, bool)
        for a, b in _runs(mis):
            if b > a:
                keep[a:b + 1] = True
        if keep.any():
            flagged[tag], diffs[tag] = keep, d
    alerts = []
    for zone in ZONES:
        tags = [t for t in flagged if zone_of(t) == zone]
        if not tags:
            continue
        zmask = np.any([flagged[t] for t in tags], axis=0)
        for a, b in _runs(zmask):
            run_tags = [t for t in tags if flagged[t][a:b + 1].any()]
            run_tags.sort(key=lambda t: (-int(flagged[t][a:b + 1].sum()), t))
            ev = []
            for h in range(a, b + 1):
                ev.append(f"{dataset}:h{h:03d}")
                ev += [ids[(t, h)] for t in run_tags if flagged[t][h]]
            worst = max(run_tags, key=lambda t: np.nanmax(np.where(flagged[t][a:b + 1],
                                                                    diffs[t][a:b + 1], -1)))
            wh = a + int(np.nanargmax(np.where(flagged[worst][a:b + 1], diffs[worst][a:b + 1], -1)))
            alerts.append(Alert(
                dataset, "network", "historian_wire", zone, _iso(hist.index[a]),
                _iso(hist.index[b]), SCORES["historian_wire"], ev[:MAX_EVIDENCE], run_tags,
                f"The historian differs from the PLC-side capture beyond tolerance for "
                f"{', '.join(run_tags)} over {b - a + 1} hours; the largest difference is "
                f"{diffs[worst][wh]:.2f}{UNITS.get(worst[:2], '')} for {worst} at "
                f"{_iso(hist.index[wh])}."))
    return alerts


def _modbus_write(records: list[dict], baseline: NetBaseline, dataset: str) -> list[Alert]:
    by_zone: dict[str, list] = {}
    for r in records:
        if r["kind"] != "write" or (r["src"], r["dst"], r["address"]) in baseline.writes:
            continue
        zone = zone_of_tag(r["tag"]) if r.get("tag") else None
        if zone is None:
            zone = next(iter(zones_of_plc(r["plc"])), "network") if r.get("plc") else "network"
        by_zone.setdefault(zone, []).append((datetime.fromisoformat(r["t"]), r))
    alerts = []
    for zone in sorted(by_zone):
        for burst in _bursts(by_zone[zone]):
            recs = [r for _, r in burst]
            seen, parts = set(), []
            for r in recs:
                what = f"{r['src']} wrote {r['tag'] or 'register ' + str(r['address'])} = " \
                       f"{r['value']:g} to {r['dst']} ({r['plc']})"
                if what not in seen:
                    seen.add(what)
                    parts.append(what)
            alerts.append(Alert(
                dataset, "network", "modbus_write", zone, recs[0]["t"], recs[-1]["t"],
                SCORES["modbus_write"], _ids(recs),
                sorted({r["tag"] or str(r["address"]) for r in recs}),
                "; ".join(parts[:4]) + ("; and more" if len(parts) > 4 else "")
                + ". The baseline weeks hold no write from that source to these registers."))
    return alerts


def _ip_mac_change(records: list[dict], baseline: NetBaseline, dataset: str) -> list[Alert]:
    known = dict(baseline.ip_mac)
    by_zone: dict[str, list] = {}
    for r in sorted(records, key=lambda r: (r["t"], r["id"])):
        for ip, mac in _bindings(r):
            expected = known.setdefault(ip, mac)
            if mac == expected:
                continue
            host = HOST_OF_IP.get(ip, "")
            plc = host if host.startswith("PLC") else r.get("plc")
            for zone in (zones_of_plc(plc) if plc else ()) or ("network",):
                by_zone.setdefault(zone, []).append(
                    (datetime.fromisoformat(r["t"]), {**r, "_seen": (ip, mac, expected)}))
    alerts = []
    for zone in sorted(by_zone):
        for burst in _bursts(by_zone[zone]):
            recs = [r for _, r in burst]
            seen = sorted({r["_seen"] for r in recs})
            alerts.append(Alert(
                dataset, "network", "ip_mac_change", zone, recs[0]["t"], recs[-1]["t"],
                SCORES["ip_mac_change"], _ids(recs), sorted({ip for ip, _, _ in seen}),
                "; ".join(f"{ip} appears with MAC {mac} instead of {exp}"
                          for ip, mac, exp in seen[:4])
                + ("; and more" if len(seen) > 4 else "") + "."))
    return alerts


def network_alerts(hist: pd.DataFrame, wire_records: Iterable[dict], baseline: NetBaseline,
                   dataset: str) -> list[Alert]:
    records = list(wire_records)
    return (_historian_wire(hist, records, dataset) + _modbus_write(records, baseline, dataset)
            + _ip_mac_change(records, baseline, dataset))


# ---------- one case ----------

def analyze_case(blue, views: dict, wire_records: Iterable[dict], baseline: NetBaseline,
                 dataset: str | None = None) -> CaseDetection:
    hist = views["historian"]
    dataset = dataset or hist.attrs.get("dataset")
    if not dataset:
        raise ValueError("give the case's historian dataset, or set "
                         "views['historian'].attrs['dataset']")
    proc, score, z = process_alerts(blue, hist, dataset)
    return CaseDetection(proc + network_alerts(hist, wire_records, baseline, dataset), score, z)


def detect_case(blue, views: dict, wire_records: Iterable[dict], baseline: NetBaseline,
                dataset: str | None = None) -> list[Alert]:
    """Every alert of one case: process detectors on `views["historian"]`, network detectors on
    the wire records of both captures."""
    return analyze_case(blue, views, wire_records, baseline, dataset).alerts


def hourly_flags(alerts: Iterable[Alert], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Per detector, the hours an alert of that detector covers."""
    n, start = len(index), index[0].to_pydatetime()
    cols: dict[str, np.ndarray] = {}
    for a in alerts:
        h0 = max(0, _hour(pd.Timestamp(a.t_start).isoformat(), start))
        h1 = min(n - 1, _hour(pd.Timestamp(a.t_end).isoformat(), start))
        if h1 >= h0:
            cols.setdefault(a.detector, np.zeros(n, bool))[h0:h1 + 1] = True
    return pd.DataFrame({k: cols[k] for k in sorted(cols)}, index=index)
