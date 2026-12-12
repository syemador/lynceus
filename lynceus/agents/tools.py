"""Read-only tools the agents call. Every tool returns record, alert or incident IDs next to
what it reports, so the agents can cite them.

Process tools read the historian. Their normal-operation baseline comes from the dataset's
family: ct:baseline for ct: datasets, dh:baseline for dh: datasets and batadal:train1 for
batadal: datasets. Tools that need the plant's column names (L_, F_, S_ and P_ columns named
after the plant's assets) return an error object for a dataset that uses another tag set.

Wire tools read the Modbus/TCP records of a case (a ctw: or dhw: dataset), captured at the PLC
side (capture plc) and at the SCADA side (capture scada) of each link. They accept the case's
historian dataset or its wire dataset. A wire value stands for an hour when it comes from the
poll at the top of that hour, the poll the historian hour corresponds to; support.py checks
assertions by the same rule, so the IDs a wire tool returns make assertions that hold.

A PlantView names the plant's zones, controller rules and PLCs. The renamed-asset check builds
one from its rename map, so the tools, their descriptions and the prompts use the new names.
A Toolbox built with layers=("process",) hides network alerts and the wire datasets, for the
process-only variant.
"""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .. import assets, knowledge
from ..store import EvidenceStore
from . import support

WIRE_TOOLS = ("wire_values", "historian_wire_agreement", "modbus_writes", "ip_mac_changes",
              "poll_gaps")
BASELINES = {"ct": "ct:baseline", "ctw": "ct:baseline", "dh": "dh:baseline",
             "dhw": "dh:baseline", "batadal": "batadal:train1",
             "site": "site:train1"}  # site: the renamed BATADAL copy of the contamination check
WIRE_OF = {"ct": "ctw", "dh": "dhw"}
HISTORIAN_OF = {w: h for h, w in WIRE_OF.items()}
PLANT_PREFIXES = ("L_", "F_", "S_", "P_")
MANY = 10 ** 8  # no practical row limit for one case's records


def family(dataset_or_id: str) -> str:
    return str(dataset_or_id).split(":", 1)[0]


def wire_dataset_of(dataset: str) -> str | None:
    """The wire dataset of a case, from its historian or wire dataset name."""
    fam, _, rest = str(dataset).partition(":")
    if fam in HISTORIAN_OF:
        return dataset
    return f"{WIRE_OF[fam]}:{rest}" if fam in WIRE_OF and rest else None


def historian_of(dataset: str) -> str:
    fam, _, rest = str(dataset).partition(":")
    return f"{HISTORIAN_OF[fam]}:{rest}" if fam in HISTORIAN_OF else dataset


@dataclass
class PlantView:
    """What the tools and prompts say about the plant: zones (tank level column, actuators and
    station pressure columns, suction side first), controller rules (actuator -> controlling
    level column, turn-on level, turn-off level), a description, and the PLC map."""
    zones: dict
    control_rules: dict
    description: str
    plcs: dict = field(default_factory=dict)

    @classmethod
    def default(cls) -> "PlantView":
        from ..redteam.plant import PLCS
        return cls(zones=copy.deepcopy(assets.ZONES), control_rules=dict(assets.CONTROL_RULES),
                   description=knowledge.PLANT_CONTEXT["batadal"], plcs=copy.deepcopy(PLCS))

    def zone_of(self, signal: str) -> str | None:
        for z, spec in self.zones.items():
            if signal == spec["tank"] or signal in spec["pressures"]:
                return z
            if any(signal in (f"F_{a}", f"S_{a}") for a in spec["actuators"]):
                return z
        return None

    def signals(self) -> list[str]:
        out = []
        for spec in self.zones.values():
            out += [spec["tank"]] + [f"{p}_{a}" for a in spec["actuators"] for p in ("F", "S")]
            out += spec["pressures"]
        return out


def _compact_alert(a: dict, n_ids: int = 6) -> dict:
    ev = a["evidence"]
    return {"alert_id": a["alert_id"], "dataset": a["dataset"], "layer": a["layer"],
            "detector": a["detector"], "asset": a["asset"], "t_start": a["t_start"],
            "t_end": a["t_end"], "score": round(a["score"], 2), "features": a["features"],
            "detail": a["detail"], "evidence_count": len(ev),
            "evidence_sample": ev[: n_ids // 2] + ev[-(n_ids // 2):] if len(ev) > n_ids else ev}


def _iso(value) -> str:
    d = support.parse_time(value)
    if d is None:
        raise ValueError(f"{value!r} is not an ISO timestamp")
    return d.isoformat()


def _hours(t_start, t_end) -> tuple[str, str]:
    """ISO bounds that cover every hour from the hour of t_start to the hour of t_end."""
    a, b = support.parse_time(t_start), support.parse_time(t_end)
    if a is None or b is None:
        raise ValueError("t_start and t_end must be ISO timestamps")
    return (support.hour_of(a).isoformat(),
            (support.hour_of(b) + timedelta(hours=1, microseconds=-1)).isoformat())


def _coverage(rows: list[dict]) -> dict:
    """The first and last record of each capture: IDs that show a capture covered a window."""
    out = {}
    for cap in ("plc", "scada"):
        ids = [r["id"] for r in sorted(rows, key=lambda r: r["t"]) if r.get("capture") == cap]
        if ids:
            out[cap] = [ids[0], ids[-1]]
    return out


class Toolbox:
    def __init__(self, store: EvidenceStore, plant: PlantView | None = None,
                 layers: tuple[str, ...] = ("network", "process")):
        self.store = store
        self.plant = plant or PlantView.default()
        self.layers = tuple(layers)
        self._baselines: dict[str, pd.DataFrame | None] = {}

    @property
    def network(self) -> bool:
        return "network" in self.layers

    def _hidden(self, dataset_or_id: str) -> bool:
        return not self.network and family(dataset_or_id) in HISTORIAN_OF

    # ---------- evidence ----------
    def get_incident(self, incident_id: str) -> dict:
        inc = self.store.get_incident(incident_id)
        alerts = [a for a in (inc or {}).get("alerts", []) if a["layer"] in self.layers]
        if inc is None or not alerts:
            return {"error": f"unknown incident {incident_id}"}
        inc["alerts"] = [_compact_alert(a) for a in alerts]
        inc["layers"] = sorted({a["layer"] for a in alerts})
        return inc

    def get_alert(self, alert_id: str) -> dict:
        a = self.store.get_alert(alert_id)
        if a is None or a["layer"] not in self.layers:
            return {"error": f"unknown alert {alert_id}"}
        return _compact_alert(a, 20)

    def get_records(self, ids: list[str]) -> dict:
        out = []
        for i in ids[:20]:
            rec = None if self._hidden(i) else self.store.get_record(i)
            out.append(rec or {"id": i, "error": "not found"})
        return {"records": out}

    def telemetry_window(self, dataset: str, t_start: str, t_end: str,
                         columns: list[str] | None = None, max_rows: int = 36) -> dict:
        if self._hidden(dataset):
            return {"error": f"no records for {dataset}"}
        rows = self.store.records_between(dataset, _iso(t_start), _iso(t_end), limit=5000)
        if not rows:
            return {"error": f"no records for {dataset} between {t_start} and {t_end}"}
        if len(rows) > max_rows:
            step = len(rows) / max_rows
            rows = [rows[int(i * step)] for i in range(max_rows)]
        if columns:
            rows = [{"id": r["id"], "t": r["t"], **{c: r.get(c) for c in columns}} for r in rows]
        return {"dataset": dataset, "rows_shown": len(rows), "rows": rows}

    def concurrent_alerts(self, dataset: str, t_start: str, t_end: str) -> dict:
        al = [a for a in self.store.alerts_between(dataset, _iso(t_start), _iso(t_end))
              if a["layer"] in self.layers]
        return {"alerts": [_compact_alert(a, 4) for a in al[:30]], "total": len(al)}

    # ---------- normal operation ----------
    def _baseline(self, dataset: str) -> tuple[str | None, pd.DataFrame | None]:
        name = BASELINES.get(family(dataset))
        if name is None:
            return None, None
        if name not in self._baselines:
            rows = self.store.records_between(name, "0", "9", limit=MANY)
            self._baselines[name] = (pd.DataFrame(rows).set_index("id").drop(columns=["t"])
                                     if rows else None)
        return name, self._baselines[name]

    def baseline_profile(self, columns: list[str], dataset: str | None = None) -> dict:
        """Normal-operation statistics of columns, from the baseline of the dataset's family
        (batadal:train1 when no dataset is named)."""
        name, b = self._baseline(dataset or "batadal:train1")
        if b is None:
            return {"error": f"no normal-operation baseline for {dataset} in the evidence store"}
        out = {}
        for c in columns:
            if c not in b:
                out[c] = {"error": "unknown column"}
                continue
            s = b[c].astype(float)
            out[c] = {"mean": round(s.mean(), 3), "std": round(s.std(), 3),
                      "p01": round(s.quantile(0.01), 3), "p99": round(s.quantile(0.99), 3),
                      "share_nonzero": round(float((s != 0).mean()), 3)}
        return {"source": f"{name} (normal operation)", "columns": out}

    def nearest_baseline_states(self, record_id: str, k: int = 3) -> dict:
        """Find the closest normal-operation hours to an hour of the historian, and how unusual
        the distance is compared with distances between normal hours."""
        rec = None if self._hidden(record_id) else self.store.get_record(record_id)
        if rec is None:
            return {"error": f"unknown record {record_id}"}
        cols = [c for c in rec if c.startswith(("L_", "F_", "P_"))]
        if not cols:
            return {"error": f"record {record_id} carries none of the plant's column names "
                             "(L_, F_ and P_ columns); this tool reads them"}
        name, b = self._baseline(record_id)
        if b is None:
            return {"error": f"no normal-operation baseline for {record_id} in the evidence store"}
        cols = [c for c in cols if c in b]
        mu, sd = b[cols].mean(), b[cols].std().replace(0, 1).fillna(1)
        X = ((b[cols] - mu) / sd).values
        x = ((pd.Series({c: rec[c] for c in cols}, dtype=float) - mu) / sd).values
        d = np.sqrt(((X - x) ** 2).sum(axis=1))
        order = np.argsort(d)[:k]
        rng = np.random.default_rng(0)
        sample = rng.choice(len(X), min(300, len(X)), replace=False)
        ref = [np.sort(np.sqrt(((X - X[i]) ** 2).sum(axis=1)))[min(1, len(X) - 1)] for i in sample]
        pct = float((np.array(ref) < d[order[0]]).mean())
        diff = (pd.Series(x, index=cols) - X[order[0]]).abs().sort_values(ascending=False)
        return {"record": record_id, "baseline": name,
                "nearest_normal": [{"id": b.index[i], "distance": round(float(d[i]), 2)}
                                   for i in order],
                "distance_percentile_vs_normal": round(pct, 3),
                "largest_differences_std_units": {c: round(float(v), 2)
                                                  for c, v in diff.head(5).items()}}

    def pump_pressure_agreement(self, dataset: str, zone: str, t_start: str, t_end: str) -> dict:
        """Check whether a station's discharge pressure follows its reported pump or valve state.

        Pressure is measured downstream of the station by a separate sensor, so it witnesses
        the actual pump state. In normal operation the two move together; when they stop
        agreeing, either the pressure reading or the reported pump state is false."""
        spec = self.plant.zones.get(zone)
        if not spec or not spec["actuators"] or len(spec["pressures"]) < 2:
            return {"error": f"zone {zone} has no station with a discharge pressure sensor"}
        p = spec["pressures"][1]  # discharge side, from the pump node order in the network file
        acts = [f"S_{a}" for a in spec["actuators"]]
        rows = [] if self._hidden(dataset) else \
            self.store.records_between(dataset, _iso(t_start), _iso(t_end), limit=5000)
        if not rows:
            return {"error": "no records in window"}
        w = pd.DataFrame(rows)
        missing = [c for c in acts + [p] if c not in w]
        if missing:
            return {"error": f"dataset {dataset} does not carry the plant's column names "
                             f"({', '.join(missing)}); this tool reads L_, F_, S_ and P_ columns"}
        name, b = self._baseline(dataset)
        if b is None or any(c not in b for c in acts + [p]):
            return {"error": f"no normal-operation baseline with {', '.join(acts + [p])}"}
        on_b = b[acts].astype(float).sum(axis=1)
        pb = b[p].astype(float)
        mid = (pb[on_b > 0].median() + pb[on_b == 0].median()) / 2
        on_w = w[acts].astype(float).sum(axis=1)
        pw = w[p].astype(float)

        def corr(x, y):
            return None if x.std() == 0 or y.std() == 0 else round(float(np.corrcoef(x, y)[0, 1]), 2)
        off_high = w[(on_w == 0) & (pw > mid)]
        on_low = w[(on_w > 0) & (pw < mid)]
        return {
            "zone": zone, "discharge_pressure": p, "reported_states": acts, "baseline": name,
            "pressure_midpoint_on_vs_off": None if np.isnan(mid) else round(float(mid), 2),
            "baseline_correlation": corr(on_b, pb), "window_correlation": corr(on_w, pw),
            "hours_in_window": len(w),
            "hours_reported_off_but_pressure_high": len(off_high),
            "hours_reported_on_but_pressure_low": len(on_low),
            "examples": [{"id": r["id"], p: r[p], **{a: r[a] for a in acts}}
                         for _, r in pd.concat([off_high, on_low]).head(6).iterrows()],
        }

    def control_logic(self, actuator: str) -> dict:
        if actuator in self.plant.control_rules:
            tank, lo, hi = self.plant.control_rules[actuator]
            return {"actuator": actuator, "controlled_by": tank, "turns_on_below": lo,
                    "turns_off_above": hi, "source": "the plant's controller rules"}
        return {"actuator": actuator, "zone": self.plant.zone_of(f"S_{actuator}"),
                "note": "no level rule; operated by schedule or manually"}

    def plant_context(self, dataset: str) -> dict:
        ctx = {"dataset": dataset, "description": self.plant.description, "zones": self.plant.zones,
               "control_rules": {a: {"level": t, "turns_on_below": lo, "turns_off_above": hi}
                                 for a, (t, lo, hi) in self.plant.control_rules.items()}}
        if self.network and self.plant.plcs and wire_dataset_of(dataset):
            ctx["plcs"] = self.plant.plcs
        return ctx

    def lookup_techniques(self, detector: str | None = None) -> dict:
        ids = set()
        if detector:
            ids |= set(knowledge.DETECTOR_TECHNIQUES.get(detector, []))
        if not ids:
            ids = set(knowledge.TECHNIQUES)
        return {"techniques": [{"id": i, "name": knowledge.TECHNIQUES[i][0],
                                "description": knowledge.TECHNIQUES[i][1]} for i in sorted(ids)]}

    # ---------- the wire ----------
    def _wire(self, dataset: str, t_start: str, t_end: str):
        """(wire dataset, records inside the hours of the window), or an error object."""
        if not self.network:
            return {"error": "this investigation reads no network traffic"}
        wds = wire_dataset_of(dataset)
        if wds is None:
            return {"error": f"dataset {dataset} has no wire capture"}
        lo, hi = _hours(t_start, t_end)
        return wds, self.store.records_between(wds, lo, hi, limit=MANY)

    def _before(self, wds: str, t_start: str) -> list[dict]:
        """The wire records of the 24 hours before the window: the reference for what is new."""
        h = support.hour_of(support.parse_time(t_start))
        return self.store.records_between(wds, (h - timedelta(hours=24)).isoformat(),
                                          (h - timedelta(microseconds=1)).isoformat(), limit=MANY)

    def wire_values(self, dataset: str, tag: str, capture: str, t_start: str, t_end: str,
                    max_rows: int = 36) -> dict:
        if capture not in ("plc", "scada"):
            return {"error": "capture must be plc (the PLC side of the link) or scada (the SCADA side)"}
        got = self._wire(dataset, t_start, t_end)
        if isinstance(got, dict):
            return got
        wds, rows = got
        recs = {r["id"]: r for r in rows}
        hours = sorted(support.wire_hours(recs, tag, capture).items())
        if not hours:
            tags = sorted({str(r.get("tag")) for r in rows
                           if r.get("capture") == capture and r.get("kind") == "read" and r.get("tag")})
            return {"error": f"no reads of {tag} at the {capture} capture between {t_start} and "
                             f"{t_end}", "tags_read": tags[:60]}
        if len(hours) > max_rows:
            step = len(hours) / max_rows
            hours = [hours[int(i * step)] for i in range(max_rows)]
        plc = next((r.get("plc") for r in rows if r.get("tag") == tag and r.get("kind") == "read"), None)
        return {"dataset": wds, "tag": tag, "capture": capture, "plc": plc,
                "reads": len(support.wire_reads(recs, tag, capture)),
                "rows": [{"hour": h.isoformat(), "value": v, "id": rid} for h, (v, rid) in hours],
                "note": "one read per hour: the poll at the top of the hour"}

    def historian_wire_agreement(self, dataset: str, tags: list[str], t_start: str,
                                 t_end: str) -> dict:
        """Compare the historian with the wire at both capture points, hour by hour."""
        got = self._wire(dataset, t_start, t_end)
        if isinstance(got, dict):
            return got
        wds, rows = got
        hds = historian_of(dataset)
        lo, hi = _hours(t_start, t_end)
        hist = {r["id"]: r for r in self.store.records_between(hds, lo, hi, limit=MANY)}
        wrecs = {r["id"]: r for r in rows}
        gap_hours = defaultdict(set)
        for r in rows:
            if r.get("kind") == "gap" and support.parse_time(r.get("t")):
                gap_hours[r.get("plc")].add(support.hour_of(support.parse_time(r["t"])).isoformat())
        out = {}
        for tag in ([tags] if isinstance(tags, str) else list(tags))[:8]:
            hh = support.historian_hours(hist, tag)
            if not hh:
                out[tag] = {"error": f"no historian readings of {tag} in the window"}
                continue
            tol = support.tolerance(tag)
            entry: dict = {"tolerance": tol}
            for cap in ("plc", "scada"):
                wh = support.wire_hours(wrecs, tag, cap)
                paired = [(h, hh[h], wh[h]) for h in sorted(hh) if h in wh]
                differ = [p for p in paired if abs(p[1][0] - p[2][0]) > tol]
                agree = [p for p in paired if abs(p[1][0] - p[2][0]) <= tol]
                entry[cap] = {
                    "compared": len(paired), "differ": len(differ),
                    "max_abs_difference": round(max((abs(a[0] - b[0]) for _, a, b in paired),
                                                    default=0.0), 3),
                    "differing": [{"hour": h.isoformat(), "historian": a[0], "wire": b[0],
                                   "ids": [a[1], b[1]]} for h, a, b in differ[:4]],
                    "agreeing": [{"hour": h.isoformat(), "ids": [a[1], b[1]]}
                                 for h, a, b in agree[:1]]}
                if differ:
                    entry[cap]["first_differ"] = differ[0][0].isoformat()
                    entry[cap]["last_differ"] = differ[-1][0].isoformat()
            plc = next((r.get("plc") for r in rows if r.get("tag") == tag and r.get("kind") == "read"),
                       None)
            entry["served_by"] = plc
            entry["hours_with_lost_polls"] = sorted(gap_hours.get(plc, ()))[:12]
            out[tag] = entry
        return {"historian": hds, "wire": wds, "tags": out}

    def modbus_writes(self, dataset: str, t_start: str, t_end: str) -> dict:
        """Write commands on the wire in the window, grouped by sender, receiver and register,
        each marked by whether the same write occurred in the 24 hours before the window."""
        got = self._wire(dataset, t_start, t_end)
        if isinstance(got, dict):
            return got
        wds, rows = got
        seen = {(r.get("src"), r.get("dst"), r.get("address"))
                for r in self._before(wds, t_start) if r.get("kind") == "write"}
        groups: dict = {}
        writes = sorted((r for r in rows if r.get("kind") == "write"), key=lambda r: r["t"])
        for r in writes:
            key = (r.get("src"), r.get("dst"), r.get("plc"), r.get("unit"), r.get("address"),
                   r.get("tag"))
            g = groups.setdefault(key, {
                "src": r.get("src"), "dst": r.get("dst"), "plc": r.get("plc"),
                "unit": r.get("unit"), "address": r.get("address"), "tag": r.get("tag"),
                "count": 0, "first": r["t"], "last": r["t"], "values": [], "captures": [],
                "ids": [], "seen_before_window": (r.get("src"), r.get("dst"), r.get("address")) in seen})
            g["count"] += 1
            g["last"] = r["t"]
            if r.get("value") not in g["values"] and len(g["values"]) < 3:
                g["values"].append(r.get("value"))
            if r.get("capture") not in g["captures"]:
                g["captures"].append(r.get("capture"))
            if len(g["ids"]) < 4:
                g["ids"].append(r["id"])
        ordered = sorted(groups.values(), key=lambda g: (g["seen_before_window"], -g["count"]))
        return {"wire": wds, "writes": len(writes), "groups": ordered[:20],
                "coverage": _coverage(rows)}

    def ip_mac_changes(self, dataset: str, t_start: str, t_end: str) -> dict:
        """IP addresses seen in the window with a MAC address they did not use in the 24 hours
        before it (or with two MAC addresses inside it)."""
        got = self._wire(dataset, t_start, t_end)
        if isinstance(got, dict):
            return got
        wds, rows = got

        def pairs(recs):
            for r in sorted(recs, key=lambda r: r["t"]):
                if r.get("kind") not in ("read", "write", "arp"):
                    continue
                for ip_key, mac_key in (("src", "src_mac"), ("dst", "dst_mac")):
                    if r.get(ip_key) and r.get(mac_key):
                        yield r.get(ip_key), str(r.get(mac_key)).lower(), r
        before = defaultdict(set)
        for ip, mac, _ in pairs(self._before(wds, t_start)):
            before[ip].add(mac)
        inside = defaultdict(list)
        for ip, mac, r in pairs(rows):
            inside[ip].append((mac, r))
        changes = []
        for ip, obs in inside.items():
            macs = list(dict.fromkeys(m for m, _ in obs))
            new = [m for m in macs if m not in before[ip]] if before[ip] else macs[1:]
            if not new:
                continue
            hits = [r for m, r in obs if m in new]
            changes.append({"ip": ip, "macs_before": sorted(before[ip]) or macs[:1],
                            "new_macs": new, "first_seen": hits[0]["t"],
                            "captures": sorted({str(r.get("capture")) for r in hits}),
                            "ids": [r["id"] for r in hits[:4]]})
        changes.sort(key=lambda c: c["first_seen"])
        return {"wire": wds, "changes": changes, "hosts": len(inside), "coverage": _coverage(rows)}

    def poll_gaps(self, dataset: str, t_start: str, t_end: str, plc: str | None = None) -> dict:
        """Polls that got no answer, per PLC and capture point."""
        got = self._wire(dataset, t_start, t_end)
        if isinstance(got, dict):
            return got
        wds, rows = got
        gaps = sorted((r for r in rows if r.get("kind") == "gap" and (plc is None or r.get("plc") == plc)),
                      key=lambda r: r["t"])
        groups: dict = {}
        for r in gaps:
            g = groups.setdefault((r.get("plc"), r.get("capture")), {
                "plc": r.get("plc"), "capture": r.get("capture"), "count": 0, "first": r["t"],
                "last": r["t"], "detail": r.get("detail"), "ids": []})
            g["count"] += 1
            g["last"] = r["t"]
            if len(g["ids"]) < 6:
                g["ids"].append(r["id"])
        return {"wire": wds, "gaps": len(gaps), "by_plc": list(groups.values()),
                "coverage": _coverage(rows)}

    # ---------- dispatch ----------
    def call(self, name: str, args: dict) -> str:
        if name not in SCHEMAS:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return json.dumps(getattr(self, name)(**args), default=str)
        except Exception as e:  # report tool errors to the model instead of crashing the run
            return json.dumps({"error": f"{type(e).__name__}: {e}"})


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}
_WINDOW = {"t_start": _S, "t_end": _S}
_CASE_DATASET = ("dataset: the case's historian dataset or its wire dataset. Times are ISO "
                 "timestamps; the window covers whole hours.")


def schemas(plant: PlantView | None = None) -> dict[str, dict]:
    """Tool schemas, with the plant's own zone and actuator names in the descriptions."""
    plant = plant or PlantView.default()
    stations = [z for z, s in plant.zones.items() if s["actuators"] and len(s["pressures"]) >= 2]
    actuators = list(plant.control_rules)[:2] or [a for s in plant.zones.values()
                                                  for a in s["actuators"]][:2]
    return {
        "get_incident": _fn("get_incident", "Fetch an incident and its alerts.",
                            {"incident_id": _S}, ["incident_id"]),
        "get_alert": _fn("get_alert", "Fetch one alert with up to 20 evidence IDs.",
                         {"alert_id": _S}, ["alert_id"]),
        "get_records": _fn("get_records", "Fetch up to 20 evidence records by ID.",
                           {"ids": _SL}, ["ids"]),
        "telemetry_window": _fn(
            "telemetry_window",
            "Records of one dataset between two ISO timestamps, evenly sampled to max_rows; "
            "columns keeps only the named fields.",
            {"dataset": _S, **_WINDOW, "columns": _SL, "max_rows": {"type": "integer"}},
            ["dataset", "t_start", "t_end"]),
        "concurrent_alerts": _fn("concurrent_alerts",
                                 "All alerts of a dataset overlapping a time window, on any asset.",
                                 {"dataset": _S, **_WINDOW}, ["dataset", "t_start", "t_end"]),
        "baseline_profile": _fn(
            "baseline_profile",
            "Normal-operation statistics of columns, from the normal-operation baseline of the "
            "dataset's plant.",
            {"columns": _SL, "dataset": _S}, ["columns", "dataset"]),
        "nearest_baseline_states": _fn(
            "nearest_baseline_states",
            "Closest normal-operation hours to one historian hour, and how unusual it is versus "
            "normal operation.",
            {"record_id": _S, "k": {"type": "integer"}}, ["record_id"]),
        "pump_pressure_agreement": _fn(
            "pump_pressure_agreement",
            "Check whether a station's discharge pressure follows its reported pump or valve "
            "state in a window, compared with normal operation. Zones with such a station: "
            + ", ".join(stations) + ".",
            {"dataset": _S, "zone": _S, **_WINDOW}, ["dataset", "zone", "t_start", "t_end"]),
        "control_logic": _fn("control_logic",
                             "Controller rule for one pump or valve (for example "
                             + " or ".join(actuators) + ").",
                             {"actuator": _S}, ["actuator"]),
        "plant_context": _fn("plant_context", "Plant description, zones, controller rules and PLCs.",
                             {"dataset": _S}, ["dataset"]),
        "lookup_techniques": _fn(
            "lookup_techniques",
            "MITRE ATT&CK for ICS techniques matching a detector name; all techniques without one.",
            {"detector": _S}, []),
        "wire_values": _fn(
            "wire_values",
            "Modbus/TCP values of one tag captured at the PLC side (capture plc) or at the SCADA "
            "side (capture scada) of its link, one read per hour (the poll at the top of the "
            "hour), with record IDs. " + _CASE_DATASET,
            {"dataset": _S, "tag": _S, "capture": {"type": "string", "enum": ["plc", "scada"]},
             **_WINDOW}, ["dataset", "tag", "capture", "t_start", "t_end"]),
        "historian_wire_agreement": _fn(
            "historian_wire_agreement",
            "Compare the historian with the Modbus/TCP values at the PLC-side and SCADA-side "
            "capture points, hour by hour, for up to 8 tags; lists the hours that differ with "
            "their record IDs and the hours with lost polls. " + _CASE_DATASET,
            {"dataset": _S, "tags": _SL, **_WINDOW}, ["dataset", "tags", "t_start", "t_end"]),
        "modbus_writes": _fn(
            "modbus_writes",
            "Modbus/TCP write commands in a window, grouped by sender, receiver and register, "
            "each marked by whether the same write occurred in the 24 hours before the window. "
            + _CASE_DATASET,
            {"dataset": _S, **_WINDOW}, ["dataset", "t_start", "t_end"]),
        "ip_mac_changes": _fn(
            "ip_mac_changes",
            "IP addresses that appear on the wire with a MAC address they did not use in the 24 "
            "hours before the window. " + _CASE_DATASET,
            {"dataset": _S, **_WINDOW}, ["dataset", "t_start", "t_end"]),
        "poll_gaps": _fn(
            "poll_gaps",
            "Polls between the SCADA server and a PLC that got no answer, per PLC and capture "
            "point; plc limits the result to one PLC. " + _CASE_DATASET,
            {"dataset": _S, **_WINDOW, "plc": _S}, ["dataset", "t_start", "t_end"]),
    }


SCHEMAS = schemas()
