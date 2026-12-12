"""Read-only tools the agents call. Every tool returns record, alert or incident IDs next
to what it reports, so the agents can cite them.
"""
from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import pandas as pd

from .. import assets, knowledge
from ..store import EvidenceStore


def _compact_alert(a: dict, n_ids: int = 6) -> dict:
    ev = a["evidence"]
    return {"alert_id": a["alert_id"], "dataset": a["dataset"], "layer": a["layer"],
            "detector": a["detector"], "asset": a["asset"], "t_start": a["t_start"],
            "t_end": a["t_end"], "score": round(a["score"], 2), "features": a["features"],
            "detail": a["detail"], "evidence_count": len(ev),
            "evidence_sample": ev[: n_ids // 2] + ev[-(n_ids // 2):] if len(ev) > n_ids else ev}


class Toolbox:
    def __init__(self, store: EvidenceStore):
        self.store = store

    # ---------- tool implementations ----------
    def get_incident(self, incident_id: str) -> dict:
        inc = self.store.get_incident(incident_id)
        if inc is None:
            return {"error": f"unknown incident {incident_id}"}
        inc["alerts"] = [_compact_alert(a) for a in inc["alerts"]]
        return inc

    def get_alert(self, alert_id: str) -> dict:
        a = self.store.get_alert(alert_id)
        return {"error": f"unknown alert {alert_id}"} if a is None else _compact_alert(a, 20)

    def get_records(self, ids: list[str]) -> dict:
        out = [self.store.get_record(i) or {"id": i, "error": "not found"} for i in ids[:20]]
        return {"records": out}

    def telemetry_window(self, dataset: str, t_start: str, t_end: str,
                         columns: list[str] | None = None, max_rows: int = 36) -> dict:
        rows = self.store.records_between(dataset, t_start, t_end, limit=5000)
        if not rows:
            return {"error": f"no records for {dataset} between {t_start} and {t_end}"}
        if len(rows) > max_rows:
            step = len(rows) / max_rows
            rows = [rows[int(i * step)] for i in range(max_rows)]
        if columns:
            rows = [{"id": r["id"], "t": r["t"], **{c: r.get(c) for c in columns}} for r in rows]
        return {"dataset": dataset, "rows_shown": len(rows), "rows": rows}

    def concurrent_alerts(self, dataset: str, t_start: str, t_end: str) -> dict:
        al = self.store.alerts_between(dataset, t_start, t_end)
        return {"alerts": [_compact_alert(a, 4) for a in al[:30]], "total": len(al)}

    @cached_property
    def _baseline(self) -> pd.DataFrame:
        rows = self.store.records_between("batadal:train1", "0", "9", limit=100000)
        df = pd.DataFrame(rows).set_index("id")
        return df.drop(columns=["t"])

    def baseline_profile(self, columns: list[str]) -> dict:
        """Normal-operation statistics for BATADAL columns, from the attack-free baseline year."""
        b = self._baseline
        out = {}
        for c in columns:
            if c not in b:
                out[c] = {"error": "unknown column"}
                continue
            s = b[c].astype(float)
            out[c] = {"mean": round(s.mean(), 3), "std": round(s.std(), 3),
                      "p01": round(s.quantile(0.01), 3), "p99": round(s.quantile(0.99), 3),
                      "share_nonzero": round(float((s != 0).mean()), 3)}
        return {"source": "batadal:train1 (attack-free baseline year)", "columns": out}

    def nearest_baseline_states(self, record_id: str, k: int = 3) -> dict:
        """Find the closest normal-operation hours to a BATADAL hour, and how unusual the
        distance is compared with distances between normal hours."""
        rec = self.store.get_record(record_id)
        if rec is None or not record_id.startswith("batadal:"):
            return {"error": "BATADAL record IDs only"}
        b = self._baseline
        cols = [c for c in b.columns if not c.startswith("S_")]
        mu, sd = b[cols].mean(), b[cols].std().replace(0, 1)
        X = ((b[cols] - mu) / sd).values
        x = ((pd.Series({c: rec[c] for c in cols}) - mu) / sd).values
        d = np.sqrt(((X - x) ** 2).sum(axis=1))
        order = np.argsort(d)[:k]
        rng = np.random.default_rng(0)
        sample = rng.choice(len(X), 300, replace=False)
        ref = [np.sort(np.sqrt(((X - X[i]) ** 2).sum(axis=1)))[1] for i in sample]
        pct = float((np.array(ref) < d[order[0]]).mean())
        diff = (pd.Series(x, index=cols) - X[order[0]]).abs().sort_values(ascending=False)
        return {"record": record_id,
                "nearest_normal": [{"id": b.index[i], "distance": round(float(d[i]), 2)}
                                   for i in order],
                "distance_percentile_vs_normal": round(pct, 3),
                "largest_differences_std_units": {c: round(float(v), 2)
                                                  for c, v in diff.head(5).items()}}

    def pump_pressure_agreement(self, dataset: str, zone: str, t_start: str, t_end: str) -> dict:
        """Check whether a station's discharge pressure follows its reported pump or valve state.

        Pressure is measured downstream of the station by a separate sensor, so it witnesses
        the actual pump state. In the baseline year the two move together; when they stop
        agreeing, either the pressure reading or the reported pump state is false."""
        spec = assets.ZONES.get(zone)
        if not spec or not spec["actuators"] or len(spec["pressures"]) < 2:
            return {"error": f"zone {zone} has no station with a discharge pressure sensor"}
        p = spec["pressures"][1]  # discharge side, from the pump node order in CTOWN.INP
        acts = [f"S_{a}" for a in spec["actuators"]]
        b = self._baseline
        on_b = b[acts].astype(float).sum(axis=1)
        pb = b[p].astype(float)
        mid = (pb[on_b > 0].median() + pb[on_b == 0].median()) / 2
        rows = self.store.records_between(dataset, t_start, t_end, limit=5000)
        if not rows:
            return {"error": "no records in window"}
        w = pd.DataFrame(rows)
        on_w = w[acts].astype(float).sum(axis=1)
        pw = w[p].astype(float)

        def corr(x, y):
            return None if x.std() == 0 or y.std() == 0 else round(float(np.corrcoef(x, y)[0, 1]), 2)
        off_high = w[(on_w == 0) & (pw > mid)]
        on_low = w[(on_w > 0) & (pw < mid)]
        return {
            "zone": zone, "discharge_pressure": p, "reported_states": acts,
            "pressure_midpoint_on_vs_off": round(float(mid), 2),
            "baseline_correlation": corr(on_b, pb), "window_correlation": corr(on_w, pw),
            "hours_in_window": len(w),
            "hours_reported_off_but_pressure_high": len(off_high),
            "hours_reported_on_but_pressure_low": len(on_low),
            "examples": [{"id": r["id"], p: r[p], **{a: r[a] for a in acts}}
                         for _, r in pd.concat([off_high, on_low]).head(6).iterrows()],
        }

    def control_logic(self, actuator: str) -> dict:
        if actuator in assets.CONTROL_RULES:
            tank, lo, hi = assets.CONTROL_RULES[actuator]
            return {"actuator": actuator, "controlled_by": tank, "turns_on_below": lo,
                    "turns_off_above": hi, "source": "CTOWN.INP [CONTROLS]"}
        zone = assets.zone_of(f"S_{actuator}")
        return {"actuator": actuator, "zone": zone,
                "note": "no level rule in CTOWN.INP; operated by schedule or manually"}

    def plant_context(self, dataset: str) -> dict:
        key = dataset.split(":")[0]
        ctx = {"dataset": key, "description": knowledge.PLANT_CONTEXT.get(key, "unknown")}
        if key == "batadal":
            ctx["zones"] = assets.ZONES
        if key == "gas":
            from ..data.gas import CLASSES
            ctx["attack_classes"] = {v[0]: v[1] for v in CLASSES.values()}
        return ctx

    def lookup_techniques(self, detector: str | None = None,
                          gas_class: str | None = None) -> dict:
        ids = set()
        if detector:
            ids |= set(knowledge.DETECTOR_TECHNIQUES.get(detector, []))
        if gas_class:
            ids |= set(knowledge.GAS_CLASS_TECHNIQUES.get(gas_class, []))
        if not ids:
            ids = set(knowledge.TECHNIQUES)
        return {"techniques": [{"id": i, "name": knowledge.TECHNIQUES[i][0],
                                "description": knowledge.TECHNIQUES[i][1]} for i in sorted(ids)]}

    # ---------- dispatch ----------
    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "call":
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return json.dumps(fn(**args), default=str)
        except Exception as e:  # report tool errors to the model instead of crashing the run
            return json.dumps({"error": f"{type(e).__name__}: {e}"})


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}

SCHEMAS = {
    "get_incident": _fn("get_incident", "Fetch an incident and its alerts.",
                        {"incident_id": _S}, ["incident_id"]),
    "get_alert": _fn("get_alert", "Fetch one alert with up to 20 evidence IDs.",
                     {"alert_id": _S}, ["alert_id"]),
    "get_records": _fn("get_records", "Fetch up to 20 evidence records by ID.",
                       {"ids": _SL}, ["ids"]),
    "telemetry_window": _fn(
        "telemetry_window",
        "Records of one dataset between two ISO timestamps, evenly sampled to max_rows. "
        "Datasets: batadal:test, batadal:train2, batadal:train1 (normal baseline), gas, honeypot.",
        {"dataset": _S, "t_start": _S, "t_end": _S, "columns": _SL,
         "max_rows": {"type": "integer"}}, ["dataset", "t_start", "t_end"]),
    "concurrent_alerts": _fn("concurrent_alerts",
                             "All alerts of a dataset overlapping a time window, on any asset.",
                             {"dataset": _S, "t_start": _S, "t_end": _S},
                             ["dataset", "t_start", "t_end"]),
    "baseline_profile": _fn("baseline_profile",
                            "Normal-operation statistics of BATADAL columns from the baseline year.",
                            {"columns": _SL}, ["columns"]),
    "nearest_baseline_states": _fn(
        "nearest_baseline_states",
        "Closest normal hours to a BATADAL hour and how unusual it is versus normal operation.",
        {"record_id": _S, "k": {"type": "integer"}}, ["record_id"]),
    "pump_pressure_agreement": _fn(
        "pump_pressure_agreement",
        "Check whether a BATADAL station's discharge pressure follows its reported pump or "
        "valve state in a window, compared with the baseline year. Zones: T1, T2, T3, T4, T5, T7.",
        {"dataset": _S, "zone": _S, "t_start": _S, "t_end": _S},
        ["dataset", "zone", "t_start", "t_end"]),
    "control_logic": _fn("control_logic",
                         "Controller rule for a BATADAL pump or valve (e.g. PU4, V2).",
                         {"actuator": _S}, ["actuator"]),
    "plant_context": _fn("plant_context", "Plant description, zones and attack classes.",
                         {"dataset": _S}, ["dataset"]),
    "lookup_techniques": _fn(
        "lookup_techniques",
        "MITRE ATT&CK for ICS techniques matching a detector name or a gas attack class "
        "(NMRI, CMRI, MSCI, MPCI, MFCI, DoS, Recon).",
        {"detector": _S, "gas_class": _S}, []),
}
