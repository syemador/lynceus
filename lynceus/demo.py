"""Export the live attack view: one self-contained HTML page that replays a BATADAL split
hour by hour, lights up compromised assets on the C-Town schematic, and draws the
compromise graph of each attack next to what LYNCEUS detected.

Run:  python -m lynceus demo        (after `python -m lynceus build`)
Open: demo/lynceus_live.html
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

from . import assets, network
from .data import batadal as B
from .detect import process_batadal as PB
from .store import EvidenceStore
from .htmlkit import inline_fonts

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).resolve().parent / "demo_template.html"
OUT = ROOT / "demo" / "lynceus_live.html"

# controllers named in the published attack descriptions
ATTACK_PLCS = {1: ["PLC9"], 2: ["PLC9"], 3: ["PLC2", "PLC1"], 4: ["PLC2", "PLC1"],
               8: ["PLC3"], 9: ["PLC3"], 12: ["PLC3"], 13: ["PLC5"], 14: ["PLC6"]}

DETECTOR_NAMES = {
    "residual": "Readings disagree with each other",
    "control_rule": "Pump state breaks the control rule",
    "novel_state": "Pump runs that never ran before",
    "replay": "Readings repeat an earlier block",
}


def _zone_geometry() -> dict:
    """Schematic elements of each zone: tank node, pump and valve links, sensor junctions."""
    out = {}
    for z, spec in assets.ZONES.items():
        out[z] = {"tank": z, "links": spec["actuators"],
                  "junctions": [p[2:] for p in spec["pressures"]],
                  "sensors": assets.zone_sensors(z)}
    return out


def _reports(store: EvidenceStore) -> dict:
    out = {}
    for iid, payload in store.db.execute("SELECT id, payload FROM reports"):
        r = json.loads(payload)
        inv = r.get("investigation", {}).get("output", {})
        exp = r.get("explanation", {}).get("output", {})
        out[iid] = {"hypothesis": inv.get("hypothesis"), "attack_type": inv.get("attack_type"),
                    "confidence": inv.get("confidence"), "title": exp.get("title"),
                    "summary": exp.get("summary"),
                    "techniques": [f"{t.get('id')} {t.get('name')}" for t in exp.get("techniques", [])
                                   if isinstance(t, dict)],
                    "actions": exp.get("recommended_actions", [])[:4]}
    return out


def export(split: str = "test", out: Path = OUT) -> Path:
    df = B.load(split)
    train1 = B.load("train1")
    model = pickle.load(open(ROOT / "data" / "processed" / "models" / "batadal_residual.pkl", "rb"))
    _, table = PB.detect(df, split, model, train1)
    idx = {t: i for i, t in enumerate(df.index)}
    store = EvidenceStore()

    def hour(ts: str) -> int:
        t = pd.Timestamp(ts)
        return idx.get(t, max(0, min(len(df) - 1, int((t - df.index[0]) / pd.Timedelta(hours=1)))))

    alerts = []
    for a in store.alerts_between(f"batadal:{split}", "0", "9"):
        alerts.append({"id": a["alert_id"], "detector": a["detector"],
                       "name": DETECTOR_NAMES.get(a["detector"], a["detector"]),
                       "zone": a["asset"], "t0": hour(a["t_start"]), "t1": hour(a["t_end"]),
                       "detail": a["detail"], "features": a["features"][:6]})
    alerts.sort(key=lambda a: a["t0"])
    reports = _reports(store)
    incidents = []
    for i in store.list_incidents(f"batadal:{split}", 200):
        incidents.append({"id": i["incident_id"], "zone": i["asset"], "t0": hour(i["t_start"]),
                          "t1": hour(i["t_end"]), "score": i["score"],
                          "detectors": sorted({a["detector"] for a in i["alerts"]}),
                          "report": reports.get(i["incident_id"])})
    attacks = []
    for a in B.attacks(split):
        attacks.append({"id": a.attack_id, "t0": idx[a.t_start], "t1": idx[a.t_end],
                        "description": a.description, "targets": list(a.targets),
                        "concealed": list(a.concealed), "plcs": ATTACK_PLCS.get(a.attack_id, []),
                        "zones": sorted(assets.zones_of_targets(a.targets))})
    cols = [c for c in df.columns if c != "label"]
    metrics = json.loads((ROOT / "eval" / "results" / "metrics.json").read_text())
    score = metrics["batadal"][split]["score"]
    data = {
        "split": split, "start": df.index[0].isoformat(), "hours": len(df),
        "columns": cols, "values": {c: df[c].round(2).tolist() for c in cols},
        "det": {"score": table["score"].round(2).tolist(),
                "flag": table["any"].astype(int).tolist()},
        "alerts": alerts, "incidents": incidents, "attacks": attacks,
        "zones": _zone_geometry(), "rules": assets.CONTROL_RULES,
        "network": network.load(),
        "metrics": {"S": round(score["S"], 3), "tpr": round(score["tpr"], 3),
                    "tnr": round(score["tnr"], 3),
                    "ttd": {a["attack_id"]: a["ttd_hours"] for a in score["attacks"]}},
    }
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__LYNCEUS_DATA__*/null", json.dumps(data, separators=(",", ":")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(inline_fonts(html), encoding="utf-8")
    return out
