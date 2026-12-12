"""Export the red-team campaign as a page that plays like a video: demo/lynceus_redteam.html."""
from __future__ import annotations

import json
from pathlib import Path

from .plant import NETWORK, NETWORK_EDGES, PLCS
from ..htmlkit import inline_fonts

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).resolve().parent / "view_template.html"
OUT = ROOT / "demo" / "lynceus_redteam.html"
CAMPAIGN = ROOT / "eval" / "results" / "campaign.json"
TANKS = [f"T{i}" for i in range(1, 8)]
MAX_LEVELS = {"T1": 6.5, "T2": 5.9, "T3": 6.75, "T4": 4.7, "T5": 4.5, "T6": 5.5, "T7": 5.0}


def graph(episodes: list[dict]) -> dict:
    nodes = [{"id": n["id"], "layer": n["layer"], "label": n["label"]} for n in NETWORK]
    for p, s in PLCS.items():
        title = f"{p}: controls {', '.join(s['controls']) or 'nothing'}; measures {', '.join(s['measures']) or 'nothing'}"
        if s.get("inferred"):
            title += " (role inferred)"
        nodes.append({"id": p, "layer": 3, "label": p, "title": title})
    acts = [a for s in PLCS.values() for a in s["controls"]]
    for a in acts:
        nodes.append({"id": a, "layer": 4, "label": a, "title": "pump" if a.startswith("PU") else "valve"})
    for t in TANKS:
        nodes.append({"id": f"L_{t}", "layer": 4, "label": f"{t} level", "title": f"level transmitter L_{t}"})
    for t in TANKS:
        nodes.append({"id": t, "layer": 5, "label": f"Tank {t}"})
    edges = {(a, b): l for a, b, l in NETWORK_EDGES}
    for p, s in PLCS.items():
        edges[("SCADA", p)] = "polls"
        edges[("EWS", p)] = "programs"
        for a in s["controls"]:
            edges[(p, a)] = "drives"
        for lvl in s["measures"]:
            edges[(p, lvl)] = "reads"
    for t in TANKS:
        edges[(f"L_{t}", t)] = "measures"
    zone_of = {}
    from ..assets import ZONES
    for z, spec in ZONES.items():
        for a in spec["actuators"]:
            zone_of[a] = z
    for a in acts:
        edges[(a, zone_of[a])] = "feeds"
    for ep in episodes:  # every hop an attack used, including PLC-to-PLC links and replay to the HMI
        for a, b, l in ep["path"]:
            edges.setdefault((a, b), l)
        for a in ep["actuators"]:
            edges.setdefault((a, ep["zone"]), "feeds")
        edges.setdefault((ep["plc"], "HMI"), "T0856 Spoof Reporting Message")
        edges.setdefault(("SCADA", "HMI"), "operator view")
    return {"nodes": nodes, "edges": [{"a": a, "b": b, "label": l} for (a, b), l in edges.items()]}


def export(campaign: Path = CAMPAIGN, out: Path = OUT) -> Path:
    data = json.loads(campaign.read_text())
    eps = data["episodes"]
    typical = {t: round(MAX_LEVELS[t] * 0.55, 2) for t in TANKS}
    page = {"summary": data["summary"], "planner": data["planner"], "episodes": eps,
            "graph": graph(eps), "max_levels": MAX_LEVELS, "typical": typical}
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__CAMPAIGN__*/null", json.dumps(page, separators=(",", ":")))
    out.write_text(inline_fonts(html), encoding="utf-8")
    return out
