"""Export the attack sweep of a case set as a page that plays like a video:
demo/lynceus_redteam.html.

`export` reads a case set folder written by `lynceus/cases/build.py`; `latest_cases` finds the
newest WNTR case set the experiment harness built (suite first, then E1, then smoke). The page
shows every attack case in spec order: the action's path through the plant, the zone's actual readings
and the readings the historian reports (traces.jsonl), the residual score with the hourly flag of
any detector, and the truth record's impacts and detection (truth.jsonl). An episode's concealment
is the case's replay level and `injection` names where the replay happens.
"""
from __future__ import annotations

import json
from pathlib import Path

from .plant import CONCEALMENT, CONCEALMENT_TEXT, NETWORK, NETWORK_EDGES, PLCS, attack_surface
from ..htmlkit import inline_fonts

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).resolve().parent / "view_template.html"
OUT = ROOT / "demo" / "lynceus_redteam.html"
TANKS = [f"T{i}" for i in range(1, 8)]
MAX_LEVELS = {"T1": 6.5, "T2": 5.9, "T3": 6.75, "T4": 4.7, "T5": 4.5, "T6": 5.5, "T7": 5.0}
ACTUATORS = {a for s in PLCS.values() for a in s["controls"]}
INJECTION_TEXT = {"scada_server": "on the SCADA server", "network_mitm": "in the network",
                  "plc": "in the PLC firmware"}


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


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def page_from_cases(cases_root: Path) -> dict:
    """Page data from a case set folder: one episode per attack case, in spec order."""
    cases_root = Path(cases_root)
    traces = {t["case_id"]: t for t in _lines(cases_root / "traces.jsonl")}
    surface = {a.action_id: a for a in attack_surface()}
    eps = []
    for truth in _lines(cases_root / "truth.jsonl"):
        if truth["kind"] != "attack":
            continue
        a, tr = surface[truth["action"]], traces[truth["case_id"]]
        level, injection = truth["level"], truth["injection"]
        text = CONCEALMENT_TEXT[level]
        if injection:
            text += f" {INJECTION_TEXT[injection]}"
        eps.append({
            "case_id": truth["case_id"], "action": a.action_id, "step": len(eps) + 1,
            "description": a.describe(), "kind": a.kind, "intent": a.intent, "plc": a.plc,
            "zone": a.zone, "actuators": [x for x in truth["assets"] if x in ACTUATORS],
            "path": a.path, "techniques": truth["techniques"], "concealment": level,
            "injection": injection, "variant": level if not injection else f"{level}@{injection}",
            "concealment_text": text, "impacts": truth["impacts"], "detected": tr["detected"],
            "ttd_hours": tr["ttd_hours"], "detected_after_end": tr["detected_after_end"],
            "peak_over_threshold": truth["peak_over_threshold"], "detectors": tr["detectors"],
            "top_sensors": tr["top_sensors"], "window": tr["window"],
            "trace_start": tr["trace_start"],
            "trace": {"true": tr["true"], "reported": tr["reported"], "score": tr["score"],
                      "flag": tr["flag"]}})
    variants = []
    for e in eps:
        if e["variant"] not in variants:
            variants.append(e["variant"])
    variants.sort(key=lambda v: (CONCEALMENT.index(v.split("@")[0]), v))
    harmful = [e for e in eps if e["impacts"]]
    summary = {"episodes": len(eps), "actions": len({e["action"] for e in eps}),
               "harmful_cases": len(harmful),
               "missed": sum(not e["detected"] for e in harmful)}
    return {"summary": summary, "planner": "case sweep", "episodes": eps, "variants": variants}


CASES_KEY = "cases_build__generator__modeled_net__ctown_wntr"


def latest_cases(runs: Path = ROOT / "runs") -> Path | None:
    """The newest WNTR case set in the harness's run folders: suite, then E1, then smoke."""
    for stage in ("suite", "e1", "smoke"):
        root = Path(runs) / stage / CASES_KEY / "r1"
        if (root / "truth.jsonl").exists() and (root / "traces.jsonl").exists():
            return root
    return None


def export(cases: Path | None = None, out: Path = OUT) -> Path:
    """Write the page from a case set folder, by default the newest one the harness built."""
    cases = cases or latest_cases()
    if cases is None:
        raise FileNotFoundError("no case set yet: build one with "
                                f"python -m lynceus run {CASES_KEY} --stage smoke --repeat 1")
    data = page_from_cases(cases)
    eps = data["episodes"]
    typical = {t: round(MAX_LEVELS[t] * 0.55, 2) for t in TANKS}
    page = {"summary": data["summary"], "planner": data["planner"], "episodes": eps,
            "graph": graph(eps), "max_levels": MAX_LEVELS, "typical": typical}
    if "variants" in data:
        page["variants"] = data["variants"]
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__CAMPAIGN__*/null", json.dumps(page, separators=(",", ":")))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(inline_fonts(html), encoding="utf-8")
    return out
