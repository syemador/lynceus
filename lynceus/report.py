"""Render the README's result blocks from the stored result files.

Each block sits between `<!-- lynceus:NAME -->` and `<!-- /lynceus:NAME -->` markers. The text
inside is rebuilt from eval/results: metrics.json for BATADAL, and for one stage of the paper's
runs eval/results/<stage>/sweep.json (detection across the concealment grid, from the stage's
case set) and eval/results/<stage>/agents.json (the investigation scores of LYNCEUS with and
without the wire). `render` first refreshes those two files from the stage's run folders when
the runs exist on this machine, so the committed files always hold what the README shows. A
block whose result file is missing keeps its current text.
Run:  python -m lynceus report --stage suite
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
RUNS = ROOT / "runs"
README = ROOT / "README.md"
SWEEP_KEY = "cases_build__generator__modeled_net__ctown_wntr"
AGENT_KEYS = {"with the wire": "inv_main__lynceus_full__cases_all__ctown_wntr",
              "process witnesses only": "inv_coverage__process_only__cases_all__ctown_wntr"}
LEVELS = ["none", "replay", "replay_noisy", "replay_all", "replay_plant"]
LEVEL_NAMES = {"none": "No concealment", "replay": "Replay of the zone's level and pump readings",
               "replay_noisy": "Same replay with added noise",
               "replay_all": "Replay of every reading in the zone, pressures included",
               "replay_plant": "Replay of every reading in the plant"}
INJECTIONS = {"scada_server": "SCADA server", "network_mitm": "network", "plc": "PLC firmware"}
AGENT_ROWS = [("verdict_f1", "Verdict F1 (attack against benign)"),
              ("missed_attack_rate", "Missed attacks"), ("false_alarm_rate", "False alarms on benign cases"),
              ("cause_macro_f1", "Cause macro-F1 (five causes)"), ("asset_localization", "Asset localization"),
              ("concealment_recognized", "Concealment recognized"),
              ("assertion_support", "Assertions supported by their cited records"),
              ("bound_share", "Claims bound to an assertion")]


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _load(name: str) -> dict | None:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def batadal() -> str:
    m = _load("metrics.json")
    if not m:
        return None
    rows = ["| Split | S | S_TTD | S_CM | True positive rate | True negative rate |",
            "|---|---|---|---|---|---|"]
    for split, label in (("train2", "Training set 2 (tuning)"), ("test", "Test set (scored once)")):
        s = m["batadal"][split]["score"]
        rows.append(f"| {label} | {s['S']:.3f} | {s['S_TTD']:.3f} | {s['S_CM']:.3f} | "
                    f"{s['tpr']:.3f} | {s['tnr']:.3f} |")
    att = m["batadal"]["test"]["score"]["attacks"]
    det = sum(a["detected"] for a in att)
    ttd = ", ".join(f"attack {a['attack_id']}: {a['ttd_hours']} h" for a in att)
    return "\n".join(rows) + (f"\n\nOn the test set LYNCEUS detects {det} of {len(att)} attacks. "
                              f"Hours from each attack's start to the first alarm: {ttd}.")


def sweep_summary(truth: list[dict]) -> dict:
    """Detection per concealment cell over the harmful attack cases, with the whole stack and
    with the process detectors alone, and the benign cases that raised an incident."""
    cells = {}
    for t in truth:
        if t["kind"] != "attack" or not t.get("impacts"):
            continue
        c = cells.setdefault(f"{t['level']}@{t['injection']}" if t["injection"] else t["level"],
                             {"harmful": 0, "detected_full": 0, "detected_process": 0})
        c["harmful"] += 1
        c["detected_full"] += bool(t["detected_full"])
        c["detected_process"] += bool(t["detected_process"])
    benign = [t for t in truth if t["kind"] == "benign"]
    return {"cells": cells, "benign_cases": len(benign),
            "benign_detected_full": sum(bool(t["detected_full"]) for t in benign),
            "benign_detected_process": sum(bool(t["detected_process"]) for t in benign)}


def collect(stage: str, runs: Path = RUNS, results: Path = RESULTS) -> list[str]:
    """Refresh eval/results/<stage>/ from the stage's run folders; returns the files written."""
    out, written = Path(results) / stage, []
    truth = Path(runs) / stage / SWEEP_KEY / "r1" / "truth.jsonl"
    if truth.exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / "sweep.json").write_text(json.dumps(sweep_summary(_lines(truth)), indent=1) + "\n")
        written.append("sweep.json")
    agents = {}
    for label, key in AGENT_KEYS.items():
        run = Path(runs) / stage / key / "r1"
        if (run / "scores.json").exists():
            s = json.loads((run / "scores.json").read_text(encoding="utf-8"))
            m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            agents[label] = {"key": key, "cases": s.get("cases"), "errors": s.get("errors"),
                             "metrics": s.get("metrics", {}),
                             "model_sha256": m.get("model_sha256"), "platform": m.get("platform")}
    if agents:
        out.mkdir(parents=True, exist_ok=True)
        (out / "agents.json").write_text(json.dumps(agents, indent=1) + "\n")
        written.append("agents.json")
    return written


def sweep(stage: str) -> str | None:
    s = _load(f"{stage}/sweep.json")
    if not s:
        return None
    rows = ["| Readings replayed | Injected at | Harmful attacks | Detected, whole stack | "
            "Detected, process detectors alone |", "|---|---|---|---|---|"]
    for level in LEVELS:
        for inj in ([None] if level == "none" else list(INJECTIONS)):
            c = s["cells"].get(f"{level}@{inj}" if inj else level)
            if not c:
                continue
            rows.append(f"| {LEVEL_NAMES[level]} | {INJECTIONS.get(inj, 'none')} | {c['harmful']} | "
                        f"{c['detected_full']} | {c['detected_process']} |")
    return ("\n".join(rows) + f"\n\nOf the {s['benign_cases']} benign cases, {s['benign_detected_full']} "
            f"raised an incident with the whole stack and {s['benign_detected_process']} with the "
            f"process detectors alone (stage `{stage}`).")


def agents(stage: str) -> str | None:
    a = _load(f"{stage}/agents.json")
    if not a:
        return None
    labels = list(a)
    rows = ["| Metric | " + " | ".join(f"LYNCEUS, {k}" for k in labels) + " |",
            "|---" * (len(labels) + 1) + "|"]
    for key, name in AGENT_ROWS:
        vals = [a[k]["metrics"].get(key) for k in labels]
        rows.append(f"| {name} | " + " | ".join("n/a" if v is None else f"{v:.3f}" for v in vals) + " |")
    first = a[labels[0]]
    return ("\n".join(rows) + f"\n\n{first['cases']} cases per column (stage `{stage}`, first "
            f"repeat), on {first['platform']}, model file SHA-256 `{(first['model_sha256'] or '')[:12]}`.")


BLOCKS = {"batadal": lambda stage: batadal(), "sweep": sweep, "agents": agents}


def render(path: Path = README, stage: str = "suite") -> list[str]:
    collect(stage)
    text = path.read_text(encoding="utf-8")
    done = []
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- lynceus:{name} -->\n)(.*?)(<!-- /lynceus:{name} -->)", re.S)
        body = fn(stage)
        if body is not None and pat.search(text):  # no result file here: keep the stored text
            text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(3), text)
            done.append(name)
    path.write_text(text, encoding="utf-8")
    return done
