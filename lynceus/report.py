"""Render the README's result blocks from the stored result files.

Each block sits between `<!-- lynceus:NAME -->` and `<!-- /lynceus:NAME -->` markers. The text
inside is rebuilt from eval/results/*.json, so the README always shows the last measured
run. A block whose result file is missing on this machine keeps its current text.
Run:  python -m lynceus report
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
README = ROOT / "README.md"

GAS_ORDER = ["Recon", "MFCI", "DoS", "NMRI", "CMRI", "MSCI", "MPCI"]
GAS_NAMES = {"Recon": "Reconnaissance", "MFCI": "Malicious function code injection",
             "DoS": "Denial of service", "NMRI": "Naive malicious response injection",
             "CMRI": "Complex malicious response injection",
             "MSCI": "Malicious state command injection",
             "MPCI": "Malicious parameter command injection"}
LEVEL_NAMES = {"none": "No concealment", "replay": "Replay of the zone's level and pump readings",
               "replay_noisy": "Same replay with added noise",
               "replay_all": "Replay of every reading in the zone, pressures included",
               "replay_plant": "Replay of every reading in the plant from the SCADA server"}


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


def gas() -> str:
    m = _load("metrics.json")
    if not m:
        return None
    g = m["gas"]
    rows = ["| Attack class | Network-layer recall | Process-layer recall |", "|---|---|---|"]
    for c in GAS_ORDER:
        rows.append(f"| {GAS_NAMES[c]} ({c}) | {g['network'][c]['tpr']:.3f} | {g['process'][c]['tpr']:.3f} |")
    e = g["either_layer_binary"]
    return "\n".join(rows) + (
        f"\n\nWith either layer flagging, held-out binary detection reaches recall {e['tpr']:.3f} at "
        f"precision {e['precision']:.3f} (F1 {e['f1']:.3f}). The {g['split']['test_rows']:,} held-out "
        f"transactions produce {g['n_alerts']:,} alerts and {g['n_incidents']} incidents, "
        f"{g['incidents_with_both_layers']} of them with alerts from both layers.")


def agents() -> str:
    a = _load("agents_test.json")
    if not a:
        return None
    cited = f"{a['fully_cited_rate']:.0%}" if a.get("fully_cited_rate") is not None else "none"
    out = (f"Over the {a['attacks']} BATADAL test attacks, the investigation agent named an asset "
           f"the attack touched in {a['asset_hit_rate']:.0%} of cases, and {cited} of the "
           f"{a['claims']} claims across all three agents cited evidence that exists in the store.")
    if a.get("failed"):
        out += (f" The agents did not finish on {a['failed']} of the attacks; each of those counts as "
                "a miss, and its error is in agents_test.json.")
    rows = [r for r in a.get("per_attack", []) if r.get("incident") and "error" not in r]
    if rows:
        out += ("\n\n| Attack | Incident | Assets the agent named | Assets the attack touched |"
                "\n|---|---|---|---|\n" + "\n".join(
                    f"| {r['attack_id']} | `{r['incident']}` | {', '.join(r['named_assets']) or 'none'} | "
                    f"{', '.join(r['true_assets'])} |" for r in rows))
    m = a.get("model")
    if m:
        where = (f"served by llama.cpp {m['runtime']} on this machine" if m.get("local")
                 else f"served at {m['base_url']}")
        out += (f"\n\nMeasured with `{m['alias']}`"
                + (f" (`{m['file']}`, SHA-256 `{m['sha256'][:12]}`)" if m.get("file") else "")
                + f", {where}, on {m['platform']}, with temperature {m['temperature']}, top-p "
                  f"{m['top_p']} and seed {m['seed']}.")
    return out


def honeypot() -> str:
    h = _load("honeypot.json")
    if not h:
        return None
    out = "| Probe step | The decoy's answer |\n|---|---|\n" + "\n".join(
        f"| {s['step']} | {s['answer']} |" for s in h["session"])
    for i in h["incidents"]:
        out += (f"\n\nThe session raises incident `{i['incident_id']}` (score {i['score']}) from "
                f"{i['source']}, with the detectors "
                + ", ".join(f"`{d}`" for d in i["detectors"]) + ":\n\n"
                + "\n".join(f"- {d}" for d in i["alerts"]))
    start = h["clock_start"][:16].replace("T", " ")
    out += (f"\n\nThe decoys run on a clock that starts at {start} UTC and advances one second per "
            "reading, so every run gives the same log, register values and incident ID.")
    return out


def redteam() -> str:
    r = _load("redteam.json")
    if not r:
        return None
    s, man = r["summary"], r["manifest"]
    cov = s["coverage"]
    every = all(lv["harmful_attacks"] == s["vulnerabilities"] for lv in s["by_concealment"])
    out = (f"The {r['planner']} planner ran {s['episodes']} attacks and completed "
           f"{cov['actions_complete']} of {cov['actions_total']} actions on the attack surface. "
           f"{s['vulnerabilities']} actions harm the process. "
           + ("Each harmful action was repeated under every concealment level against the same "
              "simulated week, so only the data SCADA reports changes between tests.\n\n" if every else
              "Harmful actions were repeated under the concealment levels the planner chose, always "
              "against the same simulated week as the action's first test.\n\n")
           + "| Concealment | Harmful attacks | Detected during the attack | Missed | Median hours to first alarm |\n"
           "|---|---|---|---|---|\n")
    for lv in s["by_concealment"]:
        med = lv["median_ttd_hours"]
        out += (f"| {LEVEL_NAMES.get(lv['concealment'], lv['concealment'])} | {lv['harmful_attacks']} | "
                f"{lv['detected']} | {lv['missed']} | {med if med is not None else 'none'} |\n")
    missed = [f["action"] for f in r["findings"] if f.get("gap")]
    if missed:
        out += (f"\nLYNCEUS missed {len(missed)} harmful actions under some concealment: "
                f"{', '.join(f'`{m}`' for m in missed)}.\n")
    levels = {lv["concealment"]: lv for lv in s["by_concealment"]}
    plant = levels.get("replay_plant", {}).get("peak_over_threshold")
    others = [lv["peak_over_threshold"]["median"] for k, lv in levels.items()
              if k != "replay_plant" and lv.get("peak_over_threshold")]
    if plant and others:
        out += ("\nThe highest anomaly score during each attack, divided by the alarm threshold, shows "
                "how firmly LYNCEUS sees the attack. Under plant-wide replay the ratio runs from "
                f"{plant['min']:.2f} to {plant['max']:.2f} (median {plant['median']:.2f}); under the other "
                f"levels its median runs from {min(others):.1f} to {max(others):.1f}.")
        if plant["max"] < 1.5:
            out += (" Plant-wide replays sit at the threshold, so whether each one lands in the detected "
                    "or the missed column turns on small numerical differences, and another machine "
                    "splits that row differently. Process data alone does not reliably catch "
                    "plant-wide replay.")
        out += "\n"
    out += (f"\nMeasured on {man['platform']} with Python {man['python']}, WNTR {man['wntr']} and "
            f"scikit-learn {man['scikit_learn']}; the blue team's alarm threshold was "
            f"{man['blue_threshold']}. Hydraulic and gradient-boosting numerics differ slightly between "
            "platforms, and the differences move attacks whose peak score sits near the threshold "
            "between the detected and missed columns.")
    return out


BLOCKS = {"batadal": batadal, "gas": gas, "agents": agents, "redteam": redteam,
          "honeypot": honeypot}


def render(path: Path = README) -> list[str]:
    text = path.read_text(encoding="utf-8")
    done = []
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- lynceus:{name} -->\n)(.*?)(<!-- /lynceus:{name} -->)", re.S)
        body = fn()
        if body is not None and pat.search(text):  # no result file here: keep the stored text
            text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(3), text)
            done.append(name)
    path.write_text(text, encoding="utf-8")
    return done
