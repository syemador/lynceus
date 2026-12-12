"""Experiment scope for the LYNCEUS paper: the sealed case split, the run keys, and their counts.

Run once to fix the split; later runs only regenerate the key tables from the same split.

    python eval/scope/run_keys.py            # writes run_keys.csv, experiments.csv, prints counts
    python eval/scope/run_keys.py --markdown # also prints the tables for the scope document

A run key is experiment__method__protocol__domain. Every phase runs the same keys: phase A
(smoke) and phase B (E1) on development cases, phase C (the suite) on the sealed evaluation cases.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SPLIT = HERE / "case_split.json"
SPLIT_SEED = 20261212

# Concealment grid: no concealment, or one of four replay levels injected at one of three places.
LEVELS = ["replay", "replay_noisy", "replay_all", "replay_plant"]
INJECTION = ["scada_server", "network_mitm", "plc"]
VARIANTS = [("none", None)] + [(lv, inj) for lv in LEVELS for inj in INJECTION]

BENIGN = ["pump_trip", "pipe_leak", "sensor_stuck", "sensor_drift", "demand_surge", "network_loss"]
BENIGN_PER_TYPE = {"dev": 5, "eval": 10}

# DHALSIM C-Town (Zenodo 7957058): scenario folders and the attack each one holds
DHALSIM = {"dev": {"attacks": ["anomaly_ctown_output_01"], "no_attack": ["anomaly_ctown_output_07"],
                   "normal_batches": list(range(0, 27)), "benign_windows": 6},
           "eval": {"attacks": ["anomaly_ctown_output_02", "anomaly_ctown_output_03",
                                "anomaly_ctown_output_04", "anomaly_ctown_output_05",
                                "anomaly_ctown_output_06"],
                    "no_attack": ["anomaly_ctown_output_08"],
                    "normal_batches": list(range(27, 53)), "benign_windows": 12}}


def kind_of(action: str) -> str:
    if action.startswith("L_"):
        return action.split("-", 1)[1]
    return action.split("-", 1)[1]


def make_split() -> dict:
    """Stratified, seeded split of the harmful actions: one per kind for development, the rest
    for evaluation, and two per kind of the evaluation actions for the core set."""
    findings = json.loads((ROOT / "eval" / "results" / "redteam.json").read_text())["findings"]
    harmful = sorted(f["action"] for f in findings)
    rng = np.random.default_rng(SPLIT_SEED)
    by_kind: dict[str, list[str]] = {}
    for a in harmful:
        by_kind.setdefault(kind_of(a), []).append(a)
    dev, ev, core = [], [], []
    for k in sorted(by_kind):
        acts = list(by_kind[k])
        rng.shuffle(acts)
        dev.append(acts[0])
        rest = sorted(acts[1:])
        ev += rest
        pick = list(rest)
        rng.shuffle(pick)
        core += pick[:2]
    from lynceus.store import EvidenceStore
    from lynceus.data import batadal as B
    store = EvidenceStore()
    bat = {}
    for split, name in (("train2", "dev"), ("test", "eval")):
        atk = B.attacks(split)
        inc = store.list_incidents(f"batadal:{split}", limit=5000)
        benign = [i["incident_id"] for i in inc
                  if not any(i["t_start"] <= a.t_end.isoformat() and i["t_end"] >= a.t_start.isoformat()
                             for a in atk)]
        bat[name] = {"split": split, "attacks": len(atk), "benign_incidents": sorted(benign)}
    return {"seed": SPLIT_SEED, "source": "eval/results/redteam.json findings (36 harmful actions)",
            "actions": {"dev": sorted(dev), "eval": sorted(ev), "core": sorted(core)},
            "variants": [f"{lv}@{inj}" if inj else lv for lv, inj in VARIANTS],
            "benign": {"types": BENIGN, "per_type": BENIGN_PER_TYPE},
            "sim_seed_ranges": {"dev": [10000, 10999], "eval": [20000, 20999]},
            "dhalsim": DHALSIM, "batadal": bat}


def case_counts(sp: dict) -> dict:
    nv = len(sp["variants"])
    nb = {s: len(BENIGN) * BENIGN_PER_TYPE[s] for s in ("dev", "eval")}
    dh = {s: len(DHALSIM[s]["attacks"]) + len(DHALSIM[s]["no_attack"]) + DHALSIM[s]["benign_windows"]
          for s in ("dev", "eval")}
    bat = {s: sp["batadal"][s]["attacks"] + len(sp["batadal"][s]["benign_incidents"]) for s in ("dev", "eval")}
    return {
        ("cases_all", "ctown_wntr"): {"dev": len(sp["actions"]["dev"]) * nv + nb["dev"],
                                      "eval": len(sp["actions"]["eval"]) * nv + nb["eval"]},
        ("cases_core", "ctown_wntr"): {"dev": len(sp["actions"]["dev"]) * nv + nb["dev"],
                                       "eval": len(sp["actions"]["core"]) * nv + nb["eval"]},
        ("recorded", "ctown_dhalsim"): dh,
        ("original", "batadal"): bat, ("renamed", "batadal"): bat,
    }


def model_calls(method: str) -> int:
    """Upper bound on model requests per case, from the round limits in config.yaml."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    r = {k: v.get("max_tool_rounds", 0) for k, v in cfg["agents"].items()}
    chain = (r["triage"] + 1) + (r["investigate"] + 1) + (r["explain"] + 1)
    if method in ("no_tool", "hydrojev_question"):
        return 1
    if method == "react_single":
        return r["triage"] + r["investigate"] + 1
    if method == "no_validator":
        return chain
    return chain + 3  # one citation repair round per agent


# (experiment, method, protocol, domain, runs_on) for every experiment with its own runs
OWN = [
    ("net_calibration", "dhalsim_normal", "std", "ctown_dhalsim", "cpu"),
    ("cases_build", "generator", "modeled_net", "ctown_wntr", "cpu"),
    ("cases_build", "ingest", "recorded", "ctown_dhalsim", "cpu"),
    ("bat_benchmark", "lynceus", "std", "batadal", "cpu"),
    ("bat_benchmark", "pasad", "std", "batadal", "cpu"),
    ("bat_benchmark", "erba_ae", "std", "batadal", "cpu"),
    ("bat_benchmark", "cusum", "std", "batadal", "cpu"),
    ("det_replay_robust", "lag_correlation", "std", "batadal", "cpu"),
    ("det_replay_robust", "lag_correlation", "cases_all", "ctown_wntr", "cpu"),
    ("det_coverage", "pasad", "cases_all", "ctown_wntr", "cpu"),
    ("det_coverage", "erba_ae", "cases_all", "ctown_wntr", "cpu"),
    ("det_coverage", "cusum", "cases_all", "ctown_wntr", "cpu"),
    ("det_far_curve", "lynceus", "threshold_sweep", "ctown_wntr", "cpu"),
    ("inv_main", "lynceus_full", "cases_all", "ctown_wntr", "llm"),
    ("inv_main", "react_single", "cases_core", "ctown_wntr", "llm"),
    ("inv_main", "no_tool", "cases_core", "ctown_wntr", "llm"),
    ("inv_main", "hydrojev_question", "cases_core", "ctown_wntr", "llm"),
    ("inv_main", "hydrojev_screen", "cases_core", "ctown_wntr", "cpu"),
    ("inv_coverage", "process_only", "cases_all", "ctown_wntr", "llm"),
    ("inv_ablation", "no_hint", "cases_core", "ctown_wntr", "llm"),
    ("inv_ablation", "no_ppa", "cases_core", "ctown_wntr", "llm"),
    ("inv_ablation", "no_validator", "cases_core", "ctown_wntr", "llm"),
    ("inv_ablation", "no_repair", "cases_core", "ctown_wntr", "llm"),
    ("inv_onsite", "no_grammar", "cases_core", "ctown_wntr", "llm"),
    ("inv_onsite", "small_model", "cases_core", "ctown_wntr", "llm"),
    ("inv_paired", "lynceus_full", "recorded", "ctown_dhalsim", "llm"),
    ("inv_paired", "process_only", "recorded", "ctown_dhalsim", "llm"),
    ("bat_contam", "lynceus_full", "original", "batadal", "llm"),
    ("bat_contam", "lynceus_full", "renamed", "batadal", "llm"),
]

# Which paper floats each group of own-run experiments feeds
FEEDS = {
    "net_calibration": "Figure A1",
    "cases_build": "Tables 1 and 2, Figure 3",
    "bat_benchmark": "Table A1",
    "det_replay_robust": "Figure 3, Table A1",
    "det_coverage": "Figure 3",
    "det_far_curve": "Figure 4",
    "inv_main": "Figure 5, Tables 3, 4 and 6, Figure A2",
    "inv_coverage": "Figure 5, Table 6",
    "inv_ablation": "Tables 4, 5 and 6",
    "inv_onsite": "Table 6",
    "inv_paired": "Table 7",
    "bat_contam": "Table A1",
}

# Paper floats with no runs of their own: what each one reads
READING = [
    ("tm_witness_grid", "Table 1, p3", "which witnesses survive in each concealment cell, measured on the cases",
     ["cases_build__generator__modeled_net__ctown_wntr"]),
    ("cases_composition", "Table 2, p6", "case counts by class, coverage level and injection point",
     ["cases_build__generator__modeled_net__ctown_wntr", "cases_build__ingest__recorded__ctown_dhalsim"]),
    ("det_coverage_fig", "Figure 3, p7", "detection rate and peak score over threshold per coverage level",
     ["cases_build__generator__modeled_net__ctown_wntr", "det_coverage__*", "det_replay_robust__*__ctown_wntr"]),
    ("det_far_fig", "Figure 4, p7", "undetected impact against false-alarm rate as the threshold moves",
     ["det_far_curve__lynceus__threshold_sweep__ctown_wntr"]),
    ("inv_coverage_fig", "Figure 5, p8", "investigation accuracy per coverage level and injection point",
     ["inv_main__lynceus_full__cases_all__ctown_wntr", "inv_coverage__process_only__cases_all__ctown_wntr"]),
    ("inv_main_table", "Table 3, p8", "LYNCEUS against the baselines on the core cases",
     ["inv_main__*"]),
    ("inv_support_table", "Table 4, p9", "citation existence and assertion support, before and after repair, "
     "and the share of claims bound to an assertion", ["inv_main__lynceus_full__cases_all__ctown_wntr", "inv_ablation__no_validator__*"]),
    ("inv_ablation_table", "Table 5, p9", "what each part of LYNCEUS adds", ["inv_ablation__*",
                                                                             "inv_main__lynceus_full__*"]),
    ("inv_onsite_table", "Table 6, p10", "tool-call validity, repair rate, latency and seed spread on the laptop",
     ["inv_main__*", "inv_coverage__*", "inv_ablation__*", "inv_onsite__*"]),
    ("inv_paired_table", "Table 7, p10", "investigation on DHALSIM's emulated network-and-process scenarios",
     ["inv_paired__*"]),
    ("bat_table", "Table A1, appendix", "BATADAL leaderboard, detector baselines and the renamed-asset check",
     ["bat_benchmark__*", "bat_contam__*", "det_replay_robust__*__batadal"]),
    ("net_calibration_fig", "Figure A1, appendix", "modeled network loss and delay against DHALSIM's",
     ["net_calibration__dhalsim_normal__std__ctown_dhalsim", "cases_build__generator__modeled_net__ctown_wntr"]),
    ("case_study_fig", "Figure A2, appendix", "one investigation transcript under plant-wide replay",
     ["inv_main__lynceus_full__cases_all__ctown_wntr"]),
]


def keys(sp: dict) -> list[dict]:
    counts = case_counts(sp)
    rows = []
    for exp, method, protocol, domain, runs_on in OWN:
        c = counts.get((protocol, domain))
        llm = runs_on == "llm"
        rows.append({
            "key": f"{exp}__{method}__{protocol}__{domain}", "experiment": exp, "method": method,
            "protocol": protocol, "domain": domain, "runs_on": "laptop GPU (local model)" if llm else "laptop CPU",
            "dev_cases": c["dev"] if c else "", "eval_cases": c["eval"] if c else "",
            "smoke_slice": "1 development case" if llm else "planner-sized development slice",
            "model_calls_max_per_case": model_calls(method) if llm else 0,
            "phase_A_runs": 3, "phase_B_runs": 1, "phase_C_runs": 3})
    return rows


def main():
    if not SPLIT.exists():
        SPLIT.write_text(json.dumps(make_split(), indent=2))
    sp = json.loads(SPLIT.read_text())
    rows = keys(sp)
    with open(HERE / "run_keys.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    own_names = Counter(f"{r['experiment']}_{r['method']}" for r in rows)
    with open(HERE / "experiments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "group", "paper_place", "shows", "runs", "suite_runs"])
        for name, n_keys in own_names.items():
            exp = next(r["experiment"] for r in rows if name.startswith(r["experiment"] + "_"))
            ks = [r["key"] for r in rows if f"{r['experiment']}_{r['method']}" == name]
            w.writerow([name, "own runs", FEEDS[exp], "", "; ".join(ks), 3 * n_keys])
        for name, place, shows, reads in READING:
            w.writerow([name, "reading", place, shows, "reads " + "; ".join(reads), 0])
    llm = [r for r in rows if r["model_calls_max_per_case"]]
    n = len(rows)
    inv = {"A": 3 * len(llm), "B": sum(r["dev_cases"] for r in llm),
           "C": 3 * sum(r["eval_cases"] for r in llm)}
    calls = {"A": 3 * sum(r["model_calls_max_per_case"] for r in llm),
             "B": sum(r["dev_cases"] * r["model_calls_max_per_case"] for r in llm),
             "C": 3 * sum(r["eval_cases"] * r["model_calls_max_per_case"] for r in llm)}
    print(f"keys N = {n} ({len(llm)} on the local model, {n - len(llm)} on the CPU)")
    print(f"experiment names: {len(own_names)} with own runs, {len(READING)} reading, 0 already done")
    print("cases:", {f"{p}/{d}": c for (p, d), c in case_counts(sp).items()})
    for ph, runs in (("A", 3 * n), ("B", n), ("C", 3 * n)):
        print(f"phase {ph}: {runs} runs, {inv[ph]} agent investigations, at most {calls[ph]} model requests")
    print("split:", {k: len(v) for k, v in sp["actions"].items()}, "variants per action:", len(sp["variants"]))
    if "--markdown" in sys.argv:
        print("\n| Key | Runs on | Dev cases | Eval cases | Max requests per case |\n|---|---|---|---|---|")
        for r in rows:
            print(f"| `{r['key']}` | {r['runs_on']} | {r['dev_cases']} | {r['eval_cases']} | "
                  f"{r['model_calls_max_per_case']} |")


if __name__ == "__main__":
    main()
