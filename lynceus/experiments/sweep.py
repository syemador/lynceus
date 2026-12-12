"""Detection and undetected impact as the detection threshold moves (Urbina et al., CCS 2016).

For each factor from 0.5 to 2.0 in steps of 0.1, the residual detector's threshold becomes the
blue team's threshold times the factor. The rule detectors (control rule, novel state, replay)
and the network detectors have no threshold and keep their alarms at every factor. An attack
case counts as detected when an alarm falls inside its attack window; a harmful attack (one with
a physical impact) that no alarm catches adds to the undetected impact. A false alarm is any
alarm after the smoothing warm-up on a benign case or on a held-out normal week of the case set.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = [round(0.5 + 0.1 * i, 1) for i in range(16)]
WARMUP_HOURS = 12


def _process_alarms(blue, df: pd.DataFrame, replay_corr):
    """The residual score per hour (before rounding) and the alarms of the detectors that have
    no threshold, as redteam/blue.py raises them."""
    from ..redteam import blue as BT
    score = blue.model.hourly_score(blue.model.zscores(df))
    det = BT.detect(blue, df)
    replay = det["replay"]
    if replay_corr is not None:
        flags = replay_corr(df, baseline=blue.baseline)
        replay = flags.any(axis=1) if hasattr(flags, "columns") else flags.astype(bool)
    fixed = (det["control_rule"] | det["novel_state"] | replay).to_numpy(bool)
    return score, fixed


def _network_hours(store, dataset: str, start: pd.Timestamp, n: int) -> set[int]:
    hours = set()
    for a in store.alerts_between(dataset, "0", "9"):
        if a.get("layer") != "network":
            continue
        lo = int(np.floor((pd.Timestamp(a["t_start"]) - start) / pd.Timedelta(hours=1)))
        hi = int(np.floor((pd.Timestamp(a["t_end"]) - start) / pd.Timedelta(hours=1)))
        hours |= set(range(max(lo, 0), min(hi, n - 1) + 1))
    return hours


def run(cases_root: Path, factors: list[float] = FACTORS, *, case_ids: list[str] | None = None,
        blue=None, log=print) -> dict:
    """The sweep over a case set: per factor, detected attacks, missed harmful attacks and
    false alarms on the benign cases and the held-out normal weeks."""
    from ..detect import process_batadal as PB
    from .registry import ReadOnlyStore, historian, load_blue, store_weeks
    from .score import _window
    root = Path(cases_root)
    blue = blue if blue is not None else load_blue()
    replay_corr = getattr(PB, "replay_corr_flags", None)
    store = ReadOnlyStore(root / "evidence.sqlite")
    wanted = set(case_ids) if case_ids is not None else None
    cases = [json.loads(x) for x in (root / "cases.jsonl").read_text(encoding="utf-8").splitlines()
             if x.strip()]
    cases = [c for c in cases if wanted is None or c["case_id"] in wanted]
    truth = {t["case_id"]: t for t in (json.loads(x) for x in
             (root / "truth.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    weeks = []  # (kind, attack window, impacts, residual score, fixed alarms, network hours)
    for c in cases:
        t = truth[c["case_id"]]
        df = historian(store, c["dataset"])
        score, fixed = _process_alarms(blue, df, replay_corr)
        net = _network_hours(store, c["dataset"], df.index[0], len(df))
        kind = "attack" if t.get("kind") == "attack" else "benign"
        window = _window(t, df.index[0].isoformat()) if kind == "attack" else None
        weeks.append((kind, window, list(t.get("impacts") or []), score, fixed, net))
    for df in store_weeks(store):
        score, fixed = _process_alarms(blue, df, replay_corr)
        weeks.append(("normal", None, [], score, fixed, set()))
    count = {k: sum(w[0] == k for w in weeks) for k in ("attack", "benign", "normal")}
    harmful = sum(1 for w in weeks if w[0] == "attack" and w[2])
    curve = []
    for f in factors:
        threshold = float(blue.threshold) * f
        model = copy.copy(blue.model)
        model.cfg = dataclasses.replace(blue.model.cfg, threshold=threshold)
        detected = missed = impacts = alarms_benign = alarms_normal = 0
        for kind, window, hurt, score, fixed, net in weeks:
            alarm = model.flags(score).to_numpy(bool) | fixed
            alarm[:WARMUP_HOURS] = False
            for h in net:
                alarm[h] = True
            if kind == "attack":
                s, e = window
                hit = bool(alarm[s:e].any())
                detected += hit
                if hurt and not hit:
                    missed, impacts = missed + 1, impacts + len(hurt)
            elif alarm.any():
                alarms_benign += kind == "benign"
                alarms_normal += kind == "normal"
        quiet = count["benign"] + count["normal"]
        curve.append({"factor": f, "threshold": round(threshold, 6), "detected": detected,
                      "detection_rate": detected / count["attack"] if count["attack"] else None,
                      "missed_harmful": missed, "undetected_impacts": impacts,
                      "false_alarms_benign": alarms_benign, "false_alarms_baseline": alarms_normal,
                      "false_alarm_rate": (alarms_benign + alarms_normal) / quiet if quiet else None})
    log(f"threshold sweep: {len(factors)} factors over {count['attack']} attack cases, "
        f"{count['benign']} benign cases and {count['normal']} normal weeks")
    return {"factors": list(factors), "threshold": float(blue.threshold),
            "replay_rule": "lag_correlation" if replay_corr is not None else "exact_repeat",
            "case_ids": [c["case_id"] for c in cases], "attacks": count["attack"],
            "harmful": harmful, "benign_cases": count["benign"], "baseline_weeks": count["normal"],
            "curve": curve}
