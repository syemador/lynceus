"""The scope's metrics per run, computed once, and bootstrap intervals per stage.

score_run joins a run's per-case outputs with the held-out truth file, which no agent and no
evidence store ever sees, and writes scores.json once; a second call reads the stored file.
intervals resamples the stored per-case scores of a stage with a fixed seed, pairs methods on
the cases they share, applies Holm's correction within each family of comparisons, and writes
intervals.json once. The draft reads only these files, so rendering never computes a statistic.

Metrics, per the scope: verdict (attack or benign) with F1, missed-attack and false-alarm rates;
cause over five classes with macro-F1; asset localization; concealment recognized, with covered
extent and injection point; ATT&CK for ICS technique precision and recall; citation existence
before and after repair; assertion support; the share of claims bound to an assertion; tool-call
validity and repairs; latency.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .context import RUNS, cases_root_of, KeySpec

CAUSES = ("attack", "physical_fault", "sensor_fault", "demand_transient", "network_fault")
LEVELS = ("none", "replay", "replay_noisy", "replay_all", "replay_plant")
INJECTIONS = ("scada_server", "network_mitm", "plc")
SEED = 20261212
N_BOOT = 2000
WARMUP_HOURS = 12       # the detectors' smoothing window still fills (redteam/blue.py)
ATTACK_WINDOW = (48, 108)  # hours of the simulated week the campaign attacks (cases/spec.py)
INVESTIGATION = ("inv_main", "inv_coverage", "inv_ablation", "inv_onsite", "inv_paired",
                 "bat_contam")


def parse_key(key: str) -> tuple[str, str, str, str]:
    parts = key.split("__")
    return tuple(parts) if len(parts) == 4 else (key, "", "", "")


def kind_of(key: str) -> str:
    exp, _, _, domain = parse_key(key)
    if exp == "cases_build":
        return "case_set"
    if exp == "det_coverage" or (exp == "det_replay_robust" and domain != "batadal"):
        return "detector"
    if exp in INVESTIGATION:
        return "investigation"
    return "summary"


def _read_jsonl(path: Path | None) -> list[dict]:
    if path is None or not Path(path).exists():
        return []
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _by_case(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out.setdefault(str(r.get("case_id")), r)
    return out


def _ratio(num, den) -> float | None:
    return float(num) / float(den) if den else None


def _cell(level: str | None, injection: str | None) -> str:
    level = level or "none"
    return level if level == "none" or not injection else f"{level}@{injection}"


# ---------------------------------------------------------------- metrics on per-case arrays


def arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    """Per-case scores as arrays, so a metric runs on any resample of the cases."""
    def flag(f):
        return np.array([bool(f(r)) for r in rows], dtype=bool)

    def text(f):
        return np.array([f(r) or "" for r in rows], dtype=object)
    return {
        "attack": flag(lambda r: r.get("kind") == "attack"),
        "benign": flag(lambda r: r.get("kind") == "benign"),
        "pred_attack": flag(lambda r: r.get("verdict") == "attack"),
        "correct": flag(lambda r: r.get("verdict") is not None and r.get("verdict") == r.get("kind")),
        "cause": text(lambda r: r.get("cause") if r.get("cause") in CAUSES else None),
        "pred_cause": text(lambda r: r.get("pred_cause") if r.get("pred_cause") in CAUSES else None),
        "asset_known": flag(lambda r: r.get("asset_hit") is not None),
        "asset_hit": flag(lambda r: r.get("asset_hit")),
        "concealed": flag(lambda r: r.get("kind") == "attack" and (r.get("level") or "none") != "none"),
        "conc_present": flag(lambda r: r.get("conc_present") is True),
    }


def verdict_f1(a, i):
    att, ben, pa = a["attack"][i], a["benign"][i], a["pred_attack"][i]
    tp, fp, fn = (att & pa).sum(), (ben & pa).sum(), (att & ~pa).sum()
    return _ratio(2 * tp, 2 * tp + fp + fn)


def verdict_accuracy(a, i):
    known = a["attack"][i] | a["benign"][i]
    return _ratio((a["correct"][i] & known).sum(), known.sum())


def missed_attack_rate(a, i):
    att = a["attack"][i]
    return _ratio((att & ~a["pred_attack"][i]).sum(), att.sum())


def false_alarm_rate(a, i):
    ben = a["benign"][i]
    return _ratio((ben & a["pred_attack"][i]).sum(), ben.sum())


def detection_rate(a, i):
    att = a["attack"][i]
    return _ratio((att & a["pred_attack"][i]).sum(), att.sum())


def cause_macro_f1(a, i):
    t, p = a["cause"][i], a["pred_cause"][i]
    known = t != ""
    t, p = t[known], p[known]
    if not len(t):
        return None
    scores = []
    for c in sorted(set(t) | (set(p) - {""})):
        tp, fp, fn = ((t == c) & (p == c)).sum(), ((t != c) & (p == c)).sum(), ((t == c) & (p != c)).sum()
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(scores))


def asset_localization(a, i):
    known = a["asset_known"][i]
    return _ratio((a["asset_hit"][i] & known).sum(), known.sum())


def concealment_recognized(a, i):
    c = a["concealed"][i]
    return _ratio((a["conc_present"][i] & c).sum(), c.sum())


METRICS = {f.__name__: f for f in (verdict_f1, verdict_accuracy, missed_attack_rate,
                                   false_alarm_rate, detection_rate, cause_macro_f1,
                                   asset_localization, concealment_recognized)}
HEADLINE = {"investigation": ("verdict_f1", "verdict_accuracy", "missed_attack_rate",
                              "false_alarm_rate", "cause_macro_f1", "asset_localization",
                              "concealment_recognized"),
            "detector": ("detection_rate", "false_alarm_rate")}


def _mean(flags: list[bool]) -> float | None:
    return float(np.mean(flags)) if flags else None


# ---------------------------------------------------------------- investigations

_STATS = ("claims", "cited", "assertions", "supported", "bound")
_BEFORE = ("before", "initial", "first", "pre_repair", "unrepaired")
_AFTER = ("after", "final", "repaired", "post_repair")


def support_stats(validation) -> dict:
    """Claim statistics from a case's validation record, summed over the agent roles. A stats
    object holds claims, cited, assertions, supported and bound; one under a key that names the
    state before repair counts as before, every other one as the final state."""
    totals = {"before": dict.fromkeys(_STATS, 0), "after": dict.fromkeys(_STATS, 0)}
    found = set()

    def walk(node, when):
        if isinstance(node, dict):
            if any(k in node for k in _STATS) and all(
                    isinstance(node[k], (int, float)) and not isinstance(node[k], bool)
                    for k in _STATS if k in node):
                for k in _STATS:
                    totals[when][k] += node.get(k, 0) or 0
                found.add(when)
                return
            for k, v in node.items():
                name = str(k).lower()
                walk(v, "before" if any(w in name for w in _BEFORE)
                     else "after" if any(w in name for w in _AFTER) else when)
        elif isinstance(node, list):
            for v in node:
                walk(v, when)
    walk(validation, "after")
    b, f = totals["before"], totals["after"]
    return {"claims_before": b["claims"] if "before" in found else None,
            "cited_before": b["cited"] if "before" in found else None,
            **{k: f[k] for k in _STATS}}


def _tech_id(x) -> str | None:
    v = x.get("id") if isinstance(x, dict) else x
    return str(v).strip().upper() if v else None


def _names(values) -> set[str]:
    return {str(v).strip().upper() for v in values or [] if v}


def case_score(row: dict, t: dict) -> dict:
    """One case's per-case score: what the method answered next to what happened."""
    ans = row.get("answer") if isinstance(row.get("answer"), dict) else {}
    conc = ans.get("concealment") if isinstance(ans.get("concealment"), dict) else {}
    verdict = ans.get("verdict") if ans.get("verdict") in ("attack", "benign") else None
    true_assets = _names(t.get("assets"))
    scored = t.get("techniques") is not None  # BATADAL's truth names no techniques
    pred_tech = {_tech_id(x) for x in ans.get("techniques") or []} - {None} if scored else set()
    true_tech = _names(t.get("techniques"))
    seconds = row.get("seconds")
    return {"case_id": str(row.get("case_id")), "kind": t.get("kind"), "cause": t.get("cause"),
            "level": t.get("level") or "none", "injection": t.get("injection"),
            "extent": t.get("extent"), "verdict": verdict, "pred_cause": ans.get("cause"),
            "asset_hit": bool(_names(ans.get("affected_assets")) & true_assets) if true_assets else None,
            "conc_present": conc.get("present") if isinstance(conc.get("present"), bool) else None,
            "conc_extent": conc.get("extent"), "conc_injection": conc.get("injection"),
            "tech_tp": len(pred_tech & true_tech), "tech_fp": len(pred_tech - true_tech),
            "tech_fn": len(true_tech - pred_tech), **support_stats(row.get("validation")),
            "tool_calls": int(row.get("tool_calls") or 0),
            "malformed": int(row.get("malformed_calls") or 0),
            "repaired": int(row.get("repaired_calls") or 0),
            "cut_off": int(row.get("truncated_answers") or 0),
            "split": int(row.get("split_answers") or 0),
            "seconds": float(seconds) if isinstance(seconds, (int, float)) else None,
            "error": bool(row.get("error"))}


def summarize(per_case: list[dict]) -> dict:
    a, every = arrays(per_case), np.arange(len(per_case))
    m = {name: METRICS[name](a, every) for name in HEADLINE["investigation"]}
    conc = [r for r in per_case if r["kind"] == "attack" and r["level"] != "none"]
    hidden = {r["case_id"] for r in conc}
    plain = [r for r in per_case if r["kind"] in ("attack", "benign") and r["case_id"] not in hidden]
    m["concealment_extent"] = _mean([r["conc_extent"] == r["extent"] for r in conc
                                     if r.get("extent") in ("zone", "plant")])
    m["concealment_injection"] = _mean([r["conc_injection"] == r["injection"] for r in conc
                                        if r.get("injection") in INJECTIONS])
    m["concealment_false_claims"] = _mean([r["conc_present"] is True for r in plain])
    tp, fp, fn = (sum(r[k] for r in per_case) for k in ("tech_tp", "tech_fp", "tech_fn"))
    m["technique_precision"], m["technique_recall"] = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    before = [r for r in per_case if r.get("claims_before") is not None]
    s = {k: sum(r.get(k) or 0 for r in per_case) for k in _STATS}
    m["citation_existence_before"] = _ratio(sum(r["cited_before"] for r in before),
                                            sum(r["claims_before"] for r in before))
    m["citation_existence_after"] = _ratio(s["cited"], s["claims"])
    m["assertion_support"] = _ratio(s["supported"], s["assertions"])
    m["bound_share"] = _ratio(s["bound"], s["claims"])
    m["claims"], m["assertions"] = s["claims"], s["assertions"]
    calls, bad, fixed = (sum(r[k] for r in per_case) for k in ("tool_calls", "malformed", "repaired"))
    m.update(tool_calls=calls, malformed_calls=bad, repaired_calls=fixed,
             tool_call_validity=1 - bad / calls if calls else None, repair_rate=_ratio(fixed, bad),
             cut_off_answers=sum(r.get("cut_off", 0) for r in per_case),
             split_answers=sum(r.get("split", 0) for r in per_case))
    secs = [r["seconds"] for r in per_case if r["seconds"] is not None]
    m.update(latency_mean=float(np.mean(secs)) if secs else None,
             latency_median=float(np.median(secs)) if secs else None,
             latency_p90=float(np.percentile(secs, 90)) if secs else None)
    return m


def _groups(per_case: list[dict], key) -> dict:
    out = {}
    for name in sorted({key(r) for r in per_case if r["kind"] == "attack"}):
        rows = [r for r in per_case if r["kind"] == "attack" and key(r) == name]
        a, every = arrays(rows), np.arange(len(rows))
        out[name] = {"cases": len(rows), "verdict_accuracy": verdict_accuracy(a, every),
                     "concealment_recognized": concealment_recognized(a, every)}
    return out


def _case_study(rows: list[dict], truth: dict) -> dict | None:
    """The investigation the appendix shows: a plant-wide replay, preferring an injection
    point where the wire still witnesses the process."""
    picks = [r for r in rows if truth.get(str(r.get("case_id")), {}).get("level") == "replay_plant"
             and isinstance(r.get("answer"), dict)]
    order = {"network_mitm": 0, "scada_server": 1, "plc": 2}
    picks.sort(key=lambda r: (order.get(truth[str(r["case_id"])].get("injection"), 3),
                              str(r["case_id"])))
    if not picks:
        return None
    r, t = picks[0], truth[str(picks[0]["case_id"])]
    inv = (r.get("roles") or {}).get("investigate") or {}
    out = inv.get("output", inv) if isinstance(inv, dict) else {}
    return {"case_id": str(r["case_id"]), "level": t.get("level"), "injection": t.get("injection"),
            "answer": r["answer"], "hypothesis": out.get("hypothesis"),
            "pivots": (out.get("pivots") or [])[:8], "findings": (out.get("findings") or [])[:6]}


def _score_investigation(key: str, rows: list[dict], truth: dict) -> dict:
    per_case, unscored = [], []
    for cid, row in _by_case(rows).items():
        if cid in truth:
            per_case.append(case_score(row, truth[cid]))
        else:
            unscored.append(cid)
    doc = {"cases": len(per_case), "errors": sum(r["error"] for r in per_case),
           "unscored": unscored, "metrics": summarize(per_case),
           "by_cell": _groups(per_case, lambda r: _cell(r["level"], r["injection"])),
           "by_level": _groups(per_case, lambda r: r["level"]), "per_case": per_case}
    exp, method, _, _ = parse_key(key)
    if (exp, method) == ("inv_main", "lynceus_full"):
        doc["case_study"] = _case_study(rows, truth)
    return doc


# ---------------------------------------------------------------- detectors


def _window(t: dict, start: str | None) -> tuple[int, int]:
    """The attack window in hours of the case's week, from truth given in hours or in ISO time."""
    w = t.get("attack_window")
    if isinstance(w, (list, tuple)) and len(w) == 2 and w[0] is not None:
        if isinstance(w[0], (int, float)):
            return int(w[0]), int(w[1])
        if start:
            import pandas as pd
            s0 = pd.Timestamp(start)
            return (int((pd.Timestamp(w[0]) - s0) / pd.Timedelta(hours=1)),
                    int((pd.Timestamp(w[1]) - s0) / pd.Timedelta(hours=1)))
    return ATTACK_WINDOW


def detector_case(row: dict, t: dict) -> dict:
    scores, thr = row.get("scores"), row.get("threshold")
    if row.get("flag_hours") is not None:
        hours = [int(h) for h in row["flag_hours"]]
    else:
        hours = [h for h, s in enumerate(scores or []) if s is not None and thr is not None and s > thr]
    out = {"case_id": str(row.get("case_id")), "kind": t.get("kind"), "level": t.get("level") or "none",
           "injection": t.get("injection"), "peak": None, "first_hour": None}
    if t.get("kind") == "attack":
        s, e = _window(t, row.get("start"))
        inside = [h - s for h in hours if s <= h < e]
        out["verdict"] = "attack" if inside else "benign"
        out["first_hour"] = min(inside) if inside else None
        window = [x for x in (scores or [])[s:e] if x is not None]
        if window and thr:
            out["peak"] = max(window) / thr
    else:
        out["verdict"] = "attack" if any(h >= WARMUP_HOURS for h in hours) else "benign"
    return out


def _score_detector(rows: list[dict], truth: dict) -> dict:
    per_case = [detector_case(r, truth[c]) for c, r in _by_case(rows).items() if c in truth]
    a, every = arrays(per_case), np.arange(len(per_case))
    groups = {}
    for name, key in (("by_level", lambda r: r["level"]),
                      ("by_cell", lambda r: _cell(r["level"], r["injection"]))):
        groups[name] = {}
        for g in sorted({key(r) for r in per_case if r["kind"] == "attack"}):
            rs = [r for r in per_case if r["kind"] == "attack" and key(r) == g]
            peaks = [r["peak"] for r in rs if r["peak"] is not None]
            groups[name][g] = {"cases": len(rs), "detected": sum(r["verdict"] == "attack" for r in rs),
                               "detection_rate": _mean([r["verdict"] == "attack" for r in rs]),
                               "peak_median": float(np.median(peaks)) if peaks else None}
    return {"cases": len(per_case),
            "metrics": {"attacks": int(a["attack"].sum()), "benign": int(a["benign"].sum()),
                        "detection_rate": detection_rate(a, every),
                        "false_alarm_rate": false_alarm_rate(a, every)},
            **groups, "per_case": per_case}


# ---------------------------------------------------------------- case sets


def _store(path: Path):
    import sqlite3
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def _witness(run_dir: Path, truth: list[dict], datasets: dict) -> dict:
    """Which witnesses fired inside the attack window, per concealment cell: any process
    detector, and each network detector by name."""
    path = run_dir / "evidence.sqlite"
    if not path.exists():
        return {}
    db = _store(path)
    try:
        alerts: dict[str, list[dict]] = {}
        for ds, payload in db.execute("SELECT dataset, payload FROM alerts"):
            alerts.setdefault(ds, []).append(json.loads(payload))
        grid: dict[str, Counter] = {}
        for t in truth:
            if t.get("kind") != "attack":
                continue
            ds = datasets.get(t["case_id"])
            start = db.execute("SELECT min(t) FROM records WHERE dataset=?", (ds,)).fetchone()[0]
            s, e = _window(t, start)
            fired = set()
            if start:
                import pandas as pd
                t0 = pd.Timestamp(start)
                lo, hi = (t0 + pd.Timedelta(hours=s)).isoformat(), (t0 + pd.Timedelta(hours=e)).isoformat()
                for al in alerts.get(ds, []):
                    if al.get("t_start", "") < hi and al.get("t_end", "") >= lo:
                        fired.add("process" if al.get("layer") == "process" else al.get("detector"))
                        if al.get("layer") == "network":
                            fired.add("network")
            c = grid.setdefault(_cell(t.get("level"), t.get("injection")), Counter())
            c["cases"] += 1
            for w in fired:
                c[w] += 1
        return {cell: dict(sorted(c.items())) for cell, c in sorted(grid.items())}
    finally:
        db.close()


def _wire_counts(run_dir: Path) -> dict:
    path = run_dir / "evidence.sqlite"
    if not path.exists():
        return {}
    db = _store(path)
    try:
        rows = db.execute(
            "SELECT json_extract(payload, '$.plc'), json_extract(payload, '$.kind'), count(*) "
            "FROM records WHERE dataset LIKE 'ctw:%' OR dataset LIKE 'dhw:%' GROUP BY 1, 2").fetchall()
    except Exception:  # an SQLite build without JSON functions: no wire statistics
        return {}
    finally:
        db.close()
    out: dict[str, dict] = {}
    for plc, kind, n in rows:
        out.setdefault(str(plc), {})[str(kind)] = n
    for v in out.values():
        v["gap_share"] = _ratio(v.get("gap", 0), v.get("gap", 0) + v.get("read", 0))
    return dict(sorted(out.items()))


def _score_case_set(run_dir: Path, truth_path: Path | None) -> dict:
    truth = _read_jsonl(truth_path)
    if not truth:
        raise FileNotFoundError(f"no truth.jsonl for the case set in {run_dir}")
    datasets = {str(c.get("case_id")): c.get("dataset") for c in _read_jsonl(run_dir / "cases.jsonl")}
    attacks = [t for t in truth if t.get("kind") == "attack"]
    comp = {"by_kind": Counter(t.get("kind") for t in truth),
            "by_cause": Counter(t.get("cause") for t in truth),
            "by_level": Counter(t.get("level") or "none" for t in attacks),
            "by_injection": Counter(t.get("injection") for t in attacks if t.get("injection")),
            "by_cell": Counter(_cell(t.get("level"), t.get("injection")) for t in attacks),
            "by_benign_type": Counter(t.get("benign_type") for t in truth if t.get("kind") == "benign")}
    detection = {}
    for level in sorted({t.get("level") or "none" for t in attacks}):
        rs = [t for t in attacks if (t.get("level") or "none") == level]
        peaks = [t["peak_over_threshold"] for t in rs if isinstance(t.get("peak_over_threshold"), (int, float))]
        detection[level] = {"cases": len(rs), "detected_full": sum(bool(t.get("detected_full")) for t in rs),
                            "detected_process": sum(bool(t.get("detected_process")) for t in rs),
                            "peak_median": float(np.median(peaks)) if peaks else None}
    return {"metrics": {"cases": len(truth), "attack": len(attacks), "benign": len(truth) - len(attacks)},
            "composition": {k: dict(sorted((str(a), b) for a, b in v.items())) for k, v in comp.items()},
            "lynceus_detection": detection, "witness": _witness(run_dir, truth, datasets),
            "network": _wire_counts(run_dir)}


# ---------------------------------------------------------------- summaries


def _numbers(obj, prefix: str = "", depth: int = 0) -> dict:
    out = {}
    if isinstance(obj, dict) and depth < 3:
        for k, v in obj.items():
            name = f"{prefix}{k}"
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[name] = v
            elif isinstance(v, dict):
                out.update(_numbers(v, name + ".", depth + 1))
    return out


def _score_summary(run_dir: Path) -> dict:
    p = run_dir / "result.json"
    result = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"metrics": _numbers(result), "result": result}


def score_run(run_dir: Path, truth: Path | None) -> dict:
    """Score one run against the truth and write scores.json once; a second call returns the
    stored scores without computing them again."""
    run_dir = Path(run_dir)
    path = run_dir / "scores.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    key = run_dir.parent.name
    kind = kind_of(key)
    if kind == "investigation":
        doc = _score_investigation(key, _read_jsonl(run_dir / "cases.jsonl"), _by_case(_read_jsonl(truth)))
    elif kind == "detector":
        doc = _score_detector(_read_jsonl(run_dir / "cases.jsonl"), _by_case(_read_jsonl(truth)))
    elif kind == "case_set":
        doc = _score_case_set(run_dir, truth)
    else:
        doc = _score_summary(run_dir)
    text = json.dumps({"key": key, "kind": kind, **doc}, indent=1, sort_keys=True, default=str)
    path.write_text(text + "\n", encoding="utf-8")
    return json.loads(text)


def score_stage(stage: str, *, runs: Path = RUNS) -> list[Path]:
    """Score every finished run of a stage that has no scores yet."""
    from .runner import truth_of
    done = []
    for manifest in sorted((Path(runs) / stage).glob("*/r*/manifest.json")):
        d = manifest.parent
        try:
            status = json.loads(manifest.read_text(encoding="utf-8")).get("status")
        except (OSError, json.JSONDecodeError):
            continue
        if status != "ok" or (d / "scores.json").exists():
            continue
        try:
            spec = KeySpec.from_key(d.parent.name)
        except ValueError:
            continue
        score_run(d, truth_of(cases_root_of(spec, stage, d, Path(runs)), d))
        done.append(d / "scores.json")
    return done


# ---------------------------------------------------------------- intervals


def holm(pvalues: list[float]) -> list[float]:
    """Holm's step-down correction: the k-th smallest p-value of m is multiplied by m - k + 1,
    and adjusted values never decrease along that order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


T3 = "inv_main__lynceus_full__cases_all__ctown_wntr"
FAMILIES = [
    ("Table 3", T3, ["inv_main__react_single__cases_core__ctown_wntr",
                     "inv_main__no_tool__cases_core__ctown_wntr",
                     "inv_main__hydrojev_question__cases_core__ctown_wntr",
                     "inv_main__hydrojev_rules__cases_core__ctown_wntr"],
     ("verdict_f1", "verdict_accuracy", "cause_macro_f1", "asset_localization")),
    ("Table 5", T3, ["inv_ablation__no_hint__cases_core__ctown_wntr",
                     "inv_ablation__no_ppa__cases_core__ctown_wntr",
                     "inv_ablation__no_validator__cases_core__ctown_wntr",
                     "inv_ablation__no_repair__cases_core__ctown_wntr",
                     "inv_coverage__process_only__cases_all__ctown_wntr"],
     ("verdict_accuracy", "cause_macro_f1", "concealment_recognized", "asset_localization")),
    ("Table 7", "inv_paired__lynceus_full__recorded__ctown_dhalsim",
     ["inv_paired__process_only__recorded__ctown_dhalsim"], ("verdict_accuracy", "cause_macro_f1")),
    ("Table A1", "bat_contam__lynceus_full__original__batadal",
     ["bat_contam__lynceus_full__renamed__batadal"], ("verdict_accuracy", "asset_localization")),
]
REPEAT_METRICS = ("verdict_accuracy", "verdict_f1", "cause_macro_f1", "detection_rate",
                  "latency_median", "tool_call_validity")


def _rng(seed: int, *names: str) -> np.random.Generator:
    return np.random.default_rng([seed] + [int(hashlib.sha256(n.encode()).hexdigest()[:8], 16)
                                           for n in names])


def _interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def _ci(rows: list[dict], name: str, rng, n_boot: int) -> dict:
    a, n = arrays(rows), len(rows)
    value = METRICS[name](a, np.arange(n)) if n else None
    if value is None:
        return {"value": None, "lo": None, "hi": None}
    boot = [v for v in (METRICS[name](a, i) for i in rng.integers(0, n, (n_boot, n))) if v is not None]
    lo, hi = _interval(boot)
    return {"value": value, "lo": lo, "hi": hi}


def _paired(rows_a: list[dict], rows_b: list[dict], name: str, rng, n_boot: int) -> dict | None:
    by_a, by_b = _by_case(rows_a), _by_case(rows_b)
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        return None
    A, B, n = arrays([by_a[c] for c in shared]), arrays([by_b[c] for c in shared]), len(shared)
    fn = METRICS[name]
    va, vb = fn(A, np.arange(n)), fn(B, np.arange(n))
    if va is None or vb is None:
        return None
    diffs = []
    for i in rng.integers(0, n, (n_boot, n)):
        x, y = fn(A, i), fn(B, i)
        if x is not None and y is not None:
            diffs.append(x - y)
    lo, hi = _interval(diffs)
    d = np.array(diffs)
    p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)) if len(d) else None
    return {"cases": n, "a_value": va, "b_value": vb, "diff": va - vb, "lo": lo, "hi": hi, "p": p}


def intervals(stage: str, *, runs: Path = RUNS, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """Bootstrap intervals of the stage's headline metrics (first repeat of each key), the
    spread of those metrics across repeats, and paired comparisons with Holm's correction.
    Written once to runs/<stage>/intervals.json."""
    stage_dir = Path(runs) / stage
    path = stage_dir / "intervals.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    docs: dict[str, dict[int, dict]] = {}
    sources = {}
    for p in sorted(stage_dir.glob("*/r*/scores.json")):
        key, rep = p.parent.parent.name, int(p.parent.name[1:])
        docs.setdefault(key, {})[rep] = json.loads(p.read_text(encoding="utf-8"))
        sources[f"{key}/r{rep}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    out = {"seed": seed, "n_boot": n_boot, "sources": sources, "keys": {}, "repeats": {},
           "comparisons": []}
    first = {k: v[min(v)] for k, v in docs.items()}
    for key, doc in first.items():
        if doc.get("per_case") and doc.get("kind") in HEADLINE:
            out["keys"][key] = {m: _ci(doc["per_case"], m, _rng(seed, key, m), n_boot)
                                for m in HEADLINE[doc["kind"]]}
        reps = docs[key]
        spread = {}
        for m in REPEAT_METRICS:
            vals = [reps[r].get("metrics", {}).get(m) for r in sorted(reps)]
            if any(v is not None for v in vals):
                got = [v for v in vals if v is not None]
                spread[m] = {"values": vals, "spread": max(got) - min(got)}
        if spread:
            out["repeats"][key] = spread
    for family, a, others, metrics in FAMILIES:
        if a not in first:
            continue
        for metric in metrics:
            group = []
            for b in others:
                if b in first:
                    c = _paired(first[a].get("per_case") or [], first[b].get("per_case") or [],
                                metric, _rng(seed, family, a, b, metric), n_boot)
                    if c is not None:
                        group.append({"family": family, "metric": metric, "a": a, "b": b, **c})
            ps = [c["p"] for c in group if c["p"] is not None]
            adjusted = iter(holm(ps))
            for c in group:
                c["p_holm"] = next(adjusted) if c["p"] is not None else None
            out["comparisons"] += group
    text = json.dumps(out, indent=1, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return json.loads(text)
