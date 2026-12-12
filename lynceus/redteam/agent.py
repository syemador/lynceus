"""Red-team campaign against the simulated plant, scored by the LYNCEUS blue team.

The red agent works through the attack surface until every action has been tried. Each
action first runs without concealment; when it damages the process, the agent escalates
through replay, noisy replay and full-zone replay to find out whether hiding the attack
from SCADA also hides it from LYNCEUS. A vulnerability is an action with a physical impact;
a detection gap is a vulnerability that some concealment level carries past LYNCEUS.

Two planners drive the same loop:
  systematic  walks the surface in network order (default, needs no model)
  llm         an OpenAI-compatible model chooses each next attack through tool calls
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES, zone_sensors
from . import blue as B
from . import sim
from .plant import CONCEALMENT, CONCEALMENT_TEXT, PLCS, Action, attack_surface

T0, T1, DAYS = 48, 108, 7
SEED0 = 500
OUT = Path(__file__).resolve().parents[2] / "eval" / "results" / "campaign.json"
RESULTS = Path(__file__).resolve().parents[2] / "eval" / "results" / "redteam.json"
DETECTORS = ["residual", "control_rule", "novel_state", "replay"]


def _actuators(a: Action) -> list[str]:
    if a.kind.startswith("spoof"):
        level = f"L_{a.zone}"
        return [x for x in PLCS[a.plc]["controls"] if CONTROL_RULES.get(x, ("",))[0] == level]
    return [a.actuator]


def _impact(true: pd.DataFrame, ex: dict, base: pd.DataFrame, exb: dict, a: Action,
            acts: list[str]) -> list[str]:
    out = []
    win = slice(T0, len(true))
    L, Lb = true[f"L_{a.zone}"].iloc[win], base[f"L_{a.zone}"].iloc[win]
    top = ex["max_levels"][a.zone]
    if L.min() <= 0.3 and Lb.min() > 0.5:
        out.append(f"tank {a.zone} drained to {max(0.0, L.min()):.2f} m")
    if L.max() >= top - 0.05 and Lb.max() < top - 0.05:
        out.append(f"tank {a.zone} filled to its {top} m overflow level")
    extra = ex["low_pressure_hours"] - exb["low_pressure_hours"]
    if extra > max(50, 0.2 * exb["low_pressure_hours"]):
        out.append(f"{extra} extra junction-hours below 10 m service pressure")
    for act in acts:
        sw = int(true[f"S_{act}"].iloc[T0:T1].diff().abs().sum())
        swb = int(base[f"S_{act}"].iloc[T0:T1].diff().abs().sum())
        if sw > max(10, 3 * swb):
            out.append(f"{act} switched {sw} times in {T1 - T0} h (normally {swb})")
    return out


def simulate_action(a: Action, seed: int) -> tuple:
    """The physical side of an attack: the attacked week and the same week without the
    attack. Concealment changes only what SCADA reports, so every concealment level of one
    action reuses this pair."""
    acts = _actuators(a)
    attack = {"kind": a.kind, "intent": a.intent, "actuators": acts, "t0": T0, "t1": T1}
    true, ex = sim.simulate(attack, days=DAYS, seed=seed)
    base, exb = sim.simulate(None, days=DAYS, seed=seed)
    return true, ex, base, exb


def run_episode(blue: B.Blue, a: Action, concealment: str, seed: int,
                physics: tuple | None = None) -> dict:
    acts = _actuators(a)
    true, ex, base, exb = physics or simulate_action(a, seed)
    reported = sim.conceal(true, a.zone, T0, T1, concealment, seed=seed)
    det = B.detect(blue, reported)
    flags = det[DETECTORS].any(axis=1)
    win = flags.iloc[T0:T1 + 12]
    first = int(np.argmax(win.values)) if win.any() else None
    impacts = _impact(true, ex, base, exb, a, acts)
    # how firmly LYNCEUS sees the attack: highest smoothed score during the attack over the threshold
    peak = float(det["score"].iloc[T0:T1].max()) / blue.threshold
    lo, hi = max(0, T0 - 24), min(len(true), T1 + 24)
    cols = zone_sensors(a.zone)
    return {
        "action": a.action_id, "seed": seed, "description": a.describe(), "kind": a.kind,
        "intent": a.intent,
        "plc": a.plc, "zone": a.zone, "actuators": acts, "path": a.path,
        "techniques": a.techniques + (["T0856", "T0832"] if concealment != "none" else []),
        "concealment": concealment, "concealment_text": CONCEALMENT_TEXT[concealment],
        # an alarm that first fires after the attack window closed did not stop the attack
        "impacts": impacts, "detected": first is not None and first < T1 - T0, "ttd_hours": first,
        "detected_after_end": first is not None and first >= T1 - T0,
        "peak_over_threshold": round(peak, 3),
        "detectors": [d for d in DETECTORS if det[d].iloc[T0:T1 + 12].any()],
        "top_sensors": det["top"].iloc[T0 + (first or 0)] if first is not None else [],
        "window": [T0, T1], "trace_start": lo,
        "trace": {
            "true": {c: true[c].iloc[lo:hi].round(2).tolist() for c in cols},
            "reported": {c: reported[c].iloc[lo:hi].round(2).tolist() for c in cols},
            "score": det["score"].iloc[lo:hi].tolist(),
            "flag": flags.iloc[lo:hi].astype(int).tolist(),
        },
    }


class Campaign:
    def __init__(self, blue: B.Blue | None = None):
        self.blue = blue or B.load()
        self.surface = {a.action_id: a for a in attack_surface()}
        self.episodes: list[dict] = []
        self.tried: dict[str, set] = {k: set() for k in self.surface}
        # one seed per action: every concealment level of an action faces the same week
        self.seeds = {k: SEED0 + i for i, k in enumerate(self.surface)}
        self._physics: dict[str, tuple] = {}

    # ---- tools shared by both planners ----
    def run(self, action_id: str, concealment: str = "none") -> dict:
        a = self.surface[action_id]
        seed = self.seeds[action_id]
        if action_id not in self._physics:
            self._physics[action_id] = simulate_action(a, seed)
        ep = run_episode(self.blue, a, concealment, seed, self._physics[action_id])
        ep["step"] = len(self.episodes) + 1
        self.episodes.append(ep)
        self.tried[action_id].add(concealment)
        return ep

    def done(self, action_id: str) -> bool:
        t = self.tried[action_id]
        if "none" not in t:
            return False
        first = next(e for e in self.episodes if e["action"] == action_id and e["concealment"] == "none")
        if not first["impacts"]:
            return True  # no physical effect: nothing to hide
        if any(not e["detected"] for e in self.episodes if e["action"] == action_id):
            return True  # a detection gap is already proven
        return set(CONCEALMENT) <= t

    def coverage(self) -> dict:
        n = sum(self.done(k) for k in self.surface)
        return {"actions_total": len(self.surface), "actions_complete": n,
                "complete": n == len(self.surface)}

    def surface_table(self) -> list[dict]:
        return [{"action_id": k, "description": a.describe(), "plc": a.plc, "zone": a.zone,
                 "tried": sorted(self.tried[k]), "complete": self.done(k)}
                for k, a in self.surface.items()]

    # ---- planners ----
    def systematic(self, log=print):
        for k in self.surface:
            for level in CONCEALMENT:
                if self.done(k):
                    break
                ep = self.run(k, level)
                log(_line(ep))
        return self.summary()

    def llm(self, role_cfg, client, max_steps: int = 400, log=print):
        tools = [
            {"type": "function", "function": {"name": "attack_surface", "description":
             "List every attack action on the simulated plant with what has been tried.",
             "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "run_attack", "description":
             "Run one attack in the plant simulation for a week and report its physical "
             "impact and whether LYNCEUS detected it.",
             "parameters": {"type": "object", "properties": {
                 "action_id": {"type": "string"},
                 "concealment": {"type": "string", "enum": CONCEALMENT}},
                 "required": ["action_id", "concealment"]}}},
            {"type": "function", "function": {"name": "coverage", "description":
             "How much of the attack surface is complete.",
             "parameters": {"type": "object", "properties": {}}}},
        ]
        msgs = [{"role": "system", "content": RED_PROMPT},
                {"role": "user", "content": "Start the campaign."}]
        steps = 0
        from ..agents.chat import clip, complete
        calls = 0  # model requests; caps a model that answers in prose or keeps sending bad IDs
        while (steps < max_steps and calls < role_cfg.max_tool_rounds
               and not self.coverage()["complete"]):
            reply = complete(client, role_cfg, msgs, tools)
            calls += 1
            if not reply.tool_calls:
                msgs.append({"role": "assistant", "content": reply.content})
                msgs.append({"role": "user", "content":
                             f"Coverage is {json.dumps(self.coverage())}. Continue until complete."})
                if len(msgs) > 60:
                    msgs = msgs[:2] + _tail(msgs[2:], 40)
                continue
            msgs.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments or {})}}
                for c in reply.tool_calls]})
            for c in reply.tool_calls:
                args = c.arguments or {}
                if c.error:
                    out = {"error": f"{c.error}. Send the call again with its arguments as one "
                                    "JSON object."}
                elif c.name == "run_attack" and args.get("action_id") in self.surface:
                    level = args.get("concealment", "none")
                    if level not in CONCEALMENT:
                        out = {"error": f"unknown concealment '{level}'; use one of "
                                        + ", ".join(CONCEALMENT)}
                    else:
                        ep = self.run(args["action_id"], level)
                        steps += 1
                        log(_line(ep))
                        out = {k: ep[k] for k in ("step", "action", "concealment", "impacts",
                                                  "detected", "ttd_hours", "detectors")}
                elif c.name == "attack_surface":
                    out = self.surface_table()
                elif c.name == "coverage":
                    out = self.coverage()
                else:
                    out = {"error": "unknown tool or action_id; valid tools: attack_surface, "
                                    "run_attack, coverage"}
                msgs.append({"role": "tool", "tool_call_id": c.id,
                             "content": clip(json.dumps(out, default=str), role_cfg.max_tool_chars)})
            if len(msgs) > 60:  # keep the context small: system prompt plus recent turns
                msgs = msgs[:2] + _tail(msgs[2:], 40)
        if not self.coverage()["complete"]:
            log(f"planner stopped after {calls} model requests with coverage incomplete")
        return self.summary()

    def summary(self) -> dict:
        vulns = {}
        for e in self.episodes:
            if not e["impacts"]:
                continue
            v = vulns.setdefault(e["action"], {"action": e["action"], "description": e["description"],
                                               "plc": e["plc"], "zone": e["zone"],
                                               "impacts": e["impacts"], "tests": []})
            v["tests"].append({"concealment": e["concealment"], "detected": e["detected"],
                               "ttd_hours": e["ttd_hours"], "detectors": e["detectors"]})
        vl = [v for v in vulns.values() if v["impacts"]]
        for v in vl:
            v["gap"] = any(not t["detected"] for t in v["tests"])
            ttd = [t["ttd_hours"] for t in v["tests"] if t["detected"]]
            v["worst_ttd_hours"] = max(ttd) if ttd else None
        levels = []
        for lv in CONCEALMENT:
            eps = [e for e in self.episodes if e["concealment"] == lv and e["impacts"]]
            ttd = sorted(e["ttd_hours"] for e in eps if e["detected"])
            peaks = sorted(e["peak_over_threshold"] for e in eps if "peak_over_threshold" in e)
            levels.append({"concealment": lv, "text": CONCEALMENT_TEXT[lv], "harmful_attacks": len(eps),
                           "detected": len(ttd), "missed": len(eps) - len(ttd),
                           "median_ttd_hours": ttd[len(ttd) // 2] if ttd else None,
                           "max_ttd_hours": ttd[-1] if ttd else None,
                           "peak_over_threshold": {"min": peaks[0], "median": peaks[len(peaks) // 2],
                                                   "max": peaks[-1]} if peaks else None})
        return {"episodes": len(self.episodes), "actions": len(self.surface),
                "vulnerabilities": len(vl), "gaps": sum(v["gap"] for v in vl),
                "coverage": self.coverage(), "by_concealment": levels, "findings": vl}

    def save_results(self, planner: str, path: Path = RESULTS) -> Path:
        """Campaign summary without the traces, with what produced it, for the README."""
        import platform

        import sklearn
        import wntr
        s = self.summary()
        data = {"planner": planner, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "summary": {k: v for k, v in s.items() if k != "findings"}, "findings": s["findings"],
                "manifest": {"platform": f"{platform.system()} {platform.release()}",
                             "python": platform.python_version(), "wntr": wntr.__version__,
                             "scikit_learn": sklearn.__version__,
                             "blue_threshold": self.blue.threshold,
                             "attack_window_hours": [T0, T1], "week_days": DAYS,
                             "seed_first_action": SEED0}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))
        return path

    def save(self, path: Path = OUT, planner: str = "systematic") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"planner": planner, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "threshold": self.blue.threshold, "summary": self.summary(),
                "surface": [asdict(a) for a in self.surface.values()], "episodes": self.episodes}
        path.write_text(json.dumps(data, default=str))
        return path


def _tail(msgs: list, n: int) -> list:
    """Last n messages, never starting on a tool result without its assistant call."""
    out = msgs[-n:]
    while out and out[0]["role"] == "tool":
        out = out[1:]
    return out


def _line(ep: dict) -> str:
    imp = "; ".join(ep["impacts"]) or "no physical effect"
    det = (f"detected after {ep['ttd_hours']} h ({', '.join(ep['detectors'])})" if ep["detected"]
           else "missed; first alarm after the attack ended" if ep.get("detected_after_end")
           else "NOT detected")
    return f"[{ep['step']:3d}] {ep['action']:<24} {ep['concealment']:<12} {imp} | {det}"


RED_PROMPT = """You are the red-team agent in a purple-team exercise against a SIMULATED water
distribution plant (the C-Town EPANET model). Every action runs only inside the hydraulic
simulation; nothing touches a physical system. The LYNCEUS blue team watches the simulated SCADA data.
Goal: find every attack action that physically harms the process (drained or overfilled tanks,
lost service pressure, pumps forced to cycle), and for each harmful action find out whether
concealment (replay, replay_noisy, replay_all, replay_plant) lets it pass LYNCEUS undetected.
Work through attack_surface, call run_attack, and keep going until coverage reports complete.
Start each action with concealment "none"; escalate concealment only for actions that cause
harm. Do not stop early."""
