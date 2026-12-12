"""Hydraulic simulation of C-Town (EPANET through WNTR) with attacks applied inside a time
window. Returns hourly telemetry with the BATADAL column names, both as the process actually
behaves and as SCADA reports it after the attacker's concealment.

`simulate` also takes a benign event (`benign=`), applied inside its window [t0, t1) in hours:

  {"kind": "leak", "junction": J, "flow_lps": q}
      water leaves junction J at q liters per second, as an added demand whose pattern is 1 inside
      the window and 0 outside it; EPANET has no time-bounded leak element
  {"kind": "surge", "multiplier": m}
      every consumer demand is m times its pattern value inside the window
  {"kind": "sensor", "column": "L_Tk", "mode": "stuck", "value": v}
  {"kind": "sensor", "column": "L_Tk", "mode": "drift", "rate": r}
      the controller of every pump or valve that switches on the level of tank Tk reads a faulty
      level inside the window: frozen at v (the actuator runs when v is below its switch-on
      level, stops when v is above its switch-off level, and holds its state otherwise), or the
      true level plus r meters per hour since the window opened (both switching levels shift by
      that amount, hour by hour). Outside the window the normal level rules apply. A sensor that
      no rule reads changes nothing here.

The leak and surge events leave the controls alone, so the hours before the window match the
normal week. Events that rewrite controls, like the attack window rules, switch on a rule time
step and can shift a pump's switching time before the window by a few minutes.
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES, ZONES, zone_sensors
from ..network import INP

warnings.filterwarnings("ignore", module="wntr")

TANKS = [f"T{i}" for i in range(1, 8)]
PUMPS = [f"PU{i}" for i in range(1, 12)]
JUNCTIONS = ["J280", "J269", "J300", "J256", "J289", "J415", "J302", "J306", "J307", "J317",
             "J14", "J422"]
COLUMNS = ([f"L_{t}" for t in TANKS] + [c for p in PUMPS for c in (f"F_{p}", f"S_{p}")]
           + ["F_V2", "S_V2"] + [f"P_{j}" for j in JUNCTIONS])
NOISE = {"L_": 0.01, "F_": 0.3, "P_": 0.15}


def _model(demand_mult: float, seed: int):
    import wntr
    with warnings.catch_warnings():  # CTOWN.INP lists curves no element uses
        warnings.simplefilter("ignore", UserWarning)
        wn = wntr.network.WaterNetworkModel(str(INP))
    wn.options.hydraulic.demand_multiplier = demand_mult
    rng = np.random.default_rng(seed)
    for t in TANKS:
        tank = wn.get_node(t)
        tank.init_level = float(np.clip(tank.init_level + rng.normal(0, 0.3), 0.3, tank.max_level - 0.3))
    return wn


def _rule_controls(wn):
    """Replace the [CONTROLS] of every level-switched pump and valve with rules of the same logic.

    Attacks and sensor faults rewrite an actuator's logic as rules, and EPANET evaluates rules on
    its rule time step while it checks simple controls at every hydraulic step. Running every
    week, attacked or not, on rules keeps the control implementation identical across weeks, so an
    attacked week matches the normal week of its seed until the attack window opens."""
    from wntr.network.controls import ControlAction, LinkStatus, Rule, ValueCondition
    for name in list(wn.control_name_list):
        if any(a.target()[0].name in CONTROL_RULES for a in wn.get_control(name).actions()):
            wn.remove_control(name)
    for act, (tank, lo, hi) in CONTROL_RULES.items():
        link, node = wn.get_link(act), wn.get_node(tank[2:])
        for name, cond, status in ((f"{act}_n_on", ValueCondition(node, "level", "<", lo), LinkStatus.Open),
                                   (f"{act}_n_off", ValueCondition(node, "level", ">", hi), LinkStatus.Closed)):
            wn.add_control(name, Rule(cond, [ControlAction(link, "status", status)], [],
                                      priority=3, name=name))


def _window_rules(wn, attack: dict):
    """Replace the controller logic of the attacked actuators with time-windowed rules."""
    from wntr.network.controls import (AndCondition, ControlAction, LinkStatus, OrCondition,
                                       Rule, SimTimeCondition, ValueCondition)
    t0, t1 = attack["t0"] * 3600, attack["t1"] * 3600
    inwin = AndCondition(SimTimeCondition(wn, ">=", t0), SimTimeCondition(wn, "<", t1))
    outwin = OrCondition(SimTimeCondition(wn, "<", t0), SimTimeCondition(wn, ">=", t1))
    targets = attack["actuators"]
    for name in list(wn.control_name_list):
        if any(a.target()[0].name in targets for a in wn.get_control(name).actions()):
            wn.remove_control(name)

    def rule(name, cond, link, status, prio):
        wn.add_control(name, Rule(cond, [ControlAction(link, "status", status)], [],
                                  priority=prio, name=name))
    for act in targets:
        link = wn.get_link(act)
        if act in CONTROL_RULES:  # keep normal logic outside the window
            tank, lo, hi = CONTROL_RULES[act]
            node = wn.get_node(tank[2:])
            rule(f"{act}_n_on", AndCondition(outwin, ValueCondition(node, "level", "<", lo)),
                 link, LinkStatus.Open, 3)
            rule(f"{act}_n_off", AndCondition(outwin, ValueCondition(node, "level", ">", hi)),
                 link, LinkStatus.Closed, 3)
        kind = attack["kind"]
        if kind == "thresholds":
            tank = CONTROL_RULES[act][0][2:]
            node = wn.get_node(tank)
            top = node.max_level
            lo, hi = (0.3, 0.8) if attack["intent"] == "drain" else (top - 0.05, top + 5)
            if attack["intent"] == "drain":
                rule(f"{act}_a_on", AndCondition(inwin, ValueCondition(node, "level", "<", lo)),
                     link, LinkStatus.Open, 5)
                rule(f"{act}_a_off", AndCondition(inwin, ValueCondition(node, "level", ">", hi)),
                     link, LinkStatus.Closed, 5)
            else:  # pump keeps running until the tank is over the top
                rule(f"{act}_a_on", AndCondition(inwin, ValueCondition(node, "level", "<", lo)),
                     link, LinkStatus.Open, 5)
        elif kind in ("force_on", "spoof_low"):
            rule(f"{act}_a_on", inwin, link, LinkStatus.Open, 5)
        elif kind in ("force_off", "spoof_high"):
            rule(f"{act}_a_off", inwin, link, LinkStatus.Closed, 5)


def _in_window(wn, ev: dict) -> list[bool]:
    """For each pattern step of the run, whether it falls inside the event window."""
    step = wn.options.time.pattern_timestep
    n = int(np.ceil(wn.options.time.duration / step))
    return [ev["t0"] * 3600 <= k * step < ev["t1"] * 3600 for k in range(n)]


def _sensor_rules(wn, ev: dict):
    """The level rules of every actuator that switches on a faulty level sensor (module doc)."""
    from wntr.network.controls import (AndCondition, ControlAction, LinkStatus, OrCondition,
                                       Rule, SimTimeCondition, ValueCondition)
    col = ev["column"]
    acts = [a for a, (tank, _, _) in CONTROL_RULES.items() if tank == col]
    if not acts:
        return
    t0, t1 = ev["t0"] * 3600, ev["t1"] * 3600
    inwin = AndCondition(SimTimeCondition(wn, ">=", t0), SimTimeCondition(wn, "<", t1))
    outwin = OrCondition(SimTimeCondition(wn, "<", t0), SimTimeCondition(wn, ">=", t1))
    for name in list(wn.control_name_list):
        if any(a.target()[0].name in acts for a in wn.get_control(name).actions()):
            wn.remove_control(name)
    node = wn.get_node(col[2:])

    def rule(name, cond, link, status, prio):
        wn.add_control(name, Rule(cond, [ControlAction(link, "status", status)], [],
                                  priority=prio, name=name))
    for act in acts:
        link = wn.get_link(act)
        _, lo, hi = CONTROL_RULES[act]
        rule(f"{act}_n_on", AndCondition(outwin, ValueCondition(node, "level", "<", lo)),
             link, LinkStatus.Open, 3)
        rule(f"{act}_n_off", AndCondition(outwin, ValueCondition(node, "level", ">", hi)),
             link, LinkStatus.Closed, 3)
        if ev["mode"] == "stuck":
            if ev["value"] < lo:
                rule(f"{act}_s_on", inwin, link, LinkStatus.Open, 5)
            elif ev["value"] > hi:
                rule(f"{act}_s_off", inwin, link, LinkStatus.Closed, 5)
            continue
        for h in range(ev["t0"], ev["t1"]):
            d = ev["rate"] * (h - ev["t0"])
            hour = AndCondition(SimTimeCondition(wn, ">=", h * 3600),
                                SimTimeCondition(wn, "<", (h + 1) * 3600))
            rule(f"{act}_d_on_{h}", AndCondition(hour, ValueCondition(node, "level", "<", lo - d)),
                 link, LinkStatus.Open, 5)
            rule(f"{act}_d_off_{h}", AndCondition(hour, ValueCondition(node, "level", ">", hi - d)),
                 link, LinkStatus.Closed, 5)


def _benign_hook(wn, ev: dict):
    inwin = _in_window(wn, ev)
    if ev["kind"] == "leak":
        name = f"leak_{ev['junction']}"
        wn.add_pattern(name, [1.0 if w else 0.0 for w in inwin])
        wn.get_node(ev["junction"]).add_demand(ev["flow_lps"] / 1000.0, name)
    elif ev["kind"] == "surge":
        made: dict[str, str] = {}
        default = wn.options.hydraulic.pattern
        for j in wn.junction_name_list:
            for d in wn.get_node(j).demand_timeseries_list:
                if d.base_value == 0:
                    continue
                pname = d.pattern_name or default or ""
                if pname not in made:
                    mult = list(wn.get_pattern(pname).multipliers) if pname else [1.0]
                    made[pname] = f"{pname or 'flat'}_surge"
                    wn.add_pattern(made[pname], [
                        mult[k % len(mult)] * (ev["multiplier"] if w else 1.0)
                        for k, w in enumerate(inwin)])
                d.pattern_name = made[pname]
    elif ev["kind"] == "sensor":
        _sensor_rules(wn, ev)
    else:
        raise ValueError(f"unknown benign event kind {ev['kind']}")


def simulate(attack: dict | None = None, days: int = 7, demand_mult: float = 1.0,
             seed: int = 0, start: str = "2030-01-01",
             benign: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Run the plant. Returns (true hourly telemetry, extra outputs for impact scoring)."""
    import wntr
    wn = _model(demand_mult, seed)
    wn.options.time.duration = days * 24 * 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.hydraulic_timestep = 900
    _rule_controls(wn)
    if attack:
        _window_rules(wn, attack)
    if benign:
        _benign_hook(wn, benign)
    with tempfile.TemporaryDirectory() as tmp:  # EPANET writes .inp/.rpt/.bin working files
        res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=str(Path(tmp) / "run"))
    pres, flow, stat = res.node["pressure"], res.link["flowrate"], res.link["status"]
    n = days * 24
    idx = pd.date_range(start, periods=n, freq="h")
    out = {}
    for t in TANKS:
        out[f"L_{t}"] = pres[t].values[:n]
    for p in PUMPS + ["V2"]:
        out[f"F_{p}"] = np.abs(flow[p].values[:n]) * 1000
        out[f"S_{p}"] = (stat[p].values[:n] > 0).astype(float)
    for j in JUNCTIONS:
        out[f"P_{j}"] = pres[j].values[:n]
    df = pd.DataFrame(out, index=idx)[COLUMNS]
    rng = np.random.default_rng(seed + 1000)
    for c in df.columns:
        sd = next((v for k, v in NOISE.items() if c.startswith(k)), 0)
        if sd:
            df[c] = df[c] + rng.normal(0, sd, n)
    df = df.round(2)
    demand_nodes = [j for j in wn.junction_name_list if wn.get_node(j).base_demand > 0]
    low = int((pres[demand_nodes].values[:n] < 10).sum())
    max_levels = {t: wn.get_node(t).max_level for t in TANKS}
    return df, {"low_pressure_hours": low, "max_levels": max_levels}


def replay_start(true: pd.DataFrame, recording: pd.DataFrame, cols: list[str], t0: int,
                 t1: int) -> int:
    """Where in its recording the attacker starts the replay: the same hour of the day as the
    takeover, on the day whose readings just before that hour best match the plant's at the
    takeover, so the reported values do not jump when the replay begins. Tank levels decide the
    match when the replay covers any; otherwise every replayed reading does, scaled by its spread
    over the recording."""
    span = t1 - t0
    starts = [s for s in range(t0 % 24 or 24, len(recording) - span + 1, 24) if s >= 1]
    if not starts:
        raise ValueError(f"the recording ({len(recording)} hours) is shorter than the replay ({span} hours)")
    keys = [c for c in cols if c.startswith("L_")] or [c for c in cols if not c.startswith("S_")] or cols
    scale = recording[keys].std().replace(0, 1.0)
    now = true[keys].iloc[t0 - 1]
    return min(starts, key=lambda s: (float((((recording[keys].iloc[s - 1] - now) / scale) ** 2).sum()), s))


def conceal(true: pd.DataFrame, zone: str, t0: int, t1: int, level: str, seed: int = 0,
            recording: pd.DataFrame | None = None) -> pd.DataFrame:
    """What SCADA reports when the attacker replays readings it recorded earlier.

    With `recording` (the plant's readings of an earlier normal week, as the attacker captured
    them), the attacker replays one contiguous stretch of it, as long as the attack, starting on
    the matched day at the takeover's hour of the day (`replay_start`). The replayed readings keep
    the plant's day-to-day variation, so a check of the readings against their own values 24 or
    48 hours earlier finds nothing repeated. Without `recording`, the attacker loops the 24 hours
    before the attack, the construction of BATADAL's replays, which repeats every day.
    Noisy levels add sensor noise to every replayed reading except pump and valve states."""
    rep = true.copy()
    if level == "none":
        return rep
    spec = ZONES[zone]
    cols = [spec["tank"]] + [f"{p}_{a}" for a in spec["actuators"] for p in ("F", "S")]
    if level == "replay_all":
        cols = zone_sensors(zone)
    if level == "replay_plant":
        cols = list(true.columns)
    rng = np.random.default_rng(seed + 7)
    if recording is not None:
        s = replay_start(true, recording, cols, t0, t1)
        source, src_of = recording, (lambda h: s + (h - t0))
    else:
        rec0 = max(0, t0 - 24)
        source, src_of = true, (lambda h: rec0 + (h - t0) % 24)
    for h in range(t0, min(t1, len(rep))):
        src = src_of(h)
        for c in cols:
            v = source[c].iloc[src]
            if level in ("replay_noisy", "replay_all", "replay_plant") and not c.startswith("S_"):
                sd = next((s_ for k, s_ in NOISE.items() if c.startswith(k)), 0.0) * 1.5
                v = round(float(v + rng.normal(0, sd)), 2)
            rep.iloc[h, rep.columns.get_loc(c)] = v
    return rep
    spec = ZONES[zone]
    cols = [spec["tank"]] + [f"{p}_{a}" for a in spec["actuators"] for p in ("F", "S")]
    if level == "replay_all":
        cols = zone_sensors(zone)
    if level == "replay_plant":
        cols = list(true.columns)
    rec0 = max(0, t0 - 24)
    rng = np.random.default_rng(seed + 7)
    for h in range(t0, min(t1, len(rep))):
        src = rec0 + (h - t0) % 24
        for c in cols:
            v = true[c].iloc[src]
            if level in ("replay_noisy", "replay_all", "replay_plant") and not c.startswith("S_"):
                sd = next((s for k, s in NOISE.items() if c.startswith(k)), 0.0) * 1.5
                v = round(float(v + rng.normal(0, sd)), 2)
            rep.iloc[h, rep.columns.get_loc(c)] = v
    return rep
