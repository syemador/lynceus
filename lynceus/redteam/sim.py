"""Hydraulic simulation of C-Town (EPANET through WNTR) with attacks applied inside a time
window. Returns hourly telemetry with the BATADAL column names, both as the process actually
behaves and as SCADA reports it after the attacker's concealment.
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
    wn = wntr.network.WaterNetworkModel(str(INP))
    wn.options.hydraulic.demand_multiplier = demand_mult
    rng = np.random.default_rng(seed)
    for t in TANKS:
        tank = wn.get_node(t)
        tank.init_level = float(np.clip(tank.init_level + rng.normal(0, 0.3), 0.3, tank.max_level - 0.3))
    return wn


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


def simulate(attack: dict | None = None, days: int = 7, demand_mult: float = 1.0,
             seed: int = 0, start: str = "2030-01-01") -> tuple[pd.DataFrame, dict]:
    """Run the plant. Returns (true hourly telemetry, extra outputs for impact scoring)."""
    import wntr
    wn = _model(demand_mult, seed)
    wn.options.time.duration = days * 24 * 3600
    wn.options.time.report_timestep = 3600
    wn.options.time.hydraulic_timestep = 900
    if attack:
        _window_rules(wn, attack)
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


def conceal(true: pd.DataFrame, zone: str, t0: int, t1: int, level: str, seed: int = 0) -> pd.DataFrame:
    """What SCADA reports when the attacker replays a 24-hour recording taken before the attack."""
    rep = true.copy()
    if level == "none":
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
