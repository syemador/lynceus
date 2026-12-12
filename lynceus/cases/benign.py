"""Benign events of the case builder, and what each one does to the simulated week.

  pump_trip     the target pump closes inside the window and stays closed, through the same
                window rule a forced stop uses, with no write on the wire (physical_fault)
  pipe_leak     water leaks from the target junction inside the window at 6 to 12 L/s, as an
                added demand: EPANET, which every case week runs on, has no time-bounded leak
                element, and WNTR's own leak model needs WNTR's pressure-driven simulator, whose
                normal weeks differ from the EPANET weeks the detectors learned (physical_fault)
  sensor_stuck  the target sensor freezes at its reading at the window start (sensor_fault)
  sensor_drift  the target sensor's reading moves away from the true value at a constant rate,
                0.015 to 0.03 m per hour for a level and 0.1 to 0.2 m per hour for a pressure, in
                a direction drawn per case (sensor_fault)
  demand_surge  every consumer demand rises by a factor of 1.3 to 1.5 inside the window
                (demand_transient)
  network_loss  the loss on the target PLC's link rises to 30 to 50 percent of the poll frames
                inside the window (network_fault)

A stuck sensor holds the reading the normal week shows at the window start (the builder stores
it in the event as `value`), so the frozen value the controller acts on and the one every
observer sees are the same. A faulty sensor reports the faulty value to its PLC, so the historian
and both captures carry it.
When the sensor is a tank level that a pump or valve switches on, the controller acts on the
faulty reading too (`redteam/sim.py`, sensor events): a frozen reading below the switch-on level
keeps the actuator running, one above the switch-off level keeps it stopped and one in between
holds its state, while a drifting reading shifts both switching levels hour by hour. Pressure
sensors and the level of T6 drive no control, so their faults change the readings only. Every
event ends when the window closes.

Each event's magnitude comes from `numpy.random.default_rng([case seed, 5])`, so a case always
gets the same event.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES, ZONES, zone_of
from ..ctnet.registers import zones_of_plc
from .spec import BENIGN_CAUSE, T0, T1

LEAK_LPS = (6.0, 12.0)
SURGE = (1.3, 1.5)
DRIFT_PER_HOUR = {"L_": (0.015, 0.03), "P_": (0.1, 0.2)}
BURST_LOSS = (0.3, 0.5)
SENSOR_TYPES = ("sensor_stuck", "sensor_drift")


def event_of(spec, t0: int = T0, t1: int = T1) -> dict:
    """The benign event of a case: its type, target, window and drawn magnitude."""
    if spec.benign_type not in BENIGN_CAUSE:
        raise ValueError(f"unknown benign type {spec.benign_type}")
    rng = np.random.default_rng([spec.seed, 5])
    ev = {"type": spec.benign_type, "target": spec.target, "t0": t0, "t1": t1}
    if spec.benign_type == "pipe_leak":
        ev["flow_lps"] = round(float(rng.uniform(*LEAK_LPS)), 2)
    elif spec.benign_type == "demand_surge":
        ev["multiplier"] = round(float(rng.uniform(*SURGE)), 3)
    elif spec.benign_type == "sensor_drift":
        lo, hi = DRIFT_PER_HOUR[spec.target[:2]]
        sign = 1.0 if rng.random() < 0.5 else -1.0
        ev["rate"] = round(sign * float(rng.uniform(lo, hi)), 4)
    elif spec.benign_type == "network_loss":
        ev["loss"] = round(float(rng.uniform(*BURST_LOSS)), 3)
    return ev


def drives_control(column: str) -> bool:
    return any(tank == column for tank, _, _ in CONTROL_RULES.values())


def sim_inputs(event: dict, base: pd.DataFrame) -> tuple[dict | None, dict | None]:
    """(attack window rule, benign hook) for `sim.simulate`; (None, None) when the event leaves
    the physics alone. `base` is the measured normal week, which gives a frozen sensor its value."""
    kind, target, w = event["type"], event["target"], {"t0": event["t0"], "t1": event["t1"]}
    if kind == "pump_trip":
        return {"kind": "force_off", "intent": "stop", "actuators": [target], **w}, None
    if kind == "pipe_leak":
        return None, {"kind": "leak", "junction": target, "flow_lps": event["flow_lps"], **w}
    if kind == "demand_surge":
        return None, {"kind": "surge", "multiplier": event["multiplier"], **w}
    if kind in SENSOR_TYPES and drives_control(target):
        hook = {"kind": "sensor", "column": target}
        if kind == "sensor_stuck":
            value = event.get("value", base[target].iloc[event["t0"]])
            hook.update(mode="stuck", value=float(value))
        else:
            hook.update(mode="drift", rate=event["rate"])
        return None, {**hook, **w}
    return None, None


def apply_sensor_fault(measured: pd.DataFrame, event: dict) -> pd.DataFrame:
    """The measured readings with the event's sensor fault; other events return a copy."""
    out = measured.copy()
    if event["type"] not in SENSOR_TYPES:
        return out
    col, t0, t1 = event["target"], event["t0"], min(event["t1"], len(out))
    j = out.columns.get_loc(col)
    if event["type"] == "sensor_stuck":
        out.iloc[t0:t1, j] = event.get("value", measured[col].iloc[t0])
    else:
        for h in range(t0, t1):
            out.iloc[h, j] = round(float(measured[col].iloc[h]) + event["rate"] * (h - t0), 2)
    return out


def zones_of_target(target: str) -> list[str]:
    """The zones a benign target belongs to, in zone order."""
    if target == "plant":
        return list(ZONES)
    if target.startswith("PLC"):
        return list(zones_of_plc(target))
    for z, spec in ZONES.items():
        if target in spec["actuators"] or f"P_{target}" in spec["pressures"]:
            return [z]
    zone = zone_of(target)
    return [zone] if zone else []


def impacts(true: pd.DataFrame, extra: dict, base: pd.DataFrame, base_extra: dict,
            t0: int = T0) -> list[str]:
    """Physical harm of a benign event, judged as the campaign judges an attack: a tank drained
    or filled to overflow that stays in range in the normal week, or many extra junction-hours
    below service pressure."""
    out = []
    win = slice(t0, len(true))
    for tank, top in extra["max_levels"].items():
        L, Lb = true[f"L_{tank}"].iloc[win], base[f"L_{tank}"].iloc[win]
        if L.min() <= 0.3 and Lb.min() > 0.5:
            out.append(f"tank {tank} drained to {max(0.0, L.min()):.2f} m")
        if L.max() >= top - 0.05 and Lb.max() < top - 0.05:
            out.append(f"tank {tank} filled to its {top} m overflow level")
    more = extra["low_pressure_hours"] - base_extra["low_pressure_hours"]
    if more > max(50, 0.2 * base_extra["low_pressure_hours"]):
        out.append(f"{more} extra junction-hours below 10 m service pressure")
    return out
