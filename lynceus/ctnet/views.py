"""What each observer sees of one simulated case week.

`make_views` turns the measured readings of a week into three hourly frames: what the historian
records (`historian`), what the PLCs put on the wire at their own switch ports (`wire_plc`) and
what reaches the SCADA server's port (`wire_scada`). Concealment replays a recording through
`redteam/sim.py:conceal`, and the injection point decides which observers see the replay:

  injection       historian   wire_plc   wire_scada
  (none)          measured    measured   measured
  scada_server    replayed    measured   measured
  network_mitm    replayed    measured   replayed
  plc             replayed    replayed   replayed

A benign sensor fault changes the measured readings before this step, so every observer carries
it. Concealment level "none" takes no injection point, and every other level needs one.
"""
from __future__ import annotations

import pandas as pd

from ..assets import ZONES, zone_sensors
from ..redteam.sim import COLUMNS, conceal
from .registers import REGISTERS

INJECTIONS = ("scada_server", "network_mitm", "plc")
VIEWS = ("historian", "wire_plc", "wire_scada")


def concealed_columns(zone: str, level: str) -> list[str]:
    """The readings `sim.conceal` replays for a zone and level, in its column order."""
    if level == "none":
        return []
    if level == "replay_plant":
        return list(COLUMNS)
    if level == "replay_all":
        return zone_sensors(zone)
    spec = ZONES[zone]
    return [spec["tank"]] + [f"{p}_{a}" for a in spec["actuators"] for p in ("F", "S")]


def covered_plcs(zone: str, level: str) -> list[str]:
    """The PLCs that own a replayed reading, in PLC order."""
    plcs = {REGISTERS[c][0] for c in concealed_columns(zone, level)}
    return sorted(plcs, key=lambda p: int(p[3:]))


def make_views(measured: pd.DataFrame, zone: str, t0: int, t1: int, level: str,
               injection: str | None, seed: int,
               recording: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    if level == "none":
        if injection is not None:
            raise ValueError("concealment level none takes no injection point")
        return {name: measured.copy() for name in VIEWS}
    if injection not in INJECTIONS:
        raise ValueError(f"level {level} needs an injection point in {INJECTIONS}, got {injection}")
    rep = conceal(measured, zone, t0, t1, level, seed=seed, recording=recording)
    replayed = {"scada_server": ("historian",),
                "network_mitm": ("historian", "wire_scada"),
                "plc": VIEWS}[injection]
    return {name: (rep.copy() if name in replayed else measured.copy()) for name in VIEWS}
