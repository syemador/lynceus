"""C-Town asset model, derived from the EPANET network file CTOWN.INP.

Each zone is one control loop: a tank, the pumps or valve that the tank's
level switches, and the pressure junctions at that station's suction and
discharge side (from the [PUMPS] and [VALVES] node pairs). The ON/OFF
thresholds are the [CONTROLS] section of CTOWN.INP.
"""
from __future__ import annotations

ZONES: dict[str, dict] = {
    "T1": {"tank": "L_T1", "actuators": ["PU1", "PU2", "PU3"],
           "pressures": ["P_J280", "P_J269"]},
    "T2": {"tank": "L_T2", "actuators": ["V2"], "pressures": ["P_J14", "P_J422"]},
    "T3": {"tank": "L_T3", "actuators": ["PU4", "PU5"], "pressures": ["P_J300", "P_J256"]},
    "T4": {"tank": "L_T4", "actuators": ["PU6", "PU7"], "pressures": ["P_J289", "P_J415"]},
    "T5": {"tank": "L_T5", "actuators": ["PU8", "PU9"], "pressures": ["P_J302", "P_J306"]},
    "T6": {"tank": "L_T6", "actuators": [], "pressures": []},
    "T7": {"tank": "L_T7", "actuators": ["PU10", "PU11"], "pressures": ["P_J307", "P_J317"]},
}

# actuator -> (controlling tank, open-below level, close-above level), from [CONTROLS]
CONTROL_RULES: dict[str, tuple[str, float, float]] = {
    "PU1": ("L_T1", 4.0, 6.3),
    "PU2": ("L_T1", 1.0, 4.5),
    "V2": ("L_T2", 0.5, 5.5),
    "PU4": ("L_T3", 3.0, 5.3),
    "PU5": ("L_T3", 1.0, 3.5),
    "PU6": ("L_T4", 2.0, 3.5),
    "PU7": ("L_T4", 3.0, 4.5),
    "PU8": ("L_T5", 1.5, 4.0),
    "PU10": ("L_T7", 2.5, 4.8),
    "PU11": ("L_T7", 1.0, 3.0),
}


def zone_of(sensor: str) -> str | None:
    """Map a BATADAL column (L_T3, F_PU4, S_V2, P_J300) to its zone."""
    for z, spec in ZONES.items():
        if sensor == spec["tank"] or sensor in spec["pressures"]:
            return z
        for act in spec["actuators"]:
            if sensor in (f"F_{act}", f"S_{act}"):
                return z
    return None


def zone_sensors(zone: str) -> list[str]:
    spec = ZONES[zone]
    cols = [spec["tank"]]
    for act in spec["actuators"]:
        cols += [f"F_{act}", f"S_{act}"]
    return cols + spec["pressures"]


def zones_of_targets(targets: tuple[str, ...]) -> set[str]:
    """Zones touched by an attack's physical targets (tank names or actuator names)."""
    out = set()
    for t in targets:
        if t in ZONES:
            out.add(t)
        for z, spec in ZONES.items():
            if t in spec["actuators"]:
                out.add(z)
    return out
