"""C-Town as DHALSIM emulates it: PLCs and their tags, zones, network addresses and the clock.

The PLC map is `ctown_plcs.yaml` of the archive; the order of `TAGS` is the column order of
every `scada_values.csv`. Tag names follow DHALSIM: tank levels `T1`..`T7`, pump and valve flows
`PU1F`..`V2F`, junction pressures `J280`..`J422`, and actuator states `PU1`..`V2`.

The emulation advances the hydraulics in steps of 300 seconds (one iteration) and runs 2,880
iterations, ten days of plant time. Every case uses the same plant clock: iteration 0 at
2030-01-01T00:00:00, so no record carries the wall-clock date on which DHALSIM ran.
"""
from __future__ import annotations

import pandas as pd

from ..assets import ZONES

ANOMALY_DIR = "anomalies/config/data"
NORMAL_DIR = "normal_operating_conditions_2_0"
SCENARIOS = [f"anomaly_ctown_output_{i:02d}" for i in range(1, 9)]
N_BATCHES = 53
CAPTURE_BATCH = 0      # the normal batch whose SCADA capture gives the measured poll period

PLCS: dict[str, dict[str, list[str]]] = {
    "PLC1": {"sensors": ["PU1F", "PU2F", "J280", "J269"], "actuators": ["PU1", "PU2"]},
    "PLC2": {"sensors": ["T1"], "actuators": []},
    "PLC3": {"sensors": ["T2", "V2F", "J300", "J256", "J289", "J415", "J14", "J422", "PU4F", "PU5F",
                         "PU6F", "PU7F"], "actuators": ["V2", "PU4", "PU5", "PU6", "PU7"]},
    "PLC4": {"sensors": ["T3"], "actuators": []},
    "PLC5": {"sensors": ["PU8F", "PU10F", "PU11F", "J302", "J306", "J307", "J317"],
             "actuators": ["PU8", "PU10", "PU11"]},
    "PLC6": {"sensors": ["T4"], "actuators": []},
    "PLC7": {"sensors": ["T5"], "actuators": []},
    "PLC8": {"sensors": ["T6"], "actuators": []},
    "PLC9": {"sensors": ["T7"], "actuators": []},
}
TAGS: list[str] = [t for s in PLCS.values() for t in s["sensors"] + s["actuators"]]
STATES: list[str] = [t for s in PLCS.values() for t in s["actuators"]]
PLC_OF_TAG: dict[str, str] = {t: plc for plc, s in PLCS.items() for t in s["sensors"] + s["actuators"]}

# Zones of the BATADAL asset model (lynceus/assets.py), translated to DHALSIM tag names.
ZONE_OF_TAG: dict[str, str] = {}
for _zone, _spec in ZONES.items():
    ZONE_OF_TAG[_spec["tank"][2:]] = _zone
    for _act in _spec["actuators"]:
        ZONE_OF_TAG[_act] = _zone
        ZONE_OF_TAG[_act + "F"] = _zone
    for _p in _spec["pressures"]:
        ZONE_OF_TAG[_p[2:]] = _zone


def zone_of(tag: str) -> str | None:
    return ZONE_OF_TAG.get(tag)


def plc_zone(plc: str) -> str:
    """The zone a PLC serves when all its tags sit in one zone, otherwise the PLC's name."""
    zones = {ZONE_OF_TAG.get(t) for t in PLCS.get(plc, {}).get("sensors", [])
             + PLCS.get(plc, {}).get("actuators", [])}
    zones.discard(None)
    return zones.pop() if len(zones) == 1 else plc


# Every host sits in its own LAN behind a router; the routers translate the public addresses.
LOCAL_IP = "192.168.1.1"       # the address of each PLC and of the SCADA server inside its LAN
GATEWAY_IP = "192.168.1.254"
PUBLIC_IP: dict[str, str] = {"SCADA": "10.0.1.1", **{f"PLC{i}": f"10.0.{i + 1}.1" for i in range(1, 10)}}
PLC_OF_IP: dict[str, str] = {ip: name for name, ip in PUBLIC_IP.items()}


def kind_of(tag: str) -> str:
    if tag in STATES:
        return "state"
    if tag.startswith("T"):
        return "level"
    if tag.endswith("F"):
        return "flow"
    return "pressure"


# The tolerances of the support checker (Task 3): levels, flows, pressures and states.
TOLERANCE = {"level": 0.05, "flow": 1.0, "pressure": 0.5, "state": 0.0}

EPOCH = pd.Timestamp("2030-01-01")
STEP_SECONDS = 300
ITERATIONS = 2880
PER_HOUR = 3600 // STEP_SECONDS
HOURS = ITERATIONS // PER_HOUR
# Trigger windows of the recorded scenarios, in iterations; normal windows reuse them.
WINDOWS: tuple[tuple[int, int], ...] = ((1440, 1812), (1500, 1872))


def iteration_time(i: float) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(seconds=STEP_SECONDS * float(i))


def iso(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).isoformat()


def hour_time(h: int) -> str:
    return iso(EPOCH + pd.Timedelta(hours=int(h)))
