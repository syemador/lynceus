"""Register map and host addresses of the modeled C-Town control network.

Every reading of `redteam/sim.py:COLUMNS` lives in one holding register of one PLC, owned as
`redteam/plant.py:PLCS` assigns it: a tank level belongs to the PLC that measures it, the flow and
state of a pump or valve belong to the PLC that controls it, and each pressure belongs to the PLC
whose `pressures` list names it. A column that no PLC lists goes to the PLC of its zone. Within a
PLC the polled registers form one block from address 0, in the order levels, then flow and state
of each actuator, then pressures, so one Read Holding Registers request (function code 3) covers
them.

Three further register blocks hold what the PLCs exchange and what an engineer changes:

  100 + k   the k-th tank level a PLC receives from another PLC (the `receives` map of
            plant.PLCS), written by the measuring PLC with Write Multiple Registers (code 16)
  200 + 2j  the switch-on level of the j-th rule-driven actuator a PLC controls (SP_ON_<actuator>)
  201 + 2j  the switch-off level of that actuator (SP_OFF_<actuator>)
  300 + i   the command register of the i-th actuator a PLC controls (CMD_<actuator>):
            0 automatic, 1 run, 2 stop

Every PLC answers as Modbus unit 1. Values travel as signed 16-bit integers: levels, flows and
pressures in hundredths (scale 100), states and commands as whole numbers (scale 1). A value
outside the register range saturates at the range ends, as an analog input module does when its
signal goes over range.

All hosts share one switched segment, 192.168.1.0/24: the SCADA server at .2, the engineering
workstation at .3, PLC i at .(10 + i) and the adversary-in-the-middle host at .66. Each MAC address
is the locally administered prefix 02:00 followed by the host's IPv4 address in hexadecimal.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..assets import CONTROL_RULES, ZONES, zone_of
from ..redteam.plant import PLCS
from ..redteam.sim import COLUMNS

UNIT = 1
SCALE = {"L_": 100.0, "F_": 100.0, "P_": 100.0, "S_": 1.0}
RECEIVED_BASE, SETPOINT_BASE, COMMAND_BASE = 100, 200, 300
COMMAND = {"auto": 0, "run": 1, "stop": 2}
PLC_NAMES = list(PLCS)


def _mac(ip: str) -> str:
    return "02:00:" + ":".join(f"{int(o):02x}" for o in ip.split("."))


def _host(last: int) -> tuple[str, str]:
    ip = f"192.168.1.{last}"
    return ip, _mac(ip)


# host name -> (IPv4 address, MAC address)
HOSTS: dict[str, tuple[str, str]] = {"SCADA": _host(2), "EWS": _host(3),
                                     **{p: _host(10 + int(p[3:])) for p in PLC_NAMES},
                                     "MITM": _host(66)}
HOST_OF_IP = {ip: name for name, (ip, _) in HOSTS.items()}


def scale_of(tag: str) -> float:
    return SCALE.get(tag[:2], 1.0)


def _zone_plc(column: str) -> str:
    """The PLC of a column's zone: the one that controls the zone's actuators, else the one
    that measures its tank."""
    spec = ZONES[zone_of(column)]
    for plc, s in PLCS.items():
        if any(a in s["controls"] for a in spec["actuators"]):
            return plc
    return next(plc for plc, s in PLCS.items() if spec["tank"] in s["measures"])


def _blocks() -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {p: [] for p in PLCS}
    listed: set[str] = set()
    for plc, s in PLCS.items():
        tags = (list(s["measures"]) + [f"{k}_{a}" for a in s["controls"] for k in ("F", "S")]
                + list(s["pressures"]))
        for tag in tags:
            if tag in COLUMNS and tag not in listed:
                blocks[plc].append(tag)
                listed.add(tag)
    for col in COLUMNS:
        if col not in listed:
            blocks[_zone_plc(col)].append(col)
            listed.add(col)
    return blocks


# PLC -> its polled tags in address order (address = position)
BLOCKS = _blocks()
# tag -> (PLC, unit, address, scale), one entry per column of sim.COLUMNS
REGISTERS: dict[str, tuple[str, int, int, float]] = {
    tag: (plc, UNIT, i, scale_of(tag))
    for plc, tags in BLOCKS.items() for i, tag in enumerate(tags)}

# (receiving PLC, level tag) -> address; PEER_WRITES lists (sender, receiver, tag, address)
RECEIVED: dict[tuple[str, str], int] = {}
PEER_WRITES: list[tuple[str, str, str, int]] = []
# actuator -> (PLC, switch-on address, switch-off address); actuator -> (PLC, command address)
SETPOINTS: dict[str, tuple[str, int, int]] = {}
COMMANDS: dict[str, tuple[str, int]] = {}
for _plc, _s in PLCS.items():
    for _k, (_lvl, _src) in enumerate(_s["receives"].items()):
        RECEIVED[(_plc, _lvl)] = RECEIVED_BASE + _k
        PEER_WRITES.append((_src, _plc, _lvl, RECEIVED_BASE + _k))
    _j = 0
    for _i, _act in enumerate(_s["controls"]):
        COMMANDS[_act] = (_plc, COMMAND_BASE + _i)
        if _act in CONTROL_RULES:
            SETPOINTS[_act] = (_plc, SETPOINT_BASE + 2 * _j, SETPOINT_BASE + 2 * _j + 1)
            _j += 1

_BY_ADDRESS: dict[tuple[str, int], tuple[str, float]] = {}
for _tag, (_plc, _u, _a, _sc) in REGISTERS.items():
    _BY_ADDRESS[(_plc, _a)] = (_tag, _sc)
for (_plc, _tag), _a in RECEIVED.items():
    _BY_ADDRESS[(_plc, _a)] = (_tag, scale_of(_tag))
for _act, (_plc, _on, _off) in SETPOINTS.items():
    _BY_ADDRESS[(_plc, _on)] = (f"SP_ON_{_act}", 100.0)
    _BY_ADDRESS[(_plc, _off)] = (f"SP_OFF_{_act}", 100.0)
for _act, (_plc, _a) in COMMANDS.items():
    _BY_ADDRESS[(_plc, _a)] = (f"CMD_{_act}", 1.0)


def tag_at(plc: str, address: int) -> tuple[str, float] | None:
    """The tag and scale of a PLC register, or None for an address the map does not use."""
    return _BY_ADDRESS.get((plc, int(address)))


def setpoint_addresses(actuator: str) -> tuple[str, int, int]:
    return SETPOINTS[actuator]


def command_address(actuator: str) -> tuple[str, int]:
    return COMMANDS[actuator]


def zone_of_tag(tag: str) -> str | None:
    """The zone a register tag belongs to, including setpoint and command registers."""
    for prefix in ("SP_ON_", "SP_OFF_", "CMD_"):
        if tag.startswith(prefix):
            act = tag[len(prefix):]
            return next((z for z, s in ZONES.items() if act in s["actuators"]), None)
    return zone_of(tag)


@lru_cache(maxsize=None)
def zones_of_plc(plc: str) -> tuple[str, ...]:
    """The zones whose readings or received levels a PLC holds, in zone order."""
    tags = list(BLOCKS.get(plc, [])) + [t for (p, t) in RECEIVED if p == plc]
    zones = {zone_of(t) for t in tags} - {None}
    return tuple(z for z in ZONES if z in zones)


def encode(value: float, scale: float) -> int:
    """A reading as the unsigned 16-bit word that carries it, saturated at the signed range."""
    raw = int(round(float(value) * scale))
    return max(-32768, min(32767, raw)) & 0xFFFF


def decode(raw: int, scale: float) -> float:
    v = int(raw)
    v = v - 0x10000 if v >= 0x8000 else v
    return float(v) if scale == 1.0 else v / scale


def encode_array(values: np.ndarray, scale: float) -> np.ndarray:
    raw = np.clip(np.rint(np.asarray(values, dtype=float) * scale), -32768, 32767)
    return raw.astype(np.int64) & 0xFFFF


def quantize(value: float, scale: float) -> float:
    """The value a register round trip delivers."""
    return decode(encode(value, scale), scale)
