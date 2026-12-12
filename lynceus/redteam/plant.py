"""SCADA architecture of the simulated C-Town plant and its attack surface.

The controller map follows the PLC roles named in the BATADAL attack descriptions
(PLC1 drives PU1/PU2 on the T1 level sent by PLC2; PLC3 drives V2 and PU4/PU5; PLC5 drives
PU10/PU11). Links the descriptions do not name are marked `inferred: true`.

Everything here describes a simulated plant. Attack actions are simulation primitives
(change a threshold, force a pump, falsify a reading); none of them touches a physical device.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..assets import CONTROL_RULES, ZONES

# PLC -> what it controls, which tank levels it measures, which levels it receives
PLCS: dict[str, dict] = {
    "PLC1": {"controls": ["PU1", "PU2", "PU3"], "measures": [], "receives": {"L_T1": "PLC2"},
             "pressures": ["P_J280", "P_J269"]},
    "PLC2": {"controls": [], "measures": ["L_T1"], "receives": {}, "pressures": []},
    "PLC3": {"controls": ["V2", "PU4", "PU5"], "measures": ["L_T2"], "receives": {"L_T3": "PLC4"},
             "pressures": ["P_J14", "P_J422", "P_J300", "P_J256"]},
    "PLC4": {"controls": [], "measures": ["L_T3"], "receives": {}, "pressures": [], "inferred": True},
    "PLC5": {"controls": ["PU6", "PU7", "PU8", "PU9", "PU10", "PU11"], "measures": [],
             "receives": {"L_T4": "PLC6", "L_T5": "PLC7", "L_T7": "PLC9"},
             "pressures": ["P_J289", "P_J415", "P_J302", "P_J306", "P_J307", "P_J317"],
             "inferred": True},
    "PLC6": {"controls": [], "measures": ["L_T4"], "receives": {}, "pressures": []},
    "PLC7": {"controls": [], "measures": ["L_T5"], "receives": {}, "pressures": [], "inferred": True},
    "PLC8": {"controls": [], "measures": ["L_T6"], "receives": {}, "pressures": [], "inferred": True},
    "PLC9": {"controls": [], "measures": ["L_T7"], "receives": {}, "pressures": []},
}

# IT and control-center layers the attacker crosses before reaching a PLC
NETWORK = [
    {"id": "Attacker", "layer": 0, "label": "Attacker"},
    {"id": "VPN", "layer": 1, "label": "Remote access VPN"},
    {"id": "CorpIT", "layer": 1, "label": "Corporate network"},
    {"id": "Historian", "layer": 2, "label": "Historian"},
    {"id": "SCADA", "layer": 2, "label": "SCADA server"},
    {"id": "HMI", "layer": 2, "label": "Operator HMI"},
    {"id": "EWS", "layer": 2, "label": "Engineering workstation"},
]
NETWORK_EDGES = [
    ("Attacker", "VPN", "T0822 External Remote Services"),
    ("Attacker", "CorpIT", "T0817 Drive-by Compromise"),
    ("CorpIT", "Historian", "T0886 Remote Services"),
    ("VPN", "EWS", "T0886 Remote Services"),
    ("VPN", "SCADA", "T0886 Remote Services"),
    ("SCADA", "HMI", "operator view"),
    ("Historian", "SCADA", "data replication"),
]

TECH = {
    "thresholds": ("T0836", "Modify Parameter"),
    "program": ("T0843", "Program Download"),
    "force": ("T0855", "Unauthorized Command Message"),
    "spoof": ("T0830", "Adversary-in-the-Middle"),
    "conceal": ("T0856", "Spoof Reporting Message"),
    "view": ("T0832", "Manipulation of View"),
}

CONCEALMENT = ["none", "replay", "replay_noisy", "replay_all", "replay_plant"]
CONCEALMENT_TEXT = {
    "none": "no concealment",
    "replay": "replays recorded level and pump readings",
    "replay_noisy": "replays recorded readings with added noise",
    "replay_all": "replays every reading of the zone, pressures included",
    "replay_plant": "replays every reading in the plant from the SCADA server",
}


def plc_of(actuator: str) -> str:
    return next(p for p, s in PLCS.items() if actuator in s["controls"])


def zone_of_actuator(actuator: str) -> str:
    return next(z for z, s in ZONES.items() if actuator in s["actuators"])


@dataclass
class Action:
    """One attack the agent can run against the simulated plant."""
    action_id: str
    actuator: str
    kind: str  # thresholds | force_on | force_off | spoof_low | spoof_high
    intent: str  # drain | overflow | run | stop
    plc: str
    zone: str
    path: list[tuple[str, str, str]] = field(default_factory=list)  # (from, to, technique)
    techniques: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.kind == "thresholds":
            return (f"Change the {self.actuator} switching thresholds in {self.plc} so tank "
                    f"{self.zone} {'drains' if self.intent == 'drain' else 'overfills'}")
        if self.kind.startswith("force"):
            return f"Command {self.actuator} {'on' if self.kind == 'force_on' else 'off'} through {self.plc}"
        src = PLCS[self.plc]["receives"].get(f"L_{self.zone}", "the sensor PLC")
        return (f"Falsify the {self.zone} level sent from {src} to {self.plc} "
                f"({'reads low' if self.kind == 'spoof_low' else 'reads high'})")


def attack_surface() -> list[Action]:
    """Every action the simulated plant exposes: thresholds for rule-driven pumps and the
    valve, forced commands for every actuator, and falsified levels on PLC-to-PLC links."""
    out: list[Action] = []
    for plc, spec in PLCS.items():
        for act in spec["controls"]:
            zone = zone_of_actuator(act)
            entry = [("Attacker", "VPN", TECH_STR("T0822", "External Remote Services")),
                     ("VPN", "EWS", TECH_STR("T0886", "Remote Services"))]
            if act in CONTROL_RULES:
                for intent in ("drain", "overflow"):
                    out.append(Action(f"{act}-thresholds-{intent}", act, "thresholds", intent, plc, zone,
                                      entry + [("EWS", plc, TECH_STR(*TECH["program"])),
                                               (plc, act, TECH_STR(*TECH["thresholds"]))],
                                      ["T0822", "T0886", "T0843", "T0836"]))
            for k, intent in (("force_on", "run"), ("force_off", "stop")):
                out.append(Action(f"{act}-{k}", act, k, intent, plc, zone,
                                  [("Attacker", "VPN", TECH_STR("T0822", "External Remote Services")),
                                   ("VPN", "SCADA", TECH_STR("T0886", "Remote Services")),
                                   ("SCADA", plc, TECH_STR(*TECH["force"])),
                                   (plc, act, "drives")],
                                  ["T0822", "T0886", "T0855", "T0831"]))
        for level, src in spec["receives"].items():
            zone = level[2:]
            for k in ("spoof_low", "spoof_high"):
                acts = [a for a in spec["controls"] if a in CONTROL_RULES
                        and CONTROL_RULES[a][0] == level]
                if not acts:
                    continue
                out.append(Action(f"{level}-{k}", acts[0], k, "run" if k == "spoof_low" else "stop",
                                  plc, zone,
                                  [("Attacker", "CorpIT", TECH_STR("T0817", "Drive-by Compromise")),
                                   ("CorpIT", src, TECH_STR(*TECH["spoof"])),
                                   (src, plc, f"falsified {level}"),
                                   (plc, acts[0], "drives")],
                                  ["T0817", "T0830", "T0856"]))
    return out


def TECH_STR(tid: str, name: str) -> str:
    return f"{tid} {name}"
