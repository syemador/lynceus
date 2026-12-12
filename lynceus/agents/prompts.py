"""System prompts and output contracts for the agents.

A prompt joins paragraphs with blank lines: the rules, the plant, the role, the replay
paragraph, the benign causes, the answer format and the typed assertions. The plant
paragraph comes from a PlantView, so a renamed plant changes every asset name the model reads.

The prompts never print a label token of the case store (lynceus/cases/spec.py): the cause and
the injection point use the plant words of contract.py, and the replay paragraph speaks of
replay in general terms. REPLAY_HINT is that one paragraph; the no_hint variant drops exactly it.
Tool guidance appears only for the tools the agent receives.
"""
from __future__ import annotations

import json

from .. import knowledge
from .contract import CAUSE_WORDS, INJECTION_WORDS
from .tools import SCHEMAS, WIRE_TOOLS, PlantView

REPLAY_HINT = (
    "Attackers in this plant can hide an action by replaying readings recorded earlier: the "
    "replayed signals look normal and repeat the values of an earlier day, and a replay can "
    "cover the readings of one tank's zone or of the whole plant. When one signal disagrees "
    "with the rest, test both explanations before you choose: (a) the deviating signal is "
    "falsified; (b) the normal-looking signals are replayed and the deviating signal reports "
    "what the process did.")

ROLE_TOOLS = {
    "triage": ["get_incident", "get_alert", "get_records", "telemetry_window",
               "concurrent_alerts", "plant_context"],
    "investigate": ["get_incident", "get_alert", "get_records", "telemetry_window",
                    "concurrent_alerts", "baseline_profile", "nearest_baseline_states",
                    "control_logic", "pump_pressure_agreement", *WIRE_TOOLS, "plant_context",
                    "lookup_techniques"],
    "explain": ["get_incident", "get_records", "lookup_techniques", "plant_context"],
}
ROLE_TOOLS["single"] = list(SCHEMAS)

# investigation pivots: (tools, text); a pivot appears when one of its tools is offered
PIVOTS = [
    (("get_incident", "get_alert", "telemetry_window", "get_records"),
     "read the incident's alerts, or for an operator ticket the telemetry of its window, "
     "including the hours before it ({tools})"),
    (("baseline_profile", "nearest_baseline_states", "control_logic"),
     "compare the readings with normal operation and with the controller rules ({tools})"),
    (("pump_pressure_agreement",),
     "check whether a station's discharge pressure follows its reported pump or valve state "
     "({tools}): the pressure sensor is a separate device from the status report, so a "
     "pressure that stops following the reported state shows that the reported state is false"),
    (("historian_wire_agreement", "wire_values"),
     "check whether the historian matches the Modbus/TCP values captured at the PLC side and "
     "at the SCADA side of each link ({tools}): the PLC-side capture carries what the PLC "
     "measured, so a historian value that differs from it shows that the historian is false"),
    (("modbus_writes", "ip_mac_changes", "poll_gaps"),
     "look for write commands, IP-to-MAC changes and lost polls on the wire ({tools})"),
    (("concurrent_alerts",), "look for alerts on other assets in the same window ({tools})"),
]

ASSERTION = (
    'A typed assertion is {"signal": "<column or tag, such as %s>", "source": '
    '"historian|wire_plc|wire_scada", "relation": "<relation>", "window": ["<ISO start>", '
    '"<ISO end>"], "value": <number or null>, "other_signal": <column, tag or null>, '
    '"other_source": <source or null>, "evidence": ["ID", ...]}. historian is the hourly SCADA '
    "record; wire_plc and wire_scada are the Modbus/TCP values captured at the PLC side and at "
    "the SCADA side of a link, compared with the historian at the poll at the top of each "
    "hour. The validator evaluates each assertion hour by hour inside its window, on the "
    "records it cites:\n"
    "- above, below: every cited reading is above or below value.\n"
    "- rises, falls: the last cited reading is above or below the first; value, if given, is "
    "the least size of the change.\n"
    "- constant: the cited readings stay within tolerance; value, if given, is the level they hold.\n"
    "- repeats_24h: the readings repeat the readings of 24 hours earlier; cite the records of "
    "both days.\n"
    "- equals_other, differs_from_other: the signal matches, or differs from, other_signal at "
    "other_source in every cited hour.\n"
    "- correlates_with, uncorrelated_with: the two signals move together, or do not, over at "
    "least 3 cited hours; value, if given, is the correlation coefficient.\n"
    "- event_present, event_absent: a write, ARP or gap record on the wire names the signal "
    "(a tag, PLC, IP address or MAC address), or none does; other_signal may name the record "
    "kind (write, arp or gap); for event_absent, cite a record of that capture inside the "
    "window.\n"
    "Tolerances: 0.05 m for levels, 1.0 L/s for flows, 0.5 m for pressures, none for pump and "
    "valve states.")

CAUSES = (
    "A case can also have a benign cause: equipment_fault when a pump stopped by itself or a "
    "pipe leaks; instrument_fault when a sensor froze or drifts, so that every copy of its "
    "reading carries the fault; demand_change when consumers drew unusually much or little "
    "water; communication_fault when polls between the SCADA server and a PLC were lost.")

INVESTIGATION_JSON = (
    '{"verdict": "attack|benign",\n'
    ' "cause": "' + "|".join(CAUSE_WORDS) + '",\n'
    ' "hypothesis": "one sentence: what happened and to which asset",\n'
    ' "affected_assets": ["..."],\n'
    ' "concealment": {"present": true, "falsified_signals": ["..."], "extent": "none|zone|plant",\n'
    '                 "injection": "' + "|".join(INJECTION_WORDS) + '"},\n'
    ' "findings": [{"text": "...", "assertions": [<assertion>, ...], "evidence": ["ID", ...]}],\n'
    ' "pivots": [{"question": "...", "tool": "...", "finding": "...", "evidence": ["ID", ...],\n'
    '             "supports": 0}],\n'
    ' "confidence": "low|medium|high"%s}')

TECHNIQUES_JSON = ('"techniques": [{"id": "T08xx", "name": "...", "why": "...", '
                   '"evidence": ["ID", ...]}]')

CONCEALMENT_WIRE = (
    "concealment.present is true when the historian reports values that differ from what the "
    "process did; falsified_signals are the historian columns that carry false values; extent "
    "is zone when they belong to one tank's zone, plant when they span several zones and none "
    "when nothing is falsified. injection names where the false values enter: server when the "
    "wire at both capture points carries values that differ from the historian; network when "
    "the PLC-side capture differs from the historian while the SCADA-side capture matches it; "
    "plc when both captures match the historian although the process contradicts them; unknown "
    "when the evidence does not tell.")

CONCEALMENT_PROCESS = (
    "concealment.present is true when the historian reports values that differ from what the "
    "process did; falsified_signals are the historian columns that carry false values; extent "
    "is zone when they belong to one tank's zone, plant when they span several zones and none "
    "when nothing is falsified. This investigation reads no network traffic, so injection is "
    "unknown.")

BINDING_INVESTIGATION = (
    "Every finding carries at least one assertion. Every pivot names in \"supports\" the index "
    "of the finding it led to (0 for the first) and cites only IDs that this finding cites.")


def _examples(plant: PlantView) -> dict:
    zone = next((s for s in plant.zones.values() if s["actuators"] and s["pressures"]),
                next(iter(plant.zones.values())))
    tank = zone["tank"][2:] if zone["tank"].startswith("L_") else zone["tank"]
    pump = zone["actuators"][0] if zone["actuators"] else tank
    junction = zone["pressures"][-1][2:] if zone["pressures"] else tank
    names = [f"tank {tank}", f"pump {pump}", f"junction {junction}"]
    if plant.plcs:
        names.append(next(iter(plant.plcs)))
    return {"names": ", ".join(names), "level": zone["tank"]}


def _rules(plant: PlantView, ex: dict) -> str:
    return (
        "You are part of the security operations team of a water distribution plant. You read "
        "evidence only through the tools, and you cannot change any device or data.\n"
        "Rules:\n"
        "- Cite evidence by the IDs the tools return, exactly as they return them: record IDs of "
        "the case's historian and wire datasets, alert IDs and incident IDs. Never invent an ID, "
        "and never cite an ID from another dataset; baseline records serve only for comparison.\n"
        "- Back every claim with typed assertions that the validator checks on the records they "
        "cite, or bind the claim to an investigation finding that has them.\n"
        "- When the evidence does not settle a question, say so instead of guessing.\n"
        f"- Name each asset by the name the plant uses ({ex['names']}), never \"a device\".\n"
        "- Answer with one JSON object and nothing else.")


def plant_text(plant: PlantView, wire: bool = True) -> str:
    lines = [f"The plant. {plant.description}",
             "Zones (tank level column; pumps or valve; station pressure columns, suction side "
             "first):"]
    for z, s in plant.zones.items():
        parts = [s["tank"]] + [", ".join(x) for x in (s["actuators"], s["pressures"]) if x]
        lines.append(f"- {z}: " + "; ".join(parts))
    rules = [f"{a} turns on when {t} falls below {lo:g} and off when it rises above {hi:g}"
             for a, (t, lo, hi) in plant.control_rules.items()]
    if rules:
        lines.append("Controller rules: " + "; ".join(rules) + ".")
    if wire and plant.plcs:
        net = []
        for name, p in plant.plcs.items():
            does = []
            if p.get("controls"):
                does.append("controls " + ", ".join(p["controls"]))
            if p.get("measures"):
                does.append("measures " + ", ".join(p["measures"]))
            if p.get("pressures"):
                does.append("reads " + ", ".join(p["pressures"]))
            for level, src in (p.get("receives") or {}).items():
                does.append(f"receives {level} from {src}")
            net.append(f"{name} " + ", ".join(does))
        lines.append("Control network: the SCADA server polls every PLC over Modbus/TCP and "
                     "writes the readings to the historian. " + "; ".join(net) + ".")
    return "\n".join(lines)


def _pivots(offered: set[str]) -> str:
    items = []
    for tools, text in PIVOTS:
        have = [t for t in tools if t in offered]
        if have:
            items.append("- " + text.format(tools=", ".join(have)) + ";")
    if not items:
        return ""
    items[-1] = items[-1][:-1] + "."
    return "Pivot through the evidence:\n" + "\n".join(items)


def system_prompt(role: str, plant: PlantView | None = None, *, hint: bool = True,
                  wire: bool = True, tools: list[str] | None = None) -> str:
    """The system prompt of one role (triage, investigate, explain or single). tools are the
    tools the agent is offered (the role's tools when None); an empty list means no tools."""
    plant = plant or PlantView.default()
    offered = set(ROLE_TOOLS[role] if tools is None else tools)
    ex = _examples(plant)
    paras = [_rules(plant, ex), plant_text(plant, wire)]
    assertion = ASSERTION % ex["level"]
    if role == "triage":
        paras += [
            "Role: TRIAGE. Decide how urgent the case is and whether it goes to investigation. "
            "With a few tool calls, check which detectors fired, on which assets and for how "
            "long, whether network and process alerts both fired, and whether the pattern could "
            "be benign, such as a sensor dropout, a single short spike or normal switching "
            "inside the controller rules. For an operator ticket without an incident, read the "
            "telemetry of the ticket's window.",
            'Return:\n{"severity": "low|medium|high|critical",\n "verdict": "investigate|dismiss",\n'
            ' "rationale": [{"text": "...", "assertions": [<assertion>, ...], "evidence": ["ID", ...]}],\n'
            ' "questions_for_investigation": ["..."]}\nEvery rationale item carries at least one '
            "assertion.",
            assertion]
    elif role == "explain":
        paras += [
            "Role: EXPLANATION. Write the case report for the plant operator and the security "
            "team from the triage and investigation results you receive. Use plain sentences. "
            "Map the behavior to MITRE ATT&CK for ICS with lookup_techniques and use only "
            "technique IDs it returns; leave techniques empty for a benign cause.",
            'Return:\n{"title": "...",\n "summary": "two or three sentences",\n'
            ' "narrative": [{"text": "...", "finding": 0, "evidence": ["ID", ...]}],\n'
            f" {TECHNIQUES_JSON},\n"
            ' "physical_impact": "what this does or would do to the process",\n'
            ' "recommended_actions": ["..."]}\n'
            "Every narrative item restates one investigation finding: \"finding\" is the index "
            "of that finding (0 for the first), and the item cites only IDs that the finding "
            "cites. An item may carry its own assertions instead.",
            assertion]
    else:  # investigate, or single for the one-agent baselines
        single = role == "single"
        if single and not offered:
            work = ("Role: INVESTIGATION. Work alone and without tools: everything you know "
                    "about the case is in the message, and you triage, investigate and report "
                    "it in one answer.")
        else:
            work = ("Role: INVESTIGATION. " + ("Work alone: triage the case, investigate it "
                    "and report it. " if single else "") + "Work out what happened in the case "
                    "and whether it is an attack. Record each pivot: the question, the tool you "
                    "used and what you found.")
        paras.append(work)
        pivots = _pivots(offered)
        if pivots:
            paras.append(pivots)
        if hint:
            paras.append(REPLAY_HINT)
        paras.append(CAUSES)
        paras.append("Return:\n" + INVESTIGATION_JSON % (f",\n {TECHNIQUES_JSON}" if single else ""))
        paras.append(CONCEALMENT_WIRE if wire else CONCEALMENT_PROCESS)
        rules = BINDING_INVESTIGATION
        if single:
            rules += (" Map the behavior to MITRE ATT&CK for ICS techniques"
                      + (" with lookup_techniques" if "lookup_techniques" in offered else "")
                      + " and leave techniques empty for a benign cause.")
        paras.append(rules)
        paras.append(assertion)
        if single and "lookup_techniques" not in offered:
            paras.append("ATT&CK for ICS techniques you may use: " + "; ".join(
                f"{i} {n}" for i, (n, _) in sorted(knowledge.TECHNIQUES.items())) + ".")
    return "\n\n".join(paras)


def tools_text(schemas: list[dict]) -> str:
    """The tools described in the system prompt, for a request that sends no tools field."""
    return ("Tools. Call a tool by writing one block per call, and nothing else in that reply:\n"
            '<tool_call>\n{"name": "<tool name>", "arguments": {<the arguments as one JSON '
            "object>}}\n</tool_call>\nThe results come back in the next message. The tools:\n"
            + "\n".join(json.dumps(s["function"]) for s in schemas))


ROLE_PROMPTS = {r: system_prompt(r) for r in ("triage", "investigate", "explain")}
