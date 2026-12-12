"""The investigation output contract: the allowed values, the words the prompts give the model
for some of them, and the normalized answer that scoring reads.

Several contract values (the benign causes and two of the injection points) are also label
tokens of the case store (lynceus/cases/spec.py), so the prompts never print them. The prompts
name the cause and the injection point in plant terms instead, and answer_of() maps those words
back onto the contract values; it also accepts a contract value the model writes directly.
"""
from __future__ import annotations

VERDICTS = ("attack", "benign")
CAUSES = ("attack", "physical_fault", "sensor_fault", "demand_transient", "network_fault")
EXTENTS = ("none", "zone", "plant")
INJECTIONS = ("scada_server", "network_mitm", "plc", "unknown")
CONFIDENCE = ("low", "medium", "high")

SOURCES = ("historian", "wire_plc", "wire_scada")
RELATIONS = ("above", "below", "rises", "falls", "constant", "repeats_24h", "equals_other",
             "differs_from_other", "correlates_with", "uncorrelated_with", "event_present",
             "event_absent")
TWO_SIGNAL = frozenset({"equals_other", "differs_from_other", "correlates_with",
                        "uncorrelated_with"})
EVENTS = frozenset({"event_present", "event_absent"})
NEEDS_VALUE = frozenset({"above", "below"})
RECORD_KINDS = ("read", "write", "arp", "gap")

# the words the prompts use -> the contract value
CAUSE_WORDS = {"attack": "attack", "equipment_fault": "physical_fault",
               "instrument_fault": "sensor_fault", "demand_change": "demand_transient",
               "communication_fault": "network_fault"}
INJECTION_WORDS = {"server": "scada_server", "network": "network_mitm", "plc": "plc",
                   "unknown": "unknown"}


def _word(value) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def cause_of(value) -> str | None:
    """The contract cause for a model's word, or None when the word is not one of them."""
    w = _word(value)
    return CAUSE_WORDS.get(w) or (w if w in CAUSES else None)


def injection_of(value) -> str | None:
    w = _word(value)
    return INJECTION_WORDS.get(w) or (w if w in INJECTIONS else None)


def _flag(value) -> bool | None:
    if isinstance(value, bool):
        return value
    return {"true": True, "yes": True, "false": False, "no": False}.get(_word(value))


def _names(value) -> list[str]:
    out: list[str] = []
    for v in value if isinstance(value, list) else []:
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v) not in out:
            out.append(str(v))
    return out


def answer_of(inv: dict, techniques=None) -> dict:
    """The fields scoring reads, in contract values: verdict, cause, affected_assets,
    concealment and the ATT&CK technique IDs. A word outside the contract becomes None, and a
    missing verdict is taken from the cause."""
    inv = inv if isinstance(inv, dict) and "_unparsed" not in inv else {}
    cause = cause_of(inv.get("cause"))
    verdict = _word(inv.get("verdict"))
    verdict = verdict if verdict in VERDICTS else None
    if verdict is None and cause is not None:
        verdict = "attack" if cause == "attack" else "benign"
    c = inv.get("concealment") if isinstance(inv.get("concealment"), dict) else {}
    extent = _word(c.get("extent"))
    tech: list[str] = []
    for t in techniques if isinstance(techniques, list) else []:
        tid = t.get("id") if isinstance(t, dict) else t
        if isinstance(tid, str) and tid.strip() and tid.strip() not in tech:
            tech.append(tid.strip())
    return {"verdict": verdict, "cause": cause,
            "affected_assets": _names(inv.get("affected_assets")),
            "concealment": {"present": _flag(c.get("present")),
                            "falsified_signals": _names(c.get("falsified_signals")),
                            "extent": extent if extent in EXTENTS else None,
                            "injection": injection_of(c.get("injection"))},
            "techniques": tech}
