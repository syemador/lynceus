"""Claim checks for the agents' answers.

The validator checks every claim an agent makes, mechanically:

- existence: every ID it cites belongs to the case's own datasets (the caller passes those IDs,
  from EvidenceStore.known_ids_for of the case's historian and wire datasets), so an ID of
  another case fails even though the store holds it;
- support: every typed assertion holds on the records it cites (support.check);
- binding: a claim either carries an assertion or binds to an investigation finding that has
  one, by the finding's index, citing only IDs that finding cites. Findings must carry their own
  assertions; pivots bind with "supports", triage rationale and explanation narrative items with
  "finding".

ATT&CK techniques keep their earlier check: a known technique ID with existing evidence.

validate() returns the problems as sentences the agent can act on in its repair round, in the
words of the prompts. claim_stats() counts the same checks for scoring. citation_stats() is the
earlier existence count, kept for the stored BATADAL reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from .. import knowledge
from . import support
from .contract import CAUSE_WORDS, CAUSES, EXTENTS, INJECTION_WORDS, INJECTIONS, VERDICTS

CLAIM_LISTS = {"triage": ["rationale"], "investigate": ["findings", "pivots"],
               "explain": ["narrative"], "single": ["findings", "pivots"]}
WIRE_FAMILIES = ("ctw", "dhw")
NOT_JSON = "the answer is not a JSON object; answer with the JSON object only"


class CaseRecords:
    """Record lookup for one case. Called with IDs, it returns the records among them that
    belong to the case's datasets. events() returns the case's wire records that are events
    about a subject inside a window, so an absence claim is checked against everything the
    capture recorded, not only against the records the agent chose to cite."""

    def __init__(self, store, datasets: list[str]):
        self.store = store
        self.datasets = [d for d in datasets if d]
        self._windows: dict = {}

    def __call__(self, ids: list[str]) -> dict[str, dict]:
        mine = [i for i in ids if any(i.startswith(d + ":") for d in self.datasets)]
        return self.store.records_by_ids(mine)

    def events(self, capture: str, t0: str, t1: str, subject: str,
               kind: str | None = None) -> dict[str, dict]:
        a, b = support.parse_time(t0), support.parse_time(t1)
        if a is None or b is None:
            return {}
        lo = support.hour_of(a).isoformat()
        hi = (support.hour_of(b) + timedelta(hours=1, microseconds=-1)).isoformat()
        out = {}
        for ds in self.datasets:
            if ds.split(":")[0] not in WIRE_FAMILIES:
                continue
            if (ds, lo, hi) not in self._windows:
                self._windows[(ds, lo, hi)] = self.store.records_between(ds, lo, hi, limit=10**8)
            for r in self._windows[(ds, lo, hi)]:
                if r.get("capture") == capture and support.matches(r, subject, kind):
                    out[r["id"]] = r
        return out


def _ids(value) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _assertions(item: dict) -> list:
    a = item.get("assertions")
    return a if isinstance(a, list) else []


def effective_evidence(item) -> list[str]:
    """The IDs a claim rests on: its own evidence and the evidence of its assertions."""
    if not isinstance(item, dict):
        return []
    ids = list(_ids(item.get("evidence")))
    for a in _assertions(item):
        if isinstance(a, dict):
            ids += _ids(a.get("evidence"))
    return list(dict.fromkeys(ids))


def _binding(item: dict) -> int | None:
    for key in ("finding", "supports"):
        v = item.get(key)
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
    return None


def _records(lookup, ids: list[str]) -> dict[str, dict]:
    ids = list(dict.fromkeys(ids))
    if lookup is None or not ids:
        return {}
    if callable(lookup):
        return lookup(ids) or {}
    return {i: lookup[i] for i in ids if i in lookup}


def check_assertion(assertion, known_ids: set[str], records_lookup) -> str | None:
    """None when the assertion is well formed, cites only the case's IDs and holds on its
    records; otherwise what is wrong with it."""
    problem = support.malformed(assertion)
    if problem:
        return problem
    ev = _ids(assertion.get("evidence"))
    if not ev:
        return "cites no evidence"
    unknown = [i for i in ev if i not in known_ids]
    if unknown:
        return f"cites IDs outside this case's datasets: {unknown[:5]}"
    records = _records(records_lookup, ev)
    events = getattr(records_lookup, "events", None)
    if assertion["relation"] == "event_absent" and callable(events):
        w = assertion["window"]
        records = {**records, **events(support.CAPTURE[assertion["source"]], w[0], w[1],
                                       assertion["signal"], assertion.get("other_signal"))}
    ok, why = support.check(assertion, records)
    return None if ok else f"is not supported: {why}"


@dataclass
class _Claim:
    problems: list[str] = field(default_factory=list)
    cited: bool = False
    bound: bool = False
    assertions: int = 0
    supported: int = 0


def _claim(path: str, item, known: set[str], lookup, targets, own_findings: bool) -> _Claim:
    c = _Claim()
    if not isinstance(item, dict):
        c.problems.append(f"{path} must be a JSON object")
        return c
    eff = effective_evidence(item)
    if not eff:
        c.problems.append(f"{path} cites no evidence")
    unknown = [i for i in _ids(item.get("evidence")) if i not in known]
    if unknown:
        c.problems.append(f"{path} cites IDs outside this case's datasets: {unknown[:5]}")
    c.cited = bool(eff) and all(i in known for i in eff)
    asserts = _assertions(item)
    c.assertions = len(asserts)
    for j, a in enumerate(asserts):
        why = check_assertion(a, known, lookup)
        if why:
            c.problems.append(f"{path}.assertions[{j}] {why}")
        else:
            c.supported += 1
    if asserts:
        c.bound = True
        return c
    if own_findings:
        c.problems.append(f"{path} has no assertion; give it at least one typed assertion")
        return c
    k = _binding(item)
    if k is None:
        c.problems.append(f"{path} has no assertion and binds to no finding; give it an "
                          "assertion or bind it to the finding it restates")
    elif not targets:
        c.problems.append(f"{path} binds to finding {k}, but no investigation findings exist "
                          "here; give it its own assertion")
    elif not 0 <= k < len(targets):
        c.problems.append(f"{path} binds to finding {k}, but the investigation has "
                          f"{len(targets)} finding(s), numbered from 0")
    elif not isinstance(targets[k], dict) or not _assertions(targets[k]):
        c.problems.append(f"{path} binds to finding {k}, which has no assertion")
    else:
        allowed = set(effective_evidence(targets[k]))
        outside = [i for i in _ids(item.get("evidence")) if i not in allowed]
        if outside:
            c.problems.append(f"{path} cites IDs that finding {k} does not cite: {outside[:5]}")
        else:
            c.bound = True
    return c


def _claims(role: str, out: dict, known: set[str], lookup, findings) -> list[_Claim]:
    claims = []
    for key in CLAIM_LISTS[role]:
        items = out.get(key)
        if not isinstance(items, list):
            continue
        targets = out.get("findings") if key == "pivots" else findings
        targets = targets if isinstance(targets, list) else None
        for n, item in enumerate(items):
            claims.append(_claim(f"{key}[{n}]", item, known, lookup, targets, key == "findings"))
    return claims


def _word(value) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def _structure(role: str, out: dict) -> list[str]:
    errors = []
    for key in CLAIM_LISTS[role]:
        items = out.get(key)
        if key == "pivots" and items is None:
            continue
        if not isinstance(items, list) or (key != "pivots" and not items):
            errors.append(f"'{key}' must be a {'list' if key == 'pivots' else 'non-empty list'}")
    if role == "triage" and _word(out.get("verdict")) not in ("investigate", "dismiss"):
        errors.append("verdict must be 'investigate' or 'dismiss'")
    if role in ("investigate", "single"):
        if _word(out.get("verdict")) not in VERDICTS:
            errors.append("verdict must be 'attack' or 'benign'")
        if _word(out.get("cause")) not in set(CAUSE_WORDS) | set(CAUSES):
            errors.append("cause must be one of " + ", ".join(CAUSE_WORDS))
        if not isinstance(out.get("affected_assets"), list):
            errors.append("affected_assets must be a list of asset names")
        c = out.get("concealment")
        if not isinstance(c, dict):
            errors.append("concealment must be an object with present, falsified_signals, "
                          "extent and injection")
        else:
            if not isinstance(c.get("present"), bool):
                errors.append("concealment.present must be true or false")
            if not isinstance(c.get("falsified_signals", []), list):
                errors.append("concealment.falsified_signals must be a list")
            if _word(c.get("extent")) not in EXTENTS:
                errors.append("concealment.extent must be none, zone or plant")
            if _word(c.get("injection")) not in set(INJECTION_WORDS) | set(INJECTIONS):
                errors.append("concealment.injection must be one of " + ", ".join(INJECTION_WORDS))
    if role in ("explain", "single") and not isinstance(out.get("techniques", []), list):
        errors.append("'techniques' must be a list")
    return errors


def _techniques(out: dict, known: set[str]) -> list[str]:
    errors = []
    items = out.get("techniques")
    for n, t in enumerate(items if isinstance(items, list) else []):
        tid = t.get("id") if isinstance(t, dict) else None
        if tid not in knowledge.TECHNIQUES:
            errors.append(f"technique {tid} is not in the knowledge base")
        ev = _ids(t.get("evidence")) if isinstance(t, dict) else []
        if not ev:
            errors.append(f"techniques[{n}] cites no evidence")
        elif any(i not in known for i in ev):
            errors.append(f"techniques[{n}] cites IDs outside this case's datasets: "
                          f"{[i for i in ev if i not in known][:5]}")
    return errors


def validate(role: str, out: dict, known_ids: set[str], records_lookup,
             findings: list | None = None) -> list[str]:
    """Every problem of the answer: structure, existence, support and binding.

    records_lookup returns the records of a list of IDs: a callable such as
    EvidenceStore.records_by_ids or a CaseRecords, or a mapping of ID to record. findings are
    the investigation's findings, which explanation and triage items may bind to."""
    if not isinstance(out, dict) or "_unparsed" in out:
        return [NOT_JSON]
    errors = _structure(role, out)
    for c in _claims(role, out, known_ids, records_lookup, findings):
        errors += c.problems
    if role in ("explain", "single"):
        errors += _techniques(out, known_ids)
    return errors


def claim_stats(role: str, out: dict, known_ids: set[str], records_lookup,
                findings: list | None = None) -> dict:
    """claims: claim items; cited: claims whose cited IDs all exist in the case's datasets;
    assertions: typed assertions; supported: assertions that hold on their cited records;
    bound: claims that carry an assertion or bind to a finding that has one."""
    if not isinstance(out, dict) or "_unparsed" in out:
        return {"claims": 0, "cited": 0, "assertions": 0, "supported": 0, "bound": 0}
    cs = _claims(role, out, known_ids, records_lookup, findings)
    return {"claims": len(cs), "cited": sum(c.cited for c in cs),
            "assertions": sum(c.assertions for c in cs),
            "supported": sum(c.supported for c in cs), "bound": sum(c.bound for c in cs)}


def citation_stats(role: str, out: dict, known_ids: set[str]) -> dict:
    """The earlier count: claims, and claims whose cited IDs all exist."""
    total = valid = 0
    keys = CLAIM_LISTS[role] + (["techniques"] if role in ("explain", "single") else [])
    for key in keys:
        items = out.get(key) if isinstance(out, dict) else None
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict):
                total += 1
                ev = effective_evidence(item)
                valid += bool(ev) and all(i in known_ids for i in ev)
    return {"claims": total, "fully_cited": valid}
