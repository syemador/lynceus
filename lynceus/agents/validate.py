"""Citation check: every evidence ID an agent cites must exist in the evidence store, every
claim must cite something, and every ATT&CK technique must be one the knowledge base holds."""
from __future__ import annotations

from .. import knowledge

CLAIM_LISTS = {"triage": ["rationale"], "investigate": ["pivots", "findings"],
               "explain": ["narrative", "techniques"]}


def validate(role: str, out: dict, known_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for key in CLAIM_LISTS[role]:
        items = out.get(key)
        if not isinstance(items, list) or not items:
            errors.append(f"'{key}' must be a non-empty list")
            continue
        for n, item in enumerate(items):
            ev = item.get("evidence") if isinstance(item, dict) else None
            if not ev:
                errors.append(f"{key}[{n}] cites no evidence")
                continue
            missing = [i for i in ev if i not in known_ids]
            if missing:
                errors.append(f"{key}[{n}] cites unknown IDs {missing[:5]}")
    if role == "explain":
        for t in out.get("techniques", []):
            if isinstance(t, dict) and t.get("id") not in knowledge.TECHNIQUES:
                errors.append(f"technique {t.get('id')} is not in the knowledge base")
    if role == "triage" and out.get("verdict") not in ("investigate", "dismiss"):
        errors.append("verdict must be 'investigate' or 'dismiss'")
    return errors


def citation_stats(role: str, out: dict, known_ids: set[str]) -> dict:
    total = valid = 0
    for key in CLAIM_LISTS[role]:
        for item in out.get(key, []) or []:
            if isinstance(item, dict):
                total += 1
                ev = item.get("evidence") or []
                valid += bool(ev) and all(i in known_ids for i in ev)
    return {"claims": total, "fully_cited": valid}
