"""Subset of hydrojev/benchmarks/llm_baselines.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 29-29, 86-123, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from . import jev_pilot_p2v2 as v  # LYNCEUS change: relative import


REVISION = 3


SYSTEM_PROMPT = (
    "You are an expert analyst of water distribution SCADA data. You receive the evidence for one six-hour window and "
    "one multiple-choice question. Follow the question's instructions and criteria. Answer ONLY with a JSON object "
    '{"choice": <one option>, "probabilities": {<option>: <number>, ...}} giving a probability for every option; the '
    "probabilities must sum to 1."
)


def schema() -> dict[str, Any]:
    props = {c: {"type": "number"} for c in v.EVENT_TYPES}
    return {"type": "object", "properties": {"choice": {"type": "string", "enum": list(v.EVENT_TYPES)},
                                             "probabilities": {"type": "object", "properties": props, "required": list(v.EVENT_TYPES)}},
            "required": ["choice", "probabilities"]}


def user_message(state: Mapping[str, Any]) -> str:
    req = v.build_request(state, revision=REVISION)
    q = req["questions"]["event_type"]
    return json.dumps({"evidence": req["state"], "question": {"options": list(v.EVENT_TYPES), "instructions": q["instructions"],
                                                              "criteria": q["criteria"]}}, ensure_ascii=False)


def parse(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object")
    obj = json.loads(m.group(0))
    raw = obj.get("probabilities") or {}
    p = {c: max(float(raw.get(c, 0.0) or 0.0), 0.0) for c in v.EVENT_TYPES}
    s = sum(p.values())
    if s <= 0:
        raise ValueError("no probability mass")
    p = {c: x / s for c, x in p.items()}
    choice = obj.get("choice")
    if choice not in v.EVENT_TYPES:
        choice = max(p, key=p.get)
    # Jev's interface returns probabilities rounded to 2 decimals; apply the same resolution to every baseline.
    return {"choice": choice, "probabilities": {c: round(x, 2) for c, x in p.items()}}
