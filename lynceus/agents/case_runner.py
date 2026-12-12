"""One sealed case through one agent variant.

investigate_case() reads the case's entry (an incident, or an operator ticket that names only
the time window), runs the variant's chain and returns what scoring reads:

    {"case_id", "variant",
     "answer": {"verdict", "cause", "affected_assets", "concealment", "techniques"},
     "roles": {role: {"output", "tool_calls", "requests", "seconds"}},
     "tool_calls", "malformed_calls", "repaired_calls", "truncated_answers", "split_answers",
     "validation": {role: {"errors", "errors_before", "before", "after"}},
     "seconds"}

answer holds contract values (contract.py); roles hold what the model wrote. validation keeps
each agent's remaining errors and claim_stats() of its answer before and after the repair round.
The single-agent chains (react, no_tool) report their one agent under the role "investigate".

The validator checks existence against the case's own datasets only: the historian dataset and,
when the variant reads the wire, the wire dataset. A failure of one case, such as an answer
that is not JSON or a model server that went away, comes back as an "error" field; the function
never raises.

smoke=True caps the tool rounds at triage 1, investigation 2 and explanation 1 (3 for the single
agent). The answer length stays the role's own, so a smoke answer has the room an E1 answer has.
"""
from __future__ import annotations

import dataclasses
import json
import time

from .chat import clip
from .contract import answer_of
from .llm import RoleConfig, on_model
from .prompts import ROLE_TOOLS, system_prompt
from .runner import AgentRun, run_agent
from .tools import WIRE_TOOLS, PlantView, Toolbox, schemas
from .validate import CaseRecords, claim_stats, effective_evidence
from .variants import Variant

SMOKE_ROUNDS = {"triage": 1, "investigate": 2, "explain": 1}
BRIEF_CHARS = 12000


def _parsed(out) -> bool:
    return isinstance(out, dict) and "_unparsed" not in out


def case_brief(case: dict, entry_key: str, tools: Toolbox, wire: bool) -> str:
    """The first message of a case: its datasets, its window and its entry."""
    lines = [f"Case {case['case_id']}.",
             f"Historian dataset: {case['dataset']} (SCADA historian readings)."]
    if wire:
        lines.append(f"Wire dataset: {case['wire_dataset']} (Modbus/TCP records captured at the "
                     "PLC side and at the SCADA side of each link).")
    window = case.get("window") or []
    if len(window) == 2:
        lines.append(f"Case window: {window[0]} to {window[1]}.")
    entry = case.get(entry_key) or {}
    if entry.get("type") == "incident":
        inc = tools.get_incident(entry["incident_id"])
        if "error" in inc:
            raise KeyError(inc["error"])
        lines.append(f"Entry: incident {entry['incident_id']}:\n"
                     + clip(json.dumps(inc, default=str), BRIEF_CHARS))
    else:
        lines.append("Entry: " + str(entry.get("text") or "no incident; review the case window."))
    return "\n".join(lines)


def _config(roles: dict[str, RoleConfig], role: str, variant: Variant, smoke: bool,
            rounds: int | None = None) -> RoleConfig:
    """The settings of one agent: the variant's model, the role's round limit (or rounds), and
    under smoke the capped rounds."""
    cfg = roles[role]
    if variant.model_role:
        cfg = on_model(cfg, roles[variant.model_role])
    if rounds is not None:
        cfg = dataclasses.replace(cfg, max_tool_rounds=rounds)
    elif smoke:
        cfg = dataclasses.replace(cfg, max_tool_rounds=min(cfg.max_tool_rounds, SMOKE_ROUNDS[role]))
    return cfg


def investigate_case(case: dict, variant: Variant, store, roles: dict[str, RoleConfig],
                     clients: dict, smoke: bool = False, plant: PlantView | None = None) -> dict:
    """Run one case through one variant; see the module docstring for the result."""
    t0 = time.time()
    result = {"case_id": case.get("case_id") if isinstance(case, dict) else None,
              "variant": variant.name, "answer": answer_of({}), "roles": {}, "tool_calls": 0,
              "malformed_calls": 0, "repaired_calls": 0, "truncated_answers": 0, "split_answers": 0,
              "validation": {}}
    try:
        _run(case, variant, store, roles, clients, smoke, plant or PlantView.default(), result)
    except Exception as e:  # one case's failure never stops the key
        result["error"] = f"{type(e).__name__}: {e}"[:1000]
    result["seconds"] = round(time.time() - t0, 3)
    return result


def _run(case, variant, store, roles, clients, smoke, plant, result) -> None:
    wire = variant.reads_wire and bool(case.get("wire_dataset"))
    tools = Toolbox(store, plant, layers=("network", "process") if variant.reads_wire else ("process",))
    table = schemas(plant)
    datasets = [case["dataset"]] + ([case["wire_dataset"]] if wire else [])
    known = store.known_ids_for(datasets)
    lookup = CaseRecords(store, datasets)
    brief = case_brief(case, variant.entry, tools, wire)

    def offered(role: str) -> list[str]:
        if variant.chain == "no_tool":
            return []
        return [n for n in ROLE_TOOLS[role]
                if n not in variant.drop_tools and (wire or n not in WIRE_TOOLS)]

    def agent(role: str, task: str, key: str, cfg: RoleConfig, findings=None) -> AgentRun:
        names = offered(role)
        run = run_agent(role, cfg, clients[variant.model_role or key], tools, task, known,
                        repair_rounds=1 if variant.validator else 0, records=lookup,
                        findings=findings,
                        system=system_prompt(role, plant, hint=variant.hint, wire=wire, tools=names),
                        tool_names=names, grammar=variant.grammar,
                        tool_repair=variant.tool_repair, schemas=table)
        result["roles"][key] = {"output": run.output, "tool_calls": run.tool_calls,
                                "requests": run.requests, "seconds": run.seconds}
        result["tool_calls"] += run.calls
        result["malformed_calls"] += run.malformed
        result["repaired_calls"] += run.repaired
        result["truncated_answers"] += run.truncated
        result["split_answers"] += run.split
        result["validation"][key] = {
            "errors": run.errors, "errors_before": run.first_errors,
            "before": claim_stats(role, run.first_output, known, lookup, findings),
            "after": claim_stats(role, run.output, known, lookup, findings)}
        return run

    if variant.chain in ("react", "no_tool"):
        # one agent with the triage and investigation rounds together; no_tool gets none
        caps = SMOKE_ROUNDS if smoke else {r: roles[r].max_tool_rounds for r in ("triage", "investigate")}
        rounds = 0 if variant.chain == "no_tool" else caps["triage"] + caps["investigate"]
        run = agent("single", f"Investigate this case.\n{brief}", "investigate",
                    _config(roles, "investigate", variant, smoke, rounds=rounds))
        if not _parsed(run.output):
            result["error"] = "the investigation answer is not a JSON object"
            return
        result["answer"] = answer_of(run.output, run.output.get("techniques"))
        return
    if variant.chain != "three_agents":
        raise ValueError(f"unknown chain {variant.chain}")
    tri = agent("triage", f"Triage this case.\n{brief}", "triage",
                _config(roles, "triage", variant, smoke))
    inv = agent("investigate", f"Investigate this case.\n{brief}\n"
                               f"Triage result: {json.dumps(tri.output, default=str)}",
                "investigate", _config(roles, "investigate", variant, smoke))
    if not _parsed(inv.output):
        result["error"] = "the investigation answer is not a JSON object"
        return
    findings = inv.output.get("findings") if isinstance(inv.output.get("findings"), list) else []
    index = "\n".join(f"{k}: {f.get('text')} (cites {', '.join(effective_evidence(f)[:8])})"
                      for k, f in enumerate(findings) if isinstance(f, dict))
    exp = agent("explain", f"Write the report for this case.\n{brief}\n"
                           f"Triage: {json.dumps(tri.output, default=str)}\n"
                           f"Investigation: {json.dumps(inv.output, default=str)}\n"
                           f"Investigation findings by index:\n{index}",
                "explain", _config(roles, "explain", variant, smoke), findings=findings)
    techniques = exp.output.get("techniques") if _parsed(exp.output) else None
    result["answer"] = answer_of(inv.output, techniques)
