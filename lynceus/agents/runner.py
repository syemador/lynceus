"""Agent loop and the triage -> investigation -> explanation chain."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..store import EvidenceStore
from .chat import clip, complete, unfence
from .llm import RoleConfig, client_for, load_roles
from .prompts import ROLE_PROMPTS, ROLE_TOOLS
from .tools import SCHEMAS, Toolbox
from .validate import citation_stats, validate


@dataclass
class AgentRun:
    role: str
    output: dict
    errors: list[str]
    tool_calls: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def _parse_json(text: str) -> dict:
    text = unfence(text or "")
    m = re.search(r"\{.*\}", text, re.S)
    for candidate in (text, m.group(0) if m else None):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return {"_unparsed": text[:2000]}


def run_agent(role: str, cfg: RoleConfig, client, tools: Toolbox, task: str,
              known_ids: set[str], repair_rounds: int = 1) -> AgentRun:
    t0 = time.time()
    messages = [{"role": "system", "content": ROLE_PROMPTS[role]},
                {"role": "user", "content": task}]
    valid = ROLE_TOOLS[role]
    schemas = [SCHEMAS[n] for n in valid]
    log: list[dict] = []
    rounds = 0
    repairs = 0
    while True:
        offer_tools = rounds < cfg.max_tool_rounds
        reply = complete(client, cfg, messages, schemas if offer_tools else None)
        if reply.tool_calls and offer_tools:
            rounds += 1
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments or {})}}
                for c in reply.tool_calls]})
            for c in reply.tool_calls:
                if c.error:
                    result = json.dumps({"error": f"{c.error}. Send the call again with its "
                                                  "arguments as one JSON object."})
                    log.append({"tool": c.name, "error": c.error})
                elif c.name not in valid:
                    result = json.dumps({"error": f"unknown tool '{c.name}'. Valid tools: "
                                                  + ", ".join(valid)})
                    log.append({"tool": c.name, "error": "unknown tool"})
                else:
                    result = clip(tools.call(c.name, c.arguments), cfg.max_tool_chars)
                    log.append({"tool": c.name, "args": c.arguments, "result_chars": len(result)})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
            continue
        out = _parse_json(reply.content)
        errors = validate(role, out, known_ids)
        if errors and repairs < repair_rounds:
            repairs += 1
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content":
                             "Your answer failed the citation check:\n- " + "\n- ".join(errors)
                             + "\nFix it: cite only IDs the tools returned, drop claims you "
                               "cannot support, and answer with the JSON object only."})
            continue
        return AgentRun(role, out, errors, log, round(time.time() - t0, 1))


def investigate_incident(incident_id: str, store: EvidenceStore | None = None,
                         roles: dict[str, RoleConfig] | None = None,
                         clients: dict | None = None, force: bool = False) -> dict:
    store = store or EvidenceStore()
    roles = roles or load_roles()
    clients = clients or {r: client_for(c) for r, c in roles.items()}
    tools = Toolbox(store)
    known = store.known_ids()
    inc = tools.get_incident(incident_id)
    if "error" in inc:
        raise KeyError(inc["error"])
    brief = json.dumps(inc, default=str)

    tri = run_agent("triage", roles["triage"], clients["triage"], tools,
                    f"Triage incident {incident_id}:\n{brief}", known)
    report = {"incident_id": incident_id, "dataset": inc["dataset"], "asset": inc["asset"],
              "window": [inc["t_start"], inc["t_end"]], "triage": tri.__dict__}
    if tri.output.get("verdict") == "dismiss" and not force:
        report["status"] = "dismissed at triage"
    else:
        inv = run_agent("investigate", roles["investigate"], clients["investigate"], tools,
                        f"Investigate incident {incident_id}.\nIncident: {brief}\n"
                        f"Triage result: {json.dumps(tri.output)}", known)
        exp = run_agent("explain", roles["explain"], clients["explain"], tools,
                        f"Write the report for incident {incident_id}.\n"
                        f"Triage: {json.dumps(tri.output)}\n"
                        f"Investigation: {json.dumps(inv.output)}", known)
        report.update(investigation=inv.__dict__, explanation=exp.__dict__, status="explained")
    report["citations"] = {r: citation_stats(r, report[k]["output"], known)
                           for r, k in (("triage", "triage"), ("investigate", "investigation"),
                                        ("explain", "explanation")) if k in report}
    store.put_report(incident_id, report)
    return report


def to_markdown(report: dict) -> str:
    L = [f"# Incident {report['incident_id']}",
         f"Dataset `{report['dataset']}`, asset **{report['asset']}**, "
         f"{report['window'][0]} to {report['window'][1]}. Status: {report['status']}.", ""]
    t = report["triage"]["output"]
    L += ["## Triage", f"Severity **{t.get('severity')}**, verdict **{t.get('verdict')}**."]
    L += [f"- {r.get('text')} `{', '.join(r.get('evidence', [])[:4])}`"
          for r in t.get("rationale", []) if isinstance(r, dict)]
    if "investigation" in report:
        i = report["investigation"]["output"]
        L += ["", "## Investigation", f"**Hypothesis:** {i.get('hypothesis')}",
              f"**Attack type:** {i.get('attack_type')}; **confidence:** {i.get('confidence')}",
              "", "| Pivot | Tool | Finding |", "|---|---|---|"]
        L += [f"| {p.get('question')} | `{p.get('tool')}` | {p.get('finding')} |"
              for p in i.get("pivots", []) if isinstance(p, dict)]
        e = report["explanation"]["output"]
        L += ["", f"## {e.get('title', 'Explanation')}", e.get("summary", ""), ""]
        L += [f"- {n.get('text')} `{', '.join(n.get('evidence', [])[:4])}`"
              for n in e.get("narrative", []) if isinstance(n, dict)]
        L += ["", "**ATT&CK for ICS:** " + "; ".join(
            f"{x.get('id')} {x.get('name')} ({x.get('why')})"
            for x in e.get("techniques", []) if isinstance(x, dict)),
              "", f"**Physical impact:** {e.get('physical_impact')}", "",
              "**Recommended actions:**"]
        L += [f"- {a}" for a in e.get("recommended_actions", [])]
    c = report.get("citations", {})
    L += ["", "Citation check: " + ", ".join(
        f"{r} {v['fully_cited']}/{v['claims']} claims fully cited" for r, v in c.items())]
    return "\n".join(L) + "\n"


def save_markdown(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{report['incident_id']}.md"
    p.write_text(to_markdown(report), encoding="utf-8")
    return p
