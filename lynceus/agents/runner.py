"""Agent loop and the triage -> investigation -> explanation chain for one incident.

run_agent() runs one agent: it offers tools for a limited number of rounds, runs the calls,
validates the final answer (existence in the case's datasets, assertion support, binding) and
gives the agent one repair round when the answer fails. It counts the tool calls, the
malformed calls and the calls the chat layer had to repair.

investigate_incident() runs the chain on one stored incident, as `python -m lynceus investigate`
does; case_runner.investigate_case() runs it on a sealed case under an agent variant.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..store import EvidenceStore
from .chat import clip, complete, unfence
from .contract import answer_of
from .llm import RoleConfig, client_for, load_roles
from .prompts import ROLE_PROMPTS, ROLE_TOOLS, system_prompt, tools_text
from .tools import SCHEMAS, WIRE_TOOLS, PlantView, Toolbox, wire_dataset_of
from .validate import CaseRecords, citation_stats, claim_stats, validate

REPAIR = ("Your answer failed the evidence check:\n- {errors}\nFix it: cite only IDs the tools "
          "returned for this case, state in each assertion what its cited records show, give "
          "every claim an assertion or bind it to a finding, and answer with the JSON object only.")
TEXT_CALL = ("That reply wrote a tool call as text, and tool calls written as text are not run "
             "here. Call tools through the tool interface, or answer with the JSON object.")
LAST_ROUND = "The tool rounds are used up. Answer now with the JSON object."
CUT_OFF = ("Your answer was cut off at the answer limit of {limit} tokens before the JSON object "
           "closed. Answer again with a shorter JSON object: keep the claims that matter most and "
           "cite fewer records in each assertion.")


@dataclass
class AgentRun:
    role: str
    output: dict
    errors: list[str]
    tool_calls: list[dict] = field(default_factory=list)  # one entry per call, in order
    seconds: float = 0.0
    requests: int = 0
    calls: int = 0        # tool calls the agent made while tools were offered
    malformed: int = 0    # calls that could not run: bad arguments, unknown tool, text calls
    repaired: int = 0     # calls that ran only after the chat layer repaired them
    truncated: int = 0    # final answers cut off at the answer limit
    split: int = 0        # final answers written as several JSON objects and merged
    first_output: dict | None = None   # the first answer, before the repair round
    first_errors: list[str] | None = None


def parse_answer(text: str) -> tuple[dict, int]:
    """The answer object of a reply, and how many further objects were merged into it.

    The object starts at the reply's first brace; a code fence, prose before it and text after
    it are ignored. A reply that writes its answer as several JSON objects in a row gets them
    merged, the first value of each key winning. An object that does not close stays unparsed,
    so an inner object is never taken for the answer."""
    text = unfence(text or "")
    start = text.find("{")
    dec = json.JSONDecoder()
    try:
        value, pos = dec.raw_decode(text, start) if start >= 0 else (None, 0)
    except (json.JSONDecodeError, RecursionError):
        value = None
    if not isinstance(value, dict):
        return {"_unparsed": text[:2000]}, 0
    merged, extra = dict(value), 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            return merged, extra
        try:
            more, pos = dec.raw_decode(text, pos)
        except (json.JSONDecodeError, RecursionError):
            return merged, extra
        if not isinstance(more, dict):
            return merged, extra
        for k, v in more.items():
            merged.setdefault(k, v)
        extra += 1


def _parse_json(text: str) -> dict:
    return parse_answer(text)[0]


def run_agent(role: str, cfg: RoleConfig, client, tools, task: str, known_ids: set[str],
              repair_rounds: int = 1, *, records=None, findings: list | None = None,
              system: str | None = None, tool_names: list[str] | None = None,
              grammar: bool = True, tool_repair: bool = True,
              schemas: dict | None = None) -> AgentRun:
    """Run one agent. role names the answer format the validator checks (triage, investigate,
    explain or single). records looks up cited records (EvidenceStore.records_by_ids of the
    toolbox's store when None); findings are the investigation findings the answer may bind to.
    grammar=False describes the tools in the system prompt and sends no tools field;
    tool_repair=False turns off the chat layer's repairs."""
    t0 = time.time()
    valid = list(ROLE_TOOLS[role] if tool_names is None else tool_names)
    table = schemas or SCHEMAS
    offered = [table[n] for n in valid]
    text = ROLE_PROMPTS.get(role, "") if system is None else system
    if offered and not grammar:
        text += "\n\n" + tools_text(offered)
    messages = [{"role": "system", "content": text}, {"role": "user", "content": task}]
    lookup = records if records is not None else \
        getattr(getattr(tools, "store", None), "records_by_ids", None)
    run = AgentRun(role, {}, [])
    rounds = repairs = 0
    while True:
        offer = bool(offered) and rounds < cfg.max_tool_rounds
        reply = complete(client, cfg, messages, offered if offer and grammar else None,
                         repair=tool_repair, fresh=run.requests == 0)
        run.requests += 1
        if offer and (reply.tool_calls or reply.text_calls):
            rounds += 1
            if reply.tool_calls:
                messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.arguments or {})}}
                    for c in reply.tool_calls]})
                for c in reply.tool_calls:
                    run.calls += 1
                    if c.error:
                        run.malformed += 1
                        result = json.dumps({"error": f"{c.error}. Send the call again with its "
                                                      "arguments as one JSON object."})
                        run.tool_calls.append({"tool": c.name, "error": c.error})
                    elif c.name not in valid:
                        run.malformed += 1
                        result = json.dumps({"error": f"unknown tool '{c.name}'. Valid tools: "
                                                      + ", ".join(valid)})
                        run.tool_calls.append({"tool": c.name, "error": "unknown tool"})
                    else:
                        run.repaired += c.repaired
                        result = clip(tools.call(c.name, c.arguments), cfg.max_tool_chars)
                        entry = {"tool": c.name, "args": c.arguments, "result_chars": len(result)}
                        run.tool_calls.append({**entry, "repaired": True} if c.repaired else entry)
                    messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
            else:
                run.calls += reply.text_calls
                run.malformed += reply.text_calls
                run.tool_calls += [{"tool": None, "error": "tool call written as text"}] * reply.text_calls
                messages += [{"role": "assistant", "content": reply.content},
                             {"role": "user", "content": TEXT_CALL}]
            if rounds >= cfg.max_tool_rounds:
                messages.append({"role": "user", "content": LAST_ROUND})
            continue
        out, extra = parse_answer(reply.content)
        errors = validate(role, out, known_ids, lookup, findings=findings)
        run.truncated += reply.truncated
        run.split += extra > 0
        if run.first_output is None:
            run.first_output, run.first_errors = out, errors
        if errors and repairs < repair_rounds:
            repairs += 1
            ask = (CUT_OFF.format(limit=cfg.max_tokens) if reply.truncated and "_unparsed" in out
                   else REPAIR.format(errors="\n- ".join(errors[:20])))
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content": ask})
            continue
        run.output, run.errors = out, errors
        run.seconds = round(time.time() - t0, 1)
        return run


def investigate_incident(incident_id: str, store: EvidenceStore | None = None,
                         roles: dict[str, RoleConfig] | None = None,
                         clients: dict | None = None, force: bool = False,
                         plant: PlantView | None = None) -> dict:
    store = store or EvidenceStore()
    roles = roles or load_roles()
    clients = clients or {r: client_for(c) for r, c in roles.items()}
    plant = plant or PlantView.default()
    tools = Toolbox(store, plant)
    inc = tools.get_incident(incident_id)
    if "error" in inc:
        raise KeyError(inc["error"])
    wds = wire_dataset_of(inc["dataset"])
    wire = bool(wds) and bool(store.records_between(wds, "0", "9", limit=1))
    datasets = [inc["dataset"]] + ([wds] if wire else [])
    known = store.known_ids_for(datasets)
    lookup = CaseRecords(store, datasets)
    brief = json.dumps(inc, default=str)

    def agent(role, task, findings=None):
        names = [n for n in ROLE_TOOLS[role] if wire or n not in WIRE_TOOLS]
        return run_agent(role, roles[role], clients[role], tools, task, known, records=lookup,
                         findings=findings, system=system_prompt(role, plant, wire=wire, tools=names),
                         tool_names=names)

    tri = agent("triage", f"Triage incident {incident_id}:\n{brief}")
    report = {"incident_id": incident_id, "dataset": inc["dataset"], "asset": inc["asset"],
              "window": [inc["t_start"], inc["t_end"]], "triage": tri.__dict__}
    if tri.output.get("verdict") == "dismiss" and not force:
        report["status"] = "dismissed at triage"
    else:
        inv = agent("investigate", f"Investigate incident {incident_id}.\nIncident: {brief}\n"
                                   f"Triage result: {json.dumps(tri.output)}")
        findings = inv.output.get("findings") if isinstance(inv.output.get("findings"), list) else []
        exp = agent("explain", f"Write the report for incident {incident_id}.\n"
                               f"Triage: {json.dumps(tri.output)}\n"
                               f"Investigation: {json.dumps(inv.output)}", findings)
        report.update(investigation=inv.__dict__, explanation=exp.__dict__, status="explained",
                      answer=answer_of(inv.output, exp.output.get("techniques")))
    parts = [(r, k) for r, k in (("triage", "triage"), ("investigate", "investigation"),
                                 ("explain", "explanation")) if k in report]
    found = report.get("investigation", {}).get("output", {}).get("findings")
    report["citations"] = {r: citation_stats(r, report[k]["output"], known) for r, k in parts}
    report["claims"] = {r: claim_stats(r, report[k]["output"], known, lookup,
                                       findings=found if r == "explain" else None)
                        for r, k in parts}
    store.put_report(incident_id, report)
    return report


def _assertion_text(a) -> str:
    if not isinstance(a, dict):
        return ""
    other = f" {a.get('other_signal')} at {a.get('other_source')}" if a.get("other_signal") else ""
    value = f" {a.get('value')}" if a.get("value") is not None else ""
    return f"{a.get('signal')} at {a.get('source')} {a.get('relation')}{value}{other}"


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
        ans = report.get("answer") or answer_of(i)
        c = ans["concealment"]
        L += ["", "## Investigation", f"**Hypothesis:** {i.get('hypothesis')}",
              f"**Verdict:** {ans['verdict']}; **cause:** {ans['cause']}; "
              f"**confidence:** {i.get('confidence')}",
              f"**Concealment:** {'present' if c['present'] else 'not found'}"
              + (f", falsified {', '.join(c['falsified_signals'])}, extent {c['extent']}, "
                 f"injected at {c['injection']}" if c["present"] else ""),
              "", "| Pivot | Tool | Finding |", "|---|---|---|"]
        L += [f"| {p.get('question')} | `{p.get('tool')}` | {p.get('finding')} |"
              for p in i.get("pivots", []) if isinstance(p, dict)]
        L += ["", "Findings:"]
        L += [f"- {f.get('text')} (" + "; ".join(_assertion_text(a) for a in f.get("assertions", []))
              + f") `{', '.join(f.get('evidence', [])[:4])}`"
              for f in i.get("findings", []) if isinstance(f, dict)]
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
    s = report.get("claims", {})
    if s:
        L += ["Assertion check: " + ", ".join(
            f"{r} {v['supported']}/{v['assertions']} assertions supported, "
            f"{v['bound']}/{v['claims']} claims bound" for r, v in s.items())]
    return "\n".join(L) + "\n"


def save_markdown(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{report['incident_id']}.md"
    p.write_text(to_markdown(report), encoding="utf-8")
    return p
