"""Agent variants: LYNCEUS in full, the ablations that switch one part off, and the two agent
baselines. The case runner (case_runner.py) reads a Variant and nothing else.

    chain        three_agents (triage, investigation, explanation), react (one agent with every
                 tool) or no_tool (one request, no tools)
    drop_tools   tools the agents are not offered; dropping every wire tool also hides the
                 network alerts and the wire dataset (the process-only view)
    hint         keep the prompt paragraph that names replay (prompts.REPLAY_HINT)
    validator    give each agent one repair round when its answer fails the claim checks; the
                 checks are recorded either way
    tool_repair  let the chat layer repair malformed tool calls and read tool calls written as
                 text; off, such calls count as malformed
    grammar      send the tools through the API, so llama.cpp constrains tool calls with a
                 grammar; off, the tools are described in the system prompt and the calls are
                 read from the reply text
    model_role   the config.yaml role whose endpoint and sampling every agent uses (small: the
                 second model server); each agent keeps its own round limit
    entry        the case's entry: entry_full (incident from every alert) or entry_process

The single-agent baselines run without the repair round, which keeps their request budget at
the scope's bound: react_single gets the triage and investigation rounds together plus one
answer (15 requests), no_tool one request.
"""
from __future__ import annotations

from dataclasses import dataclass

from .llm import SMALL
from .tools import WIRE_TOOLS


@dataclass(frozen=True)
class Variant:
    name: str
    chain: str = "three_agents"
    drop_tools: frozenset[str] = frozenset()
    hint: bool = True
    validator: bool = True
    tool_repair: bool = True
    grammar: bool = True
    model_role: str | None = None
    entry: str = "entry_full"

    @property
    def reads_wire(self) -> bool:
        return not set(WIRE_TOOLS) <= self.drop_tools


VARIANTS: dict[str, Variant] = {v.name: v for v in (
    Variant("lynceus_full"),
    Variant("process_only", drop_tools=frozenset(WIRE_TOOLS), entry="entry_process"),
    Variant("no_hint", hint=False),
    Variant("no_ppa", drop_tools=frozenset({"pump_pressure_agreement"})),
    Variant("no_validator", validator=False),
    Variant("no_repair", tool_repair=False),
    Variant("no_grammar", grammar=False),
    Variant("small_model", model_role=SMALL),
    Variant("react_single", chain="react", validator=False),
    Variant("no_tool", chain="no_tool", validator=False),
)}
