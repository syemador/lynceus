"""The case runner, the agent variants and the wire tools, on a hand-built case store.

The case: pump PU4 is forced on from hour 48, and a host between PLC4 and the SCADA server
replays the T3 level of the day before. The historian and the SCADA-side capture carry the
replayed level, the PLC-side capture carries the level PLC4 measured.
"""
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from lynceus.agents import prompts
from lynceus.agents.case_runner import investigate_case
from lynceus.agents.llm import RoleConfig
from lynceus.agents.tools import SCHEMAS, WIRE_TOOLS, PlantView, Toolbox
from lynceus.agents.variants import VARIANTS
from lynceus.cases.spec import scan_for_labels
from lynceus.schema import Alert, Incident
from lynceus.store import EvidenceStore

CASE = "C-1a2b3c4d5e"
H, W = f"ct:dev:{CASE}", f"ctw:dev:{CASE}"
OTHER = "ct:dev:C-9f8e7d6c5b"
DH = "dh:dev:C-0000000001"
T0 = datetime(2030, 1, 1)
I_FULL, I_PROC = "I-0000000001", "I-0000000002"
PLC4, PLC3, SCADA, EWS = "192.168.1.14", "192.168.1.13", "192.168.1.2", "192.168.1.3"
MAC4, MITM = "02:00:00:00:00:14", "02:00:00:00:00:66"


def t(hours: float) -> str:
    return (T0 + timedelta(hours=hours)).isoformat()


def true_level(h: int) -> float:
    return round(5.0 + 0.05 * (h - 48), 2) if h >= 48 else round(3.0 + 0.1 * (h % 12), 2)


def state(h: int) -> float:
    return 1.0 if h >= 48 or h % 12 < 6 else 0.0


def reported(h: int) -> int:
    return h - 24 if h >= 48 else h  # the replay repeats the day before inside the window


def _put(store: EvidenceStore, dataset: str, rows: list[dict]) -> None:
    store.put_records(dataset, pd.DataFrame([{k: v for k, v in r.items() if k not in ("id", "t")}
                                             for r in rows]),
                      [r["id"] for r in rows], [r["t"] for r in rows])


def _wire(n, capture, hours, kind, src, dst, src_mac, plc, tag, value, address=0, detail=""):
    return {"id": f"{W}:{capture}:{n}", "t": t(hours), "capture": capture, "kind": kind,
            "src": src, "dst": dst, "src_mac": src_mac, "dst_mac": "02:00:00:00:00:02",
            "plc": plc, "unit": 1, "function": {"read": 3, "write": 16}.get(kind),
            "address": address, "tag": tag, "value": value, "detail": detail}


@pytest.fixture
def case(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    hours = range(24, 60)
    _put(store, H, [{"id": f"{H}:h{h:03d}", "t": t(h), "L_T3": true_level(reported(h)),
                     "S_PU4": state(reported(h)), "F_PU4": 35.0 * state(reported(h)),
                     "P_J256": 90.0 if state(h) else 30.0} for h in hours])
    ids = {}
    rows, n = [], {"plc": 0, "scada": 0}

    def add(capture, hours_, *args, **kw):
        n[capture] += 1
        rows.append(_wire(n[capture], capture, hours_, *args, **kw))
        return rows[-1]["id"]
    for h in hours:
        ids["plc", h] = add("plc", h + 0.00001, "read", PLC4, SCADA, MAC4, "PLC4", "L_T3",
                            true_level(h))
        mac = MITM if h >= 48 else MAC4
        ids["scada", h] = add("scada", h + 0.00001, "read", PLC4, SCADA, mac, "PLC4", "L_T3",
                              true_level(reported(h)))
        add("plc", h + 0.0003, "write", PLC4, PLC3, MAC4, "PLC3", "L_T3", true_level(h))
    ids["ews"] = add("plc", 48.01, "write", EWS, PLC3, "02:00:00:00:00:03", "PLC3", "S_PU4", 1,
                     address=12)
    ids["gap"] = add("scada", 53.0001, "gap", SCADA, PLC4, "02:00:00:00:00:02", "PLC4", None, None,
                     detail="no response to the poll")
    _put(store, W, rows)
    _put(store, OTHER, [{"id": f"{OTHER}:h048", "t": t(48), "L_T3": 5.5}])
    _put(store, "ct:baseline", [{"id": f"ct:baseline:w00:h{h:03d}", "t": t(h - 1000),
                                 "L_T3": round(3.0 + 0.1 * h, 2), "S_PU4": state(h),
                                 "F_PU4": 35.0 * state(h), "P_J256": 90.0 if state(h) else 30.0}
                                for h in range(12)])
    _put(store, DH, [{"id": f"{DH}:h{h:03d}", "t": t(h), "T3": 4.0, "PU4": 1.0, "J256": 80.0}
                     for h in range(48, 51)])
    residual = Alert(H, "process", "residual", "T3", t(48), t(59), 12.0,
                     [f"{H}:h{h:03d}" for h in range(48, 60)], ["L_T3", "P_J256"],
                     "residual above threshold")
    wire_alert = Alert(H, "network", "historian_wire", "PLC4", t(48), t(59), 9.0,
                       [ids["plc", h] for h in range(48, 60)], ["L_T3"],
                       "historian differs from the PLC-side capture")
    store.put_alerts([residual, wire_alert])
    store.put_incidents([Incident(I_FULL, H, "T3", t(48), t(59), ["network", "process"], 20.0,
                                  [residual, wire_alert]),
                         Incident(I_PROC, H, "T3", t(48), t(59), ["process"], 12.0, [residual])])
    tip = {"type": "tip", "text": f"Operator ticket: review plant behavior between {t(48)} and {t(59)}."}
    spec = {"case_id": CASE, "split": "dev", "dataset": H, "wire_dataset": W,
            "window": [t(48), t(59)], "entry_full": {"type": "incident", "incident_id": I_FULL},
            "entry_process": {"type": "incident", "incident_id": I_PROC}}
    return SimpleNamespace(store=store, ids=ids, spec=spec, tip=tip, wire_alert=wire_alert)


class Scripted:
    """An OpenAI-style client that replies as scripted: (content, [(tool, raw arguments)])."""

    def __init__(self, script=()):
        self.script = list(script)
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append({**kw, "messages": [dict(m) for m in kw["messages"]]})
        content, calls, *finish = self.script.pop(0)
        tc = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a))
              for i, (n, a) in enumerate(calls)]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=content, tool_calls=tc or None), finish_reason=(finish or ["stop"])[0])])


ROLES = {r: RoleConfig(model="main", max_tool_rounds=4, max_tokens=4096)
         for r in ("triage", "investigate", "explain")}
ROLES["small"] = RoleConfig(model="small-9b", base_url="http://127.0.0.1:8081/v1", max_tokens=4096)


def hist_ids(hours=(48, 49, 50)):
    return [f"{H}:h{h:03d}" for h in hours]


def assertion(relation, evidence, signal="L_T3", source="historian", value=None,
              other_signal=None, other_source=None, h0=48, h1=50):
    return {"signal": signal, "source": source, "relation": relation, "window": [t(h0), t(h1)],
            "value": value, "other_signal": other_signal, "other_source": other_source,
            "evidence": evidence}


def triage_answer():
    return {"severity": "high", "verdict": "investigate",
            "rationale": [{"text": "T3 reads 3.0 to 3.2 m.",
                           "assertions": [assertion("below", hist_ids(), value=4.0)],
                           "evidence": hist_ids()}],
            "questions_for_investigation": ["Does the wire agree with the historian?"]}


def investigation_answer(c, injection="network"):
    plc = [c.ids["plc", h] for h in (48, 49, 50)]
    scada = [c.ids["scada", h] for h in (48, 49, 50)]
    f0 = {"text": "The historian level of T3 differs from the PLC-side capture.",
          "assertions": [assertion("differs_from_other", hist_ids() + plc, other_signal="L_T3",
                                   other_source="wire_plc")],
          "evidence": hist_ids() + plc}
    f1 = {"text": "The SCADA-side capture matches the historian.",
          "assertions": [assertion("equals_other", hist_ids() + scada, other_signal="L_T3",
                                   other_source="wire_scada")],
          "evidence": hist_ids() + scada}
    return {"verdict": "attack", "cause": "attack",
            "hypothesis": "PU4 ran while a host between PLC4 and the SCADA server replayed T3.",
            "affected_assets": ["T3", "PU4"],
            "concealment": {"present": True, "falsified_signals": ["L_T3"], "extent": "zone",
                            "injection": injection},
            "findings": [f0, f1],
            "pivots": [{"question": "Does the historian match the wire?",
                        "tool": "historian_wire_agreement", "finding": "Not at the PLC side.",
                        "evidence": hist_ids()[:1] + plc[:1], "supports": 0}],
            "confidence": "high"}


def process_answer():
    return {"verdict": "attack", "cause": "attack", "hypothesis": "T3 looks replayed.",
            "affected_assets": ["T3"],
            "concealment": {"present": True, "falsified_signals": ["L_T3"], "extent": "zone",
                            "injection": "unknown"},
            "findings": [{"text": "T3 stays below 4 m.",
                          "assertions": [assertion("below", hist_ids(), value=4.0)],
                          "evidence": hist_ids()}],
            "pivots": [], "confidence": "low"}


def explanation_answer():
    return {"title": "T3", "summary": "s",
            "narrative": [{"text": "The historian disagrees with PLC4.", "finding": 0,
                           "evidence": hist_ids()[:1]}],
            "techniques": [{"id": "T0856", "name": "Spoof Reporting Message", "why": "w",
                            "evidence": hist_ids()[:1]}],
            "physical_impact": "p", "recommended_actions": ["a"]}


def single_answer(c):
    return {**investigation_answer(c), "techniques": explanation_answer()["techniques"]}


def answers_now(c, roles=("triage", "investigate", "explain"), inv=None):
    script = {"triage": [(json.dumps(triage_answer()), [])],
              "investigate": [(json.dumps(inv or investigation_answer(c)), [])],
              "explain": [(json.dumps(explanation_answer()), [])]}
    return {r: Scripted(script[r] if r in roles else []) for r in ("triage", "investigate", "explain", "small")}


def offered(kw) -> set[str]:
    return {s["function"]["name"] for s in kw.get("tools") or []}


EXPECTED = {"verdict": "attack", "cause": "attack", "affected_assets": ["T3", "PU4"],
            "concealment": {"present": True, "falsified_signals": ["L_T3"], "extent": "zone",
                            "injection": "network_mitm"},
            "techniques": ["T0856"]}


# ---------------------------------------------------------------- the case runner


def test_full_chain_produces_the_answer_and_counts_tool_calls(case):
    tri_call = ("telemetry_window", json.dumps({"dataset": H, "t_start": t(48), "t_end": t(50),
                                                "columns": ["L_T3"]}))
    repaired = ("historian_wire_agreement",
                '{"dataset": "%s", "tags": ["L_T3"], "t_start": "%s", "t_end": "%s",}'
                % (H, t(48), t(50)))
    clients = {"triage": Scripted([("", [tri_call]), (json.dumps(triage_answer()), [])]),
               "investigate": Scripted([("", [repaired]), ("", [("wire_values", "not json")]),
                                        (json.dumps(investigation_answer(case)), [])]),
               "explain": Scripted([("", [("lookup_techniques", "{}")]),
                                    (json.dumps(explanation_answer()), [])])}
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    assert "error" not in r, r.get("error")
    assert r["case_id"] == CASE and r["variant"] == "lynceus_full"
    assert r["answer"] == EXPECTED
    assert (r["tool_calls"], r["malformed_calls"], r["repaired_calls"]) == (4, 1, 1)
    assert {role: v["errors"] for role, v in r["validation"].items()} == \
        {"triage": [], "investigate": [], "explain": []}
    assert r["validation"]["investigate"]["after"] == {"claims": 3, "cited": 3, "assertions": 2,
                                                       "supported": 2, "bound": 3}
    tool_result = clients["investigate"].sent[1]["messages"][-1]
    assert tool_result["role"] == "tool" and case.ids["plc", 48] in tool_result["content"]
    assert isinstance(r["seconds"], float)


def test_a_reply_that_is_not_json_becomes_an_error_field(case):
    clients = {"triage": Scripted([(json.dumps(triage_answer()), [])]),
               "investigate": Scripted([("It is an attack.", []), ("Yes, an attack.", [])]),
               "explain": Scripted()}
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    assert "JSON" in r["error"]
    assert r["answer"]["verdict"] is None
    assert clients["explain"].sent == []  # the chain stops at the failed investigation


def test_a_failing_model_server_never_raises(case):
    def down(**kw):
        raise ConnectionError("model server went away")
    clients = answers_now(case)
    clients["triage"].chat.completions.create = down
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    assert "model server went away" in r["error"]


def test_an_id_of_another_case_fails_validation(case):
    inv = investigation_answer(case)
    inv["findings"][1] = {"text": "T3 reads 5.5 m.", "evidence": [f"{OTHER}:h048"],
                          "assertions": [assertion("above", [f"{OTHER}:h048"], value=5.0,
                                                   h0=48, h1=48)]}
    clients = answers_now(case)
    clients["investigate"] = Scripted([(json.dumps(inv), [])] * 2)
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    errors = r["validation"]["investigate"]["errors"]
    assert any(f"{OTHER}:h048" in e for e in errors), errors
    assert len(clients["investigate"].sent) == 2  # one repair round


def test_no_validator_skips_the_repair_round_but_records_the_checks(case):
    inv = investigation_answer(case)
    inv["findings"][0]["assertions"] = []
    clients = answers_now(case, inv=inv)
    r = investigate_case(case.spec, VARIANTS["no_validator"], case.store, ROLES, clients)
    assert len(clients["investigate"].sent) == 1
    assert r["validation"]["investigate"]["errors"]


def test_no_tool_makes_one_request_without_tools(case):
    clients = answers_now(case, roles=())
    clients["investigate"] = Scripted([(json.dumps(single_answer(case)), [])])
    r = investigate_case(case.spec, VARIANTS["no_tool"], case.store, ROLES, clients)
    assert len(clients["investigate"].sent) == 1 and "tools" not in clients["investigate"].sent[0]
    assert r["answer"] == EXPECTED and r["tool_calls"] == 0


def test_react_single_offers_every_tool_to_one_agent(case):
    clients = answers_now(case, roles=())
    clients["investigate"] = Scripted([
        ("", [("modbus_writes", json.dumps({"dataset": H, "t_start": t(48), "t_end": t(48)}))]),
        (json.dumps(single_answer(case)), [])])
    r = investigate_case(case.spec, VARIANTS["react_single"], case.store, ROLES, clients)
    assert offered(clients["investigate"].sent[0]) == set(SCHEMAS)
    assert clients["triage"].sent == [] and clients["explain"].sent == []
    assert r["answer"] == EXPECTED and r["tool_calls"] == 1


def test_no_grammar_describes_the_tools_in_the_prompt_and_reads_text_calls(case):
    call = ('<tool_call>{"name": "wire_values", "arguments": {"dataset": "%s", "tag": "L_T3", '
            '"capture": "plc", "t_start": "%s", "t_end": "%s"}}</tool_call>' % (W, t(48), t(50)))
    clients = answers_now(case)
    clients["investigate"] = Scripted([(call, []), (json.dumps(investigation_answer(case)), [])])
    r = investigate_case(case.spec, VARIANTS["no_grammar"], case.store, ROLES, clients)
    first = clients["investigate"].sent[0]
    assert "tools" not in first
    assert "historian_wire_agreement" in first["messages"][0]["content"]
    result = clients["investigate"].sent[1]["messages"][-1]
    assert result["role"] == "tool" and case.ids["plc", 48] in result["content"]
    assert (r["tool_calls"], r["malformed_calls"], r["repaired_calls"]) == (1, 0, 0)


def test_no_repair_counts_fixable_calls_as_failures(case):
    clients = answers_now(case)
    clients["investigate"] = Scripted([
        ("", [("historian_wire_agreement", '{"dataset": "%s", "tags": ["L_T3"], "t_start": "%s", '
                                           '"t_end": "%s",}' % (H, t(48), t(50)))]),
        ('<tool_call>{"name": "wire_values", "arguments": {}}</tool_call>', []),
        (json.dumps(investigation_answer(case)), [])])
    r = investigate_case(case.spec, VARIANTS["no_repair"], case.store, ROLES, clients)
    assert (r["tool_calls"], r["malformed_calls"], r["repaired_calls"]) == (2, 2, 0)
    assert "error" not in r


def test_process_only_reads_the_process_entry_without_the_wire(case):
    clients = answers_now(case, inv=process_answer())
    r = investigate_case(case.spec, VARIANTS["process_only"], case.store, ROLES, clients)
    tools = offered(clients["investigate"].sent[0])
    assert "pump_pressure_agreement" in tools and not tools & set(WIRE_TOOLS)
    brief = clients["triage"].sent[0]["messages"][1]["content"]
    assert I_PROC in brief and W not in brief and "historian_wire" not in brief
    assert r["validation"]["investigate"]["errors"] == []


def test_no_ppa_drops_only_the_pressure_witness(case):
    clients = answers_now(case)
    investigate_case(case.spec, VARIANTS["no_ppa"], case.store, ROLES, clients)
    tools = offered(clients["investigate"].sent[0])
    assert "pump_pressure_agreement" not in tools and set(WIRE_TOOLS) <= tools


def test_a_tip_entry_reaches_the_agents(case):
    spec = {**case.spec, "entry_full": case.tip}
    clients = answers_now(case)
    investigate_case(spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    brief = clients["triage"].sent[0]["messages"][1]["content"]
    assert "Operator ticket" in brief and I_FULL not in brief


def test_small_model_sends_every_request_to_the_small_server(case):
    clients = answers_now(case, roles=())
    clients["small"] = Scripted([(json.dumps(triage_answer()), []),
                                 (json.dumps(investigation_answer(case)), []),
                                 (json.dumps(explanation_answer()), [])])
    r = investigate_case(case.spec, VARIANTS["small_model"], case.store, ROLES, clients)
    assert [kw["model"] for kw in clients["small"].sent] == ["small-9b"] * 3
    assert r["answer"] == EXPECTED


def test_smoke_caps_the_rounds_and_keeps_the_answer_length(case):
    call = ("concurrent_alerts", json.dumps({"dataset": H, "t_start": t(48), "t_end": t(59)}))
    clients = {"triage": Scripted([("", [call]), (json.dumps(triage_answer()), [])]),
               "investigate": Scripted([("", [call]), ("", [call]),
                                        (json.dumps(investigation_answer(case)), [])]),
               "explain": Scripted([("", [("lookup_techniques", "{}")]),
                                    (json.dumps(explanation_answer()), [])])}
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients, smoke=True)
    assert "error" not in r
    assert [bool(offered(kw)) for kw in clients["triage"].sent] == [True, False]
    assert [bool(offered(kw)) for kw in clients["investigate"].sent] == [True, True, False]
    assert [bool(offered(kw)) for kw in clients["explain"].sent] == [True, False]
    sent = [kw for c in clients.values() for kw in c.sent]
    assert {kw["max_tokens"] for kw in sent} == {4096}


def test_each_agent_starts_without_the_prompt_cache_and_reuses_it_after(case):
    call = ("concurrent_alerts", json.dumps({"dataset": H, "t_start": t(48), "t_end": t(59)}))
    clients = answers_now(case, roles=("triage", "explain"))
    clients["investigate"] = Scripted([("", [call]), (json.dumps(investigation_answer(case)), [])])
    investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    for role in ("triage", "investigate", "explain"):
        sent = clients[role].sent
        assert (sent[0].get("extra_body") or {}).get("cache_prompt") is False, role
        assert all("cache_prompt" not in (kw.get("extra_body") or {}) for kw in sent[1:]), role


def test_an_investigation_answer_split_in_two_objects_is_merged(case):
    answer = investigation_answer(case)
    tail = {"confidence": answer.pop("confidence")}
    clients = answers_now(case, roles=("triage", "explain"))
    clients["investigate"] = Scripted([(json.dumps(answer) + "\n" + json.dumps(tail), [])])
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    assert "error" not in r and r["answer"] == EXPECTED
    assert r["split_answers"] == 1 and r["roles"]["investigate"]["output"]["confidence"] == tail["confidence"]


def test_a_cut_off_answer_gets_the_repair_round_with_the_limit_named(case):
    full = json.dumps(investigation_answer(case))
    clients = answers_now(case, roles=("triage", "explain"))
    clients["investigate"] = Scripted([(full[:len(full) // 2], [], "length"), (full, [])])
    r = investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, clients)
    assert "error" not in r and r["answer"] == EXPECTED
    assert r["truncated_answers"] == 1
    repair = clients["investigate"].sent[1]["messages"][-1]["content"]
    assert "cut off" in repair and "4096 tokens" in repair


def test_smoke_gives_the_single_agent_the_triage_and_investigation_rounds(case):
    call = ("concurrent_alerts", json.dumps({"dataset": H, "t_start": t(48), "t_end": t(59)}))
    clients = answers_now(case, roles=())
    clients["investigate"] = Scripted([("", [call])] * 3 + [(json.dumps(single_answer(case)), [])])
    r = investigate_case(case.spec, VARIANTS["react_single"], case.store, ROLES, clients, smoke=True)
    assert [bool(offered(kw)) for kw in clients["investigate"].sent] == [True, True, True, False]
    assert r["tool_calls"] == 3 and r["answer"] == EXPECTED


def _system(clients, role):
    return clients[role].sent[0]["messages"][0]["content"]


def test_no_hint_drops_exactly_the_replay_paragraph(case):
    full, bare = answers_now(case), answers_now(case)
    investigate_case(case.spec, VARIANTS["lynceus_full"], case.store, ROLES, full)
    investigate_case(case.spec, VARIANTS["no_hint"], case.store, ROLES, bare)
    with_hint = _system(full, "investigate").split("\n\n")
    without = _system(bare, "investigate").split("\n\n")
    assert [p for p in with_hint if p not in without] == [prompts.REPLAY_HINT]
    assert len(with_hint) == len(without) + 1
    assert _system(full, "triage") == _system(bare, "triage")


def test_no_prompt_carries_a_label_token(case):
    for name, variant in VARIANTS.items():
        if variant.chain == "three_agents":
            clients = answers_now(case)
            if variant.model_role:
                clients[variant.model_role] = Scripted(
                    [s for r in ("triage", "investigate", "explain") for s in clients[r].script])
        else:
            clients = answers_now(case, roles=())
            clients["investigate"] = Scripted([(json.dumps(single_answer(case)), [])])
        investigate_case(case.spec, variant, case.store, ROLES, clients)
        texts = [m["content"] for c in clients.values() for kw in c.sent
                 for m in kw["messages"] if isinstance(m.get("content"), str)]
        texts += [json.dumps(kw.get("tools")) for c in clients.values() for kw in c.sent]
        assert texts and scan_for_labels(texts) == [], name


# ---------------------------------------------------------------- tools


def test_historian_wire_agreement_returns_citable_disagreements(case):
    from lynceus.agents import support
    res = Toolbox(case.store).historian_wire_agreement(H, ["L_T3"], t(48), t(50))
    tag = res["tags"]["L_T3"]
    assert (tag["plc"]["compared"], tag["plc"]["differ"]) == (3, 3)
    assert (tag["scada"]["compared"], tag["scada"]["differ"]) == (3, 0)
    ids = [i for row in tag["plc"]["differing"] for i in row["ids"]]
    a = assertion("differs_from_other", ids, other_signal="L_T3", other_source="wire_plc")
    assert support.check(a, case.store.records_by_ids(ids))[0] is True


def test_wire_values_reads_one_capture_hour_by_hour(case):
    for dataset in (W, H):
        res = Toolbox(case.store).wire_values(dataset, "L_T3", "plc", t(48), t(50))
        assert [(row["value"], row["id"]) for row in res["rows"]] == \
            [(5.0, case.ids["plc", 48]), (5.05, case.ids["plc", 49]), (5.1, case.ids["plc", 50])]
    assert "error" in Toolbox(case.store).wire_values(H, "L_T3", "router", t(48), t(50))


def test_modbus_writes_tells_new_writes_from_routine_ones(case):
    res = Toolbox(case.store).modbus_writes(H, t(48), t(48))
    seen = {(g["src"], g["dst"], g["tag"]): g["seen_before_window"] for g in res["groups"]}
    assert seen == {(EWS, PLC3, "S_PU4"): False, (PLC4, PLC3, "L_T3"): True}
    new = next(g for g in res["groups"] if g["src"] == EWS)
    assert new["ids"] == [case.ids["ews"]]


def test_ip_mac_changes_names_the_ip_and_its_new_mac(case):
    res = Toolbox(case.store).ip_mac_changes(H, t(48), t(59))
    assert [(c["ip"], c["new_macs"]) for c in res["changes"]] == [(PLC4, [MITM])]
    assert case.ids["scada", 48] in res["changes"][0]["ids"]
    assert Toolbox(case.store).ip_mac_changes(H, t(30), t(40))["changes"] == []


def test_an_ip_that_answers_only_from_a_new_mac_is_a_change(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    _put(store, W, [_wire(1, "scada", 10.00001, "read", PLC4, SCADA, MAC4, "PLC4", "L_T3", 3.0),
                    _wire(2, "scada", 30.00001, "read", PLC4, SCADA, MITM, "PLC4", "L_T3", 3.0)])
    res = Toolbox(store).ip_mac_changes(W, t(30), t(30))
    assert [(c["ip"], c["macs_before"], c["new_macs"]) for c in res["changes"]] == \
        [(PLC4, [MAC4], [MITM])]


def test_poll_gaps_lists_lost_polls(case):
    res = Toolbox(case.store).poll_gaps(H, t(48), t(59), plc="PLC4")
    assert [(g["plc"], g["capture"], g["count"], g["ids"]) for g in res["by_plc"]] == \
        [("PLC4", "scada", 1, [case.ids["gap"]])]
    assert Toolbox(case.store).poll_gaps(H, t(48), t(59), plc="PLC3")["by_plc"] == []


def test_process_tools_read_the_baseline_of_the_dataset_family(case):
    res = Toolbox(case.store).baseline_profile(["L_T3"], dataset=H)
    assert "ct:baseline" in res["source"] and res["columns"]["L_T3"]["mean"] == 3.55
    near = Toolbox(case.store).nearest_baseline_states(f"{H}:h048", k=1)
    assert near["nearest_normal"][0]["id"].startswith("ct:baseline:")


def test_tools_that_need_plant_column_names_refuse_other_tag_sets(case):
    res = Toolbox(case.store).pump_pressure_agreement(DH, "T3", t(48), t(50))
    assert "error" in res and "column" in res["error"]
    assert "error" in Toolbox(case.store).nearest_baseline_states(f"{DH}:h048")


def test_the_plant_view_drives_the_plant_tools(case):
    plant = PlantView(zones={"TK9": {"tank": "L_TK9", "actuators": ["P9"],
                                     "pressures": ["P_N1", "P_N2"]}},
                      control_rules={"P9": ("L_TK9", 1.0, 2.0)}, description="A renamed plant.")
    tools = Toolbox(case.store, plant=plant)
    rule = tools.control_logic("P9")
    assert (rule["controlled_by"], rule["turns_on_below"], rule["turns_off_above"]) == ("L_TK9", 1.0, 2.0)
    assert tools.plant_context(H)["description"] == "A renamed plant."
    assert PlantView.default().zones["T3"]["actuators"] == ["PU4", "PU5"]


def test_the_process_view_hides_network_alerts(case):
    tools = Toolbox(case.store, layers=("process",))
    alerts = tools.concurrent_alerts(H, t(48), t(59))["alerts"]
    assert {a["detector"] for a in alerts} == {"residual"}
    assert "error" in tools.get_alert(case.wire_alert.alert_id)
    assert {a["layer"] for a in tools.get_incident(I_FULL)["alerts"]} == {"process"}
