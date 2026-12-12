import json
from types import SimpleNamespace

import pandas as pd
import pytest

from lynceus import fusion
from lynceus.agents.llm import RoleConfig
from lynceus.agents.runner import investigate_incident, to_markdown
from lynceus.metrics import batadal_score
from lynceus.schema import Alert
from lynceus.store import EvidenceStore


def test_batadal_score_perfect_and_missed():
    idx = pd.date_range("2017-01-01", periods=48, freq="h")
    atk = SimpleNamespace(attack_id=1, t_start=idx[10], t_end=idx[19])
    truth = pd.Series(False, index=idx)
    truth.loc[idx[10]:idx[19]] = True
    s = batadal_score(truth, [atk])
    assert s["S"] == pytest.approx(1.0)
    s = batadal_score(pd.Series(False, index=idx), [atk])
    assert s["S_TTD"] == 0 and s["tpr"] == 0 and s["tnr"] == 1


def _alert(layer, t0, t1, asset="modbus-slave-4", det="d"):
    return Alert("gas", layer, det, asset, t0, t1, 1.0, ["gas:1"])


def test_fusion_joins_layers_and_splits_on_gap():
    al = [_alert("network", "2014-12-16T10:00:00", "2014-12-16T10:00:05", det="n"),
          _alert("process", "2014-12-16T10:00:10", "2014-12-16T10:00:20", det="p"),
          _alert("process", "2014-12-16T11:00:00", "2014-12-16T11:00:01", det="p")]
    inc = fusion.fuse(al)
    assert len(inc) == 2
    top = inc[0]
    assert top.layers == ["network", "process"] and len(top.alerts) == 2
    assert top.score > inc[1].score


def test_modbus_pcap_rules(tmp_path):
    from scapy.all import IP, TCP, Raw, wrpcap

    from lynceus.detect.modbus_pcap import Baseline, detect, parse_pcap

    def pkt(src, dst, fc, t, tid, sport=40000, data=b"\x00\x01\x00\x02"):
        pdu = bytes([fc]) + data
        mbap = tid.to_bytes(2, "big") + b"\x00\x00" + (len(pdu) + 1).to_bytes(2, "big") + b"\x01"
        p = IP(src=src, dst=dst) / TCP(sport=sport, dport=502) / Raw(mbap + pdu)
        p.time = t
        return p

    base = [pkt("10.0.0.10", "10.0.0.20", 3, 1000 + i, i) for i in range(30)]
    sus = [pkt("10.0.0.10", "10.0.0.20", 3, 2000 + i, i) for i in range(10)]
    sus += [pkt("10.0.0.66", "10.0.0.20", 6, 2005, 99, 41000)]
    sus += [pkt("10.0.0.10", "10.0.0.20", 8, 2006, 100)]
    wrpcap(str(tmp_path / "base.pcap"), base)
    wrpcap(str(tmp_path / "sus.pcap"), sus)
    b = Baseline.learn(parse_pcap(tmp_path / "base.pcap"))
    kinds = {a.detector for a in detect(parse_pcap(tmp_path / "sus.pcap"), b, "sus")}
    assert {"unknown_master", "unusual_function"} <= kinds


class FakeClient:
    """Scripted stand-in for an OpenAI-compatible client."""

    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        step = self.script.pop(0)
        if "tool" in step:
            call = SimpleNamespace(id="c1", function=SimpleNamespace(
                name=step["tool"], arguments=json.dumps(step["args"])))
            msg = SimpleNamespace(content="", tool_calls=[call])
        else:
            msg = SimpleNamespace(content=json.dumps(step["answer"]), tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_agent_chain_with_citation_repair(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    rid = "batadal:test:2017-01-16T09:00:00"
    store.put_records("batadal:test", pd.DataFrame([{"L_T3": 0.5}]), [rid],
                      ["2017-01-16T09:00:00"])
    al = Alert("batadal:test", "process", "residual", "T3", "2017-01-16T09:00:00",
               "2017-01-16T09:00:00", 5.0, [rid], ["L_T3"], "test")
    store.put_alerts([al])
    inc = fusion.fuse([al])[0]
    store.put_incidents([inc])
    iid = inc.incident_id
    roles = {r: RoleConfig(model="fake") for r in ("triage", "investigate", "explain")}
    clients = {
        "triage": FakeClient([
            {"tool": "get_incident", "args": {"incident_id": iid}},
            {"answer": {"severity": "high", "verdict": "investigate",
                        "rationale": [{"text": "T3 low", "evidence": ["batadal:test:BOGUS"]}]}},
            {"answer": {"severity": "high", "verdict": "investigate",
                        "rationale": [{"text": "T3 low", "evidence": [rid]}]}}]),
        "investigate": FakeClient([
            {"tool": "control_logic", "args": {"actuator": "PU4"}},
            {"answer": {"hypothesis": "L_T3 spoofed", "attack_type": "replay",
                        "affected_assets": ["T3", "PU4"], "confidence": "medium",
                        "pivots": [{"question": "q", "tool": "control_logic", "finding": "f",
                                    "evidence": [al.alert_id]}],
                        "findings": [{"text": "t", "evidence": [iid]}]}}]),
        "explain": FakeClient([
            {"answer": {"title": "T3", "summary": "s",
                        "narrative": [{"text": "n", "evidence": [rid]}],
                        "techniques": [{"id": "T0856", "name": "Spoof Reporting Message",
                                        "why": "w", "evidence": [rid]}],
                        "physical_impact": "p", "recommended_actions": ["a"]}}]),
    }
    rep = investigate_incident(iid, store, roles, clients)
    assert rep["status"] == "explained"
    assert rep["triage"]["errors"] == []  # repaired after one round
    assert rep["citations"]["explain"] == {"claims": 2, "fully_cited": 2}
    assert "T0856" in to_markdown(rep)


def test_redteam_surface_and_concealment():
    import numpy as np
    from lynceus.redteam.plant import CONCEALMENT, attack_surface
    from lynceus.redteam.sim import COLUMNS, conceal

    surface = attack_surface()
    ids = [a.action_id for a in surface]
    assert len(ids) == len(set(ids)) and len(ids) >= 50
    assert {"PU4-thresholds-drain", "V2-force_on", "L_T7-spoof_high"} <= set(ids)
    assert CONCEALMENT[0] == "none" and CONCEALMENT[-1] == "replay_plant"
    idx = pd.date_range("2030-01-01", periods=96, freq="h")
    true = pd.DataFrame(np.arange(96 * len(COLUMNS), dtype=float).reshape(96, -1), index=idx,
                        columns=COLUMNS)
    rep = conceal(true, "T3", 48, 72, "replay")
    assert (rep["L_T3"].iloc[48:72].values == true["L_T3"].iloc[24:48].values).all()
    assert (rep["L_T1"] == true["L_T1"]).all()  # other zones untouched
    assert (conceal(true, "T3", 48, 72, "none") == true).all().all()


def test_honeypot_logs_every_request_and_raises_one_incident(tmp_path):
    import json as _json

    from lynceus.honeypot import ingest as HI
    from lynceus.honeypot import probe as HP
    from lynceus.honeypot.server import Honeypot

    log = tmp_path / "hp.jsonl"
    hp = Honeypot(log)
    port = hp.start_in_thread()
    try:
        steps = dict(HP.run(port))
    finally:
        hp.stop()
    assert steps["unit 1: read device identification"] == "exception 11"  # not a decoy unit
    assert steps["unit 10: read device identification"].startswith("device C-Town Water")
    assert steps["unit 10: read holding registers 0-6"].startswith("registers")
    assert steps["unit 11: unsupported function code 90"] == "exception 1"
    events = [_json.loads(l) for l in log.read_text().splitlines()]
    kinds = {e["kind"] for e in events}
    assert {"connect", "discovery", "read", "write"} <= kinds
    write = next(e for e in events if e["function"] == 6)
    assert write["decoy"] == "PLC10" and write["address"] == 6 and write["values"] == [900]
    store = EvidenceStore(tmp_path / "e.sqlite")
    incidents = HI.ingest(log, store)
    assert len(incidents) == 1  # one source host, one burst
    dets = {a.detector for a in incidents[0].alerts}
    assert dets == {"honeypot_discovery", "honeypot_read", "honeypot_write"}
    assert incidents[0].score >= 10
    assert store.has_records(incidents[0].alerts[0].evidence[:1])


class ScriptedClient:
    """Replies exactly as scripted: (content, [(name, raw_arguments), ...])."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append([dict(m) for m in kw["messages"]])
        content, calls = self.script.pop(0)
        tc = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a))
              for i, (n, a) in enumerate(calls)]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=content, tool_calls=tc or None))])


def _one_incident(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    rid = "batadal:test:2017-01-16T09:00:00"
    store.put_records("batadal:test", pd.DataFrame([{"L_T3": 0.5}]), [rid], ["2017-01-16T09:00:00"])
    al = Alert("batadal:test", "process", "residual", "T3", "2017-01-16T09:00:00",
               "2017-01-16T09:00:00", 5.0, [rid], ["L_T3"], "test")
    store.put_alerts([al])
    inc = fusion.fuse([al])[0]
    store.put_incidents([inc])
    return store, inc.incident_id, rid


def test_load_roles_merges_defaults(tmp_path):
    from lynceus.agents.llm import load_roles
    cfg = tmp_path / "c.yaml"
    cfg.write_text("defaults: {model: m, base_url: 'http://127.0.0.1:8080/v1', temperature: 0.7}\n"
                   "agents: {triage: {max_tool_rounds: 4}, investigate: {max_tool_rounds: 10}}\n")
    roles = load_roles(cfg)
    assert roles["investigate"].max_tool_rounds == 10
    assert roles["investigate"].temperature == 0.7
    assert roles["triage"].base_url == "http://127.0.0.1:8080/v1"


def test_agent_recovers_from_open_weight_quirks(tmp_path):
    from lynceus.agents.runner import run_agent
    from lynceus.agents.tools import Toolbox
    store, iid, rid = _one_incident(tmp_path)
    answer = {"severity": "high", "verdict": "investigate",
              "rationale": [{"text": "T3 low", "evidence": [rid]}]}
    client = ScriptedClient([
        ('<think>look first</think><tool_call>{"name": "no_such_tool", "arguments": {}}</tool_call>', []),
        ("", [("get_incident", '{"incident_id": "%s",}' % iid)]),
        ("", [("get_incident", "not json")]),
        ("<think>done</think>\n```json\n" + json.dumps(answer) + "\n```", []),
    ])
    run = run_agent("triage", RoleConfig(model="m"), client, Toolbox(store), "triage it",
                    store.known_ids())
    assert run.errors == [] and run.output["verdict"] == "investigate"
    assert run.tool_calls[0] == {"tool": "no_such_tool", "error": "unknown tool"}
    assert run.tool_calls[1]["args"] == {"incident_id": iid}
    assert "not valid JSON" in run.tool_calls[2]["error"]
    after_first = client.sent[1][-1]["content"]
    assert "Valid tools" in after_first and "get_incident" in after_first


def test_tool_results_are_clipped(tmp_path):
    from lynceus.agents.runner import run_agent
    store, iid, rid = _one_incident(tmp_path)
    big = SimpleNamespace(call=lambda name, args: "x" * 50_000)
    answer = {"severity": "low", "verdict": "investigate",
              "rationale": [{"text": "t", "evidence": [rid]}]}
    client = ScriptedClient([("", [("get_incident", json.dumps({"incident_id": iid}))]),
                             (json.dumps(answer), [])])
    run_agent("triage", RoleConfig(model="m", max_tool_chars=1000), client, big, "t",
              store.known_ids())
    tool_msg = client.sent[1][-1]
    assert tool_msg["role"] == "tool"
    assert 1000 < len(tool_msg["content"]) < 1100 and tool_msg["content"].startswith("x" * 1000)


def test_honeypot_demo_is_reproducible(tmp_path):
    from lynceus.honeypot.demo import run_demo
    runs = [run_demo(tmp_path / f"r{i}.json", tmp_path / f"log{i}.jsonl",
                     EvidenceStore(tmp_path / f"e{i}.sqlite")) for i in range(2)]
    assert runs[0] == runs[1]
    assert len(runs[0]["incidents"]) == 1
    assert runs[0]["incidents"][0]["detectors"] == ["honeypot_discovery", "honeypot_read",
                                                    "honeypot_write"]


def test_redteam_planner_stops_when_the_model_never_attacks():
    from lynceus.redteam.agent import Campaign
    camp = Campaign(SimpleNamespace(threshold=1.0))
    client = ScriptedClient([("I will think about it first.", [])] * 3
                            + [("", [("run_attack", '{"action_id": "nope"}')])] * 3)
    role = RoleConfig(model="m", max_tool_rounds=6)
    summary = camp.llm(role, client, log=lambda s: None)
    assert len(client.sent) == 6 and summary["episodes"] == 0


def test_campaign_and_figures_use_the_stored_results():
    from lynceus.redteam import agent, view
    assert agent.OUT == view.CAMPAIGN == agent.RESULTS.with_name("campaign.json")


def test_answers_that_are_not_objects_stay_unparsed():
    from lynceus.agents.chat import parse_arguments
    from lynceus.agents.runner import _parse_json
    for text in ("5", '["PU4"]', '"dismiss"', "[" * 5000):
        assert "_unparsed" in _parse_json(text)
    assert parse_arguments("{[1]: 2}")[0] is None


def test_reports_are_written_as_utf8(tmp_path):
    from lynceus.agents.runner import save_markdown
    rep = {"incident_id": "I-x", "dataset": "d", "asset": "T3", "window": ["a", "b"],
           "status": "dismissed at triage",
           "triage": {"output": {"severity": "low", "verdict": "dismiss",
                                 "rationale": [{"text": "level → 0.3 m, Δ ≥ 2", "evidence": []}]}}}
    path = save_markdown(rep, tmp_path)
    assert "level → 0.3 m, Δ ≥ 2" in path.read_bytes().decode("utf-8")


def test_one_failed_investigation_does_not_lose_the_others(tmp_path):
    from lynceus.data import batadal as B
    from lynceus.eval_agents import evaluate
    store = EvidenceStore(tmp_path / "e.sqlite")
    a = B.attacks("test")[0]
    al = Alert("batadal:test", "process", "residual", "T3", a.t_start.isoformat(),
               a.t_end.isoformat(), 5.0, ["r"], ["L_T3"], "t")
    store.put_alerts([al])
    store.put_incidents(fusion.fuse([al]))

    def boom(incident_id):
        raise ConnectionError("model server went away")
    s = evaluate(boom, store=store, limit=1)
    assert s["failed"] == 1 and "model server went away" in s["per_attack"][0]["error"]
