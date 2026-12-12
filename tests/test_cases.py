import json
import re

import numpy as np
import pandas as pd
import pytest

from lynceus.cases import spec as S
from lynceus.ctnet.params import NetParams
from lynceus.schema import Alert, Incident
from lynceus.store import EvidenceStore

CASE_KEYS = {"case_id", "split", "dataset", "wire_dataset", "window", "entry_full", "entry_process"}
TRUTH_KEYS = {"case_id", "kind", "cause", "action", "level", "injection", "benign_type", "target",
              "assets", "zones", "falsified_signals", "extent", "techniques", "attack_window",
              "detected_full", "detected_process", "peak_over_threshold", "impacts"}
WINDOW = ["2030-01-03T00:00:00", "2030-01-05T12:00:00"]
TIP = ("Operator ticket: review plant behavior between 2030-01-03T00:00:00 and "
       "2030-01-05T12:00:00.")


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Build the first three development specs: one action at three variants, so the build
    simulates two weeks (attacked and normal). The action's normal week also stands in for the
    six held-out normal weeks, which keeps the test inside two simulated weeks."""
    from lynceus.cases import build as CB
    specs = S.enumerate_cases("dev", "all")[:3]
    mp = pytest.MonkeyPatch()
    mp.setattr(CB, "normal_weeks",
               lambda n=6, log=print: [CB.simulate_week(None, specs[0].seed)[0]])
    out = tmp_path_factory.mktemp("cases") / "r1"
    summary = CB.build("dev", "all", out, NetParams.default(), limit=3, log=lambda *a: None)
    yield {"out": out, "summary": summary, "specs": specs, "CB": CB}
    mp.undo()


def test_build_writes_the_case_set_files(built):
    out = built["out"]
    for name in ("evidence.sqlite", "cases.jsonl", "truth.jsonl", "traces.jsonl", "manifest.json"):
        assert (out / name).is_file()
    cases, truth = _lines(out / "cases.jsonl"), _lines(out / "truth.jsonl")
    ids = [s.case_id for s in built["specs"]]
    assert [c["case_id"] for c in cases] == ids == [t["case_id"] for t in truth]
    store = EvidenceStore(out / "evidence.sqlite")
    for c in cases:
        assert set(c) == CASE_KEYS
        assert c["dataset"] == f"ct:dev:{c['case_id']}"
        assert c["wire_dataset"] == f"ctw:dev:{c['case_id']}"
        assert c["window"] == WINDOW
        for key in ("entry_full", "entry_process"):
            entry = c[key]
            if entry["type"] == "tip":
                assert entry == {"type": "tip", "text": TIP}
            else:
                assert set(entry) == {"type", "incident_id"} and entry["type"] == "incident"
                assert store.get_incident(entry["incident_id"])["dataset"] == c["dataset"]
        for cap in ("plc", "scada"):
            assert (out / "captures" / c["case_id"] / f"{cap}.pcap").stat().st_size > 1000
        n = store.db.execute("SELECT COUNT(*) FROM records WHERE dataset=?", (c["dataset"],))
        assert n.fetchone()[0] == 168
        n = store.db.execute("SELECT COUNT(*) FROM records WHERE dataset=?", (c["wire_dataset"],))
        assert n.fetchone()[0] > 168
    for t in truth:
        assert set(t) == TRUTH_KEYS
    n = store.db.execute("SELECT COUNT(*) FROM records WHERE dataset='ct:baseline'").fetchone()[0]
    assert n == 168
    assert store.get_record("ct:baseline:w00:h000") is not None
    assert built["summary"]["cases"] == 3


def test_historian_records_hold_exactly_the_plant_columns(built):
    from lynceus.redteam.sim import COLUMNS
    store = EvidenceStore(built["out"] / "evidence.sqlite")
    case_id = built["specs"][0].case_id
    rec = store.get_record(f"ct:dev:{case_id}:h048")
    assert rec["t"] == "2030-01-03T00:00:00"
    assert set(rec) - {"id", "t"} == set(COLUMNS)
    wire = store.records_between(f"ctw:dev:{case_id}", "2030-01-03T00:00:00",
                                 "2030-01-03T00:05:00", limit=500)
    keys = {"capture", "kind", "src", "dst", "src_mac", "dst_mac", "plc", "unit", "function",
            "address", "tag", "value", "detail"}
    assert wire and all(set(r) - {"id", "t"} == keys for r in wire)
    assert all(re.fullmatch(rf"ctw:dev:{case_id}:(plc|scada):\d+", r["id"]) for r in wire)


def test_truth_records_concealment_and_injection(built):
    truth = _lines(built["out"] / "truth.jsonl")
    assert [(t["kind"], t["cause"], t["action"], t["level"], t["injection"]) for t in truth] == [
        ("attack", "attack", "L_T1-spoof_low", "none", None),
        ("attack", "attack", "L_T1-spoof_low", "replay", "scada_server"),
        ("attack", "attack", "L_T1-spoof_low", "replay", "network_mitm")]
    zone_t1 = ["L_T1", "F_PU1", "S_PU1", "F_PU2", "S_PU2", "F_PU3", "S_PU3"]
    assert [t["falsified_signals"] for t in truth] == [[], zone_t1, zone_t1]
    assert [t["extent"] for t in truth] == ["none", "zone", "zone"]
    assert truth[0]["techniques"] == ["T0817", "T0830", "T0856"]
    assert truth[1]["techniques"] == ["T0817", "T0830", "T0832", "T0856"]
    assert truth[0]["assets"] == ["PLC1", "PLC2", "PU1", "PU2", "T1"]
    assert truth[0]["zones"] == ["T1"]
    assert all(t["attack_window"] == WINDOW for t in truth)
    assert truth[0]["impacts"] == truth[1]["impacts"] == truth[2]["impacts"]  # one shared week
    assert all(t["benign_type"] is None and t["target"] is None for t in truth)


def test_wire_witness_appears_in_the_store(built):
    from lynceus.ctnet.registers import HOSTS
    out = built["out"]
    store = EvidenceStore(out / "evidence.sqlite")
    cases = _lines(out / "cases.jsonl")

    def alerts(c, detector):
        al = store.alerts_between(c["dataset"], WINDOW[0], WINDOW[1])
        return [a for a in al if a["detector"] == detector]
    # the relayed level write comes from a second MAC in every variant of a spoof
    assert all(alerts(c, "ip_mac_change") for c in cases)
    # replay at the SCADA server: the historian no longer matches the PLC-side wire
    hw = alerts(cases[1], "historian_wire")
    assert hw and {a["asset"] for a in hw} == {"T1"}
    assert not alerts(cases[0], "historian_wire")
    # replay in the network: the SCADA side receives the level from the second MAC
    rows = store.records_between(cases[2]["wire_dataset"], "2030-01-04T00:00:00",
                                 "2030-01-04T00:05:00", limit=1000)
    l_t1 = [r for r in rows
            if r["capture"] == "scada" and r["kind"] == "read" and r["tag"] == "L_T1"]
    assert l_t1 and {r["src_mac"] for r in l_t1} == {HOSTS["MITM"][1]}


def test_process_entry_holds_process_alerts_only(built):
    out = built["out"]
    store = EvidenceStore(out / "evidence.sqlite")
    seen = 0
    for c in _lines(out / "cases.jsonl"):
        e = c["entry_process"]
        if e["type"] == "incident":
            seen += 1
            inc = store.get_incident(e["incident_id"])
            assert {a["layer"] for a in inc["alerts"]} == {"process"}
            assert inc["t_start"] <= WINDOW[1] and inc["t_end"] >= WINDOW[0]
    assert seen  # the spoofed level forces the T1 pumps, so the process detectors see it


def test_case_store_carries_no_label_token(built):
    store = EvidenceStore(built["out"] / "evidence.sqlite")
    texts = [r[0] for r in store.db.execute(
        "SELECT id || ' ' || dataset || ' ' || payload FROM records")]
    texts += [r[0] for r in store.db.execute("SELECT id || ' ' || payload FROM alerts")]
    texts += [r[0] for r in store.db.execute("SELECT id || ' ' || payload FROM incidents")]
    texts += (built["out"] / "cases.jsonl").read_text().splitlines()
    assert len(texts) > 1000
    assert S.scan_for_labels(texts) == []


def test_rebuild_is_byte_identical(built, tmp_path):
    CB, out = built["CB"], built["out"]
    again = tmp_path / "r2"
    summary = CB.build("dev", "all", again, NetParams.default(), limit=3, log=lambda *a: None)
    assert summary == built["summary"]
    names = ["cases.jsonl", "truth.jsonl", "traces.jsonl", "manifest.json", "evidence.sqlite"]
    names += [f"captures/{s.case_id}/{cap}.pcap"
              for s in built["specs"] for cap in ("plc", "scada")]
    for name in names:
        assert (again / name).read_bytes() == (out / name).read_bytes(), name


def test_a_label_token_in_the_store_stops_the_build(built, tmp_path, monkeypatch):
    from lynceus.cases import detect as D
    original = D.analyze_case

    def leaky(*args, **kwargs):
        res = original(*args, **kwargs)
        res.alerts.append(Alert(res.alerts[0].dataset, "process", "residual", "T1",
                                "2030-01-03T00:00:00", "2030-01-03T01:00:00", 5.0, [],
                                [], "values look like replay_plant"))
        return res
    monkeypatch.setattr(D, "analyze_case", leaky)
    with pytest.raises(ValueError, match="replay_plant"):
        built["CB"].build_cases(built["specs"][:1], tmp_path / "leak", NetParams.default(),
                                log=lambda *a: None)


def test_label_check_names_the_first_hit():
    from lynceus.cases.build import check_labels
    check_labels({"record IDs": ["ct:dev:C-0123456789:h000"]})
    with pytest.raises(ValueError, match="PU4-force_on"):
        check_labels({"record IDs": ["ct:dev:C-0123456789:h000", "ct:dev:PU4-force_on:h001"]})


def _inc(iid, t0, t1, score, layers=("process",)):
    al = [Alert("ct:dev:C-1", layer, "residual" if layer == "process" else "historian_wire",
                "T1", t0, t1, score, []) for layer in layers]
    return Incident(iid, "ct:dev:C-1", "T1", t0, t1, list(layers), score, al)


def test_entry_rule_picks_the_top_incident_that_overlaps_the_window():
    from lynceus.cases.build import pick_entry
    outside = _inc("I-out", "2030-01-01T05:00:00", "2030-01-01T09:00:00", 50.0)
    low = _inc("I-low", "2030-01-03T05:00:00", "2030-01-03T09:00:00", 8.0)
    top = _inc("I-top", "2030-01-02T20:00:00", "2030-01-03T02:00:00", 12.0)
    assert pick_entry([outside, low, top], WINDOW) == {"type": "incident", "incident_id": "I-top"}
    assert pick_entry([outside], WINDOW) == {"type": "tip", "text": TIP}
    assert pick_entry([], WINDOW) == {"type": "tip", "text": TIP}


def test_network_loss_case_builds_with_gaps_and_no_wire_alert(built, tmp_path):
    spec = next(s for s in S.enumerate_cases("dev") if s.benign_type == "network_loss")
    out = tmp_path / "loss"
    built["CB"].build_cases([spec], out, NetParams.default(), log=lambda *a: None)
    truth = _lines(out / "truth.jsonl")[0]
    assert (truth["kind"], truth["cause"], truth["benign_type"]) == ("benign", "network_fault",
                                                                     "network_loss")
    assert truth["action"] is None and truth["falsified_signals"] == []
    assert truth["extent"] == "none"
    store = EvidenceStore(out / "evidence.sqlite")
    ds = f"ctw:dev:{spec.case_id}"
    gaps = [r for r in store.records_between(ds, WINDOW[0], WINDOW[1], limit=100000)
            if r["kind"] == "gap"]
    assert gaps and {r["plc"] for r in gaps} >= {spec.target}
    al = store.alerts_between(f"ct:dev:{spec.case_id}", "2030-01-01T00:00:00",
                              "2030-01-08T00:00:00")
    network = ("historian_wire", "modbus_write", "ip_mac_change")
    assert not [a for a in al if a["detector"] in network]


def test_redteam_page_reads_a_case_set(built, tmp_path):
    from lynceus.redteam import view
    page = view.export(cases=built["out"], out=tmp_path / "page.html")
    html = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const C = (\{.*?\});\n", html).group(1))
    eps = data["episodes"]
    assert [(e["action"], e["concealment"], e["injection"]) for e in eps] == [
        ("L_T1-spoof_low", "none", None), ("L_T1-spoof_low", "replay", "scada_server"),
        ("L_T1-spoof_low", "replay", "network_mitm")]
    for e in eps:
        n = len(e["trace"]["score"])
        assert n == 108 + 24 - (48 - 24) and e["trace_start"] == 24
        assert len(e["trace"]["true"]["L_T1"]) == len(e["trace"]["reported"]["L_T1"]) == n
        assert len(e["trace"]["flag"]) == n
    # the historian replays the level that the plant no longer has
    assert eps[1]["trace"]["true"]["L_T1"] != eps[1]["trace"]["reported"]["L_T1"]
    assert data["summary"]["actions"] == 1


def test_redteam_page_without_a_case_set_says_how_to_build_one(tmp_path, monkeypatch):
    import pytest
    from lynceus.redteam import view
    assert view.latest_cases(tmp_path) is None
    monkeypatch.setattr(view, "latest_cases", lambda runs=None: None)
    with pytest.raises(FileNotFoundError, match="cases_build"):
        view.export(out=tmp_path / "page.html")


# ---------- benign events ----------

def test_benign_events_change_the_physics_inside_the_window():
    from lynceus.redteam import sim
    w = {"t0": 24, "t1": 36}
    base, _ = sim.simulate(None, days=2, seed=11)
    leak, _ = sim.simulate(None, days=2, seed=11,
                           benign={"kind": "leak", "junction": "J256", "flow_lps": 10.0, **w})
    surge, _ = sim.simulate(None, days=2, seed=11, benign={"kind": "surge", "multiplier": 1.4, **w})
    stuck, _ = sim.simulate(None, days=2, seed=11, benign={
        "kind": "sensor", "column": "L_T1", "mode": "stuck", "value": 0.5, **w})
    drift, _ = sim.simulate(None, days=2, seed=11, benign={
        "kind": "sensor", "column": "L_T1", "mode": "drift", "rate": -1.0, **w})
    for df in (leak, surge):  # demand hooks leave the controls alone, so the start is untouched
        pd.testing.assert_frame_equal(df.iloc[:24], base.iloc[:24])
    win = slice(24, 36)
    assert leak["P_J256"].iloc[win].mean() < base["P_J256"].iloc[win].mean() - 1.0
    flows = [c for c in base.columns if c.startswith("F_")]
    assert surge[flows].iloc[win].sum().sum() > base[flows].iloc[win].sum().sum() * 1.05
    # a level frozen at 0.5 m sits below both T1 switch-on levels, so both pumps run
    assert (stuck[["S_PU1", "S_PU2"]].iloc[win] == 1.0).all().all()
    # a reading that falls by 1 m per hour reaches the switch-on levels within a few hours
    assert (drift[["S_PU1", "S_PU2"]].iloc[30:36] == 1.0).all().all()


def test_sensor_faults_reach_every_view():
    from lynceus.cases.benign import apply_sensor_fault
    from lynceus.ctnet.views import make_views
    from lynceus.redteam.sim import COLUMNS
    idx = pd.date_range("2030-01-01", periods=72, freq="h")
    m = pd.DataFrame({c: np.round(np.linspace(1.0, 3.0, 72), 2) for c in COLUMNS}, index=idx)
    stuck = apply_sensor_fault(m, {"type": "sensor_stuck", "target": "P_J300", "t0": 24, "t1": 48})
    assert (stuck["P_J300"].iloc[24:48] == m["P_J300"].iloc[24]).all()
    assert stuck["P_J300"].iloc[48] == m["P_J300"].iloc[48]
    assert stuck.drop(columns="P_J300").equals(m.drop(columns="P_J300"))
    drift = apply_sensor_fault(m, {"type": "sensor_drift", "target": "L_T2", "t0": 24, "t1": 48,
                                   "rate": 0.02})
    assert drift["L_T2"].iloc[34] == round(m["L_T2"].iloc[34] + 0.2, 2)
    assert drift["L_T2"].iloc[23] == m["L_T2"].iloc[23]
    for view in make_views(stuck, "T3", 24, 48, "none", None, 0).values():
        assert (view["P_J300"].iloc[24:48] == m["P_J300"].iloc[24]).all()


def test_benign_events_map_to_simulation_inputs():
    from lynceus.cases.benign import event_of, sim_inputs
    idx = pd.date_range("2030-01-01", periods=168, freq="h")
    base = pd.DataFrame({"L_T3": np.full(168, 4.0), "P_J300": np.full(168, 30.0)}, index=idx)

    def spec(btype, target):
        return S.CaseSpec("C-1", "dev", "benign", None, "none", None, btype, target, 7)
    att, hook = sim_inputs(event_of(spec("pump_trip", "PU4")), base)
    assert hook is None and att["kind"] == "force_off" and att["actuators"] == ["PU4"]
    att, hook = sim_inputs(event_of(spec("pipe_leak", "J300")), base)
    assert att is None and hook["kind"] == "leak" and hook["junction"] == "J300"
    assert hook["flow_lps"] > 0
    att, hook = sim_inputs(event_of(spec("demand_surge", "plant")), base)
    assert att is None and hook["kind"] == "surge" and hook["multiplier"] > 1.0
    att, hook = sim_inputs(event_of(spec("sensor_stuck", "L_T3")), base)
    assert att is None and hook == {"kind": "sensor", "column": "L_T3", "mode": "stuck",
                                    "value": 4.0, "t0": 48, "t1": 108}
    assert sim_inputs(event_of(spec("sensor_stuck", "P_J300")), base) == (None, None)
    assert sim_inputs(event_of(spec("network_loss", "PLC4")), base) == (None, None)
    ev = event_of(spec("network_loss", "PLC4"))
    assert 0.0 < ev["loss"] < 1.0 and (ev["t0"], ev["t1"]) == (48, 108)
    assert event_of(spec("pipe_leak", "J300")) == event_of(spec("pipe_leak", "J300"))


def test_blue_team_loads_with_lynceus_classes(tmp_path):
    from lynceus.cases.build import load_blue
    blue = load_blue()
    assert type(blue).__module__ == "lynceus.redteam.blue"
    assert type(blue.model).__module__ == "lynceus.detect.process_batadal"
    with pytest.raises(FileNotFoundError):
        load_blue(tmp_path / "missing.pkl")


def test_network_evidence_outranks_a_marginal_process_alarm():
    from lynceus.cases.build import pick_entry
    from lynceus.cases.detect import SCORES
    residual = _inc("I-res", "2030-01-03T05:00:00", "2030-01-03T09:00:00", 10.0)
    write = Incident("I-net", "ct:dev:C-1", "T2", "2030-01-03T00:00:00.005000",
                     "2030-01-03T00:00:00.005000", ["network"], SCORES["modbus_write"],
                     [Alert("ct:dev:C-1", "network", "modbus_write", "T2",
                            "2030-01-03T00:00:00.005000", "2030-01-03T00:00:00.005000",
                            SCORES["modbus_write"], [])])
    assert pick_entry([residual, write], WINDOW)["incident_id"] == "I-net"


def test_lag_correlation_flags_become_zone_alerts(monkeypatch):
    """Task 4's replay_corr_flags may flag zones or single sensors; both become zone alerts."""
    from lynceus.cases import detect as D
    idx = pd.date_range("2030-01-01", periods=48, freq="h")
    hist = pd.DataFrame({"L_T3": np.zeros(48)}, index=idx)

    def flags(df, baseline):
        assert baseline is not None  # the detector is calibrated on the blue team's normal weeks
        out = pd.DataFrame(False, index=df.index, columns=["L_T3", "F_PU4", "T5"])
        out.loc[out.index[10:20], "L_T3"] = True
        out.loc[out.index[15:22], "F_PU4"] = True
        out.loc[out.index[30:33], "T5"] = True
        return out
    monkeypatch.setattr(D, "_replay_corr", flags)
    monkeypatch.setattr(D, "REPLAY_DETECTOR", "replay_corr")
    alerts = D._replay_alerts(hist, "ct:dev:C-1", baseline=hist)
    assert [(a.detector, a.asset, a.t_start, a.t_end) for a in alerts] == [
        ("replay_corr", "T3", "2030-01-01T10:00:00", "2030-01-01T21:00:00"),
        ("replay_corr", "T5", "2030-01-02T06:00:00", "2030-01-02T08:00:00")]
    assert alerts[0].evidence[0] == "ct:dev:C-1:h010" and len(alerts[0].evidence) == 12
