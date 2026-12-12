import numpy as np
import pandas as pd
import pytest

from lynceus.cases.spec import CaseSpec
from lynceus.ctnet import registers as R
from lynceus.ctnet import views as V
from lynceus.ctnet.params import NetParams
from lynceus.redteam.sim import COLUMNS, conceal

PLC_NAMES = [f"PLC{i}" for i in range(1, 10)]


def _frame(hours: int = 72) -> pd.DataFrame:
    """A synthetic C-Town week with values that change every hour, so replayed and held values
    differ from the current ones. Periods of 5, 7 and 10 hours do not divide 24, so a 24-hour
    replay never reproduces the current value."""
    idx = pd.date_range("2030-01-01", periods=hours, freq="h")
    h = np.arange(hours)
    out = {}
    for i, c in enumerate(COLUMNS):
        if c.startswith("S_"):
            out[c] = ((h + i) // 5 % 2).astype(float)
        elif c.startswith("L_"):
            out[c] = np.round(2.0 + 0.5 * ((h + i) % 7), 2)
        elif c.startswith("F_"):
            out[c] = np.round(30.0 + 10.0 * ((h + i) % 5), 2)
        else:
            out[c] = np.round(40.0 + 2.5 * ((h + 2 * i) % 7), 2)
    return pd.DataFrame(out, index=idx)[COLUMNS]


def _spec(level="none", injection=None, kind="attack", action=None, benign_type=None,
          target=None, seed=3) -> CaseSpec:
    return CaseSpec("C-0000000001", "dev", kind, action, level, injection, benign_type, target,
                    seed)


def _quiet() -> NetParams:
    """Default parameters with no packet loss, so every poll is answered."""
    p = NetParams.default()
    return NetParams(poll_seconds=p.poll_seconds, loss={k: 0.0 for k in p.loss},
                     delay_ms=dict(p.delay_ms), jitter_ms=p.jitter_ms)


def _wire(tmp_path, views, spec, attack, benign, params, seed=3):
    from lynceus.ctnet import render, wire
    from lynceus.detect.modbus_pcap import parse_pcap
    paths = render.render_case(views, spec, attack, benign, params, tmp_path, seed)
    parsed = {cap: parse_pcap(paths[cap]) for cap in ("plc", "scada")}
    start = views["historian"].index[0]
    recs = []
    for cap in ("plc", "scada"):
        recs += wire.wire_records(parsed[cap], cap, "ctw:dev:C-0000000001", start,
                                  params.poll_seconds)
    return paths, parsed, recs


def _reads(recs, capture):
    out = {}
    for r in recs:
        if r["capture"] == capture and r["kind"] == "read":
            h = int((pd.Timestamp(r["t"]) - pd.Timestamp("2030-01-01")) / pd.Timedelta(hours=1))
            out[(r["tag"], h)] = r
    return out


# ---------- register map and hosts ----------

def test_register_map_covers_every_column_once():
    assert set(R.REGISTERS) == set(COLUMNS)
    assert R.REGISTERS["L_T3"][0] == "PLC4"      # the measuring PLC owns a level
    assert R.REGISTERS["L_T1"][0] == "PLC2"
    assert R.REGISTERS["F_PU4"][0] == "PLC3"     # the controlling PLC owns flow and state
    assert R.REGISTERS["S_V2"][0] == "PLC3"
    assert R.REGISTERS["P_J256"][0] == "PLC3"    # pressures follow the PLCS lists
    assert R.REGISTERS["P_J317"][0] == "PLC5"
    counts = {p: 0 for p in PLC_NAMES}
    for plc, unit, address, scale in R.REGISTERS.values():
        counts[plc] += 1
    assert counts == {"PLC1": 8, "PLC2": 1, "PLC3": 11, "PLC4": 1, "PLC5": 18, "PLC6": 1,
                      "PLC7": 1, "PLC8": 1, "PLC9": 1}
    for p in PLC_NAMES:  # one read of a contiguous block covers a PLC's tags
        addrs = sorted(a for plc, _, a, _ in R.REGISTERS.values() if plc == p)
        assert addrs == list(range(counts[p]))


def test_hosts_have_the_planned_addresses_and_distinct_macs():
    assert R.HOSTS["SCADA"][0] == "192.168.1.2"
    assert R.HOSTS["EWS"][0] == "192.168.1.3"
    assert R.HOSTS["PLC4"][0] == "192.168.1.14"
    assert R.HOSTS["MITM"][0] == "192.168.1.66"
    macs = [mac for _, mac in R.HOSTS.values()]
    assert len(set(macs)) == len(macs) == 12


def test_register_values_round_trip_and_saturate():
    assert R.encode(3.42, 100.0) == 342
    assert R.decode(342, 100.0) == 3.42
    assert R.encode(-0.05, 100.0) == 0xFFFB
    assert R.decode(0xFFFB, 100.0) == -0.05
    assert R.decode(R.encode(-1.0e7, 100.0), 100.0) == -327.68   # analog input over range
    assert R.decode(R.encode(400.0, 100.0), 100.0) == 327.67
    assert R.decode(R.encode(1.0, 1.0), 1.0) == 1.0


def test_extra_registers_name_received_levels_setpoints_and_commands():
    assert R.tag_at("PLC1", 100) == ("L_T1", 100.0)
    assert R.tag_at("PLC5", 102) == ("L_T7", 100.0)
    assert R.tag_at("PLC3", 0) == ("L_T2", 100.0)
    assert R.setpoint_addresses("PU4") == ("PLC3", 202, 203)
    assert R.tag_at("PLC3", 202)[0] == "SP_ON_PU4"
    assert R.command_address("PU4") == ("PLC3", 301)
    assert R.tag_at("PLC3", 301) == ("CMD_PU4", 1.0)
    assert R.tag_at("PLC3", 999) is None


# ---------- views ----------

def test_views_follow_the_injection_table():
    m = _frame(96)
    c = conceal(m, "T3", 48, 72, "replay", seed=5)
    assert not c.equals(m)
    table = {None: ("m", "m", "m"), "scada_server": ("c", "m", "m"),
             "network_mitm": ("c", "m", "c"), "plc": ("c", "c", "c")}
    for injection, want in table.items():
        level = "none" if injection is None else "replay"
        v = V.make_views(m, "T3", 48, 72, level, injection, 5)
        for name, w in zip(("historian", "wire_plc", "wire_scada"), want):
            pd.testing.assert_frame_equal(v[name], m if w == "m" else c)


def test_make_views_rejects_a_replay_without_an_injection_point():
    with pytest.raises(ValueError):
        V.make_views(_frame(96), "T3", 48, 72, "replay", None, 5)


def test_concealed_columns_are_what_conceal_changes():
    m = _frame(96)
    assert V.concealed_columns("T3", "replay") == ["L_T3", "F_PU4", "S_PU4", "F_PU5", "S_PU5"]
    assert V.concealed_columns("T3", "replay_all") == ["L_T3", "F_PU4", "S_PU4", "F_PU5", "S_PU5",
                                                       "P_J300", "P_J256"]
    assert V.concealed_columns("T3", "none") == []
    assert V.concealed_columns("T3", "replay_plant") == COLUMNS
    for level in ("replay", "replay_noisy", "replay_all", "replay_plant"):
        c = conceal(m, "T3", 48, 72, level, seed=1)
        changed = [col for col in COLUMNS if not c[col].equals(m[col])]
        assert set(changed) <= set(V.concealed_columns("T3", level))


def test_covered_plcs_are_the_owners_of_the_concealed_readings():
    assert V.covered_plcs("T3", "replay") == ["PLC3", "PLC4"]
    assert V.covered_plcs("T1", "replay_all") == ["PLC1", "PLC2"]
    assert V.covered_plcs("T3", "replay_plant") == PLC_NAMES
    assert V.covered_plcs("T3", "none") == []


# ---------- parameters ----------

def test_net_params_default_and_file_round_trip(tmp_path):
    p = NetParams.default()
    assert p.poll_seconds == 300
    assert sorted(p.loss) == sorted(p.delay_ms) == sorted(PLC_NAMES)
    q = NetParams(poll_seconds=60, loss={k: 0.02 for k in PLC_NAMES},
                  delay_ms={k: 12.5 for k in PLC_NAMES}, jitter_ms=3.0)
    q.save(tmp_path / "net.json")
    assert NetParams.load(tmp_path / "net.json") == q


def test_net_params_reject_a_poll_period_that_misses_the_hour_and_missing_plcs():
    with pytest.raises(ValueError):
        NetParams(poll_seconds=7)
    with pytest.raises(ValueError):
        NetParams(poll_seconds=300, loss={"PLC1": 0.1})


# ---------- the Modbus/TCP parser ----------

def test_parser_pairs_read_replies_with_requests_and_reads_arp(tmp_path):
    from scapy.all import ARP, IP, TCP, Ether, Raw, wrpcap

    from lynceus.detect.modbus_pcap import parse_pcap
    scada, plc = ("192.168.1.2", "02:00:c0:a8:01:02"), ("192.168.1.14", "02:00:c0:a8:01:0e")

    def frame(src, dst, sport, dport, adu, t):
        p = (Ether(src=src[1], dst=dst[1]) / IP(src=src[0], dst=dst[0])
             / TCP(sport=sport, dport=dport, flags="PA") / Raw(adu))
        p.time = t
        return p
    req = bytes.fromhex("0007 0000 0006 01 03 0000 0002".replace(" ", ""))
    rsp = bytes.fromhex("0007 0000 0007 01 03 04 0156 fffb".replace(" ", ""))
    arp = Ether(src="02:00:c0:a8:01:42", dst=scada[1]) / ARP(
        op=2, hwsrc="02:00:c0:a8:01:42", psrc=plc[0], hwdst=scada[1], pdst=scada[0])
    arp.time = 1000.9
    wrpcap(str(tmp_path / "c.pcap"), [frame(scada, plc, 50001, 502, req, 1000.25),
                                      frame(plc, scada, 502, 50001, rsp, 1000.5), arp])
    recs = parse_pcap(tmp_path / "c.pcap")
    rsp_row = recs[(recs.kind == "modbus") & ~recs.is_request].iloc[0]
    assert rsp_row.address == 0 and rsp_row["count"] == 2
    assert tuple(rsp_row.registers) == (342, 0xFFFB)
    assert rsp_row.req_time == pytest.approx(1000.25)
    assert rsp_row.src_mac == plc[1] and rsp_row.dst_mac == scada[1]
    arp_row = recs[recs.kind == "arp"].iloc[0]
    assert (arp_row.src, arp_row.src_mac, arp_row.arp_op) == (plc[0], "02:00:c0:a8:01:42", 2)
    assert not arp_row.is_request


# ---------- rendered captures parsed back ----------

PU4_ON = {"action": "PU4-force_on", "kind": "force_on", "intent": "run", "plc": "PLC3",
          "zone": "T3", "actuators": ["PU4"], "t0": 24, "t1": 48}


def test_network_mitm_case_parses_back_to_its_views(tmp_path):
    m = _frame(72)
    views = V.make_views(m, "T3", 24, 48, "replay", "network_mitm", 3)
    spec = _spec("replay", "network_mitm", action="PU4-force_on")
    _, _, recs = _wire(tmp_path, views, spec, PU4_ON, None, _quiet())
    scada, plc = _reads(recs, "scada"), _reads(recs, "plc")
    for tag in ("L_T3", "F_PU4", "S_PU4", "L_T2"):
        for h in range(72):
            assert scada[(tag, h)]["value"] == views["historian"][tag].iloc[h]
            assert plc[(tag, h)]["value"] == m[tag].iloc[h]
    assert any(scada[("L_T3", h)]["value"] != plc[("L_T3", h)]["value"] for h in range(24, 48))
    mitm, plc4 = R.HOSTS["MITM"][1], R.HOSTS["PLC4"][1]
    assert {scada[("L_T3", h)]["src_mac"] for h in range(24, 48)} == {mitm}
    assert {scada[("L_T3", h)]["src_mac"] for h in list(range(24)) + list(range(48, 72))} == {plc4}
    assert {plc[("L_T3", h)]["src_mac"] for h in range(72)} == {plc4}


def test_force_action_writes_from_the_engineering_workstation(tmp_path):
    m = _frame(72)
    views = V.make_views(m, "T3", 24, 48, "none", None, 3)
    _, _, recs = _wire(tmp_path, views, _spec(action="PU4-force_on"), PU4_ON, None, _quiet())
    writes = [r for r in recs if r["kind"] == "write" and r["src"] == R.HOSTS["EWS"][0]]
    assert [(w["dst"], w["tag"], w["value"]) for w in writes] == [
        ("192.168.1.13", "CMD_PU4", 1.0), ("192.168.1.13", "CMD_PU4", 0.0)]
    # each write lands at its window boundary, inside the window, before that round's polls
    t = [pd.Timestamp(w["t"]) for w in writes]
    ms10 = pd.Timedelta(milliseconds=10)
    assert pd.Timedelta(0) < t[0] - pd.Timestamp("2030-01-02T00:00:00") < ms10
    assert pd.Timedelta(0) < t[1] - pd.Timestamp("2030-01-03T00:00:00") < ms10


def test_spoofed_level_is_relayed_from_a_second_mac(tmp_path):
    from lynceus.cases.detect import NetBaseline, network_alerts
    m = _frame(72)
    attack = {"action": "L_T1-spoof_low", "kind": "spoof_low", "intent": "run", "plc": "PLC1",
              "zone": "T1", "actuators": ["PU1", "PU2"], "t0": 24, "t1": 48}
    views = V.make_views(m, "T1", 24, 48, "none", None, 3)
    _, _, recs = _wire(tmp_path / "a", views, _spec(action="L_T1-spoof_low"), attack, None,
                       _quiet())
    to_plc1 = [r for r in recs if r["kind"] == "write" and r["dst"] == "192.168.1.11"
               and r["tag"] == "L_T1"]
    at = {}
    for r in to_plc1:
        h = int((pd.Timestamp(r["t"]) - pd.Timestamp("2030-01-01")) / pd.Timedelta(hours=1))
        at.setdefault(h, []).append((r["src"], r["src_mac"], r["value"]))
    plc2, mitm = R.HOSTS["PLC2"][1], R.HOSTS["MITM"][1]
    assert at[30] == [("192.168.1.12", plc2, m["L_T1"].iloc[30]), ("192.168.1.12", mitm, 0.5)]
    assert at[10] == [("192.168.1.12", plc2, m["L_T1"].iloc[10])]
    # a normal week of the same plant teaches the IP-to-MAC bindings
    _, _, base = _wire(tmp_path / "b", views, _spec(), None, None, _quiet())
    alerts = network_alerts(views["historian"], recs, NetBaseline.learn(base),
                            "ct:dev:C-0000000001")
    macs = [a for a in alerts if a.detector == "ip_mac_change"]
    assert macs and {a.asset for a in macs} == {"T1"}
    assert all(a.layer == "network" for a in alerts)


def test_network_loss_leaves_gaps_and_no_historian_wire_alert(tmp_path):
    from lynceus.cases.detect import NetBaseline, network_alerts
    from lynceus.ctnet import wire
    m = _frame(72)
    views = V.make_views(m, "T3", 24, 48, "none", None, 4)
    benign = {"type": "network_loss", "target": "PLC3", "t0": 24, "t1": 48, "loss": 0.6}
    spec = _spec(kind="benign", benign_type="network_loss", target="PLC3", seed=4)
    _, parsed, recs = _wire(tmp_path / "a", views, spec, None, benign, _quiet(), seed=4)
    gaps = [r for r in recs if r["kind"] == "gap"]
    hours = {int((pd.Timestamp(r["t"]) - pd.Timestamp("2030-01-01")) / pd.Timedelta(hours=1))
             for r in gaps if r["plc"] == "PLC3" and r["capture"] == "scada"}
    assert hours and min(hours) >= 24 and max(hours) < 48
    assert {r["plc"] for r in gaps} == {"PLC3"}
    hist = wire.scada_historian(views["historian"], parsed["scada"], m.index[0], 300)
    plc = _reads(recs, "plc")
    tol = {"L_": 0.05, "F_": 1.0, "P_": 0.5, "S_": 0.0}
    tags = [t for t, (p, *_rest) in R.REGISTERS.items() if p == "PLC3"]
    off = [h for h in range(72) if any(
        (t, h) in plc and abs(hist[t].iloc[h] - plc[(t, h)]["value"]) > tol[t[:2]] for t in tags)]
    assert off and set(off) <= hours  # the historian holds a value only where a poll was lost
    _, _, base = _wire(tmp_path / "b", views, _spec(), None, None, _quiet())
    alerts = network_alerts(hist, recs, NetBaseline.learn(base), "ct:dev:C-0000000001")
    assert [a for a in alerts if a.detector == "historian_wire"] == []


def _plc4_read(m, h, value=None):
    t = m.index[h] + pd.Timedelta(milliseconds=150)
    return {"id": f"ctw:dev:C-0000000001:plc:{h}", "t": t.isoformat(timespec="microseconds"),
            "capture": "plc", "kind": "read", "src": "192.168.1.14", "dst": "192.168.1.2",
            "src_mac": R.HOSTS["PLC4"][1], "dst_mac": R.HOSTS["SCADA"][1], "plc": "PLC4",
            "unit": 1, "function": 3, "address": 0, "tag": "L_T3",
            "value": float(m["L_T3"].iloc[h] if value is None else value), "detail": ""}


def test_historian_wire_needs_two_hours_and_skips_hours_with_a_gap():
    from lynceus.cases.detect import NetBaseline, network_alerts
    m = _frame(24)
    reads = [_plc4_read(m, h) for h in range(24)]
    base = NetBaseline(writes=frozenset(), ip_mac={ip: mac for ip, mac in R.HOSTS.values()})
    hist = m.copy()
    hist.loc[hist.index[10:12], "L_T3"] += 0.3
    alerts = network_alerts(hist, reads, base, "ct:dev:C-0000000001")
    assert [(a.detector, a.asset, a.t_start, a.t_end) for a in alerts] == [
        ("historian_wire", "T3", "2030-01-01T10:00:00", "2030-01-01T11:00:00")]
    assert "ct:dev:C-0000000001:h010" in alerts[0].evidence
    assert "ctw:dev:C-0000000001:plc:11" in alerts[0].evidence
    gap = {**_plc4_read(m, 11), "id": "ctw:dev:C-0000000001:scada:1", "capture": "scada",
           "kind": "gap", "t": "2030-01-01T11:00:00.050000", "tag": None, "value": None}
    assert network_alerts(hist, reads + [gap], base, "ct:dev:C-0000000001") == []
    one = m.copy()
    one.loc[one.index[10], "L_T3"] += 0.3
    assert network_alerts(one, reads, base, "ct:dev:C-0000000001") == []


def test_replay_at_the_scada_server_raises_a_historian_wire_alert(tmp_path):
    from lynceus.cases.detect import NetBaseline, network_alerts
    from lynceus.ctnet import wire
    m = _frame(72)
    views = V.make_views(m, "T3", 24, 48, "replay", "scada_server", 3)
    spec = _spec("replay", "scada_server", action="PU4-force_on")
    _, parsed, recs = _wire(tmp_path / "a", views, spec, PU4_ON, None, _quiet())
    hist = wire.scada_historian(views["historian"], parsed["scada"], m.index[0], 300)
    _, _, base = _wire(tmp_path / "b", V.make_views(m, "T3", 24, 48, "none", None, 3), _spec(),
                       None, None, _quiet())
    alerts = network_alerts(hist, recs, NetBaseline.learn(base), "ct:dev:C-0000000001")
    hw = [a for a in alerts if a.detector == "historian_wire"]
    assert [a.asset for a in hw] == ["T3"]
    assert hw[0].t_start >= "2030-01-02T00:00:00" and hw[0].t_end < "2030-01-03T00:00:00"
    writes = [a for a in alerts if a.detector == "modbus_write"]
    assert {a.asset for a in writes} == {"T3"}


def test_measured_calibration_snaps_the_poll_and_folds_the_scada_link(tmp_path):
    import json
    from lynceus.ctnet.params import PLC_NAMES, NetParams
    loss = {p: 0.0003 for p in PLC_NAMES} | {"scada": 0.0003}
    delay = {p: 9.0 for p in PLC_NAMES} | {"scada": 9.5}
    path = tmp_path / "net_params.json"
    path.write_text(json.dumps({"poll_seconds": 433, "loss": loss, "delay_ms": delay, "jitter_ms": 7.96}))
    p = NetParams.load(path)
    assert p.poll_seconds == 450 and 3600 % p.poll_seconds == 0
    assert p.loss["PLC4"] == 1 - (1 - 0.0003) ** 2
    assert p.delay_ms["PLC1"] == 18.5 and p.jitter_ms == 7.96
