"""Tests for the DHALSIM ingest: the EtherNet/IP reader, the archive fetch, the network
calibration, the detectors and the case builder.

Every capture here is built by hand: Ethernet, IPv4 and TCP headers with struct, and the
EtherNet/IP and CIP bytes in the layout that cpppo produces for MiniCPS (an Unconnected Send
to the connection manager that carries a Read Tag request for the symbol "T3:1").
"""
from __future__ import annotations

import hashlib
import http.server
import json
import struct
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lynceus.cases import spec as S
from lynceus.dhalsim import calibrate, cases as DC, detect as DD, enip, fetch as DF, plant as P
from lynceus.store import EvidenceStore

# ---------------------------------------------------------------- frame builders

SCADA_MAC, ROUTER_MAC, PLC4_MAC, ATTACKER_MAC = (
    "aa:bb:cc:dd:01:01", "aa:bb:cc:dd:03:05", "aa:bb:cc:dd:02:05", "aa:bb:cc:dd:05:0b")
CTX = b"0\0\0\0\0\0\0\0"


def _mac(s: str) -> bytes:
    return bytes.fromhex(s.replace(":", ""))


def _ip(s: str) -> bytes:
    return bytes(int(x) for x in s.split("."))


def eth(src_mac: str, dst_mac: str, ethertype: int, payload: bytes) -> bytes:
    return _mac(dst_mac) + _mac(src_mac) + struct.pack(">H", ethertype) + payload


def tcp_frame(src_mac, dst_mac, src, dst, sport, dport, payload=b"", flags=0x18, seq=1) -> bytes:
    tcp = struct.pack(">HHIIBBHHH", sport, dport, seq, 1, 5 << 4, flags, 65535, 0, 0) + payload
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 0, 0, 64, 6, 0, _ip(src), _ip(dst))
    return eth(src_mac, dst_mac, 0x0800, ip + tcp)


def arp_frame(op: int, sender_mac: str, sender_ip: str, target_ip: str, dst_mac: str) -> bytes:
    body = struct.pack(">HHBBH6s4s6s4s", 1, 0x0800, 6, 4, op, _mac(sender_mac), _ip(sender_ip),
                       _mac("00:00:00:00:00:00" if op == 1 else dst_mac), _ip(target_ip))
    return eth(sender_mac, dst_mac, 0x0806, body)


def enip_msg(cmd: int, session: int, data: bytes, context: bytes = CTX) -> bytes:
    return struct.pack("<HHII8sI", cmd, len(data), session, 0, context, 0) + data


def symbolic(tag: str) -> bytes:
    b = tag.encode()
    return bytes([0x91, len(b)]) + b + (b"\0" if len(b) % 2 else b"")


def read_tag(tag: str) -> bytes:
    path = symbolic(tag)
    return bytes([0x4C, len(path) // 2]) + path + struct.pack("<H", 1)


def write_tag_float(tag: str, value: float) -> bytes:
    path = symbolic(tag)
    return (bytes([0x4D, len(path) // 2]) + path + struct.pack("<HH", 0x00CA, 1)
            + struct.pack("<f", value))


def unconnected_send(embedded: bytes) -> bytes:
    pad = b"\0" if len(embedded) % 2 else b""
    return (bytes([0x52, 0x02, 0x20, 0x06, 0x24, 0x01, 0x05, 0x9D]) + struct.pack("<H", len(embedded))
            + embedded + pad + bytes([0x01, 0x00, 0x01, 0x00]))


def read_reply(value: float, status: int = 0) -> bytes:
    return bytes([0xCC, 0x00, status, 0x00]) + struct.pack("<H", 0x00CA) + struct.pack("<f", value)


def rr_data(cip: bytes) -> bytes:
    return struct.pack("<IHH", 0, 0, 2) + struct.pack("<HH", 0, 0) + struct.pack("<HH", 0xB2, len(cip)) + cip


def unit_data(cip: bytes, conn_id: int, seq: int) -> bytes:
    data = struct.pack("<H", seq) + cip
    return (struct.pack("<IHH", 0, 0, 2) + struct.pack("<HHI", 0xA1, 4, conn_id)
            + struct.pack("<HH", 0xB1, len(data)) + data)


def write_pcap(path: Path, items) -> Path:
    """Classic little-endian pcap with microsecond timestamps, Ethernet link type."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t, frame in items:
            sec = int(t)
            f.write(struct.pack("<IIII", sec, int(round((t - sec) * 1e6)), len(frame), len(frame)))
            f.write(frame)
    return path


def poll(t: float, client: str, client_mac: str, server: str, server_mac: str, port: int,
         session: int, tags_values, reply_dst_mac: str | None = None, answered: bool = True):
    """One MiniCPS poll as cpppo sends it: handshake, RegisterSession, one SendRRData per tag."""
    rmac = reply_dst_mac or client_mac
    cseq, sseq = [1000 + port], [7000 + port]        # TCP data starts one past the SYN's number

    def c(tt, payload=b"", flags=0x18):
        f = tcp_frame(client_mac, server_mac, client, server, port, 44818, payload, flags, cseq[0])
        cseq[0] += len(payload) + (1 if flags & 0x02 else 0)
        return tt, f

    def s(tt, payload=b"", flags=0x18):
        f = tcp_frame(server_mac, rmac, server, client, 44818, port, payload, flags, sseq[0])
        sseq[0] += len(payload) + (1 if flags & 0x02 else 0)
        return tt, f

    out = [c(t, flags=0x02)]
    if not answered:
        return out
    out.append(s(t + 0.001, flags=0x12))
    out.append(c(t + 0.002, enip_msg(0x65, 0, struct.pack("<HH", 1, 0))))
    out.append(s(t + 0.003, enip_msg(0x65, session, struct.pack("<HH", 1, 0))))
    k = 0.004
    for tag, value in tags_values:
        out.append(c(t + k, enip_msg(0x6F, session, rr_data(unconnected_send(read_tag(tag))))))
        out.append(s(t + k + 0.02, enip_msg(0x6F, session, rr_data(read_reply(value)))))
        k += 0.05
    return out


# ---------------------------------------------------------------- EtherNet/IP reader

def test_parse_decodes_a_read_tag_request_and_its_reply(tmp_path):
    """The plan's two-packet capture, built with scapy so the decoder is checked against an
    independent packet builder."""
    from scapy.all import IP, TCP, Ether, Raw, wrpcap
    req = enip_msg(0x6F, 0xA50A9575, rr_data(unconnected_send(read_tag("T3:1"))))
    rep = enip_msg(0x6F, 0xA50A9575, rr_data(read_reply(4.646)))
    pkts = [Ether(src=SCADA_MAC, dst=ROUTER_MAC) / IP(src="10.0.1.1", dst="192.168.1.1")
            / TCP(sport=44402, dport=44818, flags="PA") / Raw(req),
            Ether(src=PLC4_MAC, dst=ROUTER_MAC) / IP(src="192.168.1.1", dst="10.0.1.1")
            / TCP(sport=44818, dport=44402, flags="PA") / Raw(rep)]
    pkts[0].time, pkts[1].time = 1652096895.668897, 1652096895.68305
    wrpcap(str(tmp_path / "two.pcap"), pkts)

    df = enip.parse(tmp_path / "two.pcap")
    assert len(df) == 2
    q, r = df.iloc[0], df.iloc[1]
    assert bool(q.is_request) and not bool(r.is_request)
    assert q.service == r.service == "Read Tag"
    assert q.tag == r.tag == "T3" and q.symbol == "T3:1"
    assert np.isnan(q.value) and r.value == pytest.approx(4.646, abs=1e-6)
    assert (q.src, q.dst, q.src_mac, q.dst_mac) == ("10.0.1.1", "192.168.1.1", SCADA_MAC, ROUTER_MAC)
    assert (r.src, r.dst, r.src_mac) == ("192.168.1.1", "10.0.1.1", PLC4_MAC)
    assert q.time == pytest.approx(1652096895.668897) and r.status == 0
    assert int(q.pair) == 1 and int(r.pair) == 0


def test_parse_pairs_replies_by_session_not_by_order(tmp_path):
    """Two clients poll the same PLC at the same time; the replies arrive in the opposite
    order of the requests, so only the session handle can pair them."""
    a = tcp_frame(SCADA_MAC, PLC4_MAC, "10.0.1.1", "192.168.1.1", 50000, 44818,
                  enip_msg(0x6F, 0x11, rr_data(unconnected_send(read_tag("T3:1")))))
    b = tcp_frame(ROUTER_MAC, PLC4_MAC, "10.0.4.1", "192.168.1.1", 50001, 44818,
                  enip_msg(0x6F, 0x22, rr_data(read_tag("T3:1"))))
    rb = tcp_frame(PLC4_MAC, ROUTER_MAC, "192.168.1.1", "10.0.4.1", 44818, 50001,
                   enip_msg(0x6F, 0x22, rr_data(read_reply(2.0))))
    ra = tcp_frame(PLC4_MAC, SCADA_MAC, "192.168.1.1", "10.0.1.1", 44818, 50000,
                   enip_msg(0x6F, 0x11, rr_data(read_reply(1.0))))
    df = enip.parse(write_pcap(tmp_path / "x.pcap", [(1.0, a), (1.1, b), (1.2, rb), (1.3, ra)]))
    reps = df[~df.is_request].set_index("dst")
    assert reps.loc["10.0.4.1", "value"] == pytest.approx(2.0)
    assert int(reps.loc["10.0.4.1", "pair"]) == 1 and int(reps.loc["10.0.1.1", "pair"]) == 0
    assert set(df.tag) == {"T3"}


def test_parse_decodes_a_write_tag_in_connected_messaging(tmp_path):
    """SendUnitData carries a sequence count; the reply echoes it under another connection ID."""
    w = tcp_frame(SCADA_MAC, PLC4_MAC, "10.0.1.1", "192.168.1.1", 50002, 44818,
                  enip_msg(0x70, 0x33, unit_data(write_tag_float("PU4", 1.0), 0x1001, 7)))
    r = tcp_frame(PLC4_MAC, SCADA_MAC, "192.168.1.1", "10.0.1.1", 44818, 50002,
                  enip_msg(0x70, 0x33, unit_data(bytes([0xCD, 0, 0, 0]), 0x2002, 7)))
    df = enip.parse(write_pcap(tmp_path / "w.pcap", [(5.0, w), (5.1, r)]))
    assert list(df.service) == ["Write Tag", "Write Tag"]
    assert df.iloc[0].value == pytest.approx(1.0) and df.iloc[0].sequence == 7
    assert df.iloc[1].tag == "PU4" and int(df.iloc[1].pair) == 0


def test_read_capture_counts_unanswered_polls_and_arp(tmp_path):
    items = poll(10.0, "10.0.1.1", ROUTER_MAC, "192.168.1.1", PLC4_MAC, 40000, 0x51, [("T3:1", 4.2)])
    items += poll(16.0, "10.0.1.1", ROUTER_MAC, "192.168.1.1", PLC4_MAC, 40001, 0x52, [], answered=False)
    items += [(16.5, tcp_frame(ROUTER_MAC, PLC4_MAC, "10.0.1.1", "192.168.1.1", 40001, 44818,
                               flags=0x02, seq=1000 + 40001))]       # the same SYN, sent again
    items += [(20.0, arp_frame(2, ATTACKER_MAC, "192.168.1.254", "192.168.1.1", PLC4_MAC))]
    cap = enip.read_capture(write_pcap(tmp_path / "p.pcap", items))
    conns = cap.connections.set_index("client_port")
    assert conns.loc[40000, "replies"] == 1 and conns.loc[40001, "replies"] == 0
    assert bool(conns.loc[40001, "syn"]) and not bool(conns.loc[40001, "synack"])
    assert len(cap.connections) == 2  # the retransmitted SYN stays one connection
    a = cap.arp.iloc[0]
    assert (a.op, a.sender_ip, a.sender_mac) == ("reply", "192.168.1.254", ATTACKER_MAC)


def test_parse_skips_a_retransmitted_segment(tmp_path):
    q = tcp_frame(SCADA_MAC, PLC4_MAC, "10.0.1.1", "192.168.1.1", 50000, 44818,
                  enip_msg(0x6F, 0x11, rr_data(read_tag("T3:1"))), seq=100)
    df = enip.parse(write_pcap(tmp_path / "r.pcap", [(1.0, q), (1.5, q)]))
    assert len(df) == 1


# ---------------------------------------------------------------- plant clock

def test_iteration_clock_rebuilds_hours_from_minutes_and_seconds():
    """The recorded scenarios keep only "mm:ss.f"; the hours come back from the rollovers and
    the local time zone (UTC+8 here) drops out against the capture's UTC clock."""
    w0 = 1652096892.8                                   # iteration 0, UTC
    wall = w0 + 4.4 * np.arange(1000)
    local = pd.to_datetime(wall + 8 * 3600, unit="s")
    stamps = pd.Series([f"{t.minute:02d}:{t.second + t.microsecond / 1e6:04.1f}" for t in local])
    got = DC.iteration_clock(stamps, first_packet=w0 + 0.3)
    assert np.abs(got - wall).max() < 0.06
    full = pd.Series([str(t) for t in pd.to_datetime(wall + 7 * 3600, unit="s")])
    assert np.abs(DC.iteration_clock(full, first_packet=w0 - 2.0) - wall).max() < 1e-3


# ---------------------------------------------------------------- truth from config.yaml

CONFIGS = {
    "anomaly_ctown_output_01": {"attacks": {"network_attacks": [
        {"name": "plc4attack", "offset": 7.0, "target": "PLC4", "type": "naive_mitm",
         "trigger": {"type": "time", "start": 1440, "end": 1812}}]}},
    "anomaly_ctown_output_03": {"attacks": {"device_attacks": [
        {"name": "plc3attack", "actuator": "PU4", "command": "closed",
         "trigger": {"type": "time", "start": 1440, "end": 1812}}]}},
    "anomaly_ctown_output_05": {"attacks": {"network_attacks": [
        {"name": "plc4attack", "direction": "source", "target": "PLC4", "type": "simple_dos",
         "trigger": {"type": "time", "start": 1500, "end": 1872}}]}},
    "anomaly_ctown_output_07": {"events": {"network_events": [
        {"name": "combined_nwk", "type": "network_delay_loss", "target": "PLC4", "loss_value": 10,
         "delay_value": 4000, "trigger": {"type": "time", "start": 1500, "end": 1872}}]}},
}


def test_scenario_truth_follows_the_configuration():
    t1 = DC.scenario_truth("anomaly_ctown_output_01", CONFIGS["anomaly_ctown_output_01"])
    assert (t1["kind"], t1["cause"], t1["target"], t1["injection"]) == ("attack", "attack", "PLC4", "network_mitm")
    assert t1["falsified_signals"] == ["T3"] and t1["level"] == "offset" and t1["extent"] == "zone"
    assert t1["attack_window"] == ["2030-01-06T00:00:00", "2030-01-07T07:00:00"]
    t3 = DC.scenario_truth("anomaly_ctown_output_03", CONFIGS["anomaly_ctown_output_03"])
    assert (t3["kind"], t3["target"], t3["level"], t3["injection"]) == ("attack", "PU4", "none", None)
    assert "PU4" in t3["assets"] and t3["falsified_signals"] == []
    t5 = DC.scenario_truth("anomaly_ctown_output_05", CONFIGS["anomaly_ctown_output_05"])
    assert t5["kind"] == "attack" and t5["attack_window"][0] == "2030-01-06T05:00:00"
    t7 = DC.scenario_truth("anomaly_ctown_output_07", CONFIGS["anomaly_ctown_output_07"])
    assert (t7["kind"], t7["cause"], t7["benign_type"], t7["target"]) == (
        "benign", "network_fault", "network_loss", "PLC4")
    assert t7["attack_window"] is None and t7["techniques"] == []
    with pytest.raises(ValueError, match="neither"):
        DC.scenario_truth("anomaly_ctown_output_99", {})


# ---------------------------------------------------------------- detectors

def _wire(rows):
    cols = ["id", "t", "capture", "kind", "plc", "src", "dst", "src_mac", "dst_mac"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_ip_mac_change_names_both_macs():
    t = lambda h: (P.EPOCH + pd.Timedelta(hours=h)).isoformat()
    rows = [(f"w:{h}", t(h), "plc", "read", "PLC4", "192.168.1.1", "10.0.1.1", PLC4_MAC, ROUTER_MAC)
            for h in (1, 2, 3)]
    rows += [(f"w:{h}", t(h), "plc", "read", "PLC4", "192.168.1.1", "10.0.1.1", PLC4_MAC, ATTACKER_MAC)
             for h in (4, 5)]
    alerts = DD.ip_mac_alerts(_wire(rows), "dh:dev:C-0000000000")
    assert len(alerts) == 1
    a = alerts[0]
    assert a.detector == "ip_mac_change" and a.layer == "network" and a.asset == "T3"
    assert ROUTER_MAC in a.detail and ATTACKER_MAC in a.detail and a.t_start == t(4)
    assert DD.ip_mac_alerts(_wire(rows[:3]), "dh:dev:C-0000000000") == []


def test_historian_wire_needs_two_hours_outside_gaps():
    hours = np.arange(10)
    hist = pd.DataFrame({"T3": np.full(10, 3.0)}, index=P.EPOCH + pd.to_timedelta(hours, unit="h"))
    vals = pd.DataFrame({"hour": hours, "plc": "PLC4", "tag": "T3", "value": 3.0})
    vals.loc[vals.hour.isin([5, 6]), "value"] = 4.0
    ds = "dh:dev:C-0000000000"
    alerts = DD.historian_wire_alerts(hist, vals, {}, ds)
    assert len(alerts) == 1 and alerts[0].detector == "historian_wire" and alerts[0].asset == "T3"
    assert f"{ds}:h005" in alerts[0].evidence
    assert DD.historian_wire_alerts(hist, vals, {"PLC4": {6}}, ds) == []


# ---------------------------------------------------------------- calibration

def test_calibration_takes_medians_and_measures_the_poll_period(tmp_path):
    base = tmp_path / P.NORMAL_DIR
    base.mkdir(parents=True)
    cols = [f"PLC{i}" for i in range(1, 10)] + ["scada"]
    loss = pd.DataFrame([[0.01] * 10, [0.03] * 10, [0.02] * 10], columns=cols)
    loss["PLC4"] = [0.5, 0.1, 0.3]
    loss.to_csv(base / "network_loss_data.csv", index=False)
    delay = pd.DataFrame([[4.0] * 10, [14.0] * 10, [9.0] * 10, [12.0] * 10], columns=cols)
    delay.to_csv(base / "network_delay_data.csv", index=False)
    bdir = base / "output" / f"batch_{calibrate.CAPTURE_BATCH}"
    bdir.mkdir(parents=True)
    w0 = 1671762929.0
    stamps = [str(pd.Timestamp(w0 + 4.0 * i, unit="s") + pd.Timedelta(hours=7)) for i in range(400)]
    pd.DataFrame({"iteration": range(400), "timestamp": stamps}).to_csv(bdir / "scada_values.csv", index=False)
    items, port, session = [], 30000, 1
    for k in range(200):                                    # one poll of each PLC every 6.0 s
        for i, plc in ((4, "PLC4"), (8, "PLC8")):
            lat = 0.020 + (0.004 if k % 2 else -0.004)      # replies 16 ms or 24 ms after the request
            frames = poll(w0 + 1.0 + 6.0 * k + 0.3 * i, "192.168.1.1", SCADA_MAC, P.PUBLIC_IP[plc],
                          ROUTER_MAC, port, session, [(f"T{i}:1", 1.0)])
            req_t = frames[4][0]
            frames[5] = (req_t + lat, frames[5][1])
            items += frames
            port, session = port + 1, session + 1
    write_pcap(bdir / "scada-eth0.pcap", sorted(items, key=lambda x: x[0]))

    out = tmp_path / "net_params.json"
    params = calibrate.run(tmp_path, out)
    saved = json.loads(out.read_text())
    assert set(saved) == {"poll_seconds", "loss", "delay_ms", "jitter_ms"}
    assert params.poll_seconds == saved["poll_seconds"] == 450   # 6.0 s of wall clock at 4.0 s per 300 s step
    assert saved["loss"]["PLC4"] == pytest.approx(0.003) and saved["loss"]["PLC1"] == pytest.approx(0.0002)
    assert saved["delay_ms"]["PLC1"] == pytest.approx(10.5) and set(saved["delay_ms"]) == set(cols)
    assert saved["jitter_ms"] == pytest.approx(5.9304, abs=0.01)    # 1.4826 times the 4 ms deviation
    detail = json.loads(out.with_name("net_params.detail.json").read_text())
    assert detail["wall_seconds_per_iteration"] == pytest.approx(4.0)
    assert detail["poll_wall_seconds"]["PLC8"] == pytest.approx(6.0)


# ---------------------------------------------------------------- archive fetch

MEMBERS = {
    "anomalies/config/data/anomaly_ctown_output_01/configuration/config.yaml": b"attacks: {}\n",
    "anomalies/config/data/anomaly_ctown_output_01/scada_values.csv": b"iteration,T3\n0,1.0\n" * 400,
    "anomalies/config/data/anomaly_ctown_output_01/PLC4-eth0.pcap": bytes(range(256)) * 300,
    "anomalies/config/ctown_map.inp": b"[JUNCTIONS]\n" * 50,
    f"{P.NORMAL_DIR}/network_loss_data.csv": b"PLC1\n0.01\n",
    f"{P.NORMAL_DIR}/network_delay_data.csv": b"PLC1\n4.0\n",
    f"{P.NORMAL_DIR}/output/configuration/map.inp": b"[CONTROLS]\n",
    f"{P.NORMAL_DIR}/demand_patterns/0.csv": b"0.5\n" * 100,
    f"{P.NORMAL_DIR}/output/batch_0/scada_values.csv": b"iteration\n0\n",
    f"{P.NORMAL_DIR}/output/batch_0/ground_truth.csv": b"iteration\n0\n",
    f"{P.NORMAL_DIR}/output/batch_0/scada-eth0.pcap": b"\xd4\xc3\xb2\xa1" + b"\0" * 2000,
    f"{P.NORMAL_DIR}/output/batch_0/r1-eth0.pcap": b"\0" * 5000,
    f"{P.NORMAL_DIR}/output/batch_51/scada_values.csv": b"iteration\n0\n",
}


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """A small archive in the layout of the Zenodo file, written with ZIP64 records like the
    8.1 GB original (the limit is lowered so the small file needs them)."""
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1000)
    path = tmp_path / "srv" / "ctown_dataset.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in MEMBERS.items():
            z.writestr(name, data)
    monkeypatch.undo()
    return path


class _ZipHandler(http.server.BaseHTTPRequestHandler):
    blob = b""
    ranges: list = []

    def do_GET(self):
        rng = self.headers.get("Range")
        _ZipHandler.ranges.append(rng)
        size = len(self.blob)
        start, end = 0, size - 1
        if rng:
            a, _, b = rng.split("=")[1].partition("-")
            start, end = (max(0, size - int(b)), size - 1) if a == "" else (int(a), int(b) if b else size - 1)
        body = self.blob[start:end + 1]
        self.send_response(206 if rng else 200)
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{start + len(body) - 1}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(archive):
    _ZipHandler.blob, _ZipHandler.ranges = archive.read_bytes(), []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ZipHandler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/ctown_dataset.zip"
    srv.shutdown()
    srv.server_close()


def test_fetch_resumes_checks_md5_and_extracts_only_the_needed_members(server, archive, tmp_path, monkeypatch):
    monkeypatch.setattr(DF, "pcap_batches", lambda: [0])
    blob = archive.read_bytes()
    root = tmp_path / "dhalsim"
    root.mkdir()
    (root / (DF.ARCHIVE + ".part")).write_bytes(blob[:3000])
    out = DF.fetch(root, url=server, size=len(blob), md5=hashlib.md5(blob).hexdigest(), log=lambda s: None)
    assert _ZipHandler.ranges[0] == "bytes=3000-"
    got = {p.relative_to(root).as_posix() for p in out}
    want = {n for n in MEMBERS if not n.endswith(("ctown_map.inp", "0.csv", "r1-eth0.pcap"))}
    assert got == want
    for n in want:
        assert (root / n).read_bytes() == MEMBERS[n]
    assert not (root / f"{P.NORMAL_DIR}/output/batch_0/r1-eth0.pcap").exists()
    # a second call finds the verified archive and the members and downloads nothing
    _ZipHandler.ranges = []
    DF.fetch(root, url=server, size=len(blob), md5=hashlib.md5(blob).hexdigest(), log=lambda s: None)
    assert _ZipHandler.ranges == []


def test_fetch_rejects_an_archive_with_the_wrong_md5(server, archive, tmp_path):
    root = tmp_path / "dhalsim"
    with pytest.raises(DF.DownloadError, match="MD5"):
        DF.fetch(root, url=server, size=archive.stat().st_size, md5="0" * 32, log=lambda s: None)
    assert not (root / DF.ARCHIVE).exists()


def test_members_and_single_files_come_by_range_request(server, archive, tmp_path):
    members = DF.remote_members(server)
    with zipfile.ZipFile(archive) as z:
        assert [m.name for m in members] == z.namelist()
    m = next(m for m in members if m.name.endswith("PLC4-eth0.pcap"))
    dest = DF.fetch_member(server, m, tmp_path / "one.pcap")
    assert dest.read_bytes() == MEMBERS[m.name]
    assert all(r is not None for r in _ZipHandler.ranges)          # never the whole archive
    assert sum(1 for r in _ZipHandler.ranges if r.startswith("bytes=-")) == 1


# ---------------------------------------------------------------- case builder

FIXTURE_SPLIT = {"dhalsim": {"dev": {"attacks": ["anomaly_ctown_output_01"], "no_attack": [],
                                     "normal_batches": [0, 1, 2, 3], "benign_windows": 1}},
                 "seed": 20261212}
SCENARIO_CONFIG = """attacks:
  network_attacks:
  - name: plc4attack
    offset: 7.0
    target: PLC4
    trigger:
      end: 1812
      start: 1440
      type: time
    type: naive_mitm
iterations: 2880
plcs:
""" + "".join(
    f"- name: {plc}\n  sensors: [{', '.join(spec['sensors'])}]\n"
    + (f"  actuators: [{', '.join(spec['actuators'])}]\n" if spec["actuators"] else "")
    for plc, spec in P.PLCS.items())


MAP_NORMAL = """[TITLE]
C-Town
[CONTROLS]
LINK          PU1 OPEN IF   NODE          T1            BELOW          4
LINK          PU8 OPEN IF   NODE          T5            BELOW          1.5
LINK          PU8 CLOSED IF NODE          T5            ABOVE          4.0
LINK          PU10 OPEN IF  NODE          T7            BELOW          1.5 ; a comment

[RULES]
"""
MAP_SCENARIO = MAP_NORMAL.replace("ABOVE          4.0", "ABOVE          4.5")


def test_zones_with_other_control_rules_are_found(tmp_path):
    (tmp_path / "normal.inp").write_text(MAP_NORMAL)
    (tmp_path / "scenario.inp").write_text(MAP_SCENARIO.replace("\n", "\r\n"))
    zones, diff = DC.differing_zones(tmp_path / "normal.inp", [tmp_path / "scenario.inp"])
    assert zones == ["T5"] and list(diff) == ["PU8"]
    assert DC.differing_zones(tmp_path / "normal.inp", [tmp_path / "normal.inp"]) == ([], {})
    assert DC.differing_zones(tmp_path / "missing.inp", [tmp_path / "scenario.inp"]) == ([], {})


ZONE_T5_TAGS = {"T5", "PU8", "PU8F", "J302", "J306"}


def _historian(seed: int, offset_window: tuple[int, int] | None = None) -> pd.DataFrame:
    """2,881 iterations of a smooth plant: the levels of T1 and T3 move, the other tags stay
    constant (constant tags are inputs only, which keeps the residual fit short)."""
    rng = np.random.default_rng(seed)
    it = np.arange(2881)
    df = pd.DataFrame({tag: np.full(len(it), 10.0 + k) for k, tag in enumerate(P.TAGS)}, index=it)
    for k in (1, 3):
        df[f"T{k}"] = 3 + 1.5 * np.sin(2 * np.pi * it / 288 + k) + rng.normal(0, 0.005, len(it))
    for s in P.STATES:
        df[s] = 1.0
    df.iloc[0] = 0.0
    if offset_window:
        a, b = offset_window
        df.loc[a + 1:b, "T3"] += 7.0
    return df


def _wall(i, w0=1652096892.8):
    return w0 + 4.2 * np.asarray(i)


def _plc_mac(plc: str) -> str:
    return f"aa:bb:cc:dd:02:{int(plc[3:]):02x}"


def _write_run(folder: Path, hist: pd.DataFrame, local_hours: int, full_stamps: bool,
               attack_window: tuple[int, int] | None = None, pcaps: bool = True,
               true_hist: pd.DataFrame | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    wall = _wall(hist.index.values)
    local = pd.to_datetime(wall + local_hours * 3600, unit="s")
    stamps = ([str(t) for t in local] if full_stamps else
              [f"{t.minute:02d}:{t.second + t.microsecond / 1e6:04.1f}" for t in local])
    out = hist.copy()
    out.insert(0, "timestamp", stamps)
    out.insert(0, "iteration", hist.index.values)
    if attack_window:
        out["ATTACK"] = ((hist.index >= attack_window[0]) & (hist.index <= attack_window[1])).astype(int)
    out.to_csv(folder / "scada_values.csv", index=False)
    if not pcaps:
        return
    true_hist = hist if true_hist is None else true_hist
    plc_items = {plc: [] for plc in P.PLCS}
    scada_items = [(_wall(0) + 0.2, arp_frame(1, SCADA_MAC, "192.168.1.1", "192.168.1.254", "ff:ff:ff:ff:ff:ff"))]
    plc_items["PLC4"].append((_wall(0) + 0.3, arp_frame(2, ROUTER_MAC, "192.168.1.254", "192.168.1.1", PLC4_MAC)))
    port, session = 41000, 0x100
    for h in range(1, 240):
        it = 12 * h
        t = float(_wall(it)) - 1.5
        for plc, tag in (("PLC2", "T1"), ("PLC4", "T3"), ("PLC7", "T5"), ("PLC5", "J306"), ("PLC5", "PU10F")):
            mitm = attack_window is not None and plc == "PLC4" and attack_window[0] < it <= attack_window[1]
            if attack_window is not None and plc == "PLC4" and it == 12 * (attack_window[0] // 12 + 1):
                plc_items["PLC4"].append((t - 5, arp_frame(2, ATTACKER_MAC, "192.168.1.254", "192.168.1.1", PLC4_MAC)))
            scada_items += poll(t, "192.168.1.1", SCADA_MAC, P.PUBLIC_IP[plc], ROUTER_MAC, port, session,
                                [(f"{tag}:1", float(hist.loc[it, tag]))])
            plc_items[plc] += poll(t + 0.0005, "10.0.1.1", ATTACKER_MAC if mitm else ROUTER_MAC,
                                   "192.168.1.1", _plc_mac(plc), port, session,
                                   [(f"{tag}:1", float(true_hist.loc[it, tag]))])
            port, session = port + 1, session + 1
    write_pcap(folder / "scada-eth0.pcap", sorted(scada_items, key=lambda x: x[0]))
    for plc, items in plc_items.items():
        write_pcap(folder / f"{plc}-eth0.pcap", sorted(items, key=lambda x: x[0]))


@pytest.fixture(scope="module")
def dh_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dhalsim")
    scen = root / P.ANOMALY_DIR / "anomaly_ctown_output_01"
    (scen / "configuration").mkdir(parents=True)
    (scen / "configuration" / "config.yaml").write_text(SCENARIO_CONFIG)
    (scen / "configuration" / "map.inp").write_text(MAP_SCENARIO)
    normal_cfg = root / P.NORMAL_DIR / "output" / "configuration"
    normal_cfg.mkdir(parents=True)
    (normal_cfg / "map.inp").write_text(MAP_NORMAL)
    true = _historian(1)
    _write_run(scen, _historian(1, (1440, 1812)), 8, False, (1440, 1812), true_hist=true)
    gt = pd.DataFrame({"iteration": true.index, "T3_LEVEL": true["T3"].values})
    gt.to_csv(scen / "ground_truth.csv", index=False)
    plan = DC.plan("dev", FIXTURE_SPLIT["dhalsim"]["dev"], FIXTURE_SPLIT["seed"])
    for b in FIXTURE_SPLIT["dhalsim"]["dev"]["normal_batches"]:
        _write_run(root / P.NORMAL_DIR / "output" / f"batch_{b}", _historian(10 + b), 7, True,
                   pcaps=b in plan["windows"])
    return root


def _build(root: Path, out: Path, monkeypatch) -> dict:
    monkeypatch.setattr(S, "load_split", lambda *a, **k: FIXTURE_SPLIT)
    return DC.build("dev", root, out, log=lambda s: None)


def test_build_writes_a_label_free_case_set(dh_root, tmp_path, monkeypatch):
    out = tmp_path / "cases"
    summary = _build(dh_root, out, monkeypatch)
    assert summary["cases"] == 2
    for name in ("evidence.sqlite", "cases.jsonl", "truth.jsonl", "manifest.json"):
        assert (out / name).exists(), name
    cases = [json.loads(x) for x in (out / "cases.jsonl").read_text().splitlines()]
    truth = {t["case_id"]: t for t in map(json.loads, (out / "truth.jsonl").read_text().splitlines())}
    assert [c["case_id"] for c in cases] == list(truth)
    for c in cases:
        assert (out / "captures" / c["case_id"] / "plc.pcap").exists()
        assert (out / "captures" / c["case_id"] / "scada.pcap").exists()
        assert c["dataset"] == f"dh:dev:{c['case_id']}" and c["wire_dataset"] == f"dhw:dev:{c['case_id']}"
    attack = next(c for c in cases if truth[c["case_id"]]["kind"] == "attack")
    normal = next(c for c in cases if truth[c["case_id"]]["kind"] == "benign")
    ta = truth[attack["case_id"]]
    assert ta["attack_window"] == attack["window"] == ["2030-01-06T00:00:00", "2030-01-07T07:00:00"]
    assert (ta["injection"], ta["falsified_signals"], ta["target"]) == ("network_mitm", ["T3"], "PLC4")
    assert truth[normal["case_id"]]["cause"] == "none" and normal["window"] in (
        ["2030-01-06T00:00:00", "2030-01-07T07:00:00"], ["2030-01-06T05:00:00", "2030-01-07T12:00:00"])

    store = EvidenceStore(out / "evidence.sqlite")
    # the MITM leaves the historian off the PLC-side wire and a second MAC at PLC4
    assert attack["entry_full"]["type"] == "incident" and ta["detected_full"] is True
    inc = store.get_incident(attack["entry_full"]["incident_id"])
    assert "network" in inc["layers"]
    assert {"historian_wire", "ip_mac_change"} <= {a["detector"] for a in inc["alerts"]}
    assert normal["entry_full"]["type"] == "tip" and "Operator ticket" in normal["entry_full"]["text"]

    # zone T5 runs other control rules in the scenario's network file, so it stays out
    assert summary["excluded_tags"] == sorted(ZONE_T5_TAGS, key=P.TAGS.index)
    kept = set(P.TAGS) - ZONE_T5_TAGS
    hist = store.records_between(attack["dataset"], "2030-01-01", "2030-01-11", limit=1000)
    assert len(hist) == 240 and set(hist[0]) == {"id", "t"} | kept
    assert hist[0]["id"] == f"{attack['dataset']}:h000"
    base = store.records_between("dh:baseline", "2030-01-01", "2030-01-02", limit=10)
    assert set(base[0]) == {"id", "t"} | kept
    wire = store.records_between(attack["wire_dataset"], "2030-01-01", "2030-01-11", limit=100000)
    caps = {r["capture"] for r in wire}
    assert caps == {"plc", "scada"} and {r["kind"] for r in wire} >= {"read", "arp"}
    assert not {r["tag"] for r in wire} & ZONE_T5_TAGS and "PLC7" not in {r["plc"] for r in wire}
    assert {("plc", "PU10F"), ("scada", "PU10F")} <= {(r["capture"], r["tag"]) for r in wire}
    w = next(r for r in wire if r["capture"] == "plc" and r["tag"] == "T3" and r["t"] == "2030-01-06T12:00:00")
    assert w["dst_mac"] == ATTACKER_MAC and w["plc"] == "PLC4"
    assert store.records_between("dh:baseline", "2030-01-01", "2030-01-02", limit=1000)
    assert {r["id"].split(":")[2] for r in store.records_between("dh:baseline", "2030-01-01", "2030-01-11", limit=10000)} == {"w00", "w01", "w02"}

    texts = [r[0] for r in store.db.execute("SELECT id FROM records")]
    texts += [r[0] for r in store.db.execute("SELECT payload FROM records")]
    texts += [r[0] for r in store.db.execute("SELECT DISTINCT dataset FROM records")]
    texts += [r[0] for r in store.db.execute("SELECT payload FROM alerts")]
    texts += [r[0] for r in store.db.execute("SELECT payload FROM incidents")]
    texts += (out / "cases.jsonl").read_text().splitlines()
    assert S.scan_for_labels(texts) == []
    assert not any("ATTACK" in t or "anomaly_ctown" in t or "batch_" in t for t in texts)


def test_build_twice_gives_identical_files(dh_root, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    _build(dh_root, a, monkeypatch)
    _build(dh_root, b, monkeypatch)
    for rel in ("cases.jsonl", "truth.jsonl"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes()
    pa = sorted(p.relative_to(a) for p in (a / "captures").rglob("*.pcap"))
    assert pa and pa == sorted(p.relative_to(b) for p in (b / "captures").rglob("*.pcap"))
    assert all((a / p).read_bytes() == (b / p).read_bytes() for p in pa)
    # the captures in the case set carry plant time, never the wall clock of the emulation
    first = next(iter(enip.frames(a / pa[0])))[1]
    assert pd.Timestamp("2030-01-01") <= pd.Timestamp(first, unit="s") < pd.Timestamp("2030-01-12")


def test_build_limit_keeps_the_first_cases(dh_root, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "load_split", lambda *a, **k: FIXTURE_SPLIT)
    s = DC.build("dev", dh_root, tmp_path / "one", limit=1, log=lambda s: None)
    assert s["cases"] == 1
    lines = (tmp_path / "one" / "truth.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["kind"] == "attack"


def test_the_archive_check_and_the_extraction_report_progress(tmp_path, monkeypatch):
    import zipfile

    from lynceus import fetch as FT
    from lynceus.dhalsim import fetch as DF
    ticks = iter(range(0, 10_000, 31))
    monkeypatch.setattr(FT, "_clock", lambda: next(ticks))
    monkeypatch.setattr(DF, "CHUNK", 4)
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"0123456789ab")
    lines = []
    assert DF.md5_of(blob, log=lines.append) == hashlib.md5(b"0123456789ab").hexdigest()
    assert lines and all(line.startswith("blob.bin: checking the MD5,") for line in lines)

    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("x/one.csv", "x/two.csv"):
            z.writestr(name, "1,2\n")
    lines = []
    with zipfile.ZipFile(archive) as z:
        out = DF.extract(z, z.infolist(), tmp_path / "root", log=lines.append)
    assert [p.name for p in out] == ["one.csv", "two.csv"]
    assert lines == ["extracting: 1 of 2 members", "extracting: 2 of 2 members"]
