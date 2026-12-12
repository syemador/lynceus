"""Render one case week of the modeled C-Town control network into two packet captures.

Topology. One switched Ethernet segment joins the SCADA server, the engineering workstation, the
nine PLCs and, in some cases, an adversary-in-the-middle host (addresses in `registers`). Two
capture points observe it. `plc.pcap` merges taps at the PLC end of every PLC link: it holds each
frame a PLC sends, at the moment the frame leaves the PLC, and each frame a host other than a PLC
sends to a PLC, at the moment it arrives. A frame between two PLCs appears once, at the sender's
tap. `scada.pcap` is a tap on the SCADA server's link and holds every frame the server sends or
receives.

Polling. Every `poll_seconds` the SCADA server reads each PLC's register block with one Read
Holding Registers request over a persistent TCP connection. PLC i is polled 10 + 50 (i - 1)
milliseconds after the round starts (less for poll periods under 5 s), so the polls do not
collide. A PLC answers 1 to 2 ms after the request arrives, with the values it holds at the
round's nominal time: the hourly readings of the view interpolated linearly between hours, with
pump and valve states held from the last hour. A poll on the hour therefore carries the hourly
reading itself. The PLC side answers from `wire_plc`; the SCADA side receives the same reply,
unless an adversary-in-the-middle host rewrites it from `wire_scada`.

Peer writes. Two seconds into each round (a quarter period for short periods) every measuring
PLC writes its tank level into the receiving PLC's register with Write Multiple Registers, as the
`receives` map of plant.PLCS lists it, 20 ms apart. The level comes from `wire_plc`.

Loss and delay. Each frame of a SCADA poll that crosses a PLC link is dropped with that link's
loss probability. A dropped request never reaches the PLC capture, and a dropped reply leaves the
PLC capture but never reaches the SCADA capture. Neither side retransmits, so a dropped frame is a
lost poll. Peer writes, workstation writes and ARP frames are never dropped, because the
simulated control loop assumes they arrive. Every frame crossing a PLC link takes the link's
one-way delay plus normal jitter, never less than 0.1 ms.

Attack artifacts.
  thresholds    when the window opens the engineering workstation writes the attack's switching
                levels (the levels `sim.py` applies) into the actuator's setpoint registers with
                Write Multiple Registers, and when the window closes it writes the original
                levels back. Each write arrives one link delay later, inside the hour it starts
                and before that round's polls, so the first poll after it shows its effect.
  force_on, force_off
                at the same moments the workstation writes the actuator's command register with
                Write Single Register: 1 run or 2 stop, then 0 automatic.
  spoof_low, spoof_high
                inside the window the adversary-in-the-middle host relays every level write from
                the measuring PLC to the receiving PLC from its own MAC address, with the level
                replaced by one below the switch-on level of every actuator the receiving PLC
                switches on that tank (spoof_low: the lowest switch-on level minus 0.5 m, at least
                0.1 m) or above every switch-off level (spoof_high: the highest plus 0.2 m).
                The original write still leaves the measuring PLC, addressed to the host's MAC.
  network_mitm concealment
                inside the window the host relays every SCADA poll of the covered PLCs (the owners
                of the replayed readings) to the PLC, takes the PLC's reply and answers the SCADA
                server from its own MAC address with the values of `wire_scada`. A reply that the
                PLC link drops never reaches the host, so the SCADA server sees a lost poll.
  For either relay the host poisons the ARP caches on both sides: half a minute before the
  window opens (half a period for short periods) and every hour inside it, it sends each victim
  an ARP reply that binds the other side's IP address to the host's MAC address, and when the
  window closes it sends replies that restore the original bindings. Without a relay no ARP
  frames cross the segment, because the hosts keep long-lived ARP entries.

Benign network loss raises the loss of the target PLC's link to the event's value inside the
window. No other benign event touches the network: a tripped pump, for one, stops without a
write on the wire.

Randomness. Every draw comes from `numpy.random.default_rng([seed, stream, index])`, one stream
per kind of traffic and one index per link, so the variants of an action, which share the case
seed, see the same losses and delays on the same polls.

Frames are Ethernet II, IPv4 and TCP with PSH and ACK set, one Modbus/TCP application data unit
each, with valid IPv4 and TCP checksums and padding to the 60-byte Ethernet minimum. TCP sequence
numbers advance with every segment a host sends. The captures hold no handshakes and no bare
acknowledgments.
"""
from __future__ import annotations

import socket
import struct
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES
from ..network import INP, _sections
from ..redteam.plant import PLCS
from .params import NetParams
from .registers import (BLOCKS, COMMAND, COMMANDS, HOSTS, PEER_WRITES, PLC_NAMES, SETPOINTS,
                        UNIT, encode, encode_array, scale_of)
from .views import covered_plcs

PORT = 502
SCADA_PORT0, PEER_PORT0, EWS_PORT0 = 50000, 51000, 52000
PROC_US = (1000, 2000)
RELAY_US = 400
SCADA_LINK_US = 100
ARP_LEAD_S = 30
SPOOF_LOW_MARGIN, SPOOF_HIGH_MARGIN, SPOOF_FLOOR = 0.5, 0.2, 0.1
DRAIN_LEVELS = (0.3, 0.8)

_IP4 = {name: socket.inet_aton(ip) for name, (ip, _) in HOSTS.items()}
_MAC = {name: bytes.fromhex(mac.replace(":", "")) for name, (_, mac) in HOSTS.items()}
_TCPH = struct.Struct("!HHIIBBHHH")
_IPH = struct.Struct("!BBHHHBBH4s4s")


@lru_cache(maxsize=1)
def max_levels() -> dict[str, float]:
    """Tank overflow levels from CTOWN.INP [TANKS]."""
    return {r[0]: float(r[4]) for r in _sections(INP.read_text())["TANKS"]}


def _csum(data: bytes) -> int:
    """Internet checksum: the ones' complement of the ones' complement sum of 16-bit words. That
    sum equals the data read as one big-endian integer modulo 0xFFFF, because 0x10000 leaves
    remainder 1, with 0xFFFF standing for a nonzero multiple of 0xFFFF."""
    if len(data) & 1:
        data += b"\0"
    n = int.from_bytes(data, "big")
    return ~(n % 0xFFFF or (0xFFFF if n else 0)) & 0xFFFF


def _tcp_frame(smac, dmac, sip, dip, sport, dport, seq, ack, payload, ipid) -> bytes:
    tcp_len = 20 + len(payload)
    hdr = _TCPH.pack(sport, dport, seq, ack, 0x50, 0x18, 65535, 0, 0)
    c = _csum(sip + dip + struct.pack("!BBH", 0, 6, tcp_len) + hdr + payload)
    hdr = hdr[:16] + struct.pack("!H", c) + hdr[18:]
    iph = _IPH.pack(0x45, 0, 20 + tcp_len, ipid, 0x4000, 64, 6, 0, sip, dip)
    iph = iph[:10] + struct.pack("!H", _csum(iph)) + iph[12:]
    frame = dmac + smac + b"\x08\x00" + iph + hdr + payload
    return frame if len(frame) >= 60 else frame + bytes(60 - len(frame))


def _arp_frame(eth_src, eth_dst, hwsrc, psrc, hwdst, pdst) -> bytes:
    frame = (eth_dst + eth_src + b"\x08\x06" + struct.pack("!HHBBH", 1, 0x0800, 6, 4, 2)
             + hwsrc + psrc + hwdst + pdst)
    return frame + bytes(60 - len(frame))


def _read_req(tid, start, count) -> bytes:
    return struct.pack("!HHHBBHH", tid, 0, 6, UNIT, 3, start, count)


def _read_rsp(tid, regs) -> bytes:
    n = len(regs)
    return struct.pack(f"!HHHBBB{n}H", tid, 0, 3 + 2 * n, UNIT, 3, 2 * n, *regs)


def _write_multi(tid, address, regs) -> bytes:
    n = len(regs)
    return struct.pack(f"!HHHBBHHB{n}H", tid, 0, 7 + 2 * n, UNIT, 16, address, n, 2 * n, *regs)


def _write_multi_rsp(tid, address, n) -> bytes:
    return struct.pack("!HHHBBHH", tid, 0, 6, UNIT, 16, address, n)


def _write_single(tid, address, value) -> bytes:
    return struct.pack("!HHHBBHH", tid, 0, 6, UNIT, 6, address, value)


class _Capture:
    def __init__(self):
        self.frames: list[tuple[int, int, bytes]] = []

    def add(self, t_us: int, frame: bytes):
        self.frames.append((int(t_us), len(self.frames), frame))

    def write(self, path: Path, epoch_us: int) -> Path:
        self.frames.sort(key=lambda f: (f[0], f[1]))
        out = bytearray(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        rec = struct.Struct("<IIII")
        for t, _, frame in self.frames:
            ts = epoch_us + t
            out += rec.pack(ts // 1_000_000, ts % 1_000_000, len(frame), len(frame))
            out += frame
        path.write_bytes(bytes(out))
        return path


class _Conn:
    """A persistent Modbus/TCP connection: client port, sequence numbers and IP IDs."""

    def __init__(self, client: str, server: str, port: int):
        self.client, self.server, self.port = client, server, port
        isn = zlib.crc32(f"{client}>{server}:{port}".encode())
        self.seq = {client: isn, server: (isn * 7 + 12345) & 0xFFFFFFFF}
        self.ipid = {client: isn & 0xFFFF, server: (isn >> 16) & 0xFFFF}

    def frame(self, sender: str, eth_src: bytes, eth_dst: bytes, payload: bytes) -> bytes:
        receiver = self.server if sender == self.client else self.client
        sport, dport = (self.port, PORT) if sender == self.client else (PORT, self.port)
        return _tcp_frame(eth_src, eth_dst, _IP4[sender], _IP4[receiver], sport, dport,
                          self.seq[sender], self.seq[receiver], payload, self.ipid[sender])

    def advance(self, sender: str, n: int):
        self.seq[sender] = (self.seq[sender] + n) & 0xFFFFFFFF
        self.ipid[sender] = (self.ipid[sender] + 1) & 0xFFFF


def _poll_raw(view: pd.DataFrame, tags: list[str], k: int, poll: int) -> list[list[int]]:
    """Register words of the tags at every nominal poll time (linear between hours, states held)."""
    n = len(view)
    t_s = np.arange(k, dtype=np.int64) * poll
    i = t_s // 3600
    frac = (t_s % 3600) / 3600.0
    j = np.minimum(i + 1, n - 1)
    cols = []
    for tag in tags:
        v = view[tag].to_numpy(dtype=float)
        val = v[i] if tag.startswith("S_") else v[i] + frac * (v[j] - v[i])
        cols.append(encode_array(val, scale_of(tag)))
    return np.stack(cols, axis=1).tolist()


def _delays(params: NetParams, plc: str, z: np.ndarray) -> np.ndarray:
    return np.maximum(100, np.rint((params.delay_ms[plc] + params.jitter_ms * z) * 1000)).astype(
        np.int64)


def spoof_level(attack: dict) -> float:
    """The level the relay writes in place of the measured one (module doc)."""
    level = f"L_{attack['zone']}"
    rules = [CONTROL_RULES[a] for a in PLCS[attack["plc"]]["controls"]
             if CONTROL_RULES.get(a, ("",))[0] == level]
    if attack["kind"] == "spoof_low":
        return round(max(SPOOF_FLOOR, min(lo for _, lo, _ in rules) - SPOOF_LOW_MARGIN), 2)
    return round(max(hi for _, _, hi in rules) + SPOOF_HIGH_MARGIN, 2)


def _offsets(poll: int) -> tuple[int, int, int, int]:
    """Microsecond offsets: first poll, step between PLCs, first peer write, step between writes."""
    period = poll * 1_000_000
    return (min(10_000, period // 200), min(50_000, period // 100), min(2_000_000, period // 4),
            min(20_000, period // 200))


def render_case(views: dict, spec, attack: dict | None, benign: dict | None, params: NetParams,
                out_dir: Path, seed: int) -> dict[str, Path]:
    """Write `plc.pcap` and `scada.pcap` of one case week into out_dir (module doc)."""
    plc_view, scada_view = views["wire_plc"], views["wire_scada"]
    hours, poll = len(plc_view), params.poll_seconds
    k_polls = hours * 3600 // poll
    epoch_us = int(pd.Timestamp(plc_view.index[0]).value // 1000)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plc_cap, scada_cap = _Capture(), _Capture()
    win = (attack["t0"] * 3600, attack["t1"] * 3600) if attack else None
    relay = set()
    if attack and getattr(spec, "injection", None) == "network_mitm":
        relay = set(covered_plcs(attack["zone"], spec.level))
    burst = None
    if benign and benign["type"] == "network_loss":
        burst = (benign["target"], benign["t0"] * 3600, benign["t1"] * 3600, benign["loss"])
    first, step, peer0, peer_step = _offsets(poll)

    # SCADA polls
    for pi, plc in enumerate(PLC_NAMES):
        tags = BLOCKS[plc]
        raw_plc = _poll_raw(plc_view, tags, k_polls, poll)
        raw_scada = _poll_raw(scada_view, tags, k_polls, poll) if plc in relay else raw_plc
        rng = np.random.default_rng([seed, 1, pi])
        u = rng.random((k_polls, 2))
        d = _delays(params, plc, rng.standard_normal((k_polls, 2)))
        proc = rng.integers(PROC_US[0], PROC_US[1], k_polls)
        conn = _Conn("SCADA", plc, SCADA_PORT0 + pi + 1)
        for k in range(k_polls):
            t_nom = k * poll
            loss = burst[3] if burst and burst[0] == plc and burst[1] <= t_nom < burst[2] \
                else params.loss[plc]
            req_lost = u[k, 0] < loss
            rsp_lost = not req_lost and u[k, 1] < loss
            mitm = plc in relay and win[0] <= t_nom < win[1]
            t_send = t_nom * 1_000_000 + first + pi * step
            tid = (k + 1) & 0xFFFF
            req = _read_req(tid, 0, len(tags))
            scada_cap.add(t_send, conn.frame("SCADA", _MAC["SCADA"],
                                             _MAC["MITM"] if mitm else _MAC[plc], req))
            t_arr = t_send + int(d[k, 0]) + (RELAY_US if mitm else 0)
            if not req_lost:
                plc_cap.add(t_arr, conn.frame("SCADA", _MAC["MITM"] if mitm else _MAC["SCADA"],
                                              _MAC[plc], req))
            conn.advance("SCADA", len(req))
            if req_lost:
                continue
            rsp = _read_rsp(tid, raw_plc[k])
            t_rsp = t_arr + int(proc[k])
            plc_cap.add(t_rsp, conn.frame(plc, _MAC[plc], _MAC["MITM"] if mitm else _MAC["SCADA"],
                                          rsp))
            if not rsp_lost:
                if mitm:
                    scada_cap.add(t_rsp + int(d[k, 1]) + RELAY_US,
                                  conn.frame(plc, _MAC["MITM"], _MAC["SCADA"],
                                             _read_rsp(tid, raw_scada[k])))
                else:
                    scada_cap.add(t_rsp + int(d[k, 1]),
                                  conn.frame(plc, _MAC[plc], _MAC["SCADA"], rsp))
            conn.advance(plc, len(rsp))

    # level writes between PLCs, and the relayed copies of a spoofed level
    spoofed = None
    if attack and attack["kind"].startswith("spoof"):
        spoofed = (attack["plc"], f"L_{attack['zone']}", encode(spoof_level(attack), 100.0))
    for j, (src, dst, tag, address) in enumerate(PEER_WRITES):
        raw = _poll_raw(plc_view, [tag], k_polls, poll)
        rng = np.random.default_rng([seed, 2, j])
        z = rng.standard_normal((k_polls, 2))
        d_src, d_dst = _delays(params, src, z[:, 0]), _delays(params, dst, z[:, 1])
        proc = rng.integers(PROC_US[0], PROC_US[1], k_polls)
        conn = _Conn(src, dst, PEER_PORT0 + j + 1)
        relayed = spoofed is not None and spoofed[0] == dst and spoofed[1] == tag
        for k in range(k_polls):
            t_nom = k * poll
            t_w = t_nom * 1_000_000 + peer0 + j * peer_step
            tid = (k + 1) & 0xFFFF
            req = _write_multi(tid, address, raw[k])
            rsp = _write_multi_rsp(tid, address, 1)
            hop = int(d_src[k]) + int(d_dst[k])
            if relayed and win[0] <= t_nom < win[1]:
                plc_cap.add(t_w, conn.frame(src, _MAC[src], _MAC["MITM"], req))
                t_in = t_w + hop + RELAY_US
                plc_cap.add(t_in, conn.frame(src, _MAC["MITM"], _MAC[dst],
                                             _write_multi(tid, address, [spoofed[2]])))
                conn.advance(src, len(req))
                t_out = t_in + int(proc[k])
                plc_cap.add(t_out, conn.frame(dst, _MAC[dst], _MAC["MITM"], rsp))
                plc_cap.add(t_out + hop + RELAY_US, conn.frame(dst, _MAC["MITM"], _MAC[src], rsp))
            else:
                plc_cap.add(t_w, conn.frame(src, _MAC[src], _MAC[dst], req))
                conn.advance(src, len(req))
                plc_cap.add(t_w + hop + int(proc[k]), conn.frame(dst, _MAC[dst], _MAC[src], rsp))
            conn.advance(dst, len(rsp))

    # writes from the engineering workstation
    if attack and attack["kind"] in ("thresholds", "force_on", "force_off"):
        rng = np.random.default_rng([seed, 4])
        conns: dict[str, _Conn] = {}
        for act in attack["actuators"]:
            plc = (SETPOINTS[act] if attack["kind"] == "thresholds" else COMMANDS[act])[0]
            conn = conns.setdefault(plc, _Conn("EWS", plc, EWS_PORT0 + PLC_NAMES.index(plc) + 1))
            for phase, when in (("attack", attack["t0"]), ("restore", attack["t1"])):
                tid = 1 if phase == "attack" else 2
                if attack["kind"] == "thresholds":
                    _, on_addr, _ = SETPOINTS[act]
                    if phase == "restore":
                        levels = CONTROL_RULES[act][1:]
                    elif attack["intent"] == "drain":
                        levels = DRAIN_LEVELS
                    else:
                        top = max_levels()[CONTROL_RULES[act][0][2:]]
                        levels = (top - 0.05, top + 5)
                    req = _write_multi(tid, on_addr, [encode(v, 100.0) for v in levels])
                    rsp = _write_multi_rsp(tid, on_addr, 2)
                else:
                    value = COMMAND["auto"] if phase == "restore" else \
                        COMMAND["run" if attack["kind"] == "force_on" else "stop"]
                    req = rsp = _write_single(tid, COMMANDS[act][1], value)
                d = _delays(params, plc, rng.standard_normal(1))
                t_in = when * 3600 * 1_000_000 + int(d[0])
                plc_cap.add(t_in, conn.frame("EWS", _MAC["EWS"], _MAC[plc], req))
                conn.advance("EWS", len(req))
                plc_cap.add(t_in + int(rng.integers(*PROC_US)), conn.frame(plc, _MAC[plc],
                                                                           _MAC["EWS"], rsp))
                conn.advance(plc, len(rsp))

    # ARP poisoning around a relay
    pairs = set()
    for plc in relay:
        pairs |= {("SCADA", plc), (plc, "SCADA")}
    if spoofed is not None:
        src = next(s for s, r, t, _ in PEER_WRITES if r == spoofed[0] and t == spoofed[1])
        pairs |= {(src, spoofed[0]), (spoofed[0], src)}
    if pairs:
        lead = min(ARP_LEAD_S * 1_000_000, poll * 500_000)
        t_open, t_close = win[0] * 1_000_000 - lead, win[1] * 1_000_000
        times = list(range(t_open, t_close, 3600 * 1_000_000))
        for victim, host in sorted(pairs):
            cap = scada_cap if victim == "SCADA" else plc_cap
            hop = SCADA_LINK_US if victim == "SCADA" else int(params.delay_ms[victim] * 1000)
            for t in times:
                cap.add(t + hop, _arp_frame(_MAC["MITM"], _MAC[victim], _MAC["MITM"], _IP4[host],
                                            _MAC[victim], _IP4[victim]))
            cap.add(t_close + hop, _arp_frame(_MAC["MITM"], _MAC[victim], _MAC[host], _IP4[host],
                                              _MAC[victim], _IP4[victim]))

    return {"plc": plc_cap.write(out_dir / "plc.pcap", epoch_us),
            "scada": scada_cap.write(out_dir / "scada.pcap", epoch_us)}
