"""Network-layer detection on Modbus/TCP packet captures.

`parse_pcap` turns a capture into one record per Modbus/TCP application data unit and one record
per ARP frame. Each record keeps the Ethernet source and destination MAC addresses (None when the
capture holds bare IP packets). A reply is paired with its request by the TCP connection (client
and server address and port) and the transaction identifier, so a reply to Read Coils, Read
Discrete Inputs, Read Holding Registers or Read Input Registers (codes 1 to 4) carries the start
address and the quantity of its request, the decoded values in `registers`, and the request time
in `req_time` (seconds) and `req_time_us` (whole microseconds since the epoch, as `time_us` gives
the record's own frame time). A request that receives a reply in the same capture has `paired`
set, and `frame` holds the frame's index in the capture. A write
request carries its values in `registers` as well: one for Write Single Register (code 6), the
written block for Write Multiple Registers (code 16). For requests, `address` and `value` keep
their earlier meaning: the first two 16-bit fields of the request.

ARP records carry the sender's protocol and hardware addresses in `src` and `src_mac`, the
target's in `dst` and `dst_mac`, and the operation (1 request, 2 reply) in `arp_op`.

The reader handles classic pcap files (either byte order, microsecond or nanosecond time stamps)
itself and reads pcapng through scapy; link types Ethernet, raw IPv4 and Linux cooked capture
are understood.

`Baseline` learns, from attack-free traffic, which hosts act as masters, which master/slave pairs
exist, which function codes each pair uses and the normal request rate. `detect` flags:

  unknown_master     a host that never sent requests in the baseline sends one
  new_pair           a known master talks to a slave it never addressed
  unusual_function   a function code outside the pair's baseline set
                     (writes, diagnostics 0x08, device identification 0x2B, ...)
  write_burst / rate_burst
                     request rate above the baseline maximum by a set factor
  exception_storm    many exception responses (function code + 0x80): scanning
"""
from __future__ import annotations

import socket
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..schema import Alert

WRITE_FCS = {5, 6, 15, 16, 22, 23}
FC_NAMES = {1: "Read Coils", 2: "Read Discrete Inputs", 3: "Read Holding Registers",
            4: "Read Input Registers", 5: "Write Single Coil", 6: "Write Single Register",
            8: "Diagnostics", 15: "Write Multiple Coils", 16: "Write Multiple Registers",
            17: "Report Server ID", 22: "Mask Write Register",
            23: "Read/Write Multiple Registers", 43: "Encapsulated Interface Transport"}
RECORD_COLUMNS = ["id", "frame", "time", "time_us", "src", "dst", "src_mac", "dst_mac", "sport",
                  "dport", "kind", "is_request", "unit", "function", "exception", "tid",
                  "address", "value", "count", "registers", "paired", "req_time", "req_time_us",
                  "arp_op"]
_PCAP_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", False), b"\x4d\x3c\xb2\xa1": ("<", True),
               b"\xa1\xb2\xc3\xd4": (">", False), b"\xa1\xb2\x3c\x4d": (">", True)}
_RAW_IP = {12, 14, 101, 228}
_ETH, _SLL = 1, 113


def _frames(path: Path):
    """Yield (frame index, time in microseconds, link type, frame bytes)."""
    data = path.read_bytes()
    fmt = _PCAP_MAGIC.get(data[:4])
    if fmt is None:  # pcapng and other formats: let scapy read the blocks
        from scapy.utils import RawPcapReader
        with RawPcapReader(str(path)) as reader:
            for i, (pkt, meta) in enumerate(reader):
                if hasattr(meta, "tsresol"):
                    us = ((meta.tshigh << 32) | meta.tslow) * 1_000_000 // meta.tsresol
                    yield i, us, meta.linktype, bytes(pkt)
                else:
                    yield i, meta.sec * 1_000_000 + meta.usec, reader.linktype, bytes(pkt)
        return
    endian, nano = fmt
    linktype = struct.unpack_from(endian + "I", data, 20)[0] & 0x0FFFFFFF
    rec = struct.Struct(endian + "IIII")
    off, i, n = 24, 0, len(data)
    while off + 16 <= n:
        sec, frac, incl, _ = rec.unpack_from(data, off)
        off += 16
        yield i, sec * 1_000_000 + (frac // 1000 if nano else frac), linktype, data[off:off + incl]
        off += incl
        i += 1


def _mac(b: bytes) -> str:
    return b.hex(":")


def _link(buf: bytes, linktype: int):
    """(ethertype, offset of the network header, source MAC, destination MAC) or None."""
    if linktype == _ETH:
        if len(buf) < 14:
            return None
        et, off = int.from_bytes(buf[12:14], "big"), 14
        while et in (0x8100, 0x88A8) and len(buf) >= off + 4:
            et, off = int.from_bytes(buf[off + 2:off + 4], "big"), off + 4
        return et, off, _mac(buf[6:12]), _mac(buf[0:6])
    if linktype in _RAW_IP:
        return (0x0800, 0, None, None) if buf and buf[0] >> 4 == 4 else None
    if linktype == _SLL and len(buf) >= 16:
        alen = int.from_bytes(buf[4:6], "big")
        src = _mac(buf[6:6 + alen]) if alen == 6 else None
        return int.from_bytes(buf[14:16], "big"), 16, src, None
    return None


def parse_pcap(path: str | Path, port: int = 502) -> pd.DataFrame:
    path = Path(path)
    name = path.stem
    rows: list[tuple] = []
    # connection and transaction ID -> (row index, function, address, count, time)
    pending: dict[tuple, tuple] = {}
    for i, ts_us, linktype, buf in _frames(path):
        if linktype == _ETH and len(buf) >= 14 and buf[12:14] in (b"\x08\x00", b"\x08\x06"):
            et, off = (buf[12] << 8) | buf[13], 14  # untagged Ethernet II: the common case
            src_mac, dst_mac = buf[6:12].hex(":"), buf[0:6].hex(":")
        else:
            link = _link(buf, linktype)
            if link is None:
                continue
            et, off, src_mac, dst_mac = link
        t = ts_us / 1e6
        if et == 0x0806:
            if len(buf) < off + 28 or buf[off + 4] != 6 or buf[off + 5] != 4:
                continue
            op = int.from_bytes(buf[off + 6:off + 8], "big")
            rows.append((f"arp:{name}:{i}", i, t, ts_us, socket.inet_ntoa(buf[off + 14:off + 18]),
                         socket.inet_ntoa(buf[off + 24:off + 28]), _mac(buf[off + 8:off + 14]),
                         _mac(buf[off + 18:off + 24]), None, None, "arp", False, None, None,
                         False, None, None, None, None, None, False, None, None, op))
            continue
        if et != 0x0800 or len(buf) < off + 20 or buf[off + 9] != 6:
            continue
        ihl = (buf[off] & 0x0F) * 4
        total = int.from_bytes(buf[off + 2:off + 4], "big")
        end = off + total if total else len(buf)
        src = socket.inet_ntoa(buf[off + 12:off + 16])
        dst = socket.inet_ntoa(buf[off + 16:off + 20])
        tcp = off + ihl
        if len(buf) < tcp + 20:
            continue
        sport, dport = struct.unpack_from("!HH", buf, tcp)
        if port not in (sport, dport):
            continue
        payload = buf[tcp + (buf[tcp + 12] >> 4) * 4:end]
        is_req = dport == port
        p = 0
        while len(payload) - p >= 8:  # MBAP (7 bytes) + function code
            tid = int.from_bytes(payload[p:p + 2], "big")
            length = int.from_bytes(payload[p + 4:p + 6], "big")
            uid, fc_raw = payload[p + 6], payload[p + 7]
            pdu = payload[p + 8:p + 6 + length]
            fc, exc = fc_raw & 0x7F, bool(fc_raw & 0x80)
            address = value = count = regs = req_time = req_us = None
            paired = False
            if is_req:
                if fc in (1, 2, 3, 4, 5, 6, 15, 16) and len(pdu) >= 4:
                    address, value = struct.unpack_from("!HH", pdu)
                    count = 1 if fc in (5, 6) else value
                    if fc == 6:
                        regs = (value,)
                    elif fc == 16 and len(pdu) >= 5:
                        n = min(value, pdu[4] // 2, (len(pdu) - 5) // 2)
                        regs = struct.unpack_from(f"!{n}H", pdu, 5)
                pending[(src, sport, dst, dport, tid)] = (len(rows), fc, address, count, ts_us)
            else:
                req = pending.pop((dst, dport, src, sport, tid), None)
                if req is not None:
                    paired = True
                    req_us = req[4]
                    req_time = req_us / 1e6
                    old = rows[req[0]]
                    rows[req[0]] = old[:20] + (True,) + old[21:]
                if not exc and fc in (3, 4) and pdu:
                    n = min(pdu[0], len(pdu) - 1) // 2
                    regs = struct.unpack_from(f"!{n}H", pdu, 1)
                    count = n
                elif not exc and fc in (1, 2) and pdu:
                    bits = int.from_bytes(pdu[1:1 + pdu[0]], "little")
                    count = req[3] if req is not None and req[3] is not None else 8 * pdu[0]
                    regs = tuple((bits >> b) & 1 for b in range(count))
                elif not exc and fc in (5, 6, 15, 16) and len(pdu) >= 4:
                    address, value = struct.unpack_from("!HH", pdu)
                if req is not None and fc in (1, 2, 3, 4) and req[1] == fc:
                    address = req[2]
                    count = req[3] if regs is None else count
            rows.append((f"modbus:{name}:{i}", i, t, ts_us, src, dst, src_mac, dst_mac, sport,
                         dport, "modbus", is_req, uid, fc, exc, tid, address, value, count, regs,
                         paired, req_time, req_us, None))
            p += 6 + max(length, 2)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


@dataclass
class Baseline:
    masters: set = field(default_factory=set)
    pairs: set = field(default_factory=set)
    pair_fcs: dict = field(default_factory=lambda: defaultdict(set))
    max_rate: dict = field(default_factory=dict)  # master -> max requests per second

    @classmethod
    def learn(cls, recs: pd.DataFrame) -> "Baseline":
        b = cls()
        recs = _modbus_only(recs)
        req = recs[recs.is_request]
        b.masters = set(req.src)
        for (s, d, u), g in req.groupby(["src", "dst", "unit"]):
            b.pairs.add((s, d, u))
            b.pair_fcs[(s, d, u)] = set(g.function)
        for s, g in req.groupby("src"):
            b.max_rate[s] = int(g.groupby(g.time.astype(int)).size().max())
        return b


def _modbus_only(recs: pd.DataFrame) -> pd.DataFrame:
    return recs[recs.kind == "modbus"] if "kind" in recs.columns else recs


def _alert(kind, rows: pd.DataFrame, asset, score, detail, capture) -> Alert:
    t0 = pd.to_datetime(rows.time.min(), unit="s").isoformat()
    t1 = pd.to_datetime(rows.time.max(), unit="s").isoformat()
    return Alert(f"modbus:{capture}", "network", kind, asset, t0, t1, score,
                 list(rows.id[:50]), ["src", "dst", "unit", "function"], detail)


def detect(recs: pd.DataFrame, base: Baseline, capture: str,
           rate_factor: float = 3.0, exc_min: int = 20) -> list[Alert]:
    alerts: list[Alert] = []
    recs = _modbus_only(recs)
    req = recs[recs.is_request]

    unknown = req[~req.src.isin(base.masters)]
    for src, g in unknown.groupby("src"):
        fcs = sorted(set(g.function))
        writes = sorted(set(g.function) & WRITE_FCS)
        alerts.append(_alert("unknown_master", g, f"{src}->{','.join(sorted(set(g.dst)))}",
                             10.0 if writes else 7.0,
                             f"{src} is not a baseline master and sent {len(g)} requests; "
                             f"function codes {[FC_NAMES.get(f, f) for f in fcs]}", capture))

    known = req[req.src.isin(base.masters)]
    for (s, d, u), g in known.groupby(["src", "dst", "unit"]):
        if (s, d, u) not in base.pairs:
            alerts.append(_alert("new_pair", g, f"{s}->{d}/unit{u}", 6.0,
                                 f"{s} addressed {d} unit {u} for the first time", capture))
            continue
        odd = g[~g.function.isin(base.pair_fcs[(s, d, u)])]
        for fc, h in odd.groupby("function"):
            alerts.append(_alert("unusual_function", h, f"{s}->{d}/unit{u}",
                                 9.0 if fc in WRITE_FCS else 6.0,
                                 f"{len(h)} x {FC_NAMES.get(fc, fc)} (fc {fc}) never seen on "
                                 f"this pair in the baseline", capture))

    for s, g in req.groupby("src"):
        per_sec = g.groupby(g.time.astype(int)).size()
        limit = rate_factor * base.max_rate.get(s, 1)
        hot = per_sec[per_sec > limit]
        if len(hot):
            rows = g[g.time.astype(int).isin(hot.index)]
            alerts.append(_alert("rate_burst", rows, s, 8.0,
                                 f"{s} peaked at {int(hot.max())} requests/s; baseline max "
                                 f"{base.max_rate.get(s, 0)}", capture))

    exc = recs[recs.exception]
    for d, g in exc.groupby("src"):
        if len(g) >= exc_min:
            alerts.append(_alert("exception_storm", g, d, 7.0,
                                 f"{d} returned {len(g)} exception responses "
                                 f"(probing of unsupported functions or addresses)", capture))
    return alerts
