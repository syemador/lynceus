"""EtherNet/IP reader for the CIP tag traffic in DHALSIM captures.

DHALSIM's PLCs and SCADA server use MiniCPS, which reads tags through cpppo: every poll opens a
TCP connection to port 44818, registers an EtherNet/IP session and sends one SendRRData per tag.
Each request carries a CIP Unconnected Send to the connection manager that wraps a Read Tag
(service 0x4C) for a symbol such as "T3:1" (MiniCPS appends the tag index after a colon); the
reply is service 0xCC with the data type and the value. The reader decodes Read Tag and Write Tag
(0x4D), sent directly or wrapped in an Unconnected Send, in unconnected (SendRRData) and
connected (SendUnitData) messaging, and leaves other services aside. DHALSIM's traffic uses no
Multiple Service Packet.

cpppo sends the requests of one session back to back and numbers them in the EtherNet/IP sender
context ("0", "1", ... as ASCII digits), and the reply echoes the context. A reply is therefore
paired with the open request of the same TCP connection, session handle, sender context and, in
connected messaging, CIP sequence count; requests that share all four are paired in order. A
reply captured before its request waits for it.

cpppo writes every message in a segment of its own, and the network sometimes delivers those
segments out of order, so the reader decodes a segment that holds whole messages as it comes and
skips a retransmitted segment by its sequence number and length. Only a segment that ends inside
a message waits in a buffer for the bytes that follow it. The reader takes classic pcap files
with an Ethernet link type.
"""
from __future__ import annotations

import socket
import struct
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

PORT = 44818
SERVICES = {0x4C: "Read Tag", 0x4D: "Write Tag"}
UNCONNECTED_SEND = 0x52
ENIP_COMMANDS = {0x0004, 0x0063, 0x0064, 0x0065, 0x0066, 0x006F, 0x0070}
# CIP elementary data types: code -> struct format
TYPES = {0xC1: "<B", 0xC2: "<b", 0xC3: "<h", 0xC4: "<i", 0xC5: "<q", 0xC6: "<B", 0xC7: "<H",
         0xC8: "<I", 0xC9: "<Q", 0xCA: "<f", 0xCB: "<d"}

MESSAGE_COLUMNS = ["frame", "time", "src", "dst", "sport", "dport", "src_mac", "dst_mac", "session",
                   "context", "sequence", "service", "symbol", "tag", "value", "status",
                   "is_request", "pair", "conn"]
CONNECTION_COLUMNS = ["frame", "time", "client", "client_port", "server", "server_port",
                      "client_mac", "server_mac", "syn", "synack", "requests", "replies",
                      "first_reply"]
ARP_COLUMNS = ["frame", "time", "op", "sender_ip", "sender_mac", "target_ip", "target_mac",
               "src_mac", "dst_mac"]

_MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
          b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}


@dataclass
class Capture:
    """Everything the case builder reads from one capture file."""
    messages: pd.DataFrame      # one row per Read Tag or Write Tag request and reply
    connections: pd.DataFrame   # one row per TCP connection to port 44818
    arp: pd.DataFrame           # one row per ARP packet
    start: float = float("nan")  # time of the first frame
    frames: int = 0


def frames(path: str | Path) -> Iterator[tuple[int, float, bytes]]:
    """Yield (index, time, frame) for every frame of a classic pcap file."""
    data = Path(path).read_bytes()
    if len(data) < 24 or data[:4] not in _MAGIC:
        raise ValueError(f"{path}: not a classic pcap file (pcapng is not supported)")
    endian, scale = _MAGIC[data[:4]]
    link = struct.unpack(endian + "I", data[20:24])[0] & 0x0FFFFFFF
    if link != 1:
        raise ValueError(f"{path}: link type {link}; only Ethernet captures are supported")
    rec = struct.Struct(endian + "IIII")
    pos, index, end = 24, 0, len(data)
    while pos + 16 <= end:
        sec, frac, incl, _ = rec.unpack_from(data, pos)
        pos += 16
        if pos + incl > end:
            return
        yield index, sec + frac * scale, data[pos:pos + incl]
        pos += incl
        index += 1


def write_pcap(path: str | Path, items: Iterable[tuple[float, bytes]]) -> Path:
    """Write frames as a little-endian pcap file with microsecond timestamps."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t, frame in items:
            sec = int(t // 1)
            usec = int(round((t - sec) * 1e6))
            if usec >= 1_000_000:
                sec, usec = sec + 1, usec - 1_000_000
            f.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
            f.write(frame)
    return path


def _value(dtype: int, data: bytes):
    fmt = TYPES.get(dtype)
    if fmt is None or len(data) < struct.calcsize(fmt):
        return None
    return float(struct.unpack_from(fmt, data, 0)[0])


def _symbol(path: bytes) -> str | None:
    """The tag name of a request path: ANSI extended symbolic segments joined by dots, with
    element segments as [n]."""
    parts, i = [], 0
    while i < len(path):
        seg = path[i]
        if seg == 0x91 and i + 1 < len(path):
            n = path[i + 1]
            name = path[i + 2:i + 2 + n].decode("latin-1")
            parts.append(("." if parts else "") + name)
            i += 2 + n + (n % 2)
        elif seg == 0x28 and i + 1 < len(path):
            parts.append(f"[{path[i + 1]}]")
            i += 2
        elif seg == 0x29 and i + 3 < len(path):
            parts.append(f"[{struct.unpack_from('<H', path, i + 2)[0]}]")
            i += 4
        elif seg == 0x2A and i + 5 < len(path):
            parts.append(f"[{struct.unpack_from('<I', path, i + 2)[0]}]")
            i += 6
        else:
            break
    return "".join(parts) or None


def _tag(symbol: str | None) -> str | None:
    """The DHALSIM tag name: MiniCPS sends tag (T3, 1) as the symbol "T3:1"."""
    if symbol is None:
        return None
    head, sep, tail = symbol.rpartition(":")
    return head if sep and tail.isdigit() else symbol


def _request(cip: bytes, depth: int = 0):
    """(service, symbol, value) of a Read Tag or Write Tag request, or None."""
    if len(cip) < 2:
        return None
    svc = cip[0]
    if svc == UNCONNECTED_SEND and depth == 0:
        p = 2 + 2 * cip[1]
        if len(cip) < p + 4:
            return None
        size = struct.unpack_from("<H", cip, p + 2)[0]
        return _request(cip[p + 4:p + 4 + size], depth + 1)
    if svc not in SERVICES:
        return None
    p = 2 + 2 * cip[1]
    symbol = _symbol(cip[2:p])
    value = None
    if svc == 0x4D and len(cip) >= p + 4:
        dtype = struct.unpack_from("<H", cip, p)[0]
        value = _value(dtype, cip[p + 4:])
    return svc, symbol, value


def _reply(cip: bytes):
    """(service, status, value) of a Read Tag or Write Tag reply, or None."""
    if len(cip) < 4 or not cip[0] & 0x80:
        return None
    svc = cip[0] & 0x7F
    if svc not in SERVICES:
        return None
    status = cip[2]
    data = cip[4 + 2 * cip[3]:]
    value = None
    if svc == 0x4C and status == 0 and len(data) >= 2:
        value = _value(struct.unpack_from("<H", data, 0)[0], data[2:])
    return svc, status, value


def _cip(data: bytes):
    """(sequence count or None, CIP bytes) from the command data of SendRRData or SendUnitData."""
    if len(data) < 8:
        return None, None
    count = struct.unpack_from("<H", data, 6)[0]
    pos, seq, cip = 8, None, None
    for _ in range(count):
        if pos + 4 > len(data):
            break
        typ, n = struct.unpack_from("<HH", data, pos)
        item = data[pos + 4:pos + 4 + n]
        pos += 4 + n
        if typ == 0x00B2:
            cip = item
        elif typ == 0x00B1 and len(item) >= 2:
            seq, cip = struct.unpack_from("<H", item, 0)[0], item[2:]
    return seq, cip


def _whole(payload: bytes) -> bool:
    """True when the payload is one or more complete EtherNet/IP messages and nothing else."""
    pos = 0
    while pos + 24 <= len(payload):
        cmd, length = struct.unpack_from("<HH", payload, pos)
        if cmd not in ENIP_COMMANDS:
            return False
        pos += 24 + length
    return pos == len(payload)


def read_capture(path: str | Path) -> Capture:
    """Decode the tag messages, TCP connections and ARP packets of one capture in one pass."""
    msg = {c: [] for c in MESSAGE_COLUMNS}
    arp = {c: [] for c in ARP_COLUMNS}
    conn = {c: [] for c in CONNECTION_COLUMNS}
    current: dict[tuple, int] = {}          # (client, cport, server, sport) -> connection row
    isn: dict[int, int] = {}                # connection row -> sequence number of its SYN
    seen: dict[tuple, set] = defaultdict(set)   # direction -> (sequence, length) of read segments
    partial: dict[tuple, list] = {}         # direction -> [next sequence, bytes of an open message]
    pending: dict[tuple, deque] = defaultdict(deque)   # requests waiting for their reply
    early: dict[tuple, deque] = defaultdict(deque)     # replies captured before their request
    ntoa, unpack = socket.inet_ntoa, struct.unpack_from
    start, count = float("nan"), 0

    def new_conn(index, t, client, cport, server, sport_, cmac, smac, syn):
        row = len(conn["frame"])
        for c, v in zip(CONNECTION_COLUMNS, (index, t, client, cport, server, sport_, cmac, smac,
                                             syn, False, 0, 0, None)):
            conn[c].append(v)
        current[(client, cport, server, sport_)] = row
        return row

    for index, t, fr in frames(path):
        if count == 0:
            start = t
        count += 1
        if len(fr) < 14:
            continue
        etype, off = fr[12:14], 14
        if etype == b"\x81\x00" and len(fr) >= 18:
            etype, off = fr[16:18], 18
        if etype == b"\x08\x06":
            if len(fr) < off + 28:
                continue
            op = unpack(">H", fr, off + 6)[0]
            for c, v in zip(ARP_COLUMNS, (index, t, {1: "request", 2: "reply"}.get(op, str(op)),
                                          ntoa(fr[off + 14:off + 18]), fr[off + 8:off + 14].hex(":"),
                                          ntoa(fr[off + 24:off + 28]), fr[off + 18:off + 24].hex(":"),
                                          fr[6:12].hex(":"), fr[0:6].hex(":"))):
                arp[c].append(v)
            continue
        if etype != b"\x08\x00" or len(fr) < off + 20 or fr[off + 9] != 6:
            continue
        ihl = (fr[off] & 0x0F) * 4
        if unpack(">H", fr, off + 6)[0] & 0x1FFF:       # a later fragment carries no TCP header
            continue
        tcp = off + ihl
        if len(fr) < tcp + 20:
            continue
        sport, dport = unpack(">HH", fr, tcp)
        if PORT not in (sport, dport):
            continue
        seq = unpack(">I", fr, tcp + 4)[0]
        flags = fr[tcp + 13]
        stop = min(len(fr), off + unpack(">H", fr, off + 2)[0])
        payload = fr[tcp + (fr[tcp + 12] >> 4) * 4:stop]
        src, dst = ntoa(fr[off + 12:off + 16]), ntoa(fr[off + 16:off + 20])
        smac, dmac = fr[6:12].hex(":"), fr[0:6].hex(":")
        to_server = dport == PORT
        key = (src, sport, dst, dport) if to_server else (dst, dport, src, sport)
        row = current.get(key)
        direction = (src, sport, dst, dport)
        if flags & 0x02 and not flags & 0x10 and to_server:            # SYN from the client
            if row is None or isn.get(row) != seq:
                row = new_conn(index, t, src, sport, dst, dport, smac, dmac, True)
                isn[row] = seq
                for d in (direction, (dst, dport, src, sport)):
                    seen.pop(d, None)
                    partial.pop(d, None)
        elif row is None:
            row = (new_conn(index, t, src, sport, dst, dport, smac, dmac, False) if to_server else
                   new_conn(index, t, dst, dport, src, sport, dmac, smac, False))
        if flags & 0x12 == 0x12 and not to_server:
            conn["synack"][row] = True
        if not payload:
            continue
        mark = (seq, len(payload))
        if mark in seen[direction]:                   # a retransmitted segment
            continue
        seen[direction].add(mark)
        open_msg = partial.get(direction)
        if open_msg is None and _whole(payload):
            buf = payload
        elif open_msg is not None and open_msg[0] == seq:
            buf = open_msg[1] + payload
        else:                                         # a new message that this segment begins
            buf = payload
        end = (seq + len(payload)) & 0xFFFFFFFF
        partial.pop(direction, None)
        while len(buf) >= 24:
            cmd, length = unpack("<HH", buf, 0)
            if cmd not in ENIP_COMMANDS:
                buf = b""
                break
            if len(buf) < 24 + length:
                break
            m, buf = buf[:24 + length], buf[24 + length:]
            if cmd not in (0x6F, 0x70):
                continue
            session = unpack("<I", m, 4)[0]
            context = m[12:20].hex()
            sequence, cip = _cip(m[24:])
            if not cip:
                continue
            dec = _request(cip) if to_server else _reply(cip)
            if dec is None:
                continue
            pkey = (row, session, context, sequence)
            n = len(msg["frame"])
            if to_server:
                svc, symbol, value = dec
                status = None
                waiting = early.get(pkey)
                pair = waiting.popleft() if waiting else -1
                if pair >= 0:                         # the reply came first: name it now
                    msg["pair"][pair] = n
                    msg["symbol"][pair], msg["tag"][pair] = symbol, _tag(symbol)
                else:
                    pending[pkey].append(n)
                conn["requests"][row] += 1
            else:
                svc, status, value = dec
                q = pending.get(pkey)
                pair = q.popleft() if q else -1
                symbol = msg["symbol"][pair] if pair >= 0 else None
                if pair >= 0:
                    msg["pair"][pair] = n
                else:
                    early[pkey].append(n)
                conn["replies"][row] += 1
                if conn["first_reply"][row] is None or t < conn["first_reply"][row]:
                    conn["first_reply"][row] = t
            for c, v in zip(MESSAGE_COLUMNS, (index, t, src, dst, sport, dport, smac, dmac, session,
                                              context, sequence, SERVICES[svc], symbol, _tag(symbol),
                                              value, status, to_server, pair, row)):
                msg[c].append(v)
        if buf:
            partial[direction] = [end, buf]

    messages = pd.DataFrame(msg, columns=MESSAGE_COLUMNS)
    for c in ("value", "status", "sequence"):
        messages[c] = pd.to_numeric(messages[c], errors="coerce").astype(float)
    messages["pair"] = messages["pair"].astype(int)
    messages["is_request"] = messages["is_request"].astype(bool)
    connections = pd.DataFrame(conn, columns=CONNECTION_COLUMNS)
    connections["first_reply"] = pd.to_numeric(connections["first_reply"], errors="coerce").astype(float)
    return Capture(messages, connections, pd.DataFrame(arp, columns=ARP_COLUMNS), start, count)


def parse(path: str | Path) -> pd.DataFrame:
    """One row per CIP Read Tag or Write Tag request and reply: time, src, dst, src_mac, dst_mac,
    service, tag, value and is_request, with the frame index, ports, session handle, sender
    context, sequence count, raw symbol, reply status, the row of the paired message and the
    row of the TCP connection in `read_capture(path).connections`."""
    return read_capture(path).messages
