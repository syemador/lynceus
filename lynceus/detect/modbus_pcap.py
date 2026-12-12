"""Network-layer detection on Modbus/TCP packet captures.

`parse_pcap` turns a pcap into one record per Modbus/TCP application data unit. `Baseline`
learns, from attack-free traffic, which hosts act as masters, which master/slave pairs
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


def parse_pcap(path: str | Path, port: int = 502) -> pd.DataFrame:
    from scapy.all import IP, TCP, PcapReader  # imported here: scapy is slow to import

    rows = []
    name = Path(path).stem
    with PcapReader(str(path)) as reader:
        for i, pkt in enumerate(reader):
            if IP not in pkt or TCP not in pkt:
                continue
            tcp = pkt[TCP]
            if port not in (tcp.sport, tcp.dport):
                continue
            payload = bytes(tcp.payload)
            off = 0
            while len(payload) - off >= 8:  # MBAP (7 bytes) + function code
                tid = int.from_bytes(payload[off:off + 2], "big")
                length = int.from_bytes(payload[off + 4:off + 6], "big")
                uid = payload[off + 6]
                fc = payload[off + 7]
                pdu = payload[off + 8:off + 6 + length]
                is_req = tcp.dport == port
                rec = {"id": f"modbus:{name}:{i}", "time": float(pkt.time),
                       "src": pkt[IP].src, "dst": pkt[IP].dst, "is_request": is_req,
                       "unit": uid, "function": fc & 0x7F, "exception": bool(fc & 0x80),
                       "tid": tid, "address": None, "value": None}
                if is_req and (fc & 0x7F) in (1, 2, 3, 4, 5, 6, 15, 16) and len(pdu) >= 4:
                    rec["address"] = int.from_bytes(pdu[0:2], "big")
                    rec["value"] = int.from_bytes(pdu[2:4], "big")
                rows.append(rec)
                off += 6 + length
    return pd.DataFrame(rows)


@dataclass
class Baseline:
    masters: set = field(default_factory=set)
    pairs: set = field(default_factory=set)
    pair_fcs: dict = field(default_factory=lambda: defaultdict(set))
    max_rate: dict = field(default_factory=dict)  # master -> max requests per second

    @classmethod
    def learn(cls, recs: pd.DataFrame) -> "Baseline":
        b = cls()
        req = recs[recs.is_request]
        b.masters = set(req.src)
        for (s, d, u), g in req.groupby(["src", "dst", "unit"]):
            b.pairs.add((s, d, u))
            b.pair_fcs[(s, d, u)] = set(g.function)
        for s, g in req.groupby("src"):
            b.max_rate[s] = int(g.groupby(g.time.astype(int)).size().max())
        return b


def _alert(kind, rows: pd.DataFrame, asset, score, detail, capture) -> Alert:
    t0 = pd.to_datetime(rows.time.min(), unit="s").isoformat()
    t1 = pd.to_datetime(rows.time.max(), unit="s").isoformat()
    return Alert(f"modbus:{capture}", "network", kind, asset, t0, t1, score,
                 list(rows.id[:50]), ["src", "dst", "unit", "function"], detail)


def detect(recs: pd.DataFrame, base: Baseline, capture: str,
           rate_factor: float = 3.0, exc_min: int = 20) -> list[Alert]:
    alerts: list[Alert] = []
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
