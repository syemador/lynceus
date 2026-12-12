"""Evidence records from parsed captures, and the historian the SCADA server keeps.

`wire_records` turns one parsed capture (`detect/modbus_pcap.parse_pcap`) into records of a `ctw:`
dataset. Every record carries the payload keys capture, kind, src, dst, src_mac, dst_mac, plc,
unit, function, address, tag, value and detail:

  read   one record per register of the reply to the poll on the hour, so every PLC gives one
         value per tag, hour and capture; src is the replying address and dst the poller
  write  one record per written register; the periodic level writes between PLCs are kept for
         the round on the hour only, and every other write is kept
  arp    one record per ARP frame, with the sender in src and src_mac and the target in dst and
         dst_mac
  gap    a poll the capture shows unanswered: a SCADA request without a reply in the capture,
         dated at the request, or a poll that never arrived, found where two consecutive SCADA
         requests to one PLC lie more than 1.5 poll periods apart and dated one period after the
         earlier request (one gap per missing period)

`plc` names the PLC at the far end of the record: the replying PLC of a read, the written PLC of a
write, the PLC whose address an ARP frame announces (else the one it is sent to) and the polled
PLC of a gap. `tag` and `value` follow `registers.tag_at`; registers the map does not name keep
their address and get no tag. The record time is the frame time in ISO format to the
microsecond, and `detail` names the frame of the capture. Records are numbered per capture in time
order, so an ID reads `<dataset>:<capture>:<n>`.

`scada_historian` builds the hourly historian the way the SCADA server fills it: for every hour
and PLC, the value of the latest answered poll at or before the top of the hour. When the poll on
the hour is lost, the historian holds the value of the last poll that came back, taken from the
view at that poll's nominal time the way the PLC computes it. Every value passes the register
round trip, so the historian holds what the registers can carry.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .registers import BLOCKS, HOSTS, PEER_WRITES, decode, encode_array, scale_of, tag_at

HOUR_US = 3_600_000_000
PAYLOAD_KEYS = ("capture", "kind", "src", "dst", "src_mac", "dst_mac", "plc", "unit", "function",
                "address", "tag", "value", "detail")
_EPOCH = datetime(1970, 1, 1)
_PLC_OF_IP = {ip: name for name, (ip, _) in HOSTS.items() if name.startswith("PLC")}
_SCADA_IP = HOSTS["SCADA"][0]
_PEER = {(HOSTS[s][0], HOSTS[r][0], address) for s, r, _, address in PEER_WRITES}


def iso_us(t_us: int) -> str:
    return (_EPOCH + timedelta(microseconds=int(t_us))).isoformat(timespec="microseconds")


def epoch_us(start) -> int:
    return int(pd.Timestamp(start).value // 1000)


def _int(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)


def _payload(capture, kind, src, dst, src_mac, dst_mac, plc, unit, function, address, tag, value,
             detail) -> dict:
    return dict(zip(PAYLOAD_KEYS, (capture, kind, src, dst, src_mac, dst_mac, plc, _int(unit),
                                   _int(function), _int(address), tag, value, detail)))


def wire_records(parsed: pd.DataFrame, capture: str, dataset: str, start,
                 poll_seconds: int) -> list[dict]:
    """The `ctw:` records of one parsed capture (module doc)."""
    s_us, p_us = epoch_us(start), poll_seconds * 1_000_000
    out: list[tuple[int, int, dict]] = []

    def add(t_us, payload):
        out.append((int(t_us), len(out), payload))

    mb = parsed[parsed.kind == "modbus"]
    reads = mb[~mb.is_request & mb.function.isin([3, 4]) & ~mb.exception.astype(bool)
               & mb.paired.astype(bool)]
    reads = reads[((reads.req_time_us.astype("int64") - s_us) % HOUR_US) < p_us]
    for r in reads.itertuples(index=False):
        plc = _PLC_OF_IP.get(r.src)
        if plc is None or r.registers is None:
            continue
        for k, word in enumerate(r.registers):
            named = tag_at(plc, int(r.address) + k)
            tag, scale = named if named else (None, 1.0)
            add(r.time_us, _payload(capture, "read", r.src, r.dst, r.src_mac, r.dst_mac, plc,
                                    r.unit, r.function, int(r.address) + k, tag,
                                    decode(word, scale) if named else int(word),
                                    f"frame {r.frame}"))
    writes = mb[mb.is_request & mb.function.isin([6, 16])]
    for r in writes.itertuples(index=False):
        if r.registers is None:
            continue
        periodic = (r.src, r.dst, int(r.address)) in _PEER
        if periodic and (r.time_us - s_us) % HOUR_US >= p_us:
            continue
        plc = _PLC_OF_IP.get(r.dst)
        for k, word in enumerate(r.registers):
            named = tag_at(plc, int(r.address) + k) if plc else None
            tag, scale = named if named else (None, 1.0)
            add(r.time_us, _payload(capture, "write", r.src, r.dst, r.src_mac, r.dst_mac, plc,
                                    r.unit, r.function, int(r.address) + k, tag,
                                    decode(word, scale) if named else int(word),
                                    f"frame {r.frame}"))
    for r in parsed[parsed.kind == "arp"].itertuples(index=False):
        plc = _PLC_OF_IP.get(r.src) or _PLC_OF_IP.get(r.dst)
        what = (f"reply: {r.src} is at {r.src_mac}" if r.arp_op == 2
                else f"request: who has {r.dst}, tell {r.src}")
        add(r.time_us, _payload(capture, "arp", r.src, r.dst, r.src_mac, r.dst_mac, plc, None,
                                None, None, None, None, f"frame {r.frame}, {what}"))
    polls = mb[mb.is_request & (mb.function == 3) & (mb.src == _SCADA_IP)]
    for r in polls[~polls.paired.astype(bool)].itertuples(index=False):
        add(r.time_us, _payload(capture, "gap", r.src, r.dst, r.src_mac, r.dst_mac,
                                _PLC_OF_IP.get(r.dst), r.unit, r.function, r.address, None, None,
                                f"frame {r.frame}, no reply in this capture to the poll sent at "
                                f"{iso_us(r.time_us)}"))
    for dst, g in polls.groupby("dst", sort=True):
        t = np.sort(g.time_us.to_numpy(dtype=np.int64))
        for a, b in zip(t[:-1], t[1:]):
            if b - a <= 1.5 * p_us:
                continue
            for m in range(1, int(round((b - a) / p_us))):
                add(a + m * p_us, _payload(capture, "gap", _SCADA_IP, dst, None, None,
                                           _PLC_OF_IP.get(dst), 1, 3, 0, None, None,
                                           f"no poll reached {dst} between {iso_us(a)} and "
                                           f"{iso_us(b)}"))
    out.sort(key=lambda x: (x[0], x[1]))
    return [{"id": f"{dataset}:{capture}:{n}", "t": iso_us(t), **p}
            for n, (t, _, p) in enumerate(out)]


def scada_historian(view: pd.DataFrame, parsed_scada: pd.DataFrame, start,
                    poll_seconds: int) -> pd.DataFrame:
    """The hourly historian the SCADA server keeps from its side of the wire (module doc)."""
    s_us, p_us, n = epoch_us(start), poll_seconds * 1_000_000, len(view)
    mb = parsed_scada[parsed_scada.kind == "modbus"]
    answered = mb[mb.is_request & (mb.function == 3) & (mb.src == _SCADA_IP)
                  & mb.paired.astype(bool)]
    tops = np.arange(n, dtype=np.int64) * HOUR_US
    out = {}
    for plc, tags in BLOCKS.items():
        t = answered[answered.dst == HOSTS[plc][0]].time_us.to_numpy(dtype=np.int64)
        nominal = np.sort((t - s_us) // p_us * p_us)
        if len(nominal):
            idx = np.searchsorted(nominal, tops, side="right") - 1
            tau = np.where(idx >= 0, nominal[np.maximum(idx, 0)], tops)
        else:
            tau = tops
        i = tau // HOUR_US
        frac = (tau % HOUR_US) / HOUR_US
        j = np.minimum(i + 1, n - 1)
        for tag in tags:
            v = view[tag].to_numpy(dtype=float)
            val = v[i] if tag.startswith("S_") else v[i] + frac * (v[j] - v[i])
            raw = encode_array(val, scale_of(tag))
            signed = np.where(raw >= 0x8000, raw - 0x10000, raw).astype(float)
            out[tag] = signed if scale_of(tag) == 1.0 else signed / scale_of(tag)
    return pd.DataFrame(out, index=view.index)[list(view.columns)]
