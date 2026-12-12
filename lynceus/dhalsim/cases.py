"""Case builder for DHALSIM's recorded C-Town scenarios and normal batches.

The split comes from the "dhalsim" block of eval/scope/case_split.json: per split, the recorded
scenarios with an attack, the scenarios without one, the normal batches and the number of benign
windows those batches give. One seeded draw per split picks the batches that become benign
windows; of the remaining batches a quarter set the detector threshold and the rest train the
residual model. All of them form `dh:baseline`.

A case is one DHALSIM run of 2,880 iterations (ten days of plant time). Its window is the
trigger window of the scenario's attack or network event, read from the scenario's own
configuration/config.yaml; a normal window reuses one of those trigger windows, so the window
alone tells nothing about the case.

Evidence of a case, under the shared formats:
  dh:<split>:<case_id>    the SCADA historian: one record per hour h (iteration 12h of
                          scada_values.csv), payload the kept DHALSIM tags and nothing else
  dhw:<split>:<case_id>   the wire, one record per hour, capture point and key:
                          read   the last value a PLC sent for a tag in the hour, per requester
                                 and MAC pair (detail: reply count and value range)
                          gap    polls of a PLC that got no reply in the hour
                          arp    ARP packets, counted per hour and claim
                          write  every Write Tag request (DHALSIM's traffic has none)
The PLC capture point is each PLC's own interface (PLC1-eth0 .. PLC9-eth0), restricted to the
traffic the PLC serves; the SCADA capture point is scada-eth0, restricted to the SCADA server's
polls. The attacker's own capture and the router captures are never read. The emulation ran on
the wall clock; the builder maps every reply to the iteration in whose row the SCADA server
logged the poll, and stores plant time only (iteration 0 at 2030-01-01T00:00:00), so no record
carries the date on which a scenario or a normal batch ran. The captures under
captures/<case_id>/ hold the packets behind the wire records, with plant-time stamps.

DHALSIM ran its recorded scenarios on a C-Town network file whose control rules for PU8, PU10
and PU11 differ from the file of the normal batches. In zones T5 and T7 the normal batches are
therefore no reference for the scenarios, and a scenario would differ from every normal window
there whatever happened in it. The builder compares the [CONTROLS] sections of the two files and
leaves the zones that differ out of the historian, the wire, the baseline and the detectors.

The historian stays as the SCADA server logged it. While PLC4 does not answer (scenarios 05 to
08), DHALSIM's SCADA server logs the value of the next PLC it polls in the columns of PLC4,
PLC6 and PLC8 (PU8's flow under T3, T5 under T4, T7 under T6); the PLCs' own captures show the
values they sent.

Ground truth goes to truth.jsonl only. The scenario historians carry an ATTACK column with the
label; the builder never reads it into the store.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..assets import CONTROL_RULES, ZONES
from ..cases import spec as S
from ..fusion import fuse
from ..schema import Alert, Incident
from ..store import EvidenceStore
from . import detect as D, enip, plant as P

SEED_OFFSET = {"dev": 51, "eval": 52}
EPOCH_SECONDS = (P.EPOCH - pd.Timestamp("1970-01-01")).total_seconds()
PAYLOAD_KEYS = ["capture", "kind", "src", "dst", "src_mac", "dst_mac", "plc", "unit", "function",
                "address", "tag", "value", "detail"]
KIND_ORDER = {"read": 0, "write": 1, "gap": 2, "arp": 3}

# ATT&CK for ICS techniques of DHALSIM's attack types:
#   naive_mitm  T0830 Adversary-in-the-Middle (ARP poisoning between the PLC and its gateway),
#               T0856 Spoof Reporting Message (the PLC's replies carry altered values),
#               T0831 Manipulation of Control (the controlling PLC acts on the altered level),
#               T0832 Manipulation of View (the SCADA server shows the altered level)
#   simple_dos  T0830 Adversary-in-the-Middle (the same ARP poisoning), T0804 Block Reporting
#               Message (the PLC's replies are dropped), T0815 Denial of View
#   device      T0889 Modify Program (code on the PLC overrides the actuator command),
#               T0831 Manipulation of Control
TECHNIQUES = {"naive_mitm": ["T0830", "T0856", "T0831", "T0832"],
              "simple_dos": ["T0830", "T0804", "T0815"],
              "device": ["T0889", "T0831"]}


@dataclass(frozen=True)
class DhCase:
    case_id: str
    split: str
    source: str            # a scenario folder name or "batch_<n>"


# ---------------------------------------------------------------------- split and cases

def _block(split: str, block: dict | None, seed: int | None) -> tuple[dict, int]:
    if block is None or seed is None:
        sp = S.load_split()
        block = block if block is not None else sp["dhalsim"][split]
        seed = sp["seed"] if seed is None else seed
    return block, int(seed)


def plan(split: str, block: dict | None = None, seed: int | None = None) -> dict:
    """The normal batches of a split: which become benign windows (and their windows), which
    set the detector threshold and which train the detectors."""
    block, seed = _block(split, block, seed)
    rng = np.random.default_rng(seed + SEED_OFFSET[split])
    order = [int(b) for b in rng.permutation(sorted(int(b) for b in block["normal_batches"]))]
    k = int(block["benign_windows"])
    rest = order[k:]
    n_hold = max(1, round(len(rest) / 4)) if len(rest) > 1 else 0
    windows = {b: P.WINDOWS[int(rng.integers(len(P.WINDOWS)))] for b in sorted(order[:k])}
    return {"windows": windows, "holdout": sorted(rest[:n_hold]), "train": sorted(rest[n_hold:])}


def enumerate_cases(split: str, block: dict | None = None, seed: int | None = None) -> list[DhCase]:
    """Attack scenarios, scenarios without an attack, then the normal windows."""
    block, seed = _block(split, block, seed)
    sources = (list(block["attacks"]) + list(block["no_attack"])
               + [f"batch_{b}" for b in sorted(plan(split, block, seed)["windows"])])
    return [DhCase(S.case_id_of({"dataset": "dhalsim", "split": split, "source": s}), split, s)
            for s in sources]


def pcap_batches() -> list[int]:
    """Normal batches whose captures the keys read: the benign windows of both splits and the
    batch the calibration measures the poll period on."""
    out = {P.CAPTURE_BATCH}
    for split in ("dev", "eval"):
        out |= set(plan(split)["windows"])
    return sorted(out)


def batch_dir(root: Path, batch: int) -> Path:
    return Path(root) / P.NORMAL_DIR / "output" / f"batch_{batch}"


def scenario_dir(root: Path, name: str) -> Path:
    return Path(root) / P.ANOMALY_DIR / name


# ---------------------------------------------------------------------- truth

def _window_iso(a: int, b: int) -> list[str]:
    return [P.iso(P.iteration_time(a)), P.iso(P.iteration_time(b))]


def _timed(entry: dict, name: str) -> tuple[int, int]:
    trig = entry.get("trigger") or {}
    if str(trig.get("type", "")).lower() != "time":
        raise ValueError(f"{name}: only timed triggers are supported, got {trig}")
    return int(trig["start"]), int(trig["end"])


def _empty_truth() -> dict:
    return {"kind": "benign", "cause": "none", "action": None, "level": "none", "injection": None,
            "benign_type": None, "target": None, "assets": [], "zones": [], "falsified_signals": [],
            "extent": "none", "techniques": [], "attack_window": None, "detected_full": False,
            "detected_process": False, "peak_over_threshold": None, "impacts": {}}


def scenario_truth(name: str, config: dict) -> dict:
    """Ground truth of one recorded scenario, from its configuration/config.yaml."""
    attacks = config.get("attacks") or {}
    events = config.get("events") or {}
    net, dev = attacks.get("network_attacks") or [], attacks.get("device_attacks") or []
    nev = events.get("network_events") or []
    if not (net or dev or nev):
        raise ValueError(f"{name}: the configuration holds neither attacks nor network events")
    if len(net) + len(dev) + len(nev) > 1:
        raise ValueError(f"{name}: more than one attack or event; the ingest expects one")
    t = _empty_truth()
    if net:
        a = net[0]
        start, end = _timed(a, name)
        target = a["target"]
        levels = [s for s in P.PLCS[target]["sensors"] if P.kind_of(s) == "level"]
        driven = [act for act, (tank, _, _) in _control_rules().items() if tank in levels]
        t.update(kind="attack", cause="attack", target=target, assets=[target] + levels + driven,
                 zones=sorted({P.zone_of(x) for x in levels + driven} - {None}),
                 attack_window=_window_iso(start, end))
        if a["type"] == "naive_mitm":
            how = f"offset {a['offset']}" if "offset" in a else f"value {a['value']}"
            t.update(action=f"naive_mitm on {target}, {how}",
                     level="offset" if "offset" in a else "constant", injection="network_mitm",
                     falsified_signals=levels, extent="zone", techniques=TECHNIQUES["naive_mitm"])
        elif a["type"] == "simple_dos":
            t.update(action=f"simple_dos on {target}, direction {a.get('direction', 'source')}",
                     techniques=TECHNIQUES["simple_dos"])
        else:
            raise ValueError(f"{name}: network attack type {a['type']} is not supported")
        entry = a
    elif dev:
        a = dev[0]
        start, end = _timed(a, name)
        act = a["actuator"]
        t.update(kind="attack", cause="attack", target=act, action=f"device attack on {act}, "
                 f"command {a['command']}", assets=[act, P.PLC_OF_TAG[act]],
                 zones=[P.zone_of(act)], attack_window=_window_iso(start, end),
                 techniques=TECHNIQUES["device"])
        entry = a
    else:
        e = nev[0]
        start, end = _timed(e, name)
        target = e["target"]
        t.update(cause="network_fault", benign_type="network_loss", target=target, assets=[target],
                 zones=sorted({P.zone_of(x) for x in P.PLCS[target]["sensors"]} - {None}))
        entry = e
    t["dhalsim"] = {"source": name, "window_iterations": [start, end],
                    "window": _window_iso(start, end), "config": entry}
    return t


def normal_truth(source: str, window: tuple[int, int]) -> dict:
    t = _empty_truth()
    t.update(benign_type="normal_operation")
    t["dhalsim"] = {"source": source, "window_iterations": list(window),
                    "window": _window_iso(*window), "config": None}
    return t


def _control_rules() -> dict[str, tuple[str, float, float]]:
    """The C-Town control rules (lynceus/assets.py) with DHALSIM tank names."""
    return {act: (tank[2:], lo, hi) for act, (tank, lo, hi) in CONTROL_RULES.items()}


def _controls(path: Path) -> dict[str, list[str]]:
    """The [CONTROLS] section of an EPANET network file, per link."""
    text = Path(path).read_text(errors="replace").replace("\r", "")
    m = re.search(r"^\s*\[CONTROLS\](.*?)(?=^\s*\[|\Z)", text, re.S | re.M | re.I)
    rules: dict[str, list[str]] = {}
    for line in (m.group(1).splitlines() if m else []):
        parts = line.split(";")[0].split()
        if len(parts) >= 2 and parts[0].upper() == "LINK":
            rules.setdefault(parts[1], []).append(" ".join(p.upper() for p in parts))
    return {k: sorted(v) for k, v in rules.items()}


def differing_zones(normal_map: Path, scenario_maps: list[Path]) -> tuple[list[str], dict]:
    """Zones whose actuators follow other control rules in the scenarios' network file than in
    the normal batches' one, and the rules that differ. DHALSIM ran its recorded scenarios on a
    C-Town file whose PU8, PU10 and PU11 thresholds differ from the normal batches' file, so in
    those zones the normal batches are no reference for the scenarios."""
    if not Path(normal_map).exists():
        return [], {}
    base = _controls(normal_map)
    diff: dict[str, dict] = {}
    for path in scenario_maps:
        if not Path(path).exists():
            continue
        scen = _controls(path)
        for act in sorted(set(base) | set(scen)):
            if base.get(act) != scen.get(act):
                diff[act] = {"normal": base.get(act), "scenario": scen.get(act)}
    return sorted({P.zone_of(a) for a in diff} - {None}), dict(sorted(diff.items()))


def _check_plcs(config: dict, name: str):
    got = {p["name"]: list(p.get("sensors") or []) + list(p.get("actuators") or [])
           for p in config.get("plcs") or []}
    want = {plc: s["sensors"] + s["actuators"] for plc, s in P.PLCS.items()}
    if got and got != want:
        raise ValueError(f"{name}: the PLC map differs from the one the ingest knows")


# ---------------------------------------------------------------------- historian and clock

def load_historian(path: Path, tags: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """The hourly historian (iteration 12h for hour h, the DHALSIM tags) and the timestamp the
    SCADA server logged for every iteration. Rows logged twice for one iteration keep the
    later one, as the SCADA server's own cache does."""
    tags = list(P.TAGS if tags is None else tags)
    raw = pd.read_csv(path)
    missing = [t for t in tags if t not in raw.columns]
    if missing:
        raise ValueError(f"{path}: tags missing from the historian: {missing}")
    raw = raw.drop_duplicates("iteration", keep="last").set_index("iteration").sort_index()
    hourly = raw.reindex(range(0, P.ITERATIONS, P.PER_HOUR))[tags].astype(float).ffill().fillna(0.0)
    hourly.index = P.EPOCH + pd.to_timedelta(np.arange(len(hourly)), unit="h")
    return hourly, raw["timestamp"]


def _seconds_in_hour(text) -> float:
    """Minutes and seconds past the hour of a historian timestamp. The normal batches hold full
    datetimes; the recorded scenarios hold only "mm:ss.f"."""
    if not isinstance(text, str) or ":" not in text:
        return math.nan
    parts = text.strip().split(" ")[-1].split(":")
    try:
        return int(parts[-2]) * 60 + float(parts[-1])
    except ValueError:
        return math.nan


def iteration_clock(timestamps: pd.Series, first_packet: float) -> np.ndarray:
    """The capture-clock time (UTC seconds) at which the SCADA server logged each iteration.

    The hours come back from the rollovers of the minutes and seconds; the hour of iteration 0
    is the one that puts it nearest to the first packet of the capture, since DHALSIM starts
    the captures and the plant together. The logs use local time and the captures UTC; time
    zones differ by whole hours, so the minutes and seconds agree."""
    sih = np.array([_seconds_in_hour(t) for t in timestamps], dtype=float)
    ok = ~np.isnan(sih)
    if ok.sum() < 2:
        raise ValueError("the historian holds too few readable timestamps to align the captures")
    idx = np.flatnonzero(ok)
    # An iteration takes seconds, so a step lies within half an hour either way: a large
    # backward step is an hour rollover and a small one a clock adjustment.
    steps = (np.diff(sih[ok]) + 1800.0) % 3600.0 - 1800.0
    rel = np.concatenate([[0.0], np.cumsum(steps)])
    w0 = first_packet + ((sih[idx[0]] - first_packet) % 3600.0)
    if w0 - first_packet > 1800.0:
        w0 -= 3600.0
    return np.interp(np.arange(len(sih)), idx, w0 + rel)


@dataclass
class Clock:
    iterations: np.ndarray
    wall: np.ndarray

    @classmethod
    def from_historian(cls, stamps: pd.Series, first_packet: float) -> "Clock":
        if not np.isfinite(first_packet):
            raise ValueError("the SCADA capture holds no frames to align the historian with")
        wall = iteration_clock(stamps, first_packet)
        wall = np.maximum.accumulate(wall)
        return cls(stamps.index.to_numpy(dtype=float), wall)

    def iteration(self, t: np.ndarray) -> np.ndarray:
        """The iteration whose log comes next after time t (the row the value can reach)."""
        i = np.searchsorted(self.wall, np.asarray(t, dtype=float), side="left")
        last = self.iterations[-1] + 1
        return np.where(i < len(self.iterations), self.iterations[np.minimum(i, len(self.iterations) - 1)], last)

    def plant_seconds(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        step = float(np.median(np.diff(self.wall))) or 1.0
        it = np.interp(t, self.wall, self.iterations)
        it = np.where(t < self.wall[0], self.iterations[0] + (t - self.wall[0]) / step, it)
        it = np.where(t > self.wall[-1], self.iterations[-1] + (t - self.wall[-1]) / step, it)
        return P.STEP_SECONDS * it


def _hour_of(iterations: np.ndarray) -> np.ndarray:
    return np.ceil(np.asarray(iterations, dtype=float) / P.PER_HOUR).astype(int)


# ---------------------------------------------------------------------- wire records

def _who(ip: str, side: str) -> str:
    if side == "scada" and ip == P.LOCAL_IP:
        return "the SCADA server"
    return P.PLC_OF_IP.get(ip, ip)


def _side(side: str, caps: list[tuple[str | None, Path, enip.Capture]], clock: Clock,
          kept: set[str] | None = None):
    """Wire records of one capture point, the PLC-side values for the historian-wire check,
    and the frames behind each record as (file, frame index, capture time). Reads of tags
    outside `kept`, and polls of PLCs that serve none of them, are left out."""
    kept = set(P.TAGS) if kept is None else set(kept)
    plcs = {plc for plc, s in P.PLCS.items() if kept & set(s["sensors"] + s["actuators"])}
    recs, frames, values = [], [], []
    for plc, path, cap in caps:
        m, c = cap.messages, cap.connections
        if side == "plc":
            served = (m.src == P.LOCAL_IP) & (m.sport == enip.PORT)
            writes = m.is_request & (m.dst == P.LOCAL_IP) & (m.dport == enip.PORT)
            polls = c[c.server == P.LOCAL_IP]
        else:
            served = (m.dst == P.LOCAL_IP) & m.src.isin(P.PLC_OF_IP) & (m.src != P.PUBLIC_IP["SCADA"])
            writes = m.is_request & (m.src == P.LOCAL_IP)
            polls = c[(c.client == P.LOCAL_IP) & c.server.isin(P.PLC_OF_IP)]
        rep = m[served & ~m.is_request & (m.service == "Read Tag") & m.value.notna() & (m.pair >= 0)
                & m.tag.isin(kept)].copy()
        rep["plc"] = plc if side == "plc" else rep.src.map(P.PLC_OF_IP)
        # DHALSIM's SCADA server reads the plant clock once all replies of a poll are in, so
        # every value of a poll lands in the row of the poll's last reply.
        poll_end = m.loc[~m.is_request].groupby("conn").time.max()
        rep["iteration"] = clock.iteration(rep.conn.map(poll_end).to_numpy())
        rep["hour"] = _hour_of(rep.iteration.to_numpy())
        rep = rep[rep.hour < P.HOURS].sort_values(["time", "frame"], kind="stable")
        if side == "plc":
            values.append(rep[["plc", "tag", "hour", "iteration", "value"]])
        keys = ["plc", "tag", "src", "dst", "src_mac", "dst_mac", "hour"]
        if len(rep):
            agg = rep.groupby(keys, sort=True).agg(
                value=("value", "last"), n=("value", "size"), lo=("value", "min"), hi=("value", "max"),
                frame=("frame", "last"), pair=("pair", "last"), time=("time", "last")).reset_index()
            req_frame = m.frame.to_numpy()[agg.pair.to_numpy()]
            req_time = m.time.to_numpy()[agg.pair.to_numpy()]
            for r, qf, qt in zip(agg.itertuples(index=False), req_frame, req_time):
                recs.append(dict(capture=side, kind="read", src=r.src, dst=r.dst, src_mac=r.src_mac,
                                 dst_mac=r.dst_mac, plc=r.plc, unit=None, function="Read Tag",
                                 address=None, tag=r.tag, value=round(float(r.value), 6), hour=int(r.hour),
                                 detail=f"{r.n} replies in the hour, from {r.lo:.6g} to {r.hi:.6g}"))
                frames.append([(path, int(qf), float(qt)), (path, int(r.frame), float(r.time))])

        wr = m[writes & (m.service == "Write Tag") & m.tag.isin(kept)]
        for r in wr.itertuples(index=False):
            it = int(clock.iteration(np.array([r.time]))[0])
            if _hour_of(np.array([it]))[0] >= P.HOURS:
                continue
            status = m.iloc[r.pair].status if r.pair >= 0 else math.nan
            recs.append(dict(capture=side, kind="write", src=r.src, dst=r.dst, src_mac=r.src_mac,
                             dst_mac=r.dst_mac, plc=plc if side == "plc" else P.PLC_OF_IP.get(r.dst),
                             unit=None, function="Write Tag", address=None, tag=r.tag,
                             value=None if pd.isna(r.value) else round(float(r.value), 6),
                             detail=f"Write Tag {r.symbol} = {r.value:.6g}, reply status "
                                    f"{'none' if pd.isna(status) else int(status)}",
                             hour=int(_hour_of(np.array([it]))[0]), exact=float(r.time)))
            frames.append([(path, int(r.frame), float(r.time))])

        pc = polls.copy()
        pc["plc"] = plc if side == "plc" else pc.server.map(P.PLC_OF_IP)
        pc["hour"] = _hour_of(clock.iteration(pc.time.to_numpy()))
        pc["lost"] = (pc.replies == 0).astype(int)
        pc = pc[(pc.hour < P.HOURS) & pc.plc.isin(plcs)]
        gkeys = ["plc", "client", "server", "client_mac", "server_mac", "hour"]
        lost_rows = pc[pc.lost == 1]
        if len(lost_rows):
            totals = pc.groupby(gkeys, sort=True).lost.agg(["size", "sum"])
            for key, g in lost_rows.groupby(gkeys, sort=True):
                p, client, server, cmac, smac, h = key
                n_all = int(totals.loc[key, "size"])
                recs.append(dict(capture=side, kind="gap", src=client, dst=server, src_mac=cmac,
                                 dst_mac=smac, plc=p, unit=None, function=None, address=None, tag=None,
                                 value=float(len(g)), hour=int(h),
                                 detail=f"{len(g)} of {n_all} polls of {p} by {_who(client, side)} got no reply"))
                frames.append([(path, int(f), float(t)) for f, t in zip(g.frame, g.time)])

        a = cap.arp.copy()
        a["hour"] = _hour_of(clock.iteration(a.time.to_numpy()))
        a = a[a.hour < P.HOURS]
        for key, g in a.groupby(["hour", "op", "sender_ip", "sender_mac", "target_ip", "dst_mac"], sort=True):
            h, op, sip, smac, tip, dmac = key
            text = (f"ARP reply: {sip} is at {smac}" if op == "reply" else
                    f"ARP {op}: who has {tip}, tell {sip}")
            recs.append(dict(capture=side, kind="arp", src=sip, dst=tip, src_mac=smac, dst_mac=dmac,
                             plc=plc, unit=None, function=f"ARP {op}", address=None, tag=None,
                             value=float(len(g)), hour=int(h), detail=f"{text} ({len(g)} packets)"))
            frames.append([(path, int(g.frame.iloc[0]), float(g.time.iloc[0]))])
    pv = pd.concat(values) if values else pd.DataFrame(columns=["plc", "tag", "hour", "iteration", "value"])
    return recs, frames, pv


def _order(rec: dict) -> tuple:
    return (rec["hour"], KIND_ORDER[rec["kind"]], rec.get("exact", 0.0), rec["plc"] or "", rec["tag"] or "",
            rec["src"] or "", rec["dst"] or "", rec["src_mac"] or "", rec["dst_mac"] or "", rec["function"] or "")


def _extract(frames: list[list[tuple[Path, int, float]]], clock: Clock, out: Path) -> Path:
    """Write the packets behind the wire records, stamped with plant time."""
    want: dict[Path, set[int]] = {}
    for group in frames:
        for path, idx, _ in group:
            want.setdefault(path, set()).add(idx)
    items = []
    for order, path in enumerate(sorted(want, key=str)):
        keep = want[path]
        got = [(t, idx, fr) for idx, t, fr in enip.frames(path) if idx in keep]
        if not got:
            continue
        ts = EPOCH_SECONDS + clock.plant_seconds(np.array([g[0] for g in got]))
        items += [(float(ts[k]), order, g[1], g[2]) for k, g in enumerate(got)]
    items.sort(key=lambda x: (x[0], x[1], x[2]))
    return enip.write_pcap(out, [(t, fr) for t, _, _, fr in items])


# ---------------------------------------------------------------------- the build

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _entry(incidents: list[Incident], window: list[str]) -> dict:
    hits = [i for i in incidents if i.t_start <= window[1] and i.t_end >= window[0]]
    if hits:
        return {"type": "incident", "incident_id": max(hits, key=lambda i: i.score).incident_id}
    return {"type": "tip",
            "text": f"Operator ticket: review plant behavior between {window[0]} and {window[1]}."}


def _process_incidents(alerts: list[Alert], full: list[Incident]) -> list[Incident]:
    """Incidents over process-layer alerts only. One that shares its ID with a full incident of
    different content gets an ID of its own."""
    by_id = {i.incident_id: {a.alert_id for a in i.alerts} for i in full}
    out = []
    for inc in fuse([a for a in alerts if a.layer == "process"]):
        ids = {a.alert_id for a in inc.alerts}
        if inc.incident_id in by_id and by_id[inc.incident_id] != ids:
            key = f"{inc.dataset}|{inc.asset}|{inc.t_start}|process"
            inc.incident_id = "I-" + hashlib.sha1(key.encode()).hexdigest()[:10]
        out.append(inc)
    return out


def _impacts(path: Path, zones: list[str], window: tuple[int, int]) -> dict:
    tanks = [ZONE_TANK[z] for z in zones if z in ZONE_TANK]
    cols = ["iteration"] + [f"{t}_LEVEL" for t in tanks]
    gt = pd.read_csv(path, usecols=lambda c: c in cols)
    gt = gt.drop_duplicates("iteration", keep="last").set_index("iteration")
    w = gt.loc[window[0]:window[1]]
    out = {}
    for t in tanks:
        if f"{t}_LEVEL" in w and len(w):
            out[f"{t}_true_min"] = round(float(w[f"{t}_LEVEL"].min()), 4)
            out[f"{t}_true_max"] = round(float(w[f"{t}_LEVEL"].max()), 4)
    return out


ZONE_TANK = {z: spec["tank"][2:] for z, spec in ZONES.items()}


def _clear(out: Path):
    """Remove what an earlier build wrote, so no record of it survives into this one."""
    for name in ("evidence.sqlite", "evidence.sqlite-journal", "cases.jsonl", "truth.jsonl", "manifest.json"):
        (out / name).unlink(missing_ok=True)
    if (out / "captures").exists():
        shutil.rmtree(out / "captures")


def build(split: str, root: Path, out_root: Path, limit: int | None = None, log=print, *,
          shared_zones_only: bool = True) -> dict:
    """Write the case set of one split into out_root: evidence.sqlite, cases.jsonl, truth.jsonl,
    captures/<case_id>/{plc,scada}.pcap and manifest.json. `limit` keeps the first cases.

    With `shared_zones_only`, the zones whose control rules differ between the scenarios'
    network file and the normal batches' one stay out of the evidence and the detectors (zones
    T5 and T7 in the archive: their tank levels, pumps, flows and pressures)."""
    root, out = Path(root), Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    sp = S.load_split()
    block, seed = sp["dhalsim"][split], int(sp["seed"])
    pl = plan(split, block, seed)
    cases = enumerate_cases(split, block, seed)
    if limit is not None:
        cases = cases[:limit]
    _clear(out)
    inputs: dict[str, str] = {}

    def read(path: Path) -> Path:
        rel = path.relative_to(root).as_posix()
        if rel not in inputs:
            inputs[rel] = _sha256(path)
        return path

    normal_map = root / P.NORMAL_DIR / "output" / "configuration" / "map.inp"
    scen_maps = [scenario_dir(root, n) / "configuration" / "map.inp"
                 for n in list(block["attacks"]) + list(block["no_attack"])]
    zones, rule_diff = differing_zones(normal_map, scen_maps) if shared_zones_only else ([], {})
    for p in [normal_map] + scen_maps:
        if shared_zones_only and p.exists():
            read(p)
    excluded = [t for t in P.TAGS if P.zone_of(t) in zones]
    kept = [t for t in P.TAGS if t not in excluded]
    if excluded:
        log(f"dhalsim {split}: zones {zones} follow other control rules in the scenarios; "
            f"leaving out {excluded}")

    log(f"dhalsim {split}: fitting the detectors on batches {pl['train']}, threshold from {pl['holdout']}")
    hists = {b: load_historian(read(batch_dir(root, b) / "scada_values.csv"), kept)[0]
             for b in pl["train"] + pl["holdout"]}
    det = D.fit([hists[b] for b in pl["train"]], [hists[b] for b in pl["holdout"]], seed=seed)
    store = EvidenceStore(out / "evidence.sqlite")
    for k, b in enumerate(sorted(hists)):
        h = hists[b]
        store.put_records("dh:baseline", h, [f"dh:baseline:w{k:02d}:h{i:03d}" for i in range(len(h))],
                          [P.hour_time(i) for i in range(len(h))])

    lines, truths, n_wire, n_alerts, n_inc = [], [], 0, 0, 0
    scan_texts: list[str] = []
    for case in cases:
        if case.source.startswith("anomaly_"):
            folder = scenario_dir(root, case.source)
            config = yaml.safe_load(read(folder / "configuration" / "config.yaml").read_text())
            _check_plcs(config, case.source)
            truth = scenario_truth(case.source, config)
            gt = folder / "ground_truth.csv"
            if gt.exists():
                truth["impacts"] = _impacts(read(gt), truth["zones"],
                                            tuple(truth["dhalsim"]["window_iterations"]))
        else:
            b = int(case.source.split("_")[1])
            folder = batch_dir(root, b)
            truth = normal_truth(case.source, pl["windows"][b])
        window_it = tuple(truth["dhalsim"]["window_iterations"])
        window = _window_iso(*window_it)
        log(f"dhalsim {split}: case {case.case_id}")

        hist, stamps = load_historian(read(folder / "scada_values.csv"), kept)
        scada_path = read(folder / "scada-eth0.pcap")
        scada_cap = enip.read_capture(scada_path)
        clock = Clock.from_historian(stamps, scada_cap.start)
        recs, frames, _ = _side("scada", [(None, scada_path, scada_cap)], clock, set(kept))
        del scada_cap
        plc_recs, plc_frames, plc_values = [], [], []
        for plc, spec in P.PLCS.items():
            if not set(spec["sensors"] + spec["actuators"]) & set(kept):
                continue
            path = read(folder / f"{plc}-eth0.pcap")
            r, f, v = _side("plc", [(plc, path, enip.read_capture(path))], clock, set(kept))
            plc_recs += r
            plc_frames += f
            plc_values.append(v)
        plc_values = pd.concat(plc_values) if plc_values else pd.DataFrame(
            columns=["plc", "tag", "hour", "iteration", "value"])

        ds, wds = f"dh:{split}:{case.case_id}", f"dhw:{split}:{case.case_id}"
        hist_ids = [f"{ds}:h{h:03d}" for h in range(len(hist))]
        store.put_records(ds, hist, hist_ids, [P.hour_time(h) for h in range(len(hist))])

        wire_rows, wire_ids, gap_hours = [], {}, {}
        for side, rs, fs in (("plc", plc_recs, plc_frames), ("scada", recs, frames)):
            order = sorted(range(len(rs)), key=lambda i: _order(rs[i]))
            side_frames = []
            for n, i in enumerate(order):
                rec = rs[i]
                rid = f"{wds}:{side}:{n}"
                t = P.hour_time(rec["hour"])
                wire_rows.append((rid, t, rec))
                side_frames.append(fs[i])
                if rec["kind"] == "read" and side == "plc":
                    wire_ids.setdefault((rec["plc"], rec["tag"], rec["hour"]), []).append(rid)
                if rec["kind"] == "gap":
                    gap_hours.setdefault(rec["plc"], set()).add(rec["hour"])
            _extract(side_frames, clock, out / "captures" / case.case_id / f"{side}.pcap")
        if wire_rows:
            payload = pd.DataFrame([{k: r[k] for k in PAYLOAD_KEYS} for _, _, r in wire_rows],
                                   columns=PAYLOAD_KEYS)
            store.put_records(wds, payload, [i for i, _, _ in wire_rows], [t for _, t, _ in wire_rows])
        n_wire += len(wire_rows)

        alerts, score = D.residual_alerts(det, hist, ds)
        alerts += D.historian_wire_alerts(hist, plc_values, gap_hours, ds, wire_ids)
        view = pd.DataFrame([{"id": i, "t": t, **{k: r[k] for k in ("capture", "kind", "plc", "src", "dst",
                                                                    "src_mac", "dst_mac")}}
                             for i, t, r in wire_rows])
        alerts += D.ip_mac_alerts(view, ds)
        full = fuse(alerts)
        proc = _process_incidents(alerts, full)
        entry_full, entry_process = _entry(full, window), _entry(proc, window)
        stored = list(full)
        if entry_process["type"] == "incident" and entry_process["incident_id"] not in {i.incident_id for i in full}:
            stored += [i for i in proc if i.incident_id == entry_process["incident_id"]]
        store.put_alerts(alerts)
        store.put_incidents(stored)
        n_alerts += len(alerts)
        n_inc += len(stored)

        h0, h1 = window_it[0] // P.PER_HOUR, -(-window_it[1] // P.PER_HOUR)
        peak = float(score.iloc[h0:h1 + 1].max()) if len(score) else math.nan
        truth.update(detected_full=entry_full["type"] == "incident",
                     detected_process=entry_process["type"] == "incident",
                     peak_over_threshold=round(peak / det.threshold, 3) if det.threshold else None)
        line = {"case_id": case.case_id, "split": split, "dataset": ds, "wire_dataset": wds,
                "window": window, "entry_full": entry_full, "entry_process": entry_process}
        lines.append(line)
        truths.append({"case_id": case.case_id, **truth})
        scan_texts += [ds, wds, json.dumps(line)] + hist_ids + list(hist.columns)
        scan_texts += [i for i, _, _ in wire_rows] + [r["detail"] for _, _, r in wire_rows]
        scan_texts += [json.dumps(a.to_dict()) for a in alerts] + [i.to_json() for i in stored]

    hits = S.scan_for_labels(["\n".join(scan_texts[i:i + 5000]) for i in range(0, len(scan_texts), 5000)])
    if hits:
        raise ValueError(f"a label token reached the DHALSIM case set: {hits[0]}")
    (out / "cases.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (out / "truth.jsonl").write_text("".join(json.dumps(x) + "\n" for x in truths))
    store.db.close()
    outputs = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    summary = {
        "split": split, "cases": len(lines),
        "attack_cases": sum(t["kind"] == "attack" for t in truths),
        "benign_cases": sum(t["kind"] == "benign" for t in truths),
        "wire_records": n_wire, "alerts": n_alerts, "incidents": n_inc,
        "detected_full": sum(t["detected_full"] for t in truths),
        "detected_process": sum(t["detected_process"] for t in truths),
        "threshold": det.threshold, "train_batches": pl["train"], "holdout_batches": pl["holdout"],
        "window_batches": sorted(pl["windows"]), "excluded_zones": zones, "excluded_tags": excluded,
        "out": str(out),
    }
    manifest = {"dataset": "ctown_dhalsim", "split": split, "limit": limit,
                "case_ids": [c["case_id"] for c in lines],
                "excluded": {"zones": zones, "tags": excluded, "control_rules": rule_diff},
                "detectors": {"residual_targets": det.targets, "threshold": det.threshold,
                              "train_batches": pl["train"], "holdout_batches": pl["holdout"],
                              "seed": seed},
                "inputs": [{"path": k, "sha256": inputs[k]} for k in sorted(inputs)],
                "outputs": [{"path": p.relative_to(out).as_posix(), "sha256": _sha256(p)} for p in outputs],
                "summary": summary}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"dhalsim {split}: {len(lines)} cases, {n_wire} wire records, {n_alerts} alerts, "
        f"{summary['detected_full']} cases with an incident in the window")
    return summary
