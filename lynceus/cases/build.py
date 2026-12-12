"""Case builder: one case set folder from the sealed case specs.

For every spec the builder simulates the case week, renders the modeled control network, parses
both captures, runs the detectors, fuses their alerts into incidents and writes a label-free
evidence store, with ground truth kept in separate files:

  evidence.sqlite   per case the historian `ct:<split>:<case_id>` (records h000 to h167, payload
                    the 43 plant columns), the wire records `ctw:<split>:<case_id>` of both
                    captures (`ctnet/wire.py`), the alerts and the incidents; once per set the
                    historian of the six held-out normal weeks of `redteam/blue.py` as
                    `ct:baseline` (records w<KK>:h<HHH>)
  cases.jsonl       what the agents read: case ID, split, datasets, window and two entry points
  truth.jsonl       ground truth, for scoring only
  traces.jsonl      for every attack case, the plant's actual and reported readings of its zone
                    from a day before to a day after the window, with the residual score and the
                    hourly flag of any detector, for the red-team page
  captures/<case_id>/{plc,scada}.pcap and captures/baseline/w<KK>/{plc,scada}.pcap
  manifest.json     what the build read and wrote, with SHA-256 hashes, and the parameters

Physics. Every concealment variant of one action shares the action's simulated week, and
`simulate_week` keeps each simulated week for the process, so the variants cost one simulation.
Each case also uses its normal week (same seed, no attack, no event) to judge physical impact as
the red-team campaign does. The network baseline (the writes and the IP-to-MAC bindings of normal
traffic) comes from rendering the held-out normal weeks with the same parameters.

Entry points. The highest-scoring incident whose window overlaps the case window becomes
`entry_full`; the same over incidents fused from process-layer alerts alone gives
`entry_process`; without such an incident the entry is an operator ticket that names only the
window. Ties go to the incident with more alerts, then the earlier start, then the smaller ID. A
process-only incident keeps its fused ID when it equals the incident of the full fusion with that
ID, and takes an ID hashed with the word "process" when that ID belongs to a different incident.
Both sets of incidents go into the store.

Label check. Before a case reaches the store, every dataset name, record ID, record payload,
alert, incident payload and `cases.jsonl` line passes `spec.scan_for_labels`; the first hit raises
ValueError and names it. The baseline records pass the same check.

The blue team comes from data/processed/models/sim_blue.pkl through `load_blue`, which reads the
pickle with lynceus classes even where it was written under the module path `janus`, and never
trains: a missing file stops the build instead of writing outside the case set folder.

Determinism. Simulation, rendering and detection draw only from seeded generators, and every file
is written in spec order, so two builds of the same specs give byte-identical files. The returned
summary holds counts and hashes, never paths or times, so repeated runs return the same summary.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import fusion
from ..assets import zone_sensors
from ..ctnet import render, wire
from ..ctnet.params import NetParams
from ..ctnet.views import concealed_columns, make_views
from ..detect.modbus_pcap import parse_pcap
from ..network import INP
from ..redteam import impact as RI
from ..redteam import blue as B
from ..redteam import sim
from ..redteam.plant import PLCS, attack_surface
from ..schema import Incident
from ..store import EvidenceStore
from . import benign as BN
from . import detect as D
from .spec import BENIGN_CAUSE, ROOT, SPLIT, T0, T1, enumerate_cases, scan_for_labels

START = pd.Timestamp("2030-01-01")
BASELINE_WEEKS, BASELINE_SEED0 = 6, 900
TRACE_PAD = 24
CAPTURES = ("plc", "scada")


def _iso(hour: int) -> str:
    return (START + pd.Timedelta(hours=hour)).isoformat()


WINDOW = [_iso(T0), _iso(T1)]


# ---------- physics ----------

@lru_cache(maxsize=64)
def _simulate(key: str) -> tuple[pd.DataFrame, dict]:
    a = json.loads(key)
    return sim.simulate(a["attack"], days=7, seed=a["seed"], start=str(START.date()),
                        benign=a["benign"])


RECORDING_SEED_OFFSET = 50000  # the attacker's recording: a normal week of its own seed


def recording_week(seed: int) -> pd.DataFrame:
    """The week before a case's week, as the attacker recorded it: a normal week of the plant
    with its own demand draw, which the replay plays back (redteam/sim.py, conceal)."""
    return simulate_week(None, seed + RECORDING_SEED_OFFSET)[0]


def simulate_week(attack: dict | None, seed: int, benign: dict | None = None):
    """One simulated case week (hourly readings, extra outputs), kept for the process."""
    df, extra = _simulate(json.dumps({"attack": attack, "seed": seed, "benign": benign},
                                     sort_keys=True))
    return df.copy(), extra


class _Unpickler(pickle.Unpickler):
    """Maps the module path `janus`, under which the stored blue team was pickled, onto
    `lynceus`; the classes it names (Blue, ResidualModel, ResidualConfig) are the same in both."""

    def find_class(self, module, name):
        if module == "janus" or module.startswith("janus."):
            module = "lynceus" + module[len("janus"):]
        return super().find_class(module, name)


def load_blue(path: Path | None = None):
    """The simulation blue team of `redteam/blue.py`, loaded with lynceus classes only."""
    path = Path(path or B.MODEL)
    if not path.exists():
        raise FileNotFoundError(f"the simulation blue team is missing at {path}; train it with "
                                "lynceus.redteam.blue.train() before building cases")
    with open(path, "rb") as f:
        return _Unpickler(f).load()


def normal_weeks(n: int = BASELINE_WEEKS, log=print) -> list[pd.DataFrame]:
    """The held-out normal weeks on which `blue.train` sets the alert threshold."""
    log(f"simulating {n} held-out normal weeks")
    return B._normal_runs(n, BASELINE_SEED0)


@lru_cache(maxsize=1)
def _surface() -> dict:
    return {a.action_id: a for a in attack_surface()}


def attack_of(spec) -> dict:
    a = _surface()[spec.action]
    return {"action": a.action_id, "kind": a.kind, "intent": a.intent, "plc": a.plc,
            "zone": a.zone, "actuators": RI.actuators(a), "t0": T0, "t1": T1}


def physics(spec) -> dict:
    """The case week: actual readings, the measured readings the plant reports before any
    concealment, the normal week of the same seed, and the attack or benign event."""
    base, base_x = simulate_week(None, spec.seed)
    if spec.kind == "attack":
        att = attack_of(spec)
        true, x = simulate_week({k: att[k] for k in ("kind", "intent", "actuators", "t0", "t1")},
                                spec.seed)
        return {"attack": att, "event": None, "true": true, "extra": x, "measured": true,
                "base": base, "base_extra": base_x}
    ev = BN.event_of(spec)
    if ev["type"] == "sensor_stuck":
        ev["value"] = float(base[ev["target"]].iloc[ev["t0"]])
    att, hook = BN.sim_inputs(ev, base)
    true, x = simulate_week(att, spec.seed, hook) if (att or hook) else (base.copy(), base_x)
    return {"attack": None, "event": ev, "true": true, "extra": x,
            "measured": BN.apply_sensor_fault(true, ev), "base": base, "base_extra": base_x}


# ---------- entry points, incidents, labels ----------

def pick_entry(incidents, window) -> dict:
    """The entry of a case: the top incident overlapping the window, else an operator ticket."""
    w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    over = [i for i in incidents if pd.Timestamp(i.t_start) <= w1 and pd.Timestamp(i.t_end) >= w0]
    if not over:
        return {"type": "tip", "text": "Operator ticket: review plant behavior between "
                                       f"{window[0]} and {window[1]}."}
    best = min(over, key=lambda i: (-i.score, -len(i.alerts), pd.Timestamp(i.t_start),
                                    i.incident_id))
    return {"type": "incident", "incident_id": best.incident_id}


def process_incidents(alerts, incidents: list[Incident]) -> list[Incident]:
    """Incidents fused from the process-layer alerts alone (module doc on their IDs)."""
    by_id = {i.incident_id: i for i in incidents}
    out = []
    for inc in fusion.fuse([a for a in alerts if a.layer == "process"]):
        same = by_id.get(inc.incident_id)
        ids = {a.alert_id for a in inc.alerts}
        if same is not None and {a.alert_id for a in same.alerts} != ids:
            key = f"{inc.dataset}|{inc.asset}|{inc.t_start}|process"
            inc = Incident("I-" + hashlib.sha1(key.encode()).hexdigest()[:10], inc.dataset,
                           inc.asset, inc.t_start, inc.t_end, inc.layers, inc.score, inc.alerts)
        out.append(inc)
    return out


def check_labels(groups: dict) -> None:
    """Raise ValueError naming the first label token found in any group of texts."""
    for what, texts in groups.items():
        hits = scan_for_labels(["\n".join(texts)])
        if hits:
            raise ValueError(f"label token in {what}: {hits[0]}")


# ---------- truth and traces ----------

def _truth(spec, ph: dict, flags: pd.DataFrame, peak: float) -> dict:
    full = flags.any(axis=1) if len(flags.columns) else pd.Series(False, index=flags.index)
    proc_cols = [c for c in flags.columns if c in D.PROCESS_DETECTORS]
    proc = flags[proc_cols].any(axis=1) if proc_cols else pd.Series(False, index=flags.index)
    if spec.kind == "attack":
        att, a = ph["attack"], _surface()[spec.action]
        level = f"L_{att['zone']}"
        spoof = att["kind"].startswith("spoof")
        sender = PLCS[att["plc"]]["receives"].get(level) if spoof else None
        techniques = set(a.techniques)
        if spec.level != "none":
            techniques |= {"T0856", "T0832"}
        if spec.injection == "network_mitm":
            techniques.add("T0830")
        cause, zones = "attack", [att["zone"]]
        assets = sorted(set(att["actuators"]) | {att["zone"], att["plc"]} | ({sender} - {None}))
        falsified = concealed_columns(att["zone"], spec.level)
        extent = {"none": "none", "replay_plant": "plant"}.get(spec.level, "zone")
        impacts = RI.impact(ph["true"], ph["extra"], ph["base"], ph["base_extra"], a,
                             att["actuators"])
        window = WINDOW
    else:
        cause, zones = BENIGN_CAUSE[spec.benign_type], BN.zones_of_target(spec.target)
        assets, falsified, extent, techniques = sorted({spec.target, *zones}), [], "none", set()
        impacts = BN.impacts(ph["true"], ph["extra"], ph["base"], ph["base_extra"])
        window = None
    return {"case_id": spec.case_id, "kind": spec.kind, "cause": cause, "action": spec.action,
            "level": spec.level, "injection": spec.injection, "benign_type": spec.benign_type,
            "target": spec.target, "assets": assets, "zones": zones,
            "falsified_signals": falsified, "extent": extent, "techniques": sorted(techniques),
            "attack_window": window, "detected_full": bool(full.iloc[T0:T1].any()),
            "detected_process": bool(proc.iloc[T0:T1].any()), "peak_over_threshold": peak,
            "impacts": impacts}


def _trace(spec, ph: dict, hist: pd.DataFrame, det, flags: pd.DataFrame) -> dict:
    full = flags.any(axis=1) if len(flags.columns) else pd.Series(False, index=flags.index)
    lo, hi = max(0, T0 - TRACE_PAD), min(len(hist), T1 + TRACE_PAD)
    cols = zone_sensors(ph["attack"]["zone"])
    win = full.iloc[T0:T1 + 12].to_numpy()
    first = int(np.argmax(win)) if win.any() else None
    top = [] if first is None else list(
        det.z.iloc[T0 + first].sort_values(ascending=False).index[:3])
    return {"case_id": spec.case_id, "trace_start": lo, "window": [T0, T1],
            "detected": first is not None and first < T1 - T0, "ttd_hours": first,
            "detected_after_end": first is not None and first >= T1 - T0,
            "detectors": [c for c in flags.columns if flags[c].iloc[T0:T1 + 12].any()],
            "top_sensors": top,
            "true": {c: [round(float(v), 2) for v in ph["true"][c].iloc[lo:hi]] for c in cols},
            "reported": {c: [round(float(v), 2) for v in hist[c].iloc[lo:hi]] for c in cols},
            "score": [round(float(v), 2) for v in det.score.iloc[lo:hi]],
            "flag": [int(v) for v in full.iloc[lo:hi]]}


# ---------- the build ----------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wire_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([[r[k] for k in wire.PAYLOAD_KEYS] for r in records],
                        columns=list(wire.PAYLOAD_KEYS), dtype=object)


def _capture(views, spec, attack, event, params, cap_dir, seed, dataset):
    paths = render.render_case(views, spec, attack, event, params, cap_dir, seed)
    parsed = {cap: parse_pcap(paths[cap]) for cap in CAPTURES}
    start = views["historian"].index[0]
    records = []
    for cap in CAPTURES:
        records += wire.wire_records(parsed[cap], cap, dataset, start, params.poll_seconds)
    hist = wire.scada_historian(views["historian"], parsed["scada"], start, params.poll_seconds)
    return paths, records, hist


def _baseline(store: EvidenceStore, out_root: Path, params: NetParams, log) -> tuple:
    weeks = normal_weeks(BASELINE_WEEKS, log)
    records, n = [], 0
    for k, week in enumerate(weeks):
        views = make_views(week, "T1", T0, T1, "none", None, BASELINE_SEED0 + k)
        _, recs, hist = _capture(views, None, None, None, params,
                                 out_root / "captures" / "baseline" / f"w{k:02d}",
                                 BASELINE_SEED0 + k, "ctw:baseline")
        ids = [f"ct:baseline:w{k:02d}:h{h:03d}" for h in range(len(hist))]
        check_labels({"baseline record IDs": ids})
        store.put_records("ct:baseline", hist, ids, [t.isoformat() for t in hist.index])
        records += recs
        n += len(ids)
    return D.NetBaseline.learn(records), len(weeks), n


def build_cases(specs, out_root: Path, params: NetParams, log=print, split: str | None = None,
                subset: str | None = None, limit: int | None = None) -> dict:
    """Build the case set of the given specs into out_root (module doc)."""
    out_root = Path(out_root)
    for name in ("evidence.sqlite", "cases.jsonl", "truth.jsonl"):
        if (out_root / name).exists():
            raise FileExistsError(f"{out_root / name} exists; build into a fresh folder")
    blue = load_blue()
    out_root.mkdir(parents=True, exist_ok=True)
    store = EvidenceStore(out_root / "evidence.sqlite")
    net_base, n_weeks, n_base = _baseline(store, out_root, params, log)
    lines, truths, traces = [], [], []
    counts = {"records": n_base, "alerts": 0, "incidents": 0}
    for i, spec in enumerate(specs):
        ph = physics(spec)
        att, ev = ph["attack"], ph["event"]
        views = make_views(ph["measured"], att["zone"] if att else "T1", T0, T1, spec.level,
                           spec.injection, spec.seed,
                           recording=recording_week(spec.seed) if spec.level != "none" else None)
        hds, wds = f"ct:{spec.split}:{spec.case_id}", f"ctw:{spec.split}:{spec.case_id}"
        _, records, hist = _capture(views, spec, att, ev, params,
                                    out_root / "captures" / spec.case_id, spec.seed, wds)
        det = D.analyze_case(blue, {**views, "historian": hist}, records, net_base, hds)
        incidents = fusion.fuse(det.alerts)
        proc = process_incidents(det.alerts, incidents)
        line = {"case_id": spec.case_id, "split": spec.split, "dataset": hds, "wire_dataset": wds,
                "window": WINDOW, "entry_full": pick_entry(incidents, WINDOW),
                "entry_process": pick_entry(proc, WINDOW)}
        stored = {inc.incident_id: inc for inc in incidents + proc}
        hist_ids = [f"{hds}:h{h:03d}" for h in range(len(hist))]
        check_labels({
            "dataset names": [hds, wds],
            "record IDs": hist_ids + [r["id"] for r in records],
            "record payloads": [json.dumps({k: r[k] for k in wire.PAYLOAD_KEYS}) for r in records],
            "alerts": [json.dumps(a.to_dict()) for a in det.alerts],
            "incident payloads": [inc.to_json() for inc in stored.values()],
            "cases.jsonl": [json.dumps(line)]})
        store.put_records(hds, hist, hist_ids, [t.isoformat() for t in hist.index])
        store.put_records(wds, _wire_frame(records), [r["id"] for r in records],
                          [r["t"] for r in records])
        store.put_alerts(det.alerts)
        store.put_incidents(list(stored.values()))
        flags = D.hourly_flags(det.alerts, hist.index)
        peak = round(float(det.score.iloc[T0:T1].max()) / blue.threshold, 3)
        lines.append(line)
        truths.append(_truth(spec, ph, flags, peak))
        if spec.kind == "attack":
            traces.append(_trace(spec, ph, hist, det, flags))
        counts["records"] += len(hist_ids) + len(records)
        counts["alerts"] += len(det.alerts)
        counts["incidents"] += len(stored)
        log(f"[{i + 1}/{len(specs)}] {spec.case_id}: {len(det.alerts)} alerts, entry "
            f"{line['entry_full']['type']} / {line['entry_process']['type']}")
    store.db.close()
    for name, rows in (("cases.jsonl", lines), ("truth.jsonl", truths), ("traces.jsonl", traces)):
        (out_root / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ids = [s.case_id for s in specs]
    outputs = ["cases.jsonl", "truth.jsonl", "traces.jsonl", "evidence.sqlite"]
    outputs += [f"captures/baseline/w{k:02d}/{cap}.pcap"
                for k in range(n_weeks) for cap in CAPTURES]
    outputs += [f"captures/{c}/{cap}.pcap" for c in ids for cap in CAPTURES]
    manifest = {
        "split": split or (specs[0].split if specs else None), "subset": subset, "limit": limit,
        "cases": len(specs), "case_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "params": params.to_dict(), "baseline_weeks": n_weeks,
        "detectors": {"process": list(D.PROCESS_DETECTORS), "network": list(D.NETWORK_DETECTORS)},
        "inputs": [{"path": str(p.relative_to(ROOT)), "sha256": _sha256(p)}
                   for p in (INP, B.MODEL, SPLIT)],
        "outputs": [{"path": o, "sha256": _sha256(out_root / o)} for o in outputs]}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = {"split": manifest["split"], "subset": subset, "limit": limit, "cases": len(specs),
               "attack_cases": sum(s.kind == "attack" for s in specs),
               "benign_cases": sum(s.kind == "benign" for s in specs),
               "entry_full_incidents": sum(l["entry_full"]["type"] == "incident" for l in lines),
               "entry_process_incidents": sum(l["entry_process"]["type"] == "incident"
                                              for l in lines),
               "detected_full": sum(t["detected_full"] for t in truths),
               "detected_process": sum(t["detected_process"] for t in truths),
               **counts, "replay_detector": D.REPLAY_DETECTOR,
               "manifest_sha256": _sha256(out_root / "manifest.json")}
    log(f"case set: {len(specs)} cases, {counts['records']} records, {counts['alerts']} alerts")
    return summary


def build(split: str, subset: str, out_root: Path, params: NetParams, limit: int | None = None,
          log=print) -> dict:
    """Build the case set of a split and subset; `limit` keeps the first specs (smoke slices)."""
    specs = enumerate_cases(split, subset)
    if limit is not None:
        specs = specs[:limit]
    return build_cases(specs, out_root, params, log=log, split=split, subset=subset, limit=limit)
