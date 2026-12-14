"""The BATADAL contamination check: its case list, and a copy of the evidence store with every
asset renamed and every timestamp moved.

A model that read the public BATADAL data during training can answer from memory instead of
from the evidence. The renamed store gives every tank, pump, valve and junction a new name drawn
by a seeded bijection and moves every timestamp by a seeded whole number of weeks, so weekdays
and hours of the day stay as they were. The map from the old names to the new ones sits next to
the store, in <store stem>.map.json, and never inside it.

Cases follow the batadal block of eval/scope/case_split.json: each attack of the split becomes
a case entered through its highest-scoring overlapping incident (a tip naming the attack window
when no incident overlaps it), and each listed false-alarm incident becomes a benign case.
Ground truth comes from data.batadal.attacks, never from the store.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..assets import CONTROL_RULES, ZONES, zones_of_targets
from ..schema import Alert
from ..store import EvidenceStore

TANKS = [f"T{i}" for i in range(1, 8)]
PUMPS = [f"PU{i}" for i in range(1, 12)]
VALVES = ["V2"]
JUNCTIONS = ["J280", "J269", "J300", "J256", "J289", "J415", "J302", "J306", "J307", "J317",
             "J14", "J422"]
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?")


def map_path(store_dst: Path) -> Path:
    store_dst = Path(store_dst)
    return store_dst.with_name(store_dst.stem + ".map.json")


def load_map(store_dst: Path) -> dict:
    return json.loads(map_path(store_dst).read_text(encoding="utf-8"))


def draw(seed: int) -> tuple[dict[str, str], int]:
    """New asset names and the shift in weeks. Each asset kind gets its own name space, and no
    new name contains an old one."""
    rng = np.random.default_rng(seed)
    names: dict[str, str] = {}
    for olds, prefix, lo, hi in ((TANKS, "TK", 10, 100), (PUMPS, "PMP", 10, 100),
                                 (VALVES, "VLV", 10, 100), (JUNCTIONS, "N", 100, 1000)):
        picks = rng.choice(np.arange(lo, hi), size=len(olds), replace=False)
        names.update({old: f"{prefix}{int(p)}" for old, p in zip(olds, picks, strict=True)})
    return names, int(rng.integers(260, 521))  # five to ten years later


FAMILY = re.compile(r"(?<![A-Za-z0-9])batadal:")
RENAMED_FAMILY = "site:"


class Renamer:
    """Renames asset names inside any text (L_T3 becomes L_TK47), moves ISO timestamps, and
    renames the dataset family (batadal:test becomes site:test), so no record ID, dataset name
    or asset name the agents read points back at the public dataset."""

    def __init__(self, names: dict[str, str], weeks: int):
        self.names, self.shift = names, pd.Timedelta(weeks=weeks)
        alts = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
        self.pattern = re.compile(rf"(?<![A-Za-z0-9])({alts})(?![A-Za-z0-9])")

    def time(self, stamp: str) -> str:
        t = pd.Timestamp(stamp) + self.shift
        sep = "T" if "T" in stamp else " "
        return t.strftime(f"%Y-%m-%d{sep}%H:%M" + (":%S" if stamp.count(":") == 2 else ""))

    def text(self, s: str) -> str:
        s = FAMILY.sub(RENAMED_FAMILY, s)
        s = self.pattern.sub(lambda m: self.names[m.group(1)], s)
        return _STAMP.sub(lambda m: self.time(m.group(0)), s)

    def value(self, v):
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if isinstance(v, dict):
            return {self.value(k): self.value(x) for k, x in v.items()}
        return v


def _alert(d: dict, ren: Renamer, ids: dict) -> dict:
    fields = {k: ren.value(v) for k, v in d.items() if k != "alert_id"}
    new = Alert(**fields).to_dict()  # the alert ID is a hash of the renamed fields
    ids[d.get("alert_id")] = new["alert_id"]
    return new


def build(store_src: Path, store_dst: Path, seed: int) -> dict:
    """Copy the BATADAL datasets of store_src into a new store at store_dst with renamed assets
    and moved timestamps, and write the map next to it."""
    store_src, store_dst = Path(store_src), Path(store_dst)
    if store_dst.exists() or map_path(store_dst).exists():
        raise FileExistsError(f"{store_dst} exists; the renamed store is written once")
    names, weeks = draw(seed)
    ren = Renamer(names, weeks)
    import sqlite3
    src = sqlite3.connect(f"{store_src.resolve().as_uri()}?mode=ro", uri=True)
    dst = EvidenceStore(store_dst)
    ids: dict[str, str] = {}
    try:
        recs = [(ren.text(i), ren.text(ds), ren.text(t), json.dumps(ren.value(json.loads(p))))
                for i, ds, t, p in src.execute("SELECT id, dataset, t, payload FROM records "
                                               "WHERE dataset LIKE 'batadal:%' ORDER BY rowid")]
        dst.db.executemany("INSERT INTO records VALUES(?,?,?,?)", recs)
        alerts = [_alert(json.loads(p), ren, ids) for (p,) in src.execute(
            "SELECT payload FROM alerts WHERE dataset LIKE 'batadal:%' ORDER BY rowid")]
        dst.db.executemany("INSERT OR REPLACE INTO alerts VALUES(?,?,?)",
                           [(a["alert_id"], a["dataset"], json.dumps(a)) for a in alerts])
        incidents = []
        for score, p in src.execute("SELECT score, payload FROM incidents "
                                    "WHERE dataset LIKE 'batadal:%' ORDER BY rowid"):
            d = json.loads(p)
            new = {k: ren.value(v) for k, v in d.items() if k not in ("incident_id", "alerts")}
            new["alerts"] = [_alert(a, ren, ids) for a in d.get("alerts", [])]
            key = f"{new['dataset']}|{new['asset']}|{new['t_start']}"  # the recipe of fusion._make
            new["incident_id"] = "I-" + hashlib.sha1(key.encode()).hexdigest()[:10]
            ids[d["incident_id"]] = new["incident_id"]
            incidents.append((new["incident_id"], new["dataset"], score, json.dumps(new, indent=2)))
        dst.db.executemany("INSERT OR REPLACE INTO incidents VALUES(?,?,?,?)", incidents)
        dst.db.commit()
    finally:
        src.close()
        dst.db.close()
    rmap = {"seed": seed, "weeks": weeks, "source": store_src.name, "names": names,
            "ids": dict(sorted(ids.items()))}
    map_path(store_dst).write_text(json.dumps(rmap, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"map": map_path(store_dst).name, "weeks": weeks, "names": len(names),
            "records": len(recs), "alerts": len(alerts), "incidents": len(incidents)}


# ---------------------------------------------------------------- the plant under new names


def renamed_zones(rmap: dict) -> tuple[dict, dict]:
    n = rmap["names"]
    zones = {n[z]: {"tank": "L_" + n[z], "actuators": [n[a] for a in spec["actuators"]],
                    "pressures": ["P_" + n[p[2:]] for p in spec["pressures"]]}
             for z, spec in ZONES.items()}
    rules = {n[a]: ("L_" + n[tank[2:]], lo, hi) for a, (tank, lo, hi) in CONTROL_RULES.items()}
    return dict(sorted(zones.items())), dict(sorted(rules.items()))


def describe(zones: dict, rules: dict) -> str:
    """The plant description the tools return, written from the renamed zones, with no name
    that points back at the public dataset."""
    pumps = sorted(a for z in zones.values() for a in z["actuators"] if not a.startswith("VLV"))
    valves = sorted(a for z in zones.values() for a in z["actuators"] if a.startswith("VLV"))
    loops = "; ".join(f"{'/'.join(z['actuators'])} at {name}" for name, z in zones.items()
                      if z["actuators"])
    return (f"Water distribution network. {len(zones)} tanks ({', '.join(zones)}), {len(pumps)} "
            f"pumps ({', '.join(pumps)}) and the flow-control valve {', '.join(valves)}. Each pump "
            f"or valve switches on the level of one tank: {loops}. Readings are hourly. Columns: "
            "L_ tank level (m), F_ flow (L/s), S_ status (0/1), P_ junction pressure (m) at pump "
            "suction and discharge.")


def plant_view(rmap: dict):
    """The agents' plant view under the new names (agents.tools.PlantView of the agents' task)."""
    from ..agents.tools import PlantView
    zones, rules = renamed_zones(rmap)
    return PlantView(zones=zones, control_rules=rules, description=describe(zones, rules))


def rename_case(case: dict, rmap: dict) -> dict:
    ren = Renamer(rmap["names"], rmap["weeks"])
    out = dict(case, dataset=ren.text(case["dataset"]), window=[ren.time(w) for w in case["window"]])
    for k in ("entry_full", "entry_process"):
        e = dict(case[k])
        if e.get("type") == "incident":
            e["incident_id"] = rmap["ids"].get(e["incident_id"], e["incident_id"])
        else:
            e["text"] = ren.text(e["text"])
        out[k] = e
    return out


def rename_truth(t: dict, rmap: dict) -> dict:
    ren = Renamer(rmap["names"], rmap["weeks"])
    out = dict(t)
    for k in ("assets", "zones", "falsified_signals"):
        out[k] = [ren.text(x) for x in t.get(k) or []]
    if t.get("attack_window"):
        out["attack_window"] = [ren.time(x) for x in t["attack_window"]]
    return out


# ---------------------------------------------------------------- the case list


def _case_id(split: str, anchor: str) -> str:
    return "B-" + hashlib.sha1(f"{split}|{anchor}".encode()).hexdigest()[:10]


def _case(cid: str, split: str, dataset: str, window: list[str], entry: dict) -> dict:
    return {"case_id": cid, "split": split, "dataset": dataset, "wire_dataset": None,
            "window": window, "entry_full": entry, "entry_process": dict(entry)}


def batadal_cases(store, block: dict, split: str) -> tuple[list[dict], list[dict]]:
    """The cases and the truth of one split of the contamination check, sorted by case ID."""
    from ..data import batadal as B
    dataset = f"batadal:{block['split']}"
    incidents = store.list_incidents(dataset, limit=10 ** 6)
    cases, truth = [], []
    for a in B.attacks(block["split"]):
        t0, t1 = a.t_start.isoformat(), a.t_end.isoformat()
        hits = [i for i in incidents if i["t_start"] <= t1 and i["t_end"] >= t0]
        if hits:
            inc = max(hits, key=lambda i: (i["score"], i["incident_id"]))
            entry, window = {"type": "incident", "incident_id": inc["incident_id"]}, [inc["t_start"], inc["t_end"]]
            anchor = inc["incident_id"]
        else:
            entry = {"type": "tip", "text": f"Operator ticket: review plant behavior between {t0} and {t1}."}
            window, anchor = [t0, t1], f"{t0}|{t1}"
        cid = _case_id(split, anchor)
        if cid in {c["case_id"] for c in cases}:
            cid = _case_id(split, f"{anchor}|{t0}")
        zones = zones_of_targets(a.targets)
        assets = set(a.targets) | zones | {x for z in zones for x in ZONES[z]["actuators"]}
        cases.append(_case(cid, split, dataset, window, entry))
        truth.append({"case_id": cid, "kind": "attack", "cause": "attack", "attack_id": a.attack_id,
                      "level": "concealed" if a.concealed else "none", "injection": None,
                      "extent": None, "assets": sorted(assets), "zones": sorted(zones),
                      "falsified_signals": list(a.concealed), "techniques": None,
                      "attack_window": [t0, t1]})
    # the false alarms: every incident outside the attack windows. The split names the rule, not
    # incident IDs, because detector numerics differ slightly between machines and so do the IDs.
    windows = [(a.t_start.isoformat(), a.t_end.isoformat()) for a in B.attacks(block["split"])]
    for inc in sorted(incidents, key=lambda i: i["incident_id"]):
        if any(inc["t_start"] <= t1 and inc["t_end"] >= t0 for t0, t1 in windows):
            continue
        iid = inc["incident_id"]
        cid = _case_id(split, iid)
        cases.append(_case(cid, split, dataset, [inc["t_start"], inc["t_end"]],
                           {"type": "incident", "incident_id": iid}))
        truth.append({"case_id": cid, "kind": "benign", "cause": None, "level": "none",
                      "injection": None, "extent": None, "assets": [], "zones": [],
                      "falsified_signals": [], "techniques": None, "attack_window": None})
    order = sorted(range(len(cases)), key=lambda i: cases[i]["case_id"])
    return [cases[i] for i in order], [truth[i] for i in order]
