"""Evidence store (SQLite): the records every alert cites, plus alerts and incidents.

The agents read only through this class, so a different storage backend would not touch them.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import Alert, Incident

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "processed" / "evidence.sqlite"


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


class EvidenceStore:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, dataset TEXT, t TEXT,
                                               payload TEXT);
            CREATE INDEX IF NOT EXISTS rec_ds_t ON records(dataset, t);
            CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY, dataset TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS incidents(id TEXT PRIMARY KEY, dataset TEXT,
                                                 score REAL, payload TEXT);
            CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY, payload TEXT);
        """)

    # ---- writing (pipeline only; agents never call these) ----
    def put_records(self, dataset: str, df: pd.DataFrame, ids: list[str], times: list[str]):
        rows = [(i, dataset, t, json.dumps({k: _clean(v) for k, v in r.items()}))
                for i, t, r in zip(ids, times, df.to_dict("records"))]
        self.db.executemany("INSERT OR REPLACE INTO records VALUES(?,?,?,?)", rows)
        self.db.commit()

    def put_alerts(self, alerts: list[Alert]):
        self.db.executemany("INSERT OR REPLACE INTO alerts VALUES(?,?,?)",
                            [(a.alert_id, a.dataset, json.dumps(a.to_dict())) for a in alerts])
        self.db.commit()

    def put_incidents(self, incidents: list[Incident]):
        self.db.executemany("INSERT OR REPLACE INTO incidents VALUES(?,?,?,?)",
                            [(i.incident_id, i.dataset, i.score, i.to_json()) for i in incidents])
        self.db.commit()

    def put_report(self, incident_id: str, report: dict):
        self.db.execute("INSERT OR REPLACE INTO reports VALUES(?,?)",
                        (incident_id, json.dumps(report)))
        self.db.commit()

    def clear_dataset(self, prefix: str):
        for tbl in ("records", "alerts", "incidents"):
            self.db.execute(f"DELETE FROM {tbl} WHERE dataset LIKE ?", (prefix + "%",))
        self.db.commit()

    # ---- reading ----
    def get_record(self, rid: str) -> dict | None:
        r = self.db.execute("SELECT t, payload FROM records WHERE id=?", (rid,)).fetchone()
        return None if r is None else {"id": rid, "t": r[0], **json.loads(r[1])}

    def has_records(self, ids: list[str]) -> dict[str, bool]:
        out = {}
        for i in ids:
            out[i] = self.db.execute("SELECT 1 FROM records WHERE id=?", (i,)).fetchone() is not None
        return out

    def records_between(self, dataset: str, t0: str, t1: str, limit: int = 500) -> list[dict]:
        cur = self.db.execute(
            "SELECT id, t, payload FROM records WHERE dataset=? AND t>=? AND t<=? ORDER BY t LIMIT ?",
            (dataset, t0, t1, limit))
        return [{"id": i, "t": t, **json.loads(p)} for i, t, p in cur]

    def get_alert(self, aid: str) -> dict | None:
        r = self.db.execute("SELECT payload FROM alerts WHERE id=?", (aid,)).fetchone()
        return None if r is None else json.loads(r[0])

    def alerts_between(self, dataset: str, t0: str, t1: str) -> list[dict]:
        cur = self.db.execute("SELECT payload FROM alerts WHERE dataset=?", (dataset,))
        out = [json.loads(p) for (p,) in cur]
        return [a for a in out if a["t_start"] <= t1 and a["t_end"] >= t0]

    def get_incident(self, iid: str) -> dict | None:
        r = self.db.execute("SELECT payload FROM incidents WHERE id=?", (iid,)).fetchone()
        return None if r is None else json.loads(r[0])

    def list_incidents(self, dataset: str | None = None, limit: int = 100) -> list[dict]:
        q = "SELECT payload FROM incidents"
        args: tuple = ()
        if dataset:
            q += " WHERE dataset LIKE ?"
            args = (dataset + "%",)
        q += " ORDER BY score DESC LIMIT ?"
        return [json.loads(p) for (p,) in self.db.execute(q, args + (limit,))]

    def known_ids_for(self, prefixes: list[str]) -> set[str]:
        """IDs of the records, alerts and incidents whose dataset starts with one of the
        prefixes. Given a case's own dataset names, these are the only IDs its agents may cite."""
        ids: set[str] = set()
        for tbl in ("records", "alerts", "incidents"):
            for pre in prefixes:
                cur = self.db.execute(f"SELECT id FROM {tbl} WHERE substr(dataset, 1, ?) = ?",
                                      (len(pre), pre))
                ids |= {r[0] for r in cur}
        return ids

    def records_by_ids(self, ids: list[str]) -> dict[str, dict]:
        """The records among the IDs, keyed by ID; IDs without a record are left out."""
        out = {}
        for i in ids:
            r = self.get_record(i)
            if r is not None:
                out[i] = r
        return out

    def known_ids(self) -> set[str]:
        """Every ID an agent may cite: records, alerts and incidents."""
        ids = set()
        for tbl in ("records", "alerts", "incidents"):
            ids |= {r[0] for r in self.db.execute(f"SELECT id FROM {tbl}")}
        return ids
