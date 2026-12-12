"""Turn the honeypot log into evidence records, alerts and incidents.

Every request to a decoy is suspicious, so the alert score depends only on what the
contact did: a write scores 10, a read 7, discovery (device identification, diagnostics,
unit sweeps, function-code probing, bare TCP connects) 6. Requests from one source host
within 60 seconds of each other form one burst; fusion then joins a host's bursts into
incidents.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .. import fusion
from ..schema import Alert
from ..store import EvidenceStore
from .server import LOG

SCORE = {"write": 10.0, "read": 7.0, "discovery": 6.0}
DETECTOR = {"write": "honeypot_write", "read": "honeypot_read", "discovery": "honeypot_discovery"}
BURST_GAP_S = 60


def load_log(path: Path = LOG) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["id"] = [f"honeypot:{i}" for i in range(len(df))]
    df["kind"] = df["kind"].replace({"connect": "discovery", "invalid": "discovery"})
    df["ts"] = pd.to_datetime(df["t"], utc=True)
    return df


def alerts_from(df: pd.DataFrame) -> list[Alert]:
    alerts: list[Alert] = []
    for src, g in df.sort_values("ts").groupby("src_ip"):
        burst = (g["ts"].diff().dt.total_seconds().fillna(0) > BURST_GAP_S).cumsum()
        for _, b in g.groupby(burst):
            for kind, k in b.groupby("kind"):
                decoys = sorted({d for d in k["decoy"].dropna()})
                funcs = sorted({f for f in k["function_name"].dropna()})
                what = {"write": "wrote to", "read": "read from", "discovery": "probed"}[kind]
                detail = (f"{src} {what} the honeypot {len(k)} time(s)"
                          + (f" on decoy {', '.join(decoys)}" if decoys else "")
                          + f": {', '.join(funcs)}")
                if kind == "write":
                    w = k.dropna(subset=["address"]).head(3)
                    detail += "; " + "; ".join(f"{r.decoy} address {int(r.address)} <- {r.values}"
                                               for r in w.itertuples())
                alerts.append(Alert("honeypot", "network", DETECTOR[kind], src,
                                    k["ts"].min().tz_localize(None).isoformat(),
                                    k["ts"].max().tz_localize(None).isoformat(),
                                    SCORE[kind], list(k["id"][:50]), funcs, detail))
    return alerts


def ingest(path: Path = LOG, store: EvidenceStore | None = None) -> list:
    store = store or EvidenceStore()
    df = load_log(path)
    store.clear_dataset("honeypot")
    if df.empty:
        return []
    cols = ["t", "src_ip", "src_port", "unit", "decoy", "function", "function_name", "kind",
            "address", "count", "values", "response"]
    recs = df.reindex(columns=cols)
    recs["values"] = recs["values"].apply(lambda v: json.dumps(v) if isinstance(v, list) else v)
    store.put_records("honeypot", recs, list(df["id"]),
                      [t.tz_localize(None).isoformat() for t in df["ts"]])
    alerts = alerts_from(df)
    store.put_alerts(alerts)
    incidents = fusion.fuse(alerts)
    store.put_incidents(incidents)
    return incidents
