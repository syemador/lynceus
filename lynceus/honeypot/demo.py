"""Reproducible honeypot demo: start the decoys on this machine, run the scripted probe,
ingest the log and store the session and the incident in eval/results/honeypot.json.

The decoys run on a step clock that starts at a fixed instant and advances one second per
reading, so the log, the register values, the alerts and the incident ID match on every run.

    python -m lynceus honeypot demo
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import ingest as HI
from . import probe as HP
from .server import LOG, Honeypot

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "eval" / "results" / "honeypot.json"
DEMO_LOG = LOG.with_name("honeypot_demo.jsonl")


class StepClock:
    START = datetime(2026, 1, 5, tzinfo=timezone.utc)

    def __init__(self, start: datetime = START):
        self.start = start
        self.n = 0
        self._lock = threading.Lock()

    def __call__(self) -> datetime:
        with self._lock:
            t = self.start + timedelta(seconds=self.n)
            self.n += 1
            return t


def run_demo(results: Path = RESULTS, log_path: Path = DEMO_LOG, store=None) -> dict:
    log_path = Path(log_path)
    log_path.unlink(missing_ok=True)
    hp = Honeypot(log_path, clock=StepClock())
    port = hp.start_in_thread()
    try:
        session = [{"step": step, "answer": answer} for step, answer in HP.run(port)]
    finally:
        hp.stop()
    incidents = HI.ingest(log_path, store)
    out = {"clock_start": StepClock.START.isoformat(), "session": session,
           "incidents": [{"incident_id": i.incident_id, "score": round(i.score, 1),
                          "source": i.asset,
                          "detectors": sorted({a.detector for a in i.alerts}),
                          "alerts": [a.detail for a in i.alerts]} for i in incidents]}
    results = Path(results)
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(out, indent=2))
    return out
