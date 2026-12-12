"""Build step: fit detectors, run them on the evaluation splits, fuse alerts into incidents,
write everything to the evidence store, and write metrics once to eval/results.

Run:  python -m lynceus build
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import pandas as pd

from . import fusion
from .data import batadal as B
from .detect import process_batadal as PB
from .metrics import batadal_score, confusion
from .store import EvidenceStore

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
MODELS = ROOT / "data" / "processed" / "models"


def build_batadal(store: EvidenceStore) -> dict:
    train1 = B.load("train1")
    model = PB.ResidualModel().fit(train1)
    MODELS.mkdir(parents=True, exist_ok=True)
    pickle.dump(model, open(MODELS / "batadal_residual.pkl", "wb"))
    out = {}
    store.clear_dataset("batadal")
    # the baseline year is evidence too: agents compare an incident with normal operation
    store.put_records("batadal:train1", train1.drop(columns=["label"]),
                      [f"batadal:train1:{t.isoformat()}" for t in train1.index],
                      [t.isoformat() for t in train1.index])
    for split in ("train2", "test"):
        df = B.load(split)
        alerts, table = PB.detect(df, split, model, train1)
        ids = [f"batadal:{split}:{t.isoformat()}" for t in df.index]
        recs = df.drop(columns=["label"]).copy()
        recs["detector_score"] = table["score"].round(3)
        store.put_records(f"batadal:{split}", recs, ids, [t.isoformat() for t in df.index])
        for a in alerts:
            a.dataset = f"batadal:{split}"
        store.put_alerts(alerts)
        incidents = fusion.fuse(alerts)
        store.put_incidents(incidents)
        score = batadal_score(table["any"], B.attacks(split))
        per_detector = {d: batadal_score(table[d], B.attacks(split))["S"]
                        for d in ("residual", "control_rule", "novel_state", "replay")}
        out[split] = {"score": score, "S_by_detector_alone": per_detector,
                      "n_alerts": len(alerts), "n_incidents": len(incidents),
                      "residual_config": vars(model.cfg)}
    return out


def build(store: EvidenceStore | None = None) -> dict:
    from . import manifest
    store = store or EvidenceStore()
    t0 = time.time()
    results = {"batadal": build_batadal(store)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    manifest.record("build", time.time() - t0)
    return results
