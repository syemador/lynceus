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
from .data import gas as G
from .detect import gas as DG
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


def build_gas(store: EvidenceStore) -> dict:
    df = G.add_context(G.load())
    train, test = DG.split(df)
    models = DG.fit_models(train)
    pickle.dump(models, open(MODELS / "gas_layers.pkl", "wb"))
    pred = DG.predictions(models, test)
    store.clear_dataset("gas")
    # ground-truth labels stay out of the store: the agents must not be able to read them
    recs = test[G.NETWORK + G.PROCESS + ["time"]]
    recs = pd.concat([recs, pred.round(4)], axis=1)
    store.put_records("gas", recs, [f"gas:{i}" for i in test.index],
                      [pd.to_datetime(t, unit="s").isoformat() for t in test["time"]])
    alerts = DG.alerts_from(test, pred)
    store.put_alerts(alerts)
    incidents = fusion.fuse(alerts)
    store.put_incidents(incidents)
    y = test["label"].values
    res = {}
    for layer in ("network", "process"):
        cls = pred[f"{layer}_class"].values
        res[layer] = {G.CLASSES[c][0]: confusion(y == c, cls == c) for c in sorted(G.CLASSES)}
        res[layer]["binary"] = confusion(y > 0, pred[f"{layer}_attack_p"].values >= 0.5)
    either = (pred["network_attack_p"] >= 0.5) | (pred["process_attack_p"] >= 0.5)
    res["either_layer_binary"] = confusion(y > 0, either.values)
    res["split"] = {"train_rows": len(train), "test_rows": len(test),
                    "rule": "first 70% of capture order trains, last 30% tests"}
    res["n_alerts"], res["n_incidents"] = len(alerts), len(incidents)
    res["incidents_with_both_layers"] = sum(len(i.layers) > 1 for i in incidents)
    return res


def build(store: EvidenceStore | None = None) -> dict:
    from . import manifest
    store = store or EvidenceStore()
    t0 = time.time()
    results = {"batadal": build_batadal(store), "gas": build_gas(store)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    manifest.record("build", time.time() - t0)
    return results
