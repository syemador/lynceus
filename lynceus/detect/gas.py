"""Cross-layer detection on the gas pipeline transactions.

Two classifiers read the same transaction through different fields:
  network model: Modbus address, function code, length, CRC rate, command/response
                 flag and timing between transactions
  process model: setpoint, PID parameters, control mode and scheme, pump, solenoid,
                 pressure, and the last-known pressure and setpoint
A transaction flagged by both layers is the cross-layer evidence the fusion step looks for.

Split: the dataset is in capture order; the first 70% trains, the last 30% is held out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..data import gas as G
from ..schema import Alert

TRAIN_FRAC = 0.7


class LayerModel:
    def __init__(self, layer: str, features: list[str], seed: int = 0):
        self.layer, self.features = layer, features
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                  random_state=seed)

    def fit(self, df: pd.DataFrame) -> "LayerModel":
        self.clf.fit(df[self.features], df["label"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.clf.predict_proba(df[self.features])
        return pd.DataFrame(p, index=df.index, columns=self.clf.classes_)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = int(len(df) * TRAIN_FRAC)
    return df.iloc[:n], df.iloc[n:]


def fit_models(train: pd.DataFrame, seed: int = 0) -> dict[str, LayerModel]:
    return {"network": LayerModel("network", G.NETWORK_CTX, seed).fit(train),
            "process": LayerModel("process", G.PROCESS_CTX, seed).fit(train)}


def predictions(models: dict[str, LayerModel], df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for layer, m in models.items():
        p = m.predict_proba(df)
        out[f"{layer}_attack_p"] = 1 - p[0]
        out[f"{layer}_class"] = p.idxmax(axis=1)
    return out


def alerts_from(df: pd.DataFrame, pred: pd.DataFrame, p_min: float = 0.5,
                gap_s: float = 5.0, max_ids: int = 50) -> list[Alert]:
    """Group flagged transactions per layer into alerts; a new alert starts after `gap_s`
    seconds without a flagged transaction on the same slave address."""
    alerts: list[Alert] = []
    for layer in ("network", "process"):
        flagged = pred.index[pred[f"{layer}_attack_p"] >= p_min]
        if not len(flagged):
            continue
        sub = df.loc[flagged, ["time", "address"]].assign(
            cls=pred.loc[flagged, f"{layer}_class"], p=pred.loc[flagged, f"{layer}_attack_p"])
        for addr, grp in sub.groupby("address"):
            new = grp["time"].diff().fillna(np.inf) > gap_s
            for _, g in grp.groupby(new.cumsum()):
                cls = int(g["cls"].mode().iloc[0])
                name, desc = G.CLASSES.get(cls, (str(cls), ""))
                ids = [f"gas:{i}" for i in g.index]
                feats = G.NETWORK if layer == "network" else G.PROCESS
                alerts.append(Alert(
                    "gas", layer, f"gas_{layer}_clf", f"modbus-slave-{int(addr)}",
                    pd.to_datetime(g["time"].iloc[0], unit="s").isoformat(),
                    pd.to_datetime(g["time"].iloc[-1], unit="s").isoformat(),
                    float(g["p"].max()), ids[:max_ids], feats,
                    f"{len(g)} transactions classified as {name} ({desc}) "
                    f"from {layer} fields; ids truncated to {max_ids}" if len(ids) > max_ids
                    else f"{len(g)} transactions classified as {name} ({desc}) from {layer} fields"))
    return alerts
