"""Detection metrics.

BATADAL score S (Taormina et al., "The Battle of the Attack Detection
Algorithms", J. Water Resour. Plann. Manage., 2018):
  S = gamma * S_TTD + (1 - gamma) * S_CM, gamma = 0.5
  S_TTD = 1 - (1/n) * sum_i TTD_i / dT_i   (TTD_i = dT_i when attack i is missed)
  S_CM  = (TPR + TNR) / 2
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def confusion(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "tpr": tpr, "tnr": tnr,
            "precision": prec, "f1": f1}


def batadal_score(pred: pd.Series, attacks, gamma: float = 0.5) -> dict:
    """`pred` is a boolean Series on the hourly index; `attacks` have t_start/t_end."""
    label = pd.Series(False, index=pred.index)
    ratios, per_attack = [], []
    for a in attacks:
        window = pred.loc[a.t_start:a.t_end]
        label.loc[a.t_start:a.t_end] = True
        dT = len(window)
        hits = np.flatnonzero(window.values)
        ttd = int(hits[0]) if len(hits) else dT
        ratios.append(ttd / dT)
        per_attack.append({"attack_id": a.attack_id, "detected": bool(len(hits)),
                           "ttd_hours": ttd, "duration_hours": dT,
                           "hours_flagged": int(window.sum())})
    cm = confusion(label.values, pred.values)
    s_ttd = 1 - float(np.mean(ratios))
    s_cm = (cm["tpr"] + cm["tnr"]) / 2
    return {"S": gamma * s_ttd + (1 - gamma) * s_cm, "S_TTD": s_ttd, "S_CM": s_cm,
            **cm, "attacks": per_attack}
