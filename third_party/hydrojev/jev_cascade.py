"""Subset of hydrojev/benchmarks/jev_cascade.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 44-53, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import jev_pilot_p2v2 as v  # LYNCEUS change: relative import


def calibrated(pm: np.ndarray, prior: Sequence[float]) -> np.ndarray:
    q = np.maximum(pm, 0.005) / np.maximum(np.asarray(prior, dtype=float), 0.01)
    return q / q.sum(1, keepdims=True)


def decisions(pm: np.ndarray, prior: Sequence[float], valid: np.ndarray | None = None) -> np.ndarray:
    d = np.asarray([v.CLASSES[k] for k in calibrated(pm, prior).argmax(1)], dtype=object)
    if valid is not None:
        d[~np.asarray(valid, bool)] = "insufficient_evidence"  # a failed answer is a wrong answer
    return d
