"""Subset of hydrojev/methods/hydrojev_detector.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 52-82, 120-121, 132-165, 325-353, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Mapping

import numpy as np


_FORBIDDEN_LABEL_KEYS = frozenset(
    {
        "ground_truth",
        "true_cause",
        "true_label",
        "label",
        "attack_label",
        "scenario_label",
        "expected_cause",
        "y_true",
        "scenario_id",
        "att_flag",
        "attack_id",
        "attack_ids",
        "scenario_ids",
        "severity_label",
        "true_severity",
        "expected_severity",
        "row_index",
        "row_indices",
        "row_id",
        "row_ids",
        "raw_index",
        "raw_indices",
        "grid_index",
        "grid_indices",
        "attack_onset",
        "attack_start",
        "attack_end",
    }
)


class HydroJEVSchemaError(ValueError):
    """Raised when the detection state, request, or typed answer is invalid."""


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _json_safe(value: Any, *, path: str = "value") -> Any:
    """Convert supported scalar/container values to strict JSON values."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (Integral, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (Real, np.floating)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{path} is NaN or infinity")
        return number
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{path} contains unsupported type {type(value).__name__}")


def _assert_no_ground_truth(value: Any, *, path: str = "state") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).strip().lower() in _FORBIDDEN_LABEL_KEYS:
                raise HydroJEVSchemaError(
                    f"{path} contains forbidden ground-truth key {key!r}"
                )
            _assert_no_ground_truth(child, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_no_ground_truth(child, path=f"{path}[{index}]")


def _probability(value: Any, *, label: str) -> float:
    if not _is_finite_number(value):
        raise HydroJEVSchemaError(f"{label} must be a finite number")
    number = float(value)
    if number < -1e-9 or number > 1.0 + 1e-9:
        raise HydroJEVSchemaError(f"{label} must lie in [0, 1]")
    return min(max(number, 0.0), 1.0)


def _distribution(
    raw: Any, *, expected_keys: set[Any], label: str
) -> dict[Any, float]:
    if not isinstance(raw, Mapping):
        raise HydroJEVSchemaError(f"{label} must be an object")
    converted: dict[Any, float] = {}
    for key, value in raw.items():
        converted[key] = _probability(value, label=f"{label}[{key}]")
    if set(converted) != expected_keys:
        raise HydroJEVSchemaError(
            f"{label} options {sorted(converted)} must equal {sorted(expected_keys)}"
        )
    # TypeSafe responses are often serialized with two decimal places; a
    # displayed distribution such as 0.07 + 0.11 + 0.81 can therefore total
    # 0.99 even though the underlying probabilities sum to one.  Accept that
    # bounded rounding and renormalize the typed values used downstream.
    total = sum(converted.values())
    if total <= 0.0 or abs(total - 1.0) >= 2.5e-2:
        raise HydroJEVSchemaError(f"{label} must sum to 1")
    return {key: value / total for key, value in converted.items()}
