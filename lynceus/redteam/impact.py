"""Physical harm of an attack on the simulated plant, against the same week without it.

The case builder scores every attack case with `impact`: a drained or overfilled tank, extra
junction-hours below service pressure, or a pump forced to cycle far more often than in the
normal week. `actuators` names the pumps or valve an action drives; a falsified level on a
PLC-to-PLC link drives the pumps whose control rule reads that level.
"""
from __future__ import annotations

import pandas as pd

from ..assets import CONTROL_RULES
from ..cases.spec import T0, T1
from .plant import PLCS, Action


def actuators(a: Action) -> list[str]:
    if a.kind.startswith("spoof"):
        level = f"L_{a.zone}"
        return [x for x in PLCS[a.plc]["controls"] if CONTROL_RULES.get(x, ("",))[0] == level]
    return [a.actuator]


def impact(true: pd.DataFrame, ex: dict, base: pd.DataFrame, exb: dict, a: Action,
           acts: list[str]) -> list[str]:
    out = []
    win = slice(T0, len(true))
    L, Lb = true[f"L_{a.zone}"].iloc[win], base[f"L_{a.zone}"].iloc[win]
    top = ex["max_levels"][a.zone]
    if L.min() <= 0.3 and Lb.min() > 0.5:
        out.append(f"tank {a.zone} drained to {max(0.0, L.min()):.2f} m")
    if L.max() >= top - 0.05 and Lb.max() < top - 0.05:
        out.append(f"tank {a.zone} filled to its {top} m overflow level")
    extra = ex["low_pressure_hours"] - exb["low_pressure_hours"]
    if extra > max(50, 0.2 * exb["low_pressure_hours"]):
        out.append(f"{extra} extra junction-hours below 10 m service pressure")
    for act in acts:
        sw = int(true[f"S_{act}"].iloc[T0:T1].diff().abs().sum())
        swb = int(base[f"S_{act}"].iloc[T0:T1].diff().abs().sum())
        if sw > max(10, 3 * swb):
            out.append(f"{act} switched {sw} times in {T1 - T0} h (normally {swb})")
    return out
