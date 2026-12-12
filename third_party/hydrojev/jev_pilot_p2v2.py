"""Subset of hydrojev/benchmarks/jev_pilot_p2v2.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 49-49, 52-53, 86-209, 212-224, 788-845, 869-874, 1017-1031, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from . import jev_pilot_p2 as p2  # LYNCEUS change: relative import
from .hydrojev_detector import _assert_no_ground_truth, _json_safe  # LYNCEUS change: relative import


SCHEMA_VERSION = "hydrojev.cause_state/2"


CLASSES = p2.CLASSES
EVENT_TYPES = p2.EVENT_TYPES


SYSTEM_DESCRIPTION = (
    "Water distribution network with tanks, pumps and valves, hourly SCADA historian. Channel names: "
    "L_<tank> tank level (m), S_<link> actuator status (1 = running/open), F_<link> pump flow (L/s), "
    "P_<node> junction pressure (m), Fin_<tank> tank net inflow meter (L/s, positive = filling), "
    "Fsrc_<source> source outflow meter (L/s). Pumps and valves are switched by local controllers from "
    "their own tank-level instruments or by time schedules (see control_configuration); the local "
    "controllers do not read the historian. The digital twin is a hydraulic model of this network with "
    "nominal demand and nominal assets, re-synchronised to the reported tank levels 11 h before the window "
    "end and driven hour by hour by the reported actuator states, so twin residuals show what the reported "
    "operation cannot explain. z-scores and check thresholds are calibrated on event-free operation of this "
    "network with ordinary demand variability. The window may contain an event that began before or during it."
)

EVENT_CRITERIA_V2 = {
    "cyber_attack": (
        "Concealed manipulation of control or telemetry: the hydraulics really changed (several physically "
        "related channels deviate from the twin), but at least one reported reading or actuator status is "
        "contradicted by those independent measurements, or an actuator runs against its control logic given "
        "the physically estimated level. The reported telemetry does not tell one consistent physical story, "
        "and a single faulty instrument cannot explain the pattern."
    ),
    "physical_fault": (
        "A real fault of a network asset (pipe, fitting, pump or valve) that the twin does not model: measurements "
        "deviate from the twin but stay mutually consistent with one another, actuators follow their control "
        "logic, and the effect is concentrated around one location or asset rather than affecting the whole "
        "network in the same way."
    ),
    "normal_transient": (
        "Ordinary operation: a change in the amount or timing of consumption that acts on the whole network "
        "coherently, or a legitimate actuator switch whose hydraulic effects agree with all measurements. "
        "Telemetry is mutually consistent and the reported actuator states explain the hydraulics."
    ),
    "sensor_fault": (
        "A single measuring instrument misreports: one channel deviates from the twin and from the channels "
        "physically related to it, while those related channels, the actuators and the hydraulics show "
        "nothing unusual."
    ),
    "insufficient_evidence": (
        "Use only when the evidence is missing or genuinely contradictory so that none of the other four "
        "explanations can be preferred."
    ),
}

INSTRUCTIONS = {
    1: (
        "Using only the supplied evidence for this six-hour SCADA window, decide which cause best explains what "
        "the twin residuals and consistency checks show. Treat the four causes as equally likely before looking "
        "at the evidence. First ask whether the reported telemetry tells one mutually consistent physical story "
        "(see signed_summary.corroboration and the violated checks); then ask whether the effect is confined to "
        "one channel, concentrated at one location, or network-wide. Give every cause a non-zero probability "
        "that reflects how well the evidence fits its definition."
    ),
}


# Revision 2 (fixed on dev only, after revision 1): the revision-1 cyber definition also matched honest operation, because
# the twin's estimated levels drift whenever consumption departs from nominal and an operator switch breaks the
# configured logic by design. Revision 2 ties cyber to contradictions between reported values and independent
# measurements, and states what the twin cannot know.
EVENT_CRITERIA_R2 = {
    "cyber_attack": (
        "Concealed manipulation of control or telemetry: a reported actuator status or reading is contradicted by "
        "independent, physically related measurements (meters of other assets, pressures, flows, mass balance), so "
        "the reported operation does not match what the network is physically doing. Concealment may make several "
        "reported channels agree with one another while the physics measured elsewhere disagrees; a single faulty "
        "instrument cannot explain the pattern."
    ),
    "physical_fault": (
        "A real fault of a network asset (pipe, fitting, pump or valve) that the twin does not model: measurements "
        "deviate from the twin, yet independent meters agree with one another and with the reported actuator states; "
        "the effect is concentrated around one location or asset rather than acting on the whole network in the same "
        "way."
    ),
    "normal_transient": (
        "Ordinary, honestly reported operation: consumption higher, lower or earlier/later than nominal acting on the "
        "whole network coherently, or an actuator switched by an operator. The twin assumes nominal consumption and "
        "only knows the configured control logic, so under this cause its residuals, its estimated tank levels and "
        "the control-logic checks can all disagree with operation, while the independent measurements agree with one "
        "another and confirm every reported actuator state."
    ),
    "sensor_fault": EVENT_CRITERIA_V2["sensor_fault"],
    "insufficient_evidence": EVENT_CRITERIA_V2["insufficient_evidence"],
}
INSTRUCTIONS[2] = (
    "Using only the supplied evidence for this six-hour SCADA window, decide which cause best explains it. Treat the "
    "four causes as equally likely before looking at the evidence. Reason in this order: (1) Are the independent "
    "measurements (source and tank meters, pressures, pump flows, reported levels) mutually consistent, and do they "
    "confirm every reported actuator state? A contradiction between a reported value and independent physics points "
    "to manipulation or to a faulty instrument; decide between them by whether one channel alone is wrong. (2) If "
    "everything reported is consistent, the twin disagreement comes from the world: decide whether it acts on the "
    "whole network coherently (ordinary operation) or is concentrated at one location or asset (asset fault). "
    "Remember that the twin uses nominal consumption and the configured logic only. Give every cause a non-zero "
    "probability that reflects how well the evidence fits its definition."
)
# Revision 3 (dev only): revision 2 still read honest consumption changes as manipulation, treating disagreement with
# the twin as a contradiction. The instruction now separates model-versus-measurement from measurement-versus-measurement.
INSTRUCTIONS[3] = (
    "Using only the supplied evidence for this six-hour SCADA window, decide which cause best explains it. Treat the "
    "four causes as equally likely before looking at the evidence. The twin is a model with nominal consumption and "
    "nominal assets, not a measurement: a measurement that disagrees with the twin shows that the world differs from "
    "the model, not that the measurement is false. Only a disagreement between measurements, or between a reported "
    "actuator state and the measurements it should produce, is a contradiction. Reason in this order: (1) Is there "
    "such a contradiction (for example a violated check that compares two reported quantities with each other)? If "
    "yes, decide between concealed manipulation and a faulty instrument by whether one channel alone is wrong while "
    "every channel related to it is normal. (2) If there is none, decide how the world differs from the model: "
    "consumption changed network-wide (pressures, tank levels, source outflow and pump flows all shifted in the "
    "direction that more or less consumption implies), an operator switched an actuator, or an asset fault acts at "
    "one location. Give every cause a non-zero probability that reflects how well the evidence fits its definition."
)
# Revision 4 (round 3, for state format 3; designed on dev_s3 and on the burned round-2 sets, see PILOT_PROTOCOL_v2.md):
# revision 3 read a running pump with little flow as a contradiction and a level hidden from its controller as a faulty
# level instrument. Revision 4 states which asset laws decide those two cases.
INSTRUCTIONS[4] = INSTRUCTIONS[3][: INSTRUCTIONS[3].index(" Give every cause")] + (
    " Asset laws decide whether reported values contradict each other: a running pump may deliver little or no flow "
    "when the path downstream of it is blocked or throttled, and that is no contradiction while its measured head gain "
    "lies on its curve (pump_operating_point_vs_curve consistent); a pump reported running whose measured head and flow "
    "lie off its curve, or a station reported stopped whose discharge head exceeds the head of the tank it feeds, is a "
    "contradiction of the reported pump status itself. A faulty historian instrument corrupts one channel and only the "
    "checks computed from it, and it cannot change what the local controllers do; if a pump kept running although its "
    "tank's meter-integrated level passed the pump's stop setpoint (control_logic_vs_metered_level), the controller "
    "itself acted on a false level. Give every cause a non-zero probability that reflects how well the evidence fits "
    "its definition."
)
CRITERIA = {1: EVENT_CRITERIA_V2, 2: EVENT_CRITERIA_R2, 3: EVENT_CRITERIA_R2, 4: EVENT_CRITERIA_R2}


def build_questions(revision: int = 1) -> dict[str, dict[str, Any]]:
    return {"event_type": {"type": "choice", "instructions": INSTRUCTIONS[revision], "criteria": dict(CRITERIA[revision])}}


def questions_sha256(revision: int = 1) -> str:
    return hashlib.sha256(json.dumps(build_questions(revision), sort_keys=True).encode()).hexdigest()


def build_request(state: Mapping[str, Any], *, revision: int = 1, model: str = "jev-latest") -> dict[str, Any]:
    _assert_no_ground_truth(state)
    request = {"model": model, "state": _json_safe(dict(state), path="state"), "questions": build_questions(revision)}
    json.dumps(request, ensure_ascii=False, allow_nan=False)
    return request


def _direction(z: float, tol: float = 1.0) -> str:
    return "above twin" if z > tol else ("below twin" if z < -tol else "near twin")


def signed_summary(spec: p2.NetSpec, sim: Mapping[str, Any], we: int, cal: Mapping[str, Any], ev: Mapping[str, Any]) -> dict[str, Any]:
    st = ev["stats"]
    zz = st["z"]
    kz = cal["channel_z_threshold"]
    has_demand = "system_demand_vs_twin" in st["detail"]  # LYNCEUS change: absent without source and inflow meters
    dz = float(st["detail"]["system_demand_vs_twin"]["mean_z_last3h"]) if has_demand else 0.0  # LYNCEUS change
    tanks = {k: p2._r(float(v[-1]), 1) for k, v in zz.items() if p2._kind(k) == "L"}
    pumps = {k: p2._r(float(v[-1]), 1) for k, v in zz.items() if p2._kind(k) == "F"}
    sp = ev["pressure_spread"]
    anomalous = ev["anomalous_channels"]
    kinds = sorted({p2._kind(k) for k in anomalous})
    out = {  # LYNCEUS change: built without the system demand block, which is added below when available
        "pressures": {"mean_z_all_sensors_last3h": sp["mean_z_all_sensors_last3h"], "direction": _direction(float(sp["mean_z_all_sensors_last3h"]), 1.0),
                      "pattern": sp["pattern"], "fraction_anomalous": sp["fraction_anomalous"]},
        "tank_levels_z_now": dict(sorted(tanks.items())),
        "pump_flows_z_now": {k: v for k, v in sorted(pumps.items()) if abs(v) >= 1.0},
        "corroboration": {
            "n_anomalous_channels": len(anomalous), "channel_kinds_anomalous": kinds,
            "single_anomalous_channel": len(anomalous) == 1,
            "n_violated_checks": len(ev["violated"]),
            "note": "anomalous = |z| above the event-free 99th percentile for its channel kind",
        },
    }
    if has_demand:  # LYNCEUS change: upstream always has this block first
        out = {"system_demand": {"mean_z_last3h": p2._r(dz), "direction": _direction(dz, 2.0),
                                 "relative_change_last3h": p2._r(float(st["detail"]["system_demand_vs_twin"]["relative_change_last3h"]), 3)}, **out}
    return out


def build_state(spec: p2.NetSpec, sim: Mapping[str, Any], we: int, cal: Mapping[str, Any], bcal: Mapping[str, Any] | None = None,
                pcal: Mapping[str, Any] | None = None) -> dict[str, Any]:
    state = p2.build_state(spec, sim, we, cal)
    ev = p2.evaluate_window(spec, sim, we, cal)
    for c, entry in state["consistency_checks"].items():
        if entry["status"] == "consistent":
            entry.pop("detail", None)
            if c == "pressure_vs_twin":
                entry.pop("spread", None)
    # LYNCEUS change: callers pass bcal=None and pcal=None, so balance_check and physics_checks are not vendored
    if bcal is not None and bcal["stations"]:
        bc = balance_check(sim, we, bcal)
        state["consistency_checks"]["source_meter_vs_station_pump_flows"] = bc
        if bc["status"] == "violated":
            state["violated_checks"] = list(state["violated_checks"]) + ["source_meter_vs_station_pump_flows"]
    if pcal is not None:
        for c, entry in physics_checks(spec, sim, we, pcal).items():
            state["consistency_checks"][c] = entry
            if entry["status"] == "violated":
                state["violated_checks"] = list(state["violated_checks"]) + [c]
    state["schema_version"] = SCHEMA_VERSION
    state["system"] = SYSTEM_DESCRIPTION
    state["signed_summary"] = _round(signed_summary(spec, sim, we, cal, ev))
    # v1 check descriptions say "the twin replaying ..."; reword so the leak scan can also forbid "replay"
    return json.loads(json.dumps(state, ensure_ascii=False).replace("the twin replaying", "the twin driven by"))


def _round(v: Any) -> Any:
    return p2._round_tree(p2._safe(v))


LEAK_TOKENS = p2._STATE_LEAK_TOKENS + ("replay", "closure", "gain_error", "pattern_shift", "spoofed")


def scan_state(state: Mapping[str, Any]) -> list[str]:
    text = json.dumps(state, ensure_ascii=False).lower()
    return [t for t in LEAK_TOKENS if t in text]


def prior_from(probs: Mapping[str, Mapping[str, float]], ids: Sequence[str] | None = None) -> np.ndarray:
    """Label-free class prior: mean Jev probability vector over unlabeled windows (floored at 0.01)."""

    keys = list(probs) if ids is None else list(ids)
    m = np.asarray([[max(probs[k][c], 0.0) for c in CLASSES] for k in keys]).mean(0)
    return np.maximum(m, 0.01)


def jev_matrix(probs: Mapping[str, Mapping[str, float]], ids: Sequence[str]) -> np.ndarray:
    return np.asarray([[max(float(probs[i].get(c, 0.0)), 0.0) for c in CLASSES] for i in ids])


def _decide(p: np.ndarray, prior: np.ndarray | None = None) -> list[str]:
    q = np.maximum(p, 0.005) / (1.0 if prior is None else prior)
    return [CLASSES[k] for k in q[:, : len(CLASSES)].argmax(1)]
