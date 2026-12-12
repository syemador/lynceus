"""Subset of hydrojev/benchmarks/jev_pilot_p2.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 55-59, 63-64, 75-77, 79-115, 167-195, 208-225, 233-243, 246-309, 312-333, 367-374, 398-418, 433-461, 596-610, 613-722, 725-779, 787-811, 813-827, 830-867, 933-940, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .hydrojev_detector import HydroJEVSchemaError, _distribution, _json_safe, _probability  # LYNCEUS change: relative import


SCHEMA_VERSION = "hydrojev.cause_state/1"
CLASSES = ("cyber_attack", "physical_fault", "normal_transient", "sensor_fault")
EVENT_TYPES = CLASSES + ("insufficient_evidence",)
WINDOW_H = 6
SYNC_LAG_H = 11  # twin re-synchronised this many hours before the window end (always before onset)


CAL_QUANTILE = 0.975
TOP_RESIDUALS = 8


LEVEL_TOL_M = 0.25  # hourly sampling: switches are triggered between samples
SIGMA_FLOOR = {"L": 0.02, "P": 0.2, "F": 0.5, "Fin": 0.5, "Fsrc": 1.0}
UNITS = {"L": "m", "P": "m", "F": "L/s", "Fin": "L/s", "Fsrc": "L/s"}


CHECKS = (
    "pump_status_vs_flow",
    "pump_head_gain_vs_twin",
    "tank_mass_balance",
    "tank_level_vs_twin",
    "pressure_vs_twin",
    "system_demand_vs_twin",
    "pump_flow_vs_twin",
    "control_logic_vs_reported_level",
    "control_logic_vs_twin_level",
)
CHECK_DESCRIPTIONS = {
    "pump_status_vs_flow": "reported pump status contradicts the same pump's reported flow (count of pump-hours)",
    "pump_head_gain_vs_twin": "head gain across a pump (from its suction/discharge pressure sensors) versus the twin replaying the reported status (max |z|)",
    "tank_mass_balance": "hourly change of a reported tank level versus the volume from that tank's own inflow meter (max |z|)",
    "tank_level_vs_twin": "reported tank level versus the twin (max |z|)",
    "pressure_vs_twin": "junction pressures versus the twin (max |z|); see spread",
    "system_demand_vs_twin": "consumption estimated from source and tank inflow meters versus the twin's nominal consumption (|mean z| over the last 3 h)",
    "pump_flow_vs_twin": "reported pump flows versus the twin replaying the reported statuses (max |z|)",
    "control_logic_vs_reported_level": "actuator states or switches that the configured control logic cannot explain from the REPORTED tank levels or schedule (count)",
    "control_logic_vs_twin_level": "actuator states or switches that the control logic cannot explain from the TWIN-estimated tank levels (count)",
}

SYSTEM_DESCRIPTION = (
    "Water distribution network with tanks, pumps and valves, hourly SCADA historian. Channel names: "
    "L_<tank> tank level (m), S_<link> actuator status (1 = running/open), F_<link> pump flow (L/s), "
    "P_<node> junction pressure (m), Fin_<tank> tank net inflow meter (L/s, positive = filling), "
    "Fsrc_<source> source outflow meter (L/s). Pumps and valves are switched by local controllers from "
    "their own tank-level instruments or by time schedules (see control_configuration); the local "
    "controllers do not read the historian, so an error in a historian channel alone does not change "
    "pump behaviour. An attacker could alter historian readings and controller commands. The digital twin "
    "is a hydraulic model of this network with nominal demand, re-synchronised to the reported tank "
    "levels 11 h before the window end and replaying the reported actuator states hour by hour, so twin "
    "residuals show what the reported operation cannot explain. z-scores and check thresholds are "
    "calibrated on event-free operation of this network with ordinary demand variability. The window may "
    "contain an event that began before or during it."
)


@dataclass(frozen=True)
class CauseDecision:
    event_type: str
    probabilities: dict[str, float]
    confidence: float
    model: str
    usage: dict[str, int]


def parse_response(body: Mapping[str, Any]) -> CauseDecision:
    if not isinstance(body, Mapping) or not isinstance(body.get("answers"), Mapping):
        raise HydroJEVSchemaError("response must contain an answers object")
    event = body["answers"].get("event_type")
    if not isinstance(event, Mapping) or event.get("type") != "choice":
        raise HydroJEVSchemaError("event_type answer must have type 'choice'")
    probs = _distribution({str(k): v for k, v in dict(event.get("probabilities") or {}).items()},
                          expected_keys=set(EVENT_TYPES), label="event_type.probabilities")
    choice = event.get("choice")
    if choice not in EVENT_TYPES:
        raise HydroJEVSchemaError("event_type.choice is outside the taxonomy")
    model = body.get("model", "")
    if not isinstance(model, str) or not model.strip():
        raise HydroJEVSchemaError("response model must be a non-empty string")
    usage_raw = body.get("usage", {}) if isinstance(body.get("usage", {}), Mapping) else {}
    return CauseDecision(
        event_type=str(choice), probabilities=probs,
        confidence=_probability(event.get("confidence"), label="event_type.confidence"),
        model=model, usage={k: int(usage_raw.get(k, 0) or 0) for k in ("input_tokens", "output_tokens")},
    )


@dataclass
class NetSpec:
    name: str
    tanks: list[str]
    tank_area: dict[str, float]
    tank_elev: dict[str, float]
    pumps: list[str]
    actuated: list[str]
    level_rules: list[dict[str, Any]]  # {link, tank, open_below | close_above | ...}
    schedules: dict[str, list[tuple[float, int]]]  # link -> [(hour, status)]
    pump_ends: dict[str, tuple[str, str]]
    pressure_nodes: list[str]
    sources: dict[str, list[tuple[str, int]]]  # reservoir -> [(link, sign)]
    tank_links: dict[str, list[tuple[str, int]]]
    reservoir_head: dict[str, float]
    elevation: dict[str, float]
    node_meta: dict[str, dict[str, Any]]



def _incident(wn: Any, node: str) -> list[tuple[str, int]]:
    out = []
    for name in wn.get_links_for_node(node):
        link = wn.get_link(name)
        out.append((name, +1 if link.end_node_name == node else -1))
    return out


def _control_parts(control: Any) -> tuple[Any, Any, Any]:
    action = control.actions()[0]
    return control.condition, action._target_obj, action._value


def net_spec(wn: Any, network: str, pressure_nodes: Sequence[str]) -> NetSpec:  # LYNCEUS change: takes the model and the sensor junctions
    import networkx as nx
    from wntr.network.controls import SimTimeCondition, ValueCondition

    # LYNCEUS change: the caller passes the loaded model instead of _load_model(config, network)
    level_rules: dict[tuple[str, str], dict[str, Any]] = {}
    schedules: dict[str, list[tuple[float, int]]] = {}
    actuated = list(wn.pump_name_list)
    for _, control in wn.controls():
        cond, link, value = _control_parts(control)
        if link.name not in actuated:
            actuated.append(link.name)
        if isinstance(cond, SimTimeCondition):
            schedules.setdefault(link.name, []).append((float(cond._threshold) / 3600.0, int(value)))
        elif isinstance(cond, ValueCondition) and cond._source_attr == "level":
            r = level_rules.setdefault((link.name, cond._source_obj.name), {"link": link.name, "tank": cond._source_obj.name})
            key = ("close" if int(value) == 0 else "open") + ("_above" if ">" in str(cond._relation) or "gt" in str(cond._relation) else "_below")
            r[key] = float(cond._threshold)
    for s in schedules.values():
        s.sort()
    pump_ends = {p: (wn.get_link(p).start_node_name, wn.get_link(p).end_node_name) for p in wn.pump_name_list}
    g = nx.Graph(wn.to_graph().to_undirected())
    # LYNCEUS change: upstream puts pressure sensors at every pump suction and discharge junction plus
    # N_MONITORS monitoring junctions picked by farthest-point sampling; a plant historian has fixed
    # sensors, so the caller passes their junctions and the monitor selection is left out.
    pressure_nodes = list(pressure_nodes)
    hops = dict(nx.all_pairs_shortest_path_length(g)) if len(g) < 600 else None
    node_meta = {}
    for n in pressure_nodes:
        tank = min(wn.tank_name_list, key=lambda t: (hops[n][t], t))
        role = [f"{'suction' if pump_ends[p][0] == n else 'discharge'} of pump {p}" for p in pump_ends if n in pump_ends[p]]
        node_meta[n] = {"role": ", ".join(role) if role else "monitoring junction", "nearest_tank": tank, "hops_to_nearest_tank": int(hops[n][tank])}
    sources = {r: _incident(wn, r) for r in wn.reservoir_name_list}
    return NetSpec(
        name=network,
        tanks=list(wn.tank_name_list),
        tank_area={t: math.pi * float(wn.get_node(t).diameter) ** 2 / 4.0 for t in wn.tank_name_list},
        tank_elev={t: float(wn.get_node(t).elevation) for t in wn.tank_name_list},
        pumps=list(wn.pump_name_list), actuated=actuated, level_rules=list(level_rules.values()),
        schedules=schedules, pump_ends=pump_ends, pressure_nodes=pressure_nodes, sources=sources,
        tank_links={t: _incident(wn, t) for t in wn.tank_name_list},
        reservoir_head={r: float(wn.get_node(r).base_head) for r in wn.reservoir_name_list},
        elevation={n: float(wn.get_node(n).elevation) for n in wn.junction_name_list},
        node_meta=node_meta,
    )


def control_configuration(spec: NetSpec) -> list[str]:
    out = []
    for r in spec.level_rules:
        kind = "pump" if r["link"] in spec.pumps else "link"
        parts = []
        if "open_below" in r:
            parts.append(f"{'starts' if kind == 'pump' else 'opens'} when L_{r['tank']} < {r['open_below']:.2f} m")
        if "close_above" in r:
            parts.append(f"{'stops' if kind == 'pump' else 'closes'} when L_{r['tank']} > {r['close_above']:.2f} m")
        if "close_below" in r:
            parts.append(f"closes when L_{r['tank']} < {r['close_below']:.2f} m")
        if "open_above" in r:
            parts.append(f"opens when L_{r['tank']} > {r['open_above']:.2f} m")
        out.append(f"{kind} {r['link']}: " + "; ".join(parts))
    for link, sched in spec.schedules.items():
        on = sorted({h % 24 for h, s in sched if s == 1})
        off = sorted({h % 24 for h, s in sched if s == 0})
        out.append(f"pump {link}: time schedule, on at {', '.join(f'{h:02.0f}:00' for h in on)}, off at {', '.join(f'{h:02.0f}:00' for h in off)} daily")
    free = [a for a in spec.actuated if not any(r["link"] == a for r in spec.level_rules) and a not in spec.schedules]
    if free:
        out.append("no automatic control (operator only): " + ", ".join(free))
    return out


def _run(wn: Any) -> Any:
    import wntr

    tmp = tempfile.mkdtemp(prefix="p2run_")
    try:
        return wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=str(Path(tmp) / "run"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _true_channels(res: Any, wn: Any, spec: NetSpec) -> dict[str, np.ndarray]:
    ch: dict[str, np.ndarray] = {}
    head = res.node["head"]
    flow = res.link["flowrate"]
    status = res.link["status"]
    for t in spec.tanks:
        ch[f"L_{t}"] = head[t].values - spec.tank_elev[t]
        ch[f"Fin_{t}"] = sum(sign * flow[l].values for l, sign in spec.tank_links[t]) * 1000.0
    for a in spec.actuated:
        ch[f"S_{a}"] = (np.asarray(status[a].values, dtype=float) > 0.5).astype(float)
    for p in spec.pumps:
        ch[f"F_{p}"] = flow[p].values * 1000.0
    for n in spec.pressure_nodes:
        ch[f"P_{n}"] = res.node["pressure"][n].values
    for r, links in spec.sources.items():
        ch[f"Fsrc_{r}"] = -sum(sign * flow[l].values for l, sign in links) * 1000.0
    return {k: np.asarray(v, dtype=float) for k, v in ch.items()}


def _kind(channel: str) -> str:
    return channel.split("_", 1)[0]


def twin_channels(wn: Any, spec: NetSpec, reported: Mapping[str, np.ndarray], window_end: int, start_hour: int = 0) -> dict[str, np.ndarray]:  # LYNCEUS change: see below
    """Nominal-demand twin re-synchronised at ``window_end - SYNC_LAG_H`` and replaying reported states."""

    from wntr.network.base import LinkStatus
    from wntr.network.controls import Control, ControlAction, SimTimeCondition

    sync = window_end - SYNC_LAG_H
    # LYNCEUS change: the caller passes a fresh copy of the model (this function edits it) instead of _load_model
    for name, _ in list(wn.controls()):
        wn.remove_control(name)
    for t in spec.tanks:
        node = wn.get_node(t)
        node.init_level = float(np.clip(reported[f"L_{t}"][sync], node.min_level + 1e-3, node.max_level - 1e-3))
        node.overflow = True
    for a in spec.actuated:
        s = reported[f"S_{a}"]
        link = wn.get_link(a)
        link.initial_status = LinkStatus.Open if s[sync] > 0.5 else LinkStatus.Closed
        for k in range(1, SYNC_LAG_H + 1):
            if s[sync + k] != s[sync + k - 1]:
                st = LinkStatus.Open if s[sync + k] > 0.5 else LinkStatus.Closed
                wn.add_control(f"replay_{a}_{k}", Control(SimTimeCondition(wn, "=", k * 3600), ControlAction(link, "status", st), name=f"replay_{a}_{k}"))
    wn.options.time.pattern_start = int((start_hour + sync) * 3600)  # LYNCEUS change: reported arrays may start after hour 0 of the patterns
    wn.options.time.duration = int(SYNC_LAG_H * 3600)
    wn.options.time.report_timestep = 3600
    res = _run(wn)
    twin = _true_channels(res, wn, spec)
    pad = np.full(sync, np.nan)
    return {k: np.concatenate([pad, v]) for k, v in twin.items()}


def _win(we: int) -> slice:
    return slice(we - WINDOW_H + 1, we + 1)


def _gain(spec: NetSpec, ch: Mapping[str, np.ndarray], pump: str) -> np.ndarray | None:
    def head(node: str) -> np.ndarray | None:
        if node in spec.reservoir_head:
            return np.full_like(ch[f"S_{pump}"], spec.reservoir_head[node])
        if f"P_{node}" in ch and node in spec.elevation:
            return ch[f"P_{node}"] + spec.elevation[node]
        return None

    s, e = spec.pump_ends[pump]
    hs, he = head(s), head(e)
    return None if hs is None or he is None else he - hs


def raw_statistics(spec: NetSpec, rep: Mapping[str, np.ndarray], twin: Mapping[str, np.ndarray], we: int, cal: Mapping[str, Any] | None) -> dict[str, Any]:
    """Window statistics. ``cal`` supplies residual scales; ``None`` = unit scale (used to calibrate)."""

    w = _win(we)
    sig = (cal or {}).get("sigma", {})
    on_flow = (cal or {}).get("on_flow", {})

    def z(name: str, obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
        return (obs - pred) / float(sig.get(name, SIGMA_FLOOR.get(_kind(name), 1.0)))

    out: dict[str, Any] = {"z": {}, "detail": {}}
    for k in rep:
        if _kind(k) != "S":
            out["z"][k] = z(k, rep[k][w], twin[k][w])
    # pump status vs flow
    viol = []
    for p in spec.pumps:
        ref = float(on_flow.get(p, 5.0))
        s, f = rep[f"S_{p}"][w], rep[f"F_{p}"][w]
        bad = ((s > 0.5) & (f < 0.1 * ref)) | ((s < 0.5) & (f > 0.1 * ref))
        if bad.any():
            viol.append({"pump": p, "hours": int(bad.sum())})
    out["pump_status_vs_flow"] = float(sum(v["hours"] for v in viol))
    out["detail"]["pump_status_vs_flow"] = viol
    # head gain
    best, det = 0.0, None
    for p in spec.pumps:
        go, gt = _gain(spec, rep, p), _gain(spec, twin, p)
        if go is None:
            continue
        zz = z(f"G_{p}", go[w], gt[w])
        i = int(np.nanargmax(np.abs(zz)))
        if abs(zz[i]) > best:
            best, det = float(abs(zz[i])), {"pump": p, "z": float(zz[i]), "reported_status_now": int(rep[f"S_{p}"][we])}
    out["pump_head_gain_vs_twin"] = best
    out["detail"]["pump_head_gain_vs_twin"] = det
    # tank mass balance on reported channels only
    best, det = 0.0, None
    has_meters = all(f"Fin_{t}" in rep for t in spec.tanks) and all(f"Fsrc_{r}" in rep for r in spec.sources)  # LYNCEUS change
    for t in (spec.tanks if has_meters else []):  # LYNCEUS change: without inflow meters the check is left out
        lv, fin = rep[f"L_{t}"], rep[f"Fin_{t}"]
        idx = np.arange(we - WINDOW_H + 1, we + 1)
        r = (lv[idx] - lv[idx - 1]) - 0.5 * (fin[idx] + fin[idx - 1]) * 3.6 / spec.tank_area[t]
        zz = r / float(sig.get(f"MB_{t}", SIGMA_FLOOR["L"]))
        i = int(np.argmax(np.abs(zz)))
        if abs(zz[i]) > best:
            best, det = float(abs(zz[i])), {"tank": t, "z": float(zz[i]), "reported_level_change_m": float(lv[idx][i] - lv[idx - 1][i]), "meter_implied_change_m": float(0.5 * (fin[idx][i] + fin[idx - 1][i]) * 3.6 / spec.tank_area[t])}
    if has_meters:  # LYNCEUS change
        out["tank_mass_balance"] = best
        out["detail"]["tank_mass_balance"] = det

    def zmax(kind: str) -> tuple[float, str | None]:
        items = [(float(np.max(np.abs(v))), k) for k, v in out["z"].items() if _kind(k) == kind]
        return max(items) if items else (0.0, None)

    out["tank_level_vs_twin"], lt = zmax("L")
    out["detail"]["tank_level_vs_twin"] = {"channel": lt, "z_now": float(out["z"][lt][-1])} if lt else None
    out["pressure_vs_twin"], pt = zmax("P")
    recent = {k: float(np.mean(v[-3:])) for k, v in out["z"].items() if _kind(k) == "P"}
    out["pump_flow_vs_twin"], ft = zmax("F")
    out["detail"]["pump_flow_vs_twin"] = {"channel": ft, "z_now": float(out["z"][ft][-1])} if ft else None
    # system demand
    def demand(ch: Mapping[str, np.ndarray]) -> np.ndarray:
        return sum(ch[f"Fsrc_{r}"] for r in spec.sources) - sum(ch[f"Fin_{t}"] for t in spec.tanks)

    if has_meters:  # LYNCEUS change: without source and inflow meters the check is left out
        dz = z("D", demand(rep)[w], demand(twin)[w])
        out["system_demand_vs_twin"] = float(abs(np.mean(dz[-3:])))
        dt = demand(twin)[w]
        out["detail"]["system_demand_vs_twin"] = {"mean_z_last3h": float(np.mean(dz[-3:])), "relative_change_last3h": float(np.mean(demand(rep)[w][-3:] - dt[-3:]) / max(1e-6, float(np.mean(np.abs(dt[-3:])))))}
    out["_pressure_recent"] = recent
    # control logic
    for which, levels in (("control_logic_vs_reported_level", rep), ("control_logic_vs_twin_level", twin)):
        events = []
        for r in spec.level_rules:
            s, lv = rep[f"S_{r['link']}"], levels[f"L_{r['tank']}"]
            for h in range(we - WINDOW_H + 1, we + 1):
                on, prev = s[h] > 0.5, s[h - 1] > 0.5
                l_now, l_prev = lv[h], lv[h - 1]
                if not np.isfinite(l_now) or not np.isfinite(l_prev):
                    continue
                hi, lo = r.get("close_above", r.get("open_above")), r.get("open_below", r.get("close_below"))
                pump_like = "close_above" in r or "open_below" in r
                run_state = on if pump_like else not on
                if hi is not None and run_state and l_now > hi + LEVEL_TOL_M:
                    events.append({"link": r["link"], "hour_offset": h - we, "issue": f"{'running' if pump_like else 'closed'} while L_{r['tank']} is above its {hi:.2f} m setpoint"})
                if lo is not None and not run_state and l_now < lo - LEVEL_TOL_M:
                    events.append({"link": r["link"], "hour_offset": h - we, "issue": f"{'stopped' if pump_like else 'open'} while L_{r['tank']} is below its {lo:.2f} m setpoint"})
                if on != prev:
                    started = run_state and not (prev if pump_like else not prev)
                    if started and lo is not None and min(l_now, l_prev) > lo + LEVEL_TOL_M:
                        events.append({"link": r["link"], "hour_offset": h - we, "issue": f"switched to {'running' if pump_like else 'closed'} although L_{r['tank']} stayed above {lo:.2f} m"})
                    if not started and hi is not None and max(l_now, l_prev) < hi - LEVEL_TOL_M:
                        events.append({"link": r["link"], "hour_offset": h - we, "issue": f"switched to {'stopped' if pump_like else 'open'} although L_{r['tank']} stayed below {hi:.2f} m"})
        if which == "control_logic_vs_reported_level":
            for link, sched in spec.schedules.items():
                s = rep[f"S_{link}"]
                for h in range(we - WINDOW_H + 1, we + 1):
                    past = [st for hh, st in sched if hh % 24 <= h % 24]
                    expected = (past or [st for _, st in sched])[-1] if sched else None
                    if expected is not None and int(s[h] > 0.5) != expected:
                        events.append({"link": link, "hour_offset": h - we, "issue": f"state {int(s[h] > 0.5)} contradicts its time schedule"})
            ruled = {r["link"] for r in spec.level_rules} | set(spec.schedules)
            for a in spec.actuated:
                if a in ruled:
                    continue
                s = rep[f"S_{a}"]
                for h in range(we - WINDOW_H + 1, we + 1):
                    if s[h] != s[h - 1]:
                        events.append({"link": a, "hour_offset": h - we, "issue": "switched although it has no automatic control"})
        out[which] = float(len(events))
        out["detail"][which] = events[:6]
    return out


def calibrate(spec: NetSpec, runs: Sequence[tuple[int, Mapping[str, Any]]]) -> dict[str, Any]:  # LYNCEUS change: see below
    """Residual scales, on-flows and check thresholds from event-free noise-only runs."""

    # LYNCEUS change: upstream simulates N_CALIBRATION event-free scenarios with its own generator;
    # here the caller passes (window end, {"reported", "twin"}) pairs from normal operation of the plant.
    resid: dict[str, list[float]] = {}
    on_flow: dict[str, list[float]] = {}
    for we, sim in runs:  # LYNCEUS change: (window end, sim) pairs
        rep, tw = sim["reported"], sim["twin"]
        w = _win(we)
        for k in rep:
            if _kind(k) != "S":
                resid.setdefault(k, []).extend((rep[k][w] - tw[k][w]).tolist())
        for p in spec.pumps:
            g1, g2 = _gain(spec, rep, p), _gain(spec, tw, p)
            if g1 is not None:
                resid.setdefault(f"G_{p}", []).extend((g1[w] - g2[w]).tolist())
            on = rep[f"S_{p}"] > 0.5
            on_flow.setdefault(p, []).extend(rep[f"F_{p}"][on].tolist())
        if not (all(f"Fin_{t}" in rep for t in spec.tanks) and all(f"Fsrc_{r}" in rep for r in spec.sources)):
            continue  # LYNCEUS change: no meters, no mass-balance or demand residuals
        for t in spec.tanks:
            lv, fin = rep[f"L_{t}"], rep[f"Fin_{t}"]
            idx = np.arange(we - WINDOW_H + 1, we + 1)
            resid.setdefault(f"MB_{t}", []).extend(((lv[idx] - lv[idx - 1]) - 0.5 * (fin[idx] + fin[idx - 1]) * 3.6 / spec.tank_area[t]).tolist())
        d_rep = sum(rep[f"Fsrc_{r}"] for r in spec.sources) - sum(rep[f"Fin_{t}"] for t in spec.tanks)
        d_tw = sum(tw[f"Fsrc_{r}"] for r in spec.sources) - sum(tw[f"Fin_{t}"] for t in spec.tanks)
        resid.setdefault("D", []).extend((d_rep[w] - d_tw[w]).tolist())
    sigma = {}
    for k, v in resid.items():
        a = np.asarray(v, dtype=float)
        a = a[np.isfinite(a)]
        mad = 1.4826 * float(np.median(np.abs(a - np.median(a)))) if a.size else 0.0
        kind = _kind(k)
        floor = SIGMA_FLOOR.get(kind, SIGMA_FLOOR["L"] if kind == "MB" else (SIGMA_FLOOR["P"] if kind == "G" else SIGMA_FLOOR["Fsrc"]))
        sigma[k] = max(mad, float(np.std(a)) * 0.5 if a.size else 0.0, floor)
    cal = {"sigma": sigma, "on_flow": {p: float(np.median(v)) if v else 5.0 for p, v in on_flow.items()}}
    stats = [raw_statistics(spec, sim["reported"], sim["twin"], we, cal) for we, sim in runs]  # LYNCEUS change: (window end, sim) pairs
    thresholds, rates = {}, {}
    for c in (c for c in CHECKS if c in stats[0]):  # LYNCEUS change: only the checks the channels allow
        vals = np.asarray([s[c] for s in stats], dtype=float)
        thr = float(np.quantile(vals, CAL_QUANTILE))
        if c in ("pump_status_vs_flow", "control_logic_vs_reported_level", "control_logic_vs_twin_level"):
            thr = max(thr, 0.0)
        else:
            thr = max(thr, 3.0)
        thresholds[c] = thr
        rates[c] = float(np.mean(vals > thr))
    kinds = {}
    for kind in ("L", "P", "F", "Fin", "Fsrc"):
        vals = [float(np.max(np.abs(v))) for s in stats for k, v in s["z"].items() if _kind(k) == kind]
        kinds[kind] = max(3.0, float(np.quantile(vals, 0.99))) if vals else 3.0
    cal.update(thresholds=thresholds, violation_rate=rates, channel_z_threshold=kinds, n_runs=len(runs))  # LYNCEUS change: n_runs counted
    return cal


def _safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_safe(v) for v in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _round_tree(value: Any, nd: int = 2) -> Any:
    if isinstance(value, dict):
        return {k: _round_tree(v, nd) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_tree(v, nd) for v in value]
    return round(value, nd) if isinstance(value, float) else value


def _r(x: float, nd: int = 2) -> float:
    return float(round(float(x), nd))



def evaluate_window(spec: NetSpec, sim: Mapping[str, Any], we: int, cal: Mapping[str, Any]) -> dict[str, Any]:
    st = raw_statistics(spec, sim["reported"], sim["twin"], we, cal)
    thr, kz = cal["thresholds"], cal["channel_z_threshold"]
    violated = [c for c in CHECKS if c in st and st[c] > thr[c]]  # LYNCEUS change: absent checks are skipped
    anomalous = sorted(k for k, v in st["z"].items() if float(np.max(np.abs(v))) > kz[_kind(k)])
    recent = st["_pressure_recent"]
    p_anom = {k: v for k, v in recent.items() if abs(v) > kz["P"]}
    frac = len(p_anom) / max(1, len(recent))
    spread = {
        "n_pressure_sensors": len(recent), "n_anomalous_last3h": len(p_anom), "fraction_anomalous": _r(frac),
        "mean_z_all_sensors_last3h": _r(float(np.mean(list(recent.values()))) if recent else 0.0),
        "pattern": "none" if not p_anom else ("widespread" if frac >= 0.5 else "localized"),
        "anomalous_sensors": [{"channel": k, "mean_z_last3h": _r(v), **spec.node_meta[k[2:]]} for k, v in sorted(p_anom.items(), key=lambda kv: -abs(kv[1]))[:4]],
    }
    return {"stats": st, "violated": violated, "anomalous_channels": anomalous, "pressure_spread": spread}


def build_state(spec: NetSpec, sim: Mapping[str, Any], we: int, cal: Mapping[str, Any]) -> dict[str, Any]:
    ev = evaluate_window(spec, sim, we, cal)
    st, thr = ev["stats"], cal["thresholds"]
    rep, twin = sim["reported"], sim["twin"]
    w = _win(we)
    checks = {}
    for c in (c for c in CHECKS if c in st):  # LYNCEUS change: absent checks are left out of the state
        entry = {"status": "violated" if c in ev["violated"] else "consistent", "statistic": _r(st[c]), "threshold": _r(thr[c]),
                 "event_free_violation_rate": _r(cal["violation_rate"][c], 3), "meaning": CHECK_DESCRIPTIONS[c]}
        d = st["detail"].get(c)
        if c == "pressure_vs_twin":
            entry["spread"] = ev["pressure_spread"]
        elif d:
            entry["detail"] = _round_tree(_json_safe(d, path=c))
        checks[c] = entry
    ranked = sorted(st["z"].items(), key=lambda kv: -float(np.max(np.abs(kv[1]))))[:TOP_RESIDUALS]
    residuals = []
    for k, zz in ranked:
        item = {"channel": k, "unit": UNITS[_kind(k)], "reported": [_r(x) for x in rep[k][w]], "twin": [_r(x) for x in twin[k][w]],
                "z": [_r(x, 1) for x in zz], "anomalous": k in ev["anomalous_channels"]}
        if _kind(k) == "P":
            item.update(spec.node_meta[k[2:]])
        residuals.append(item)
    present = {_kind(k) for k in rep}  # LYNCEUS change: count only the channel kinds the historian has
    counts = {kind: sum(1 for k in ev["anomalous_channels"] if _kind(k) == kind) for kind in ("L", "P", "F", "Fin", "Fsrc") if kind in present}
    state = {
        "schema_version": SCHEMA_VERSION,
        "system": SYSTEM_DESCRIPTION,
        "network": {"tanks": len(spec.tanks), "pumps": len(spec.pumps), "pressure_sensors": len(spec.pressure_nodes), "sources": len(spec.sources)},
        "window": {"length_h": WINDOW_H, "hour_of_day_at_end": int(we % 24), "sampling": "hourly, index 0 = oldest, 5 = latest"},
        "control_configuration": control_configuration(spec),
        "reported_actuator_states": {a: "".join(str(int(x)) for x in rep[f"S_{a}"][w]) for a in spec.actuated},
        "consistency_checks": checks,
        "violated_checks": list(ev["violated"]),
        "anomalous_channel_counts": counts,
        "largest_twin_residuals": residuals,
        "provenance": {"labels_removed": True, "twin_sync_hours_before_window_end": SYNC_LAG_H, "calibration_runs": int(cal["n_runs"])},
    }
    return state


_STATE_LEAK_TOKENS = ("cyber", "attack", "burst", "leak", "spoof", "stuck", "drift", "offset_units", "surge", "scenario", "label_", "subtype",
                      "ctown", "c-town", "net3", "batadal", "evt_step", "overpump", "masked", "operator_switch", "sensor_fault", "physical_fault", "normal_transient")


def scan_state(state: Mapping[str, Any]) -> list[str]:
    # the fixed system description (identical in every request) names the threat model; scan the rest
    text = json.dumps({k: v for k, v in state.items() if k != "system"}, ensure_ascii=False).lower()
    return [t for t in _STATE_LEAK_TOKENS if t in text]


# Copied verbatim from upstream benchmarks/jev_pilot_p2.py (commit 891d390): HydroJEV's R1
# rule tree, the training-free baseline its paper reports next to Jev.
def r1_classify(ev: Mapping[str, Any]) -> str:
    """Hand-written decision tree over the same evidence (frozen before any Jev P2 call)."""

    v = set(ev["violated"])
    n_anom = len(ev["anomalous_channels"])
    spread = ev["pressure_spread"]["pattern"]
    if "system_demand_vs_twin" in v and spread == "widespread":
        return "normal_transient"
    if "pump_head_gain_vs_twin" in v and "tank_level_vs_twin" in v:
        return "cyber_attack"
    if "tank_mass_balance" in v:
        return "cyber_attack" if "control_logic_vs_twin_level" in v else "sensor_fault"
    if "pump_status_vs_flow" in v or (n_anom == 1 and "system_demand_vs_twin" not in v):
        return "sensor_fault"
    if "system_demand_vs_twin" in v or spread == "localized":
        return "physical_fault"
    return "normal_transient"
