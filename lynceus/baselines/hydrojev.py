"""HydroJEV adapter: HydroJEV's evidence state and frozen LLM question on LYNCEUS windows, its
answer parsers, and the parts of its training-free screen that can run on this machine.

Source: github.com/mutianwei521/hydrojev at commit 891d39037f20035dfdc586d87102d090121bac7c (MIT
license), vendored in third_party/hydrojev with the changes listed in its README. Paper: T. Mu,
"A One-Second, Training-Free Screen for Cyber-Attack and Fault Attribution in Water Distribution
Networks", arXiv 2610.02048.

What HydroJEV does (docs/protocols/PILOT_PROTOCOL_v2.md, benchmarks/jev_cascade.py). For a
six-hour SCADA window it builds a label-free evidence state (state format 2): a digital twin of
the network with nominal demand is re-synchronized to the reported tank levels 11 hours before
the window end and driven by the reported actuator states, and the state reports the twin
residuals of every reading, nine consistency checks plus a source-meter check, and a signed
summary, with residual scales and check thresholds calibrated on event-free operation. Its screen sends that state and the
frozen question q3 (revision 3, five options) to Jev and corrects Jev's class probabilities
with a label-free prior: the decision is the argmax of p / prior over the four causes, the prior
being Jev's mean answer on 40 unlabeled development windows. Its LLM baselines receive the same
state and question as chat messages (benchmarks/llm_baselines.py), and each model is corrected
with its own prior.

What runs here:

- `state(window)`: the evidence state on an hourly window of the BATADAL columns of
  redteam/sim.py, computed by HydroJEV's own code with a WNTR twin of CTOWN.INP.
- `question(window)`: the two chat messages HydroJEV's LLM baselines received, with their
  system prompt, their user message and the frozen q3 question; `response_schema()` and
  `LLM_OPTIONS` hold the answer schema and the sampling options of their Ollama requests.
- `parse(text)`: their parser of an LLM answer; `prior_from` and `decide` apply their prior
  correction to LLM answers.
- `rules(window)`: HydroJEV's R1 rule tree, its training-free offline baseline, on the same
  evidence its screen reads.
- `jev_request(window)`: the exact request body Jev would receive; `screen(window, response=...)`
  applies the screen's published prior correction to Jev's answer to that request.

What cannot run here, reported instead of approximated:

- Jev itself. Jev is TypeSafe's hosted typed-judgment model ("jev-latest", which answered as
  jev-1.13.0 in the code's rounds 5 to 7, the paper's rounds 4 to 6), reached at
  https://api.typesafe.ai/v1/systemone with an API key (hydrojev/arbiter/jev_client.py,
  hydrojev/config.py). Its weights are not published, and LYNCEUS contacts no host other than
  127.0.0.1 at run time. The offline stand-ins in the
  repository are not Jev: simulation/mock_jev_server.py answers a different three-question
  contract over other classes, and jev_pilot_p2.mock_response returns the verdict of the rule
  tree R1 with probability 0.8 for dry runs. `screen` therefore raises `JevUnavailable` unless
  the caller passes Jev's answer, and LYNCEUS runs HydroJEV's R1 rule tree (`rules`, run key
  inv_main__hydrojev_rules) as its offline HydroJEV baseline next to the frozen question.
- The meters the state needs and the LYNCEUS historian lacks. HydroJEV's channels are tank
  levels (L_), tank net inflow meters (Fin_), actuator states (S_), pump flows (F_ of pumps),
  junction pressures (P_) and source outflow meters (Fsrc_). Levels, actuator states and pump
  flows map one to one. F_V2 is a valve flow, not a pump flow, and stays out of the state. Their
  pressure sensors sit at all 22 pump suction and discharge junctions plus eight monitoring
  junctions chosen by farthest-point sampling; the 12 pressure readings of the historian cover
  the suction and discharge junctions of PU2, PU5, PU6, PU9 and PU10 and the two ends of valve V2
  (J14, J422), which the state labels as monitoring junctions, as HydroJEV's own node metadata
  does for any sensor away from a pump. With no Fin_ and no Fsrc_ readings, three checks are left
  out: tank_mass_balance, system_demand_vs_twin and the format 2 check
  source_meter_vs_station_pump_flows, and the signed summary has no system_demand block. The
  pump head-gain check covers the five pumps with both end pressures. The frozen system text,
  kept verbatim, still names the Fin_ and Fsrc_ channels.

Calibration. HydroJEV calibrates on 80 event-free runs of its own scenario generator. Here the
same statistics come from windows of the plant's own normal operation: by default the six held-
out normal weeks of redteam/blue.py (the weeks of the ct:baseline dataset), with a window ending
every 12 hours from hour 24 on, 72 windows in all.

Prior. The screen's prior is (cyber_attack 0.302, physical_fault 0.429, normal_transient 0.146,
sensor_fault 0.121), Jev's mean q3 answer on the 40 unlabeled dev_s2 windows as published in
PILOT_PROTOCOL_v2.md revision v2.1 B to three decimals; the exact values are in a freeze file
that the repository does not include.

Classes. HydroJEV's four causes map onto LYNCEUS classes as cyber_attack to attack,
physical_fault to physical_fault, normal_transient to demand_transient and sensor_fault to
sensor_fault. Its fifth option, insufficient_evidence, is an abstention with no LYNCEUS class
(class None), and the LYNCEUS class network_fault has no HydroJEV counterpart.

Windows. The last row of `window` ends the six-hour evidence window, and the twin starts 11 rows
earlier, so a window needs at least 12 rows. The first row is hour `start_hour` of the demand
patterns of CTOWN.INP; a simulated case week starts at hour 0.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import importlib.util
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

VENDOR = Path(__file__).resolve().parents[2] / "third_party" / "hydrojev"
COMMIT = "891d39037f20035dfdc586d87102d090121bac7c"
_PACKAGE = "lynceus_third_party_hydrojev"

CLASS_MAP = {"cyber_attack": "attack", "physical_fault": "physical_fault",
             "normal_transient": "demand_transient", "sensor_fault": "sensor_fault"}
JEV_PRIOR = {"cyber_attack": 0.302, "physical_fault": 0.429, "normal_transient": 0.146,
             "sensor_fault": 0.121}
JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-latest"
LLM_OPTIONS = {"temperature": 0, "seed": 20260925}  # llm_baselines.ask, Ollama options


class JevUnavailable(RuntimeError):
    """HydroJEV's screen needs an answer of Jev, which cannot be obtained on this machine."""


def _load() -> SimpleNamespace:
    if _PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            _PACKAGE, VENDOR / "__init__.py", submodule_search_locations=[str(VENDOR)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PACKAGE] = module
        spec.loader.exec_module(module)
    names = {"p1": "jev_pilot_p1", "p2": "jev_pilot_p2", "v": "jev_pilot_p2v2",
             "lb": "llm_baselines", "jc": "jev_cascade"}
    return SimpleNamespace(**{k: importlib.import_module(f"{_PACKAGE}.{m}")
                              for k, m in names.items()})


_H = _load()
CLASSES = _H.p2.CLASSES
REVISION = _H.lb.REVISION
MIN_ROWS = _H.p2.SYNC_LAG_H + 1


@functools.lru_cache(maxsize=1)
def _plant():
    """The CTOWN.INP model and HydroJEV's description of it, with the historian's sensors."""
    import wntr

    from ..network import INP
    from ..redteam.sim import COLUMNS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(INP))
    nodes = [c[2:] for c in COLUMNS if c.startswith("P_")]
    return wn, _H.p2.net_spec(wn, "plant", nodes)


def _reported(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """HydroJEV channels of a historian frame: levels, actuator states, pump flows, pressures."""
    _, spec = _plant()
    cols = ([f"L_{t}" for t in spec.tanks] + [f"S_{a}" for a in spec.actuated]
            + [f"F_{p}" for p in spec.pumps] + [f"P_{n}" for n in spec.pressure_nodes])
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"the window lacks the historian columns {missing}")
    return {c: frame[c].to_numpy(dtype=float) for c in cols}


def _sim(rep: dict[str, np.ndarray], we: int, start_hour: int) -> dict:
    wn, spec = _plant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twin = _H.p2.twin_channels(copy.deepcopy(wn), spec, rep, we, start_hour)
    return {"reported": rep, "twin": twin}


def calibrate(normal: list[pd.DataFrame], window_ends: list[int] | None = None,
              start_hour: int = 0) -> dict:
    """HydroJEV's residual scales, pump on-flows and check thresholds, from windows of normal
    operation. Each frame starts at hour `start_hour` of the demand patterns; without
    `window_ends`, a window ends every 12 hours from hour 24 to the end of each frame."""
    runs = []
    for frame in normal:
        rep = _reported(frame)
        ends = window_ends if window_ends is not None else range(24, len(frame), 12)
        for we in ends:
            part = {k: v[:we + 1] for k, v in rep.items()}
            runs.append((int(we), _sim(part, int(we), start_hour)))
    return _H.p2.calibrate(_plant()[1], runs)


@functools.lru_cache(maxsize=1)
def default_calibration() -> dict:
    """Calibration on the six held-out normal weeks of redteam/blue.py."""
    from ..redteam import blue
    return calibrate(blue._normal_runs(6, 900))


def state(window: pd.DataFrame, *, calibration: dict | None = None, start_hour: int = 0) -> dict:
    """HydroJEV's evidence state (format 2) for the six hours that end at the last row."""
    if len(window) < MIN_ROWS:
        raise ValueError(f"HydroJEV's evidence needs at least {MIN_ROWS} hourly rows: the twin "
                         f"starts {MIN_ROWS - 1} hours before the end of the window")
    cal = calibration if calibration is not None else default_calibration()
    we = len(window) - 1
    st = _H.v.build_state(_plant()[1], _sim(_reported(window), we, start_hour), we, cal)
    leaks = leak_tokens(st)
    if leaks:  # as HydroJEV's prepare_split, which refuses a state that names its answer
        raise _H.p2.HydroJEVSchemaError(f"state leak tokens {leaks}")
    return st


def rules(window: pd.DataFrame, *, calibration: dict | None = None, start_hour: int = 0) -> dict:
    """HydroJEV's R1 rule tree on one window: its hand-written decision tree over the same
    evidence (p2.evaluate_window) that its screen and LLM baselines read, as its p2v2 rounds
    compute it. Runs offline; returns the cause in LYNCEUS class names and the violated checks."""
    if len(window) < MIN_ROWS:
        raise ValueError(f"HydroJEV's evidence needs at least {MIN_ROWS} hourly rows")
    cal = calibration if calibration is not None else default_calibration()
    we = len(window) - 1
    ev = _H.p2.evaluate_window(_plant()[1], _sim(_reported(window), we, start_hour), we, cal)
    cause = _H.p2.r1_classify(ev)
    return {"class": CLASS_MAP.get(cause), "hydrojev_class": cause, "violated": sorted(ev["violated"])}


def leak_tokens(st: dict) -> list[str]:
    """HydroJEV's scan for words that would reveal a window's cause (jev_pilot_p2v2.scan_state)."""
    return _H.v.scan_state(st)


def questions() -> dict:
    """The frozen q3 question payload (revision 3) that Jev and the LLM baselines received."""
    return _H.v.build_questions(REVISION)


def response_schema() -> dict:
    """The JSON schema HydroJEV's LLM baselines were asked to answer in."""
    return _H.lb.schema()


def question(window: pd.DataFrame, *, calibration: dict | None = None, start_hour: int = 0
             ) -> list[dict]:
    """HydroJEV's frozen LLM question as chat messages: their system prompt, then a user message
    with the evidence state and the q3 question."""
    st = state(window, calibration=calibration, start_hour=start_hour)
    return [{"role": "system", "content": _H.lb.SYSTEM_PROMPT},
            {"role": "user", "content": _H.lb.user_message(st)}]


def parse(text: str) -> dict:
    """HydroJEV's parser of an LLM answer (llm_baselines.parse), with the LYNCEUS class of the
    model's choice and the probabilities of the four causes under LYNCEUS class names. Raises
    ValueError when the text holds no JSON object with probability mass."""
    out = _H.lb.parse(text)
    return {**out, "class": CLASS_MAP.get(out["choice"]),
            "class_probabilities": {CLASS_MAP[c]: out["probabilities"][c] for c in CLASSES}}


def prior_from(answers: list[dict]) -> dict:
    """A model's label-free prior: its mean probability per cause over answers on unlabeled
    windows (the `probabilities` of `parse`), floored at 0.01 (jev_pilot_p2v2.prior_from)."""
    prior = _H.v.prior_from(dict(enumerate(answers)))
    return {c: float(p) for c, p in zip(CLASSES, prior)}


def decide(probabilities: dict, prior: dict) -> str:
    """The LYNCEUS class of HydroJEV's prior-corrected decision (jev_cascade.decisions)."""
    pm = np.asarray([[float(probabilities[c]) for c in CLASSES]])
    return CLASS_MAP[str(_H.jc.decisions(pm, [prior[c] for c in CLASSES])[0])]


def jev_request(window: pd.DataFrame, *, calibration: dict | None = None, start_hour: int = 0
                ) -> dict:
    """The request body that HydroJEV sends Jev for this window."""
    st = state(window, calibration=calibration, start_hour=start_hour)
    return _H.v.build_request(st, revision=REVISION, model=JEV_MODEL)


def screen(window: pd.DataFrame, *, response: dict | None = None, calibration: dict | None = None,
           start_hour: int = 0) -> dict:
    """HydroJEV's screen on one window: Jev's answer, corrected with the published prior.

    `response` is Jev's answer (the JSON body of its reply) to `jev_request(window)`. Without
    it the function raises JevUnavailable, because Jev cannot be reached from here. Returns the
    prior-corrected probabilities of the four causes under LYNCEUS class names, the LYNCEUS
    class of the decision, Jev's own probabilities, the model name and the request digest.
    """
    req = jev_request(window, calibration=calibration, start_hour=start_hour)
    digest = hashlib.sha256(_H.p1.canonical_bytes(req)).hexdigest()
    if response is None:
        raise JevUnavailable(
            f"HydroJEV's screen needs Jev, TypeSafe's hosted typed-judgment model at {JEV_ENDPOINT} "
            f"(model {JEV_MODEL}), to answer this request (sha256 {digest}). Jev's weights are not "
            "published and LYNCEUS contacts no host other than 127.0.0.1 at run time. Pass "
            "response=<Jev's answer to jev_request(window)> to apply the screen's prior correction.")
    d = _H.p2.parse_response(response)
    pm = np.asarray([[d.probabilities[c] for c in CLASSES]])
    q = _H.jc.calibrated(pm, [JEV_PRIOR[c] for c in CLASSES])[0]
    return {"probabilities": {CLASS_MAP[c]: float(x) for c, x in zip(CLASSES, q)},
            "class": CLASS_MAP[CLASSES[int(np.argmax(q))]],
            "jev_probabilities": d.probabilities, "model": d.model, "request_sha256": digest}
