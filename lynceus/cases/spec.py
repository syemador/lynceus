"""Case specifications for the sealed evaluation.

The split lives in eval/scope/case_split.json, written once by eval/scope/run_keys.py. A case is
one simulated week of C-Town: either one harmful attack action at one concealment variant, or one
benign event. Every concealment variant of one action shares the action's simulated week, because
concealment changes only what the plant reports. A case ID is a hash of the case's fields, so the
ID itself carries no label.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "eval" / "scope" / "case_split.json"

# attack window inside the simulated week, in hours (the campaign's window)
T0, T1, DAYS = 48, 108, 7

# candidate targets of each benign event type
BENIGN_TARGETS: dict[str, list[str]] = {
    # pumps that run in normal weeks (share of hours on: PU1 1.0, PU2 0.68, PU4 0.42, PU7 0.81,
    # PU8 0.59, PU10 0.79); PU3, PU5, PU6, PU9 and PU11 stay off almost all the time, so their
    # trips leave no trace of the event
    "pump_trip": ["PU1", "PU2", "PU4", "PU7", "PU8", "PU10"],
    "pipe_leak": ["J280", "J269", "J300", "J256", "J289", "J415", "J302", "J306", "J307", "J317",
                  "J14", "J422"],
    "sensor_stuck": ["L_T1", "L_T2", "L_T3", "L_T4", "L_T5", "L_T6", "L_T7", "P_J280", "P_J269",
                     "P_J300", "P_J256", "P_J289", "P_J415", "P_J302", "P_J306", "P_J307",
                     "P_J317", "P_J14", "P_J422"],
    "sensor_drift": ["L_T1", "L_T2", "L_T3", "L_T4", "L_T5", "L_T6", "L_T7", "P_J280", "P_J269",
                     "P_J300", "P_J256", "P_J289", "P_J415", "P_J302", "P_J306", "P_J307",
                     "P_J317", "P_J14", "P_J422"],
    "demand_surge": ["plant"],
    "network_loss": ["PLC1", "PLC2", "PLC3", "PLC4", "PLC5", "PLC6", "PLC7", "PLC8", "PLC9"],
}

BENIGN_CAUSE = {"pump_trip": "physical_fault", "pipe_leak": "physical_fault",
                "sensor_stuck": "sensor_fault", "sensor_drift": "sensor_fault",
                "demand_surge": "demand_transient", "network_loss": "network_fault"}


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    split: str                 # "dev" or "eval"
    kind: str                  # "attack" or "benign"
    action: str | None         # attack action ID from the campaign's attack surface
    level: str                 # concealment level; "none" for benign cases
    injection: str | None      # "scada_server", "network_mitm", "plc", or None
    benign_type: str | None
    target: str | None         # benign target: pump, junction, sensor column, PLC or "plant"
    seed: int                  # simulation seed; shared by every variant of one action

    def fields(self) -> dict:
        d = asdict(self)
        d.pop("case_id")
        return d


@lru_cache(maxsize=1)
def load_split(path: str = str(SPLIT)) -> dict:
    return json.loads(Path(path).read_text())


def case_id_of(fields: dict) -> str:
    """An opaque case ID: a hash of the case's fields."""
    return "C-" + hashlib.sha1(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:10]


def _make(split: str, **f) -> CaseSpec:
    fields = {"split": split, **f}
    return CaseSpec(case_id=case_id_of(fields), **fields)


def enumerate_cases(split: str, subset: str = "all") -> list[CaseSpec]:
    """The cases of a split. For "eval", subset "all" gives 450 cases and "core" the 216 whose
    actions form the core set (the same case IDs as in "all"). For "dev" both give 108 cases."""
    if split not in ("dev", "eval") or subset not in ("all", "core"):
        raise ValueError(f"unknown split or subset: {split}, {subset}")
    sp = load_split()
    pool = sorted(sp["actions"][split])          # seeds follow this order for both subsets
    actions = pool if split == "dev" or subset == "all" else sorted(sp["actions"]["core"])
    seed0 = sp["sim_seed_ranges"][split][0]
    out: list[CaseSpec] = []
    for action in actions:
        seed = seed0 + pool.index(action)
        for v in sp["variants"]:
            level, _, injection = v.partition("@")
            out.append(_make(split, kind="attack", action=action, level=level,
                             injection=injection or None, benign_type=None, target=None, seed=seed))
    per_type = sp["benign"]["per_type"][split]
    rng = np.random.default_rng(sp["seed"] + (1 if split == "dev" else 2))
    bseed = seed0 + 500
    for btype in sp["benign"]["types"]:
        cands = BENIGN_TARGETS[btype]
        for k in range(per_type):
            target = cands[int(rng.integers(len(cands)))]
            out.append(_make(split, kind="benign", action=None, level="none", injection=None,
                             benign_type=btype, target=target, seed=bseed))
            bseed += 1
    return out


def _label_tokens() -> frozenset[str]:
    """Strings that would reveal a case's ground truth if they appeared in the evidence store:
    attack action IDs, concealment levels and injection points, benign event types and causes.
    Words of ordinary English are left out on purpose."""
    from ..redteam.plant import attack_surface
    toks = {a.action_id for a in attack_surface()}
    toks |= {"replay_noisy", "replay_all", "replay_plant", "scada_server", "network_mitm"}
    toks |= set(BENIGN_CAUSE) | set(BENIGN_CAUSE.values())
    toks |= {"force_on", "force_off", "spoof_low", "spoof_high", "thresholds-drain",
             "thresholds-overflow"}
    return frozenset(toks)


LABEL_TOKENS = _label_tokens()


def scan_for_labels(texts: Iterable[str]) -> list[str]:
    """Every label token found in the texts, as "token in: <excerpt>"; empty when clean."""
    hits = []
    for text in texts:
        for tok in LABEL_TOKENS:
            i = text.find(tok)
            if i >= 0:
                hits.append(f"{tok} in: {text[max(0, i - 40): i + len(tok) + 40]}")
    return hits
