"""Which function of which part of LYNCEUS runs each run key.

ROUTES maps (experiment, method, protocol, domain) to a Route: the glue function that opens the
key's inputs and calls the code that owns the computation, a note naming that code, and the
model server the key needs. METHODS maps each method name of eval/scope/run_keys.csv to one
dispatcher, which finds the route from the run context.

The other parts of LYNCEUS are imported inside the glue functions only, so a missing part fails
its own keys with ImportError or NotImplementedError, never the import of the harness.

Smoke slices: a case build builds 3 cases, a detector key reads 3 cases, a local-model key
investigates 1 case with its rounds capped (the agents' smoke switch), and a BATADAL detector
key reads the first week of the test set.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from ..fetch import sha256_of
from ..store import DEFAULT_DB, EvidenceStore
from .context import DHALSIM_CASES, ROOT, WNTR_CASES, RunContext

DHALSIM_ROOT = ROOT / "data" / "raw" / "dhalsim"
NET_KEY = "net_calibration__dhalsim_normal__std__ctown_dhalsim"
NET_FILE = "net_params.json"
WEEK = 168
SMOKE_DETECTOR_CASES = 3
SMOKE_MODEL_CASES = 1


@dataclass(frozen=True)
class Route:
    fn: Callable[[RunContext], dict]
    calls: str            # the code the glue calls, by task and name
    server: str | None    # the model server the key needs: None, "main" or "small"


# ---------------------------------------------------------------- shared glue


class ReadOnlyStore(EvidenceStore):
    """An evidence store opened read-only, so no run can change the case set another run built."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"no evidence store at {self.path}")
        self.db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)


class RecordingClient:
    """Passes chat requests to a model client and keeps the raw text of every reply, so the
    harness can compare the model's outputs across repeats."""

    def __init__(self, client, role: str, sink: list):
        self._client, self._role, self._sink = client, role, sink
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        resp = self._client.chat.completions.create(**kw)
        try:
            msg = resp.choices[0].message
            calls = [{"name": c.function.name, "arguments": c.function.arguments}
                     for c in (getattr(msg, "tool_calls", None) or [])]
            self._sink.append({"role": self._role, "content": getattr(msg, "content", None),
                               "tool_calls": calls,
                               "finish_reason": getattr(resp.choices[0], "finish_reason", None)})
        except (AttributeError, IndexError, TypeError):
            self._sink.append({"role": self._role, "content": None, "tool_calls": [],
                               "unreadable": True})
        return resp

    def __getattr__(self, name):
        return getattr(self._client, name)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def case_list(ctx: RunContext, smoke_cases: int) -> list[dict]:
    """The cases a key reads from its case set: the core cases for a core key, the first
    smoke_cases cases in a smoke run. Notes the case IDs for the manifest."""
    root = ctx.cases_root
    path = Path(root) / "cases.jsonl" if root else None
    if path is None or not path.exists():
        builder = DHALSIM_CASES if ctx.domain == "ctown_dhalsim" else WNTR_CASES
        raise FileNotFoundError(f"no case set at {root}; run {builder} in stage {ctx.stage} first")
    rows = _read_jsonl(ctx.use(path))
    if ctx.subset == "core":
        from ..cases.spec import SPLIT, enumerate_cases
        ctx.use(SPLIT)  # read once per process (cached), so named here for every run
        core = {c.case_id for c in enumerate_cases(ctx.split, "core")}
        rows = [r for r in rows if r.get("case_id") in core]
    if ctx.smoke:
        rows = rows[:smoke_cases]
    ctx.loaded_cases([str(r["case_id"]) for r in rows])
    return rows


def open_store(ctx: RunContext) -> ReadOnlyStore:
    """The case set's evidence store, read-only, noted as an input of the run."""
    return ReadOnlyStore(ctx.use(Path(ctx.cases_root) / "evidence.sqlite"))


def _frame(rows: list[dict]):
    import pandas as pd

    from ..redteam.sim import COLUMNS
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t")), name="time")
    df = df.sort_index()
    cols = [c for c in COLUMNS if c in df.columns] or [c for c in df.columns if c != "id"]
    return df[cols].astype(float)


def historian(store, dataset: str, t0: str = "0", t1: str = "9"):
    """A dataset's hourly records as a frame with the BATADAL column order."""
    rows = store.records_between(dataset, t0, t1, limit=10 ** 7)
    if not rows:
        raise ValueError(f"no records for {dataset} between {t0} and {t1}")
    return _frame(rows)


def _case_window(store, case: dict):
    w = case.get("window") or ["0", "9"]
    return historian(store, case["dataset"], w[0], w[1])


def _weeks(df) -> list:
    return [df.iloc[i:i + WEEK] for i in range(0, len(df) - WEEK + 1, WEEK)]


def store_weeks(store, dataset: str = "ct:baseline") -> list:
    """The held-out normal weeks of a case set, one frame per week (record IDs
    ct:baseline:w<KK>:h<HHH>)."""
    groups: dict[str, list] = {}
    for r in store.records_between(dataset, "0", "9", limit=10 ** 7):
        groups.setdefault(r["id"].split(":")[2], []).append(r)
    return [_frame(groups[w]) for w in sorted(groups)]


def load_blue():
    """The blue team's model, which the case build trains; a run never trains it, because
    training would write outside the run's folder."""
    from ..redteam import blue as BT
    return BT.load()  # refuses a missing or stale model instead of fitting one


def normal_weeks(store) -> list:
    """The normal weeks the LYNCEUS detectors learned from: the 16 training weeks stored with
    the blue team's model, then the held-out weeks of the case set."""
    return _weeks(load_blue().baseline) + store_weeks(store)


def _hours(flags) -> list[int]:
    import numpy as np
    return [int(h) for h in np.flatnonzero(np.asarray(flags, dtype=bool))]


def _any(flags):
    return flags.any(axis=1) if hasattr(flags, "columns") else flags.astype(bool)


def _plain(obj):
    if is_dataclass(obj):
        return asdict(obj)
    return obj


def store_digest(path: Path) -> str:
    """A hash of an evidence store's content in ID order, so two builds compare by what they
    hold rather than by SQLite's page layout."""
    h = hashlib.sha256()
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        for table in ("records", "alerts", "incidents"):
            for row in db.execute(f"SELECT id, dataset, payload FROM {table} ORDER BY id"):
                h.update(("\t".join(str(v) for v in row) + "\n").encode())
    finally:
        db.close()
    return h.hexdigest()


_HARNESS_FILES = {"manifest.json", "result.json", "scores.json", "log.txt", "error.txt",
                  "scores_error.txt"}


def _case_set_result(ctx: RunContext, returned, params_source: str | None) -> dict:
    """What a case build returns, plus the hash of every file it wrote, so the repeats of a
    build compare byte for byte through result.json."""
    out = ctx.out_dir
    ids = [str(r["case_id"]) for r in _read_jsonl(out / "cases.jsonl")]
    ctx.loaded_cases(ids)
    files = {}
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and rel not in _HARNESS_FILES and not p.name.startswith("evidence.sqlite"):
            files[rel] = sha256_of(p)
    store = out / "evidence.sqlite"
    return {"returned": _plain(returned), "network_params": params_source, "cases": len(ids),
            "files": files, "store_content_sha256": store_digest(store) if store.exists() else None}


# ---------------------------------------------------------------- the model server


def _model_file(name: str) -> tuple[Path | None, str | None]:
    """The model file the server reads and its hash when the install verified it."""
    from .. import localmodel
    cfg = localmodel.load_server_config(name=name)
    path = localmodel.model_file(cfg)
    return path, (cfg.sha256 if localmodel.model_verified(cfg) else None)


def _serve(ctx: RunContext, name: str):
    from .. import localmodel
    return localmodel.running(name=name, log=ctx.log)


def _finish(ctx: RunContext, rows: int, errors: int, first_error: str | None) -> None:
    if rows and errors == rows:
        raise RuntimeError(f"every case of {ctx.key} failed; the first error: {first_error}")


def _agents(ctx: RunContext, cases: list[dict], store, variant, server: str, plant=None) -> dict:
    """Run the agents on each case inside the model server's lifetime; one case's failure
    stays in its row, and the raw text of every model reply goes with the row."""
    from ..agents.case_runner import investigate_case
    from ..agents.llm import client_for, load_roles
    roles = load_roles()
    texts: list = []
    clients = {r: RecordingClient(client_for(c), r, texts) for r, c in roles.items()}
    extra = {"plant": plant} if plant is not None else {}
    errors, first = 0, None
    with _serve(ctx, server):
        ctx.use_model_file(*_model_file(server))
        for case in cases:
            texts.clear()
            row = dict(investigate_case(case, variant, store, roles, clients, smoke=ctx.smoke, **extra))
            row["model_texts"] = list(texts)
            ctx.write_case(row)
            if row.get("error"):
                errors += 1
                first = first or str(row["error"])
    _finish(ctx, len(cases), errors, first)
    return {"variant": getattr(variant, "name", ctx.method), "server": server,
            "cases": len(cases), "errors": errors}


# ---------------------------------------------------------------- glue per key


def _net_calibration(ctx: RunContext) -> dict:
    from ..dhalsim import calibrate
    params = calibrate.run(DHALSIM_ROOT, ctx.out_dir / NET_FILE)
    return {"params": _plain(params), "file": NET_FILE}


def _cases_generator(ctx: RunContext) -> dict:
    from ..cases.build import build
    from ..cases.spec import SPLIT
    from ..ctnet.params import NetParams
    ctx.use(SPLIT)
    calibrated = ctx.out_dir.parents[1] / NET_KEY / "r1" / NET_FILE
    if calibrated.exists():
        params, source = NetParams.load(ctx.use(calibrated)), f"{NET_KEY}/r1/{NET_FILE}"
    else:
        params, source = NetParams.default(), "default"
        ctx.log(f"no {NET_KEY} run in stage {ctx.stage}; the build uses the default network parameters")
    returned = build(ctx.split, "all", ctx.out_dir, params,
                     limit=SMOKE_DETECTOR_CASES if ctx.smoke else None, log=ctx.log)
    return _case_set_result(ctx, returned, source)


def _cases_dhalsim(ctx: RunContext) -> dict:
    from ..dhalsim.cases import build
    returned = build(ctx.split, DHALSIM_ROOT, ctx.out_dir,
                     limit=SMOKE_DETECTOR_CASES if ctx.smoke else None, log=ctx.log)
    return _case_set_result(ctx, returned, None)


def _bat_split(ctx: RunContext) -> str:
    """BATADAL's evaluation protocol scores the test set; the development stages score
    training set 2, so phases A and B never read the test set."""
    return "test" if ctx.split == "eval" else "train2"


def _bat_benchmark(ctx: RunContext) -> dict:
    from ..baselines import batadal_benchmark
    return batadal_benchmark(ctx.method, ctx.seed, smoke=ctx.smoke, split=_bat_split(ctx))


def _flag_summary(pred, attacks) -> dict:
    from ..metrics import batadal_score
    inside = pred.copy() & False
    per = []
    for a in attacks:
        w = pred.loc[a.t_start:a.t_end]
        inside.loc[a.t_start:a.t_end] = True
        hits = _hours(w.values)
        per.append({"attack_id": a.attack_id, "concealed": bool(a.concealed),
                    "detected": bool(hits), "ttd_hours": hits[0] if hits else None})
    out = {"attacks": per, "flagged_hours": int(pred.sum()),
           "false_alarm_hours": int((pred & ~inside).sum())}
    if attacks:
        out["score"] = batadal_score(pred, attacks)
    return out


def _replay_batadal(ctx: RunContext) -> dict:
    """The lag-correlation replay detector alone on BATADAL, next to the exact-repeat rule it
    replaces, on the same scored hours."""
    from ..baselines import SMOKE_SCORED, batadal_benchmark
    from ..data import batadal as B
    from ..detect import process_batadal as PB
    lag = batadal_benchmark("lag_correlation", ctx.seed, smoke=ctx.smoke, split=_bat_split(ctx))
    split = lag["split"]
    df = B.load(split)
    if ctx.smoke:
        df = df.loc[SMOKE_SCORED[0]:SMOKE_SCORED[1]]
    attacks = [a for a in B.attacks(split) if a.t_start >= df.index[0] and a.t_end <= df.index[-1]]
    exact = _flag_summary(_any(PB.replay_flags(df.drop(columns=["label"]))), attacks)
    return {"split": split, "hours": len(df), "lag_correlation": lag, "exact_repeat": exact}


def _replay_cases(ctx: RunContext) -> dict:
    from ..detect import process_batadal as PB
    if not hasattr(PB, "replay_corr_flags"):
        raise NotImplementedError("Task 4 adds detect.process_batadal.replay_corr_flags")
    from ..redteam.blue import MODEL
    cases = case_list(ctx, SMOKE_DETECTOR_CASES)
    store = open_store(ctx)
    ctx.use(MODEL)
    baseline = load_blue().baseline  # the detector is calibrated on the blue team's normal weeks
    for c in cases:
        df = historian(store, c["dataset"])
        ctx.write_case({"case_id": c["case_id"], "start": df.index[0].isoformat(),
                        "flag_hours": _hours(_any(PB.replay_corr_flags(df, baseline=baseline))),
                        "exact_flag_hours": _hours(_any(PB.replay_flags(df)))})
    return {"detector": "replay_corr_flags", "cases": len(cases)}


def _det_coverage(ctx: RunContext) -> dict:
    import numpy as np
    mod = importlib.import_module(f"lynceus.baselines.{ctx.method}")
    from ..redteam.blue import MODEL
    cases = case_list(ctx, SMOKE_DETECTOR_CASES)
    store = open_store(ctx)
    normal = normal_weeks(store)
    ctx.use(MODEL)
    from ..baselines import PUBLISHED_RULES
    model = mod.fit(normal, ctx.seed)  # the last quarter of the weeks, the held-out ones, sets the threshold
    threshold = float(model.threshold)
    rule = PUBLISHED_RULES.get(ctx.method)
    for c in cases:
        df = historian(store, c["dataset"])
        s = mod.score(model, df).reindex(df.index)
        uniform = _hours((s > threshold).fillna(False).to_numpy(bool))
        # each baseline is judged by its own published alarm rule where one exists
        flags = _hours(_any(rule[1](mod, model, df)).reindex(df.index).fillna(False)) if rule else uniform
        ctx.write_case({"case_id": c["case_id"], "start": df.index[0].isoformat(),
                        "threshold": threshold, "flag_hours": flags, "uniform_flag_hours": uniform,
                        "scores": [None if not np.isfinite(x) else round(float(x), 6) for x in s]})
    return {"detector": ctx.method, "threshold": threshold, "normal_weeks": len(normal),
            "rule": rule[0] if rule else "highest held-out normal score times 1.15",
            "cases": len(cases)}


def _sweep(ctx: RunContext) -> dict:
    from ..redteam.blue import MODEL
    from . import sweep
    cases = case_list(ctx, SMOKE_DETECTOR_CASES)
    result = sweep.run(Path(ctx.cases_root), sweep.FACTORS, case_ids=[c["case_id"] for c in cases],
                       log=ctx.log)
    for name in ("evidence.sqlite", "truth.jsonl"):
        ctx.use(Path(ctx.cases_root) / name)
    ctx.use(MODEL)
    return result


def _route_server(ctx: RunContext) -> str:
    return ROUTES[(ctx.experiment, ctx.method, ctx.protocol, ctx.domain)].server


def _investigate(ctx: RunContext) -> dict:
    from ..agents.variants import VARIANTS
    cases = case_list(ctx, SMOKE_MODEL_CASES)
    return _agents(ctx, cases, open_store(ctx), VARIANTS[ctx.method], _route_server(ctx))


_CLASS_NAMES = {"cyberattack": "attack", "cyber attack": "attack", "attack": "attack",
                "physical fault": "physical_fault", "normal transient": "demand_transient",
                "demand transient": "demand_transient", "faulty sensor": "sensor_fault",
                "sensor fault": "sensor_fault", "network fault": "network_fault"}


def _class_name(name) -> str | None:
    k = str(name).strip().lower().replace("_", " ").replace("-", " ")
    return _CLASS_NAMES.get(k)


def answer_from_classes(d) -> dict:
    """An answer in the agents' shape from HydroJEV's class label or class probabilities, in
    their four class names or in ours."""
    label, probs = None, {}
    if isinstance(d, dict):
        label = d.get("label") or d.get("class") or d.get("prediction")
        raw = d.get("probabilities") or d.get("probs") or d.get("scores") or d
        for k, v in (raw.items() if isinstance(raw, dict) else []):
            c = _class_name(k)
            if c and isinstance(v, (int, float)) and not isinstance(v, bool):
                probs[c] = probs.get(c, 0.0) + float(v)
    cause = _class_name(label) if label else None
    if cause is None and probs:
        cause = max(sorted(probs), key=lambda c: probs[c])
    return {"verdict": None if cause is None else "attack" if cause == "attack" else "benign",
            "cause": cause, "affected_assets": [], "concealment": {"present": None},
            "techniques": []}


def _hydrojev_rules(ctx: RunContext) -> dict:
    """HydroJEV's R1 rule tree on its own evidence for each case window. Its screen, Jev, is a
    hosted model and cannot run here; R1 is the training-free baseline its paper reports."""
    from ..baselines import hydrojev
    cases = case_list(ctx, SMOKE_DETECTOR_CASES)
    store = open_store(ctx)
    for c in cases:
        out = hydrojev.rules(_hydrojev_window(store, c))
        ctx.write_case({"case_id": c["case_id"], "answer": answer_from_classes(out), "rules": out})
    return {"method": "hydrojev_rules", "cases": len(cases)}


def _hydrojev_window(store, case: dict):
    """The hours from the start of the case's week to the end of its window: HydroJEV's twin
    starts 11 hours before the end of its six-hour evidence window and needs the history."""
    start = store.records_between(case["dataset"], "0", "9", limit=1)[0]["t"]
    return historian(store, case["dataset"], start, case["window"][1])


def _hydrojev_question(ctx: RunContext) -> dict:
    """HydroJEV's frozen question on its own evidence state, asked of the local model with
    HydroJEV's sampling options and answer schema. The decision applies HydroJEV's label-free
    prior correction, with the model's own prior: its mean answer on the development cases. The
    development stages take the prior from their own answers; the suite reads the answers of the
    E1 run of this key, so evaluation labels never shape the prior."""
    from ..agents.chat import complete
    from ..agents.llm import client_for, load_roles
    from ..baselines import hydrojev
    from .context import RUNS
    base = load_roles()["investigate"]
    extra = dict(base.extra_body or {})
    extra["response_format"] = {"type": "json_schema",
                                "json_schema": {"name": "hydrojev", "schema": hydrojev.response_schema()}}
    cfg = replace(base, temperature=hydrojev.LLM_OPTIONS["temperature"],
                  seed=hydrojev.LLM_OPTIONS["seed"], extra_body=extra,
                  max_tokens=min(base.max_tokens or 1024, 1024) if ctx.smoke else base.max_tokens)
    texts: list = []
    client = RecordingClient(client_for(cfg), "investigate", texts)
    cases = case_list(ctx, SMOKE_MODEL_CASES)
    store = open_store(ctx)
    rows, errors, first = [], 0, None
    with _serve(ctx, "main"):
        ctx.use_model_file(*_model_file("main"))
        for c in cases:
            texts.clear()
            t0 = time.perf_counter()
            try:
                reply = complete(client, cfg, hydrojev.question(_hydrojev_window(store, c)), None,
                                 fresh=True)
                row = {"case_id": c["case_id"], "parsed": hydrojev.parse(reply.content)}
            except Exception as e:  # one case's failure stays in its row
                row = {"case_id": c["case_id"], "error": f"{type(e).__name__}: {e}"}
                errors += 1
                first = first or row["error"]
            row.update(model_texts=list(texts), seconds=round(time.perf_counter() - t0, 3))
            rows.append(row)
    if ctx.stage == "suite":
        dev = RUNS / "e1" / ctx.key / "r1" / "cases.jsonl"
        if not dev.exists():
            raise FileNotFoundError(f"{dev} is missing: the suite takes HydroJEV's prior from the "
                                    "E1 run of this key")
        ctx.use(dev)
        answers = [r["parsed"]["probabilities"] for r in _read_lines(dev) if r.get("parsed")]
        prior_source = "e1 answers on the development cases"
    else:
        answers = [r["parsed"]["probabilities"] for r in rows if r.get("parsed")]
        prior_source = "this run's answers on the development cases"
    prior = hydrojev.prior_from(answers) if answers else None
    for row in rows:
        if row.get("parsed") and prior:
            decided = hydrojev.decide(row["parsed"]["probabilities"], prior)
            row["answer"] = answer_from_classes({"class": decided})
            row["decision"] = {"class": decided, "argmax_class": row["parsed"]["class"]}
        ctx.write_case(row)
    _finish(ctx, len(cases), errors, first)
    return {"method": "hydrojev_question", "cases": len(cases), "errors": errors,
            "prior": prior, "prior_source": prior_source, "options": hydrojev.LLM_OPTIONS}


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _bat_contam(ctx: RunContext) -> dict:
    """The contamination check: the agents on BATADAL incidents, with the original asset names
    or in a store whose assets and timestamps are renamed."""
    from ..agents.variants import VARIANTS
    from ..cases.spec import SPLIT, load_split
    from . import renamed
    from ..pipeline import require_store
    ctx.use(SPLIT)
    require_store(DEFAULT_DB)
    src = ctx.use(DEFAULT_DB)
    store = ReadOnlyStore(src)
    cases, truth = renamed.batadal_cases(store, load_split()["batadal"][ctx.split], ctx.split)
    plant = None
    if ctx.protocol == "renamed":
        dst = ctx.out_dir / "renamed.sqlite"
        renamed.build(src, dst, ctx.seed)
        rmap = renamed.load_map(dst)
        cases = [renamed.rename_case(c, rmap) for c in cases]
        truth = [renamed.rename_truth(t, rmap) for t in truth]
        store, plant = ReadOnlyStore(dst), renamed.plant_view(rmap)
    _write_jsonl(ctx.out_dir / "case_list.jsonl", cases)
    _write_jsonl(ctx.out_dir / "truth.jsonl", truth)
    if ctx.smoke:
        cases = cases[:SMOKE_MODEL_CASES]
    ctx.loaded_cases([c["case_id"] for c in cases])
    return {**_agents(ctx, cases, store, VARIANTS["lynceus_full"], "main", plant),
            "protocol": ctx.protocol}


# ---------------------------------------------------------------- the table

_T3 = "Task 3: agents.case_runner.investigate_case with agents.variants.VARIANTS[{m}]"
ROUTES: dict[tuple[str, str, str, str], Route] = {
    ("net_calibration", "dhalsim_normal", "std", "ctown_dhalsim"):
        Route(_net_calibration, "Task 5: dhalsim.calibrate.run", None),
    ("cases_build", "generator", "modeled_net", "ctown_wntr"):
        Route(_cases_generator, "Task 2: cases.build.build with ctnet.params.NetParams", None),
    ("cases_build", "ingest", "recorded", "ctown_dhalsim"):
        Route(_cases_dhalsim, "Task 5: dhalsim.cases.build", None),
    **{("bat_benchmark", m, "std", "batadal"):
       Route(_bat_benchmark, "Task 4: baselines.batadal_benchmark; smoke: "
             + ("detect.process_batadal (existing)" if m == "lynceus" else f"baselines.{m}.fit and score")
             + " on one test week", None)
       for m in ("lynceus", "pasad", "erba_ae", "cusum")},
    ("det_replay_robust", "lag_correlation", "std", "batadal"):
        Route(_replay_batadal, "Task 4: detect.process_batadal.replay_corr_flags", None),
    ("det_replay_robust", "lag_correlation", "cases_all", "ctown_wntr"):
        Route(_replay_cases, "Task 4: detect.process_batadal.replay_corr_flags", None),
    **{("det_coverage", m, "cases_all", "ctown_wntr"):
       Route(_det_coverage, f"Task 4: baselines.{m}.fit and score", None)
       for m in ("pasad", "erba_ae", "cusum")},
    ("det_far_curve", "lynceus", "threshold_sweep", "ctown_wntr"):
        Route(_sweep, "Task 6: experiments.sweep.run", None),
    **{("inv_main", m, p, "ctown_wntr"): Route(_investigate, _T3.format(m=m), "main")
       for m, p in (("lynceus_full", "cases_all"), ("react_single", "cases_core"),
                    ("no_tool", "cases_core"))},
    ("inv_main", "hydrojev_question", "cases_core", "ctown_wntr"):
        Route(_hydrojev_question, "Task 4: baselines.hydrojev.question and parse", "main"),
    ("inv_main", "hydrojev_rules", "cases_core", "ctown_wntr"):
        Route(_hydrojev_rules, "Task 4: baselines.hydrojev.rules (HydroJEV's R1 rule tree)", None),
    ("inv_coverage", "process_only", "cases_all", "ctown_wntr"):
        Route(_investigate, _T3.format(m="process_only"), "main"),
    **{("inv_ablation", m, "cases_core", "ctown_wntr"): Route(_investigate, _T3.format(m=m), "main")
       for m in ("no_hint", "no_ppa", "no_validator", "no_repair")},
    ("inv_onsite", "no_grammar", "cases_core", "ctown_wntr"):
        Route(_investigate, _T3.format(m="no_grammar"), "main"),
    ("inv_onsite", "small_model", "cases_core", "ctown_wntr"):
        Route(_investigate, _T3.format(m="small_model"), "small"),
    **{("inv_paired", m, "recorded", "ctown_dhalsim"): Route(_investigate, _T3.format(m=m), "main")
       for m in ("lynceus_full", "process_only")},
    **{("bat_contam", "lynceus_full", p, "batadal"):
       Route(_bat_contam, _T3.format(m="lynceus_full")
             + ("; Task 6: experiments.renamed.build with Task 3: agents.tools.PlantView"
                if p == "renamed" else ""), "main")
       for p in ("original", "renamed")},
}


def _dispatch(ctx: RunContext) -> dict:
    route = ROUTES.get((ctx.experiment, ctx.method, ctx.protocol, ctx.domain))
    if route is None:
        raise NotImplementedError(f"the registry has no route for {ctx.key}")
    return route.fn(ctx)


METHODS: dict[str, Callable[[RunContext], dict]] = {m: _dispatch for (_, m, _, _) in ROUTES}


def table() -> list[dict]:
    """The registry as rows: key, glue function, the code it calls, the model server."""
    return [{"key": "__".join(k), "function": r.fn.__name__, "calls": r.calls, "server": r.server}
            for k, r in ROUTES.items()]
