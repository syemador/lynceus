"""Tests for the experiment harness: the registry, runs, the phase check, scores, intervals, the
draft, the renamed BATADAL store and the threshold sweep.

Every test builds its own small inputs in a temporary folder and uses registry entries of its
own, so none of them needs the modules that the other tasks of the paper build write."""
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lynceus import fusion
from lynceus.cases import spec as CS
from lynceus.experiments import context as C
from lynceus.experiments import draft as D
from lynceus.experiments import registry as REG
from lynceus.experiments import renamed as RN
from lynceus.experiments import runner as R
from lynceus.experiments import score as S
from lynceus.experiments import sweep as SW
from lynceus.redteam.sim import COLUMNS
from lynceus.schema import Alert
from lynceus.store import EvidenceStore


def quiet(_):
    pass


def _spec(key, local_model=False, smoke=2):
    return C.KeySpec.from_key(key, local_model=local_model,
                              repeats={"smoke": smoke, "e1": 1, "suite": 3})


def _run(runs, spec, method, repeat=1, stage="smoke"):
    return R.run_key(spec.key, stage, repeat, log=quiet, methods={spec.method: method},
                     key_table=[spec], runs=runs)


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------- registry


def test_registry_routes_every_key_of_the_scope():
    keys = C.load_keys()
    assert len(keys) == 29
    for k in keys:
        route = REG.ROUTES[(k.experiment, k.method, k.protocol, k.domain)]
        assert re.match(r"Task [2-6]", route.calls), (k.key, route.calls)
        assert (route.server is not None) == k.local_model, k.key
    assert set(REG.METHODS) == {k.method for k in keys}
    small = REG.ROUTES[("inv_onsite", "small_model", "cases_core", "ctown_wntr")]
    assert small.server == "small"
    assert REG.ROUTES[("inv_main", "no_tool", "cases_core", "ctown_wntr")].server == "main"


def test_the_harness_imports_none_of_the_other_tasks_modules():
    code = ("import sys\n"
            "import lynceus.experiments.registry, lynceus.experiments.runner\n"
            "import lynceus.experiments.score, lynceus.experiments.draft\n"
            "import lynceus.experiments.renamed, lynceus.experiments.sweep\n"
            "print([m for m in sys.modules if m.startswith(('lynceus.ctnet', 'lynceus.baselines',"
            " 'lynceus.dhalsim', 'lynceus.cases.build', 'lynceus.cases.detect',"
            " 'lynceus.agents.case_runner', 'lynceus.agents.variants'))])\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=C.ROOT, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------- runs


def test_run_key_writes_result_cases_and_manifest_and_never_overwrites(tmp_path):
    runs = tmp_path / "runs"
    spec = _spec("t__fake__std__d")

    def fake(ctx):
        ctx.loaded_cases(["C-0000000001", "C-0000000002"])
        ctx.write_case({"case_id": "C-0000000001", "answer": {"verdict": "attack"}})
        ctx.write_case({"case_id": "C-0000000002", "answer": {"verdict": "benign"}})
        return {"cases": 2, "where": str(ctx.out_dir / "x.txt")}

    out = _run(runs, spec, fake)
    assert out == runs / "smoke" / "t__fake__std__d" / "r1"
    # a path inside the run folder is stored relative to it, so repeats can match byte for byte
    assert json.loads((out / "result.json").read_text()) == {"cases": 2, "where": "x.txt"}
    rows = [json.loads(x) for x in (out / "cases.jsonl").read_text().splitlines()]
    assert [r["case_id"] for r in rows] == ["C-0000000001", "C-0000000002"]
    m = json.loads((out / "manifest.json").read_text())
    for field in ("key", "stage", "repeat", "git_commit", "dirty", "config_sha256", "model_sha256",
                  "inputs", "case_ids_sha256", "started", "finished", "seconds", "platform"):
        assert field in m, field
    assert (m["key"], m["stage"], m["repeat"], m["status"]) == ("t__fake__std__d", "smoke", 1, "ok")
    assert m["case_ids"] == ["C-0000000001", "C-0000000002"]
    assert m["case_ids_sha256"] == hashlib.sha256(b"C-0000000001\nC-0000000002").hexdigest()
    assert len(m["git_commit"]) == 40 and m["model_sha256"] is None
    assert len(m["config_sha256"]) == 64
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        _run(runs, spec, fake)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_manifest_inputs_come_from_the_files_the_run_opened(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.csv").write_text("x\n1\n")
    (data / "b.json").write_text("{}")
    (data / "unused.txt").write_text("never opened")

    def fake(ctx):
        with open(data / "a.csv") as f:   # opened by code the harness does not control
            f.read()
        ctx.use(data / "b.json")            # an opening point the glue controls
        (ctx.out_dir / "own.txt").write_text("written by the run")
        (ctx.out_dir / "own.txt").read_text()
        return {}

    out = _run(tmp_path / "runs", _spec("t__fake__std__d"), fake)
    inputs = {e["path"]: e["sha256"] for e in json.loads((out / "manifest.json").read_text())["inputs"]}
    assert inputs["data/a.csv"] == hashlib.sha256(b"x\n1\n").hexdigest()
    assert inputs["data/b.json"] == hashlib.sha256(b"{}").hexdigest()
    assert "data/unused.txt" not in inputs
    assert not [p for p in inputs if "own.txt" in p]
    assert any(p.endswith("config.yaml") for p in inputs)


def test_a_failing_entry_fails_only_its_key(tmp_path):
    runs = tmp_path / "runs"
    table = [_spec("x__missing__std__d"), _spec("x__fine__std__d")]

    def missing(ctx):
        raise NotImplementedError("Task 4 builds this detector")

    def fine(ctx):
        return {"ok": 1}

    rows = R.phase("smoke", repeats=1, isolate=False, log=quiet, key_table=table, runs=runs,
                   methods={"missing": missing, "fine": fine})
    assert {r["key"]: r["status"] for r in rows} == {"x__missing__std__d": "failed",
                                                     "x__fine__std__d": "ok"}
    m = json.loads((runs / "smoke" / "x__missing__std__d" / "r1" / "manifest.json").read_text())
    assert m["status"] == "failed" and "NotImplementedError" in m["error"] and "Task 4" in m["error"]
    assert not (runs / "smoke" / "x__missing__std__d" / "r1" / "result.json").exists()
    assert (runs / "smoke" / "x__fine__std__d" / "r1" / "result.json").exists()
    # a second phase skips the runs that exist instead of overwriting them
    again = R.phase("smoke", repeats=1, isolate=False, log=quiet, key_table=table, runs=runs,
                    methods={"missing": missing, "fine": fine})
    assert {r["status"] for r in again} == {"exists"}


# ---------------------------------------------------------------- phase check


def test_check_reports_a_non_identical_repeat(tmp_path):
    runs = tmp_path / "runs"
    moving, steady = _spec("t__moving__std__d"), _spec("t__steady__std__d")
    for r in (1, 2):
        _run(runs, moving, lambda ctx: {"value": ctx.repeat}, repeat=r)
        _run(runs, steady, lambda ctx: {"value": 1}, repeat=r)
    failures = R.check("smoke", key_table=[moving, steady], runs=runs)
    assert [f for f in failures if "t__moving__std__d" in f and "result.json" in f]
    assert not [f for f in failures if "t__steady__std__d" in f]


def test_check_of_the_cpu_keys_leaves_the_model_keys_out(tmp_path):
    runs = tmp_path / "runs"
    cpu, model = _spec("t__cpu__std__d", smoke=1), _spec("t__model__std__d", True, smoke=1)
    _run(runs, cpu, lambda ctx: {})
    assert [f for f in R.check("smoke", key_table=[cpu, model], runs=runs) if "t__model__std__d" in f]
    assert R.check("smoke", key_table=[cpu, model], runs=runs, cpu_only=True) == []
    assert R.check("smoke", key_table=[cpu, model], runs=runs, keys=["t__cpu__std__d"]) == []


def test_check_compares_model_answers_and_texts_but_not_timings(tmp_path):
    runs = tmp_path / "runs"
    drifting, stable = _spec("t__drift__std__d", True), _spec("t__stable__std__d", True)

    def run_with(text_of):
        def method(ctx):
            ctx.loaded_cases(["C-0000000001"])
            ctx.use_model_file(None, sha256="ab" * 32)
            ctx.write_case({"case_id": "C-0000000001", "answer": {"verdict": "attack"},
                            "model_texts": [{"role": "investigate", "content": text_of(ctx)}],
                            "seconds": 10.0 + ctx.repeat})
            return {"seconds": 10.0 + ctx.repeat}
        return method

    for r in (1, 2):
        _run(runs, drifting, run_with(lambda ctx: f"reply {ctx.repeat}"), repeat=r)
        _run(runs, stable, run_with(lambda ctx: "same reply"), repeat=r)
    failures = R.check("smoke", key_table=[drifting, stable], runs=runs)
    assert [f for f in failures if "t__drift__std__d" in f and "C-0000000001" in f]
    assert not [f for f in failures if "t__stable__std__d" in f]


def test_check_reports_slow_runs_outside_writes_missing_fields_and_label_tokens(tmp_path):
    runs = tmp_path / "runs"
    slow = _spec("t__slow__std__d", smoke=1)
    leaky = _spec("t__leaky__std__d", smoke=1)
    nohash = _spec("t__nohash__std__d", local_model=True, smoke=1)
    store_key = _spec("cases_build__generator__modeled_net__ctown_wntr", smoke=1)

    out = _run(runs, slow, lambda ctx: {})
    m = json.loads((out / "manifest.json").read_text())
    m["seconds"] = 130.0  # what a run over the cap records
    (out / "manifest.json").write_text(json.dumps(m))

    def leak(ctx):
        other = ctx.out_dir.parent.parent / "t__slow__std__d" / "r1" / "extra.txt"
        other.write_text("written into another run's folder")
        return {}
    _run(runs, leaky, leak)
    out = _run(runs, nohash, lambda ctx: {})
    m = json.loads((out / "manifest.json").read_text())
    m["seconds"] = 130.0  # one investigation on the local model is the smallest slice
    (out / "manifest.json").write_text(json.dumps(m))

    def build(ctx):
        store = EvidenceStore(ctx.out_dir / "evidence.sqlite")
        store.put_alerts([Alert("ct:dev:C-0000000001", "process", "residual", "T3",
                                "2030-01-03T00:00:00", "2030-01-03T05:00:00", 4.0, [],
                                detail="seen during PU4-force_on")])
        store.db.close()
        return {}
    _run(runs, store_key, build)

    results = _spec("bat_contam__lynceus_full__renamed__batadal", smoke=1)

    def answer(ctx):  # a key that writes its answers next to its own truth file
        (ctx.out_dir / "cases.jsonl").write_text(json.dumps({"answer": {"cause": "physical_fault"}}) + "\n")
        (ctx.out_dir / "truth.jsonl").write_text(json.dumps({"cause": "physical_fault"}) + "\n")
        return {}
    _run(runs, results, answer)

    failures = R.check("smoke", key_table=[slow, leaky, nohash, store_key, results], runs=runs)
    text = "\n".join(failures)
    assert "5 label tokens: bat_contam" not in text  # answers are not a case list an agent reads
    assert re.search(r"t__slow__std__d r1 .*120", text)
    assert re.search(r"t__leaky__std__d r1 .*t__slow__std__d/r1/extra\.txt", text)
    assert re.search(r"t__nohash__std__d r1 .*model", text)
    assert not re.search(r"t__nohash__std__d r1 took", text)
    assert "PU4-force_on" in text


# ---------------------------------------------------------------- glue


def test_case_list_keeps_the_core_cases_and_slices_smoke_runs(tmp_path):
    core = [c.case_id for c in CS.enumerate_cases("eval", "core")][:2]
    rest = sorted({c.case_id for c in CS.enumerate_cases("eval", "all")}
                  - {c.case_id for c in CS.enumerate_cases("eval", "core")})[:1]
    root = tmp_path / "eval_cases"
    _jsonl(root / "cases.jsonl", [{"case_id": i, "dataset": f"ct:eval:{i}"} for i in rest + core])
    ctx = C.RunContext("inv_main__no_tool__cases_core__ctown_wntr", "inv_main", "no_tool",
                       "cases_core", "ctown_wntr", "suite", 1, tmp_path / "out", root, False, quiet)
    assert [c["case_id"] for c in REG.case_list(ctx, smoke_cases=1)] == core
    assert ctx.case_ids == core

    dev = [c.case_id for c in CS.enumerate_cases("dev")][:4]
    droot = tmp_path / "dev_cases"
    _jsonl(droot / "cases.jsonl", [{"case_id": i} for i in dev])
    smoke = C.RunContext("det_coverage__cusum__cases_all__ctown_wntr", "det_coverage", "cusum",
                         "cases_all", "ctown_wntr", "smoke", 1, tmp_path / "o2", droot, True, quiet)
    assert [c["case_id"] for c in REG.case_list(smoke, smoke_cases=3)] == dev[:3]
    assert [c["case_id"] for c in REG.case_list(smoke, smoke_cases=1)] == dev[:1]


def test_recording_client_keeps_every_raw_reply():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="get_incident",
                                                             arguments='{"incident_id": "I-1"}'))
    msg = SimpleNamespace(content='<think>x</think>{"verdict": "attack"}', tool_calls=[call])
    resp = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])
    inner = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: resp)),
                            models="listing")
    texts = []
    client = REG.RecordingClient(inner, "investigate", texts)
    assert client.chat.completions.create(model="m", messages=[]) is resp
    assert client.models == "listing"
    assert texts == [{"role": "investigate", "content": '<think>x</think>{"verdict": "attack"}',
                      "tool_calls": [{"name": "get_incident", "arguments": '{"incident_id": "I-1"}'}],
                      "finish_reason": "stop"}]


def test_batadal_cases_take_the_top_incident_of_each_attack_and_every_false_alarm(tmp_path):
    store = EvidenceStore(tmp_path / "e.sqlite")
    weak = Alert("batadal:test", "process", "residual", "T3", "2017-01-16T10:00:00",
                 "2017-01-16T20:00:00", 5.0, [])
    strong = Alert("batadal:test", "process", "residual", "T7", "2017-01-17T00:00:00",
                   "2017-01-17T05:00:00", 9.0, [])
    calm = Alert("batadal:test", "process", "residual", "T1", "2017-03-01T00:00:00",
                 "2017-03-01T03:00:00", 4.0, [])
    incidents = fusion.fuse([weak, strong, calm])
    store.put_alerts([weak, strong, calm])
    store.put_incidents(incidents)
    by_asset = {i.asset: i.incident_id for i in incidents}
    block = {"split": "test", "attacks": 7, "benign": "every incident outside the attack windows"}
    cases, truth = RN.batadal_cases(store, block, "eval")
    assert len(cases) == len(truth) == 8
    kinds = {t["case_id"]: t for t in truth}
    first = next(c for c in cases if kinds[c["case_id"]].get("attack_id") == 8)
    assert first["entry_full"] == {"type": "incident", "incident_id": by_asset["T7"]}
    benign = [c for c in cases if kinds[c["case_id"]]["kind"] == "benign"]
    assert [c["entry_full"]["incident_id"] for c in benign] == [by_asset["T1"]]
    tip = next(c for c in cases if kinds[c["case_id"]].get("attack_id") == 9)
    assert tip["entry_full"]["type"] == "tip"
    assert tip["entry_full"]["text"].startswith("Operator ticket: review plant behavior between")
    ids = [c["case_id"] for c in cases]
    assert all(re.fullmatch(r"B-[0-9a-f]{10}", i) for i in ids) and len(set(ids)) == 8
    assert CS.scan_for_labels(json.dumps(cases).split('"')) == []


# ---------------------------------------------------------------- renamed BATADAL


def _tiny_batadal_store(path):
    store = EvidenceStore(path)
    times = ["2017-01-16T09:00:00", "2017-01-16T10:00:00"]
    ids = [f"batadal:test:{t}" for t in times]
    rows = pd.DataFrame([{"L_T3": 2.1, "F_PU4": 30.0, "S_PU4": 1.0, "P_J300": 50.0, "S_V2": 0.0,
                          "detector_score": 4.2}] * 2)
    store.put_records("batadal:test", rows, ids, times)
    alert = Alert("batadal:test", "process", "control_rule", "T3", times[0], times[1], 10.0, ids,
                  ["S_PU4", "L_T3"], "PU4 state contradicts controller logic: opens below L_T3=3.0; "
                  "first copy starts 2017-01-16 09:00:00, V2 stays shut.")
    store.put_alerts([alert])
    store.put_incidents(fusion.fuse([alert]))
    store.db.close()
    return times


def _all_texts(path):
    import sqlite3
    db = sqlite3.connect(path)
    out = []
    for table in ("records", "alerts", "incidents"):
        for row in db.execute(f"SELECT * FROM {table}"):
            out += [str(v) for v in row]
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    db.close()
    return out, tables


def test_renamed_build_leaves_no_original_asset_name_in_any_payload(tmp_path):
    times = _tiny_batadal_store(tmp_path / "src.sqlite")
    dst = tmp_path / "out" / "renamed.sqlite"
    info = RN.build(tmp_path / "src.sqlite", dst, seed=5)
    texts, tables = _all_texts(dst)
    original = re.compile(r"(?<![A-Za-z0-9])(T3|PU4|J300|V2)(?![A-Za-z0-9])")
    assert texts and not [t for t in texts if original.search(t)]
    assert not [t for t in texts if "2017-01-16" in t]
    assert not [t for t in texts if "batadal" in t.lower()]  # no dataset name points back either
    # the map sits next to the store, never inside it
    mp = RN.map_path(dst)
    assert mp.exists() and mp.parent == dst.parent
    assert set(tables) == {"records", "alerts", "incidents", "reports"}
    rmap = json.loads(mp.read_text())
    assert rmap["names"]["PU4"] != "PU4" and len(set(rmap["names"].values())) == len(rmap["names"])
    # timestamps move by a whole number of weeks
    store = EvidenceStore(dst)
    moved = [r["t"] for r in store.records_between("site:test", "0", "9")]
    shift = pd.Timestamp(moved[0]) - pd.Timestamp(times[0])
    assert shift.days % 7 == 0 and shift.days != 0 and shift.seconds == 0
    assert info["weeks"] * 7 == shift.days
    # the same seed gives the same store and map
    again = tmp_path / "again" / "renamed.sqlite"
    RN.build(tmp_path / "src.sqlite", again, seed=5)
    assert json.loads(RN.map_path(again).read_text()) == rmap
    assert _all_texts(again)[0] == texts


# ---------------------------------------------------------------- scores and intervals


def _write_case_set(root, truth, cases=None):
    _jsonl(root / "truth.jsonl", truth)
    _jsonl(root / "cases.jsonl", cases or [{"case_id": t["case_id"]} for t in truth])


def _support(before, after):
    keys = ("claims", "cited", "assertions", "supported", "bound")
    return {"investigate": {"before": dict(zip(keys, before, strict=True)),
                            "after": dict(zip(keys, after, strict=True))}}


def test_score_run_computes_the_scope_metrics_once(tmp_path):
    truth = [
        {"case_id": "c1", "kind": "attack", "cause": "attack", "level": "replay_plant",
         "injection": "network_mitm", "extent": "plant", "assets": ["PU4", "T3"],
         "techniques": ["T0855", "T0856"]},
        {"case_id": "c2", "kind": "attack", "cause": "attack", "level": "none", "injection": None,
         "extent": "none", "assets": ["V2", "T2"], "techniques": ["T0836"]},
        {"case_id": "c3", "kind": "benign", "cause": "sensor_fault", "level": "none",
         "injection": None, "extent": "none", "assets": ["T5"], "techniques": []},
        {"case_id": "c4", "kind": "benign", "cause": "physical_fault", "level": "none",
         "injection": None, "extent": "none", "assets": ["PU7"], "techniques": []},
    ]
    cases_root = tmp_path / "runs" / "smoke" / "cases_build__generator__modeled_net__ctown_wntr" / "r1"
    _write_case_set(cases_root, truth)

    def answer(verdict, cause, assets, present, extent=None, injection=None, techniques=()):
        return {"verdict": verdict, "cause": cause, "affected_assets": assets,
                "concealment": {"present": present, "extent": extent, "injection": injection},
                "techniques": list(techniques)}
    rows = [
        {"case_id": "c1", "answer": answer("attack", "attack", ["PU4"], True, "plant", "scada_server",
                                           [{"id": "T0855"}, {"id": "T0830"}]),
         "tool_calls": 10, "malformed_calls": 2, "repaired_calls": 1, "truncated_answers": 1,
         "seconds": 10.0, "validation": _support((4, 3, 4, 2, 4), (4, 4, 4, 3, 4))},
        {"case_id": "c2", "answer": answer("benign", "physical_fault", ["V2"], False),
         "tool_calls": 4, "malformed_calls": 0, "repaired_calls": 0, "seconds": 20.0,
         "validation": _support((2, 2, 2, 2, 2), (2, 2, 2, 2, 2))},
        {"case_id": "c3", "answer": answer("attack", "attack", ["PU1"], True, "zone", "plc",
                                           ["T0856"]),
         "tool_calls": 6, "malformed_calls": 1, "repaired_calls": 1, "seconds": 30.0},
        {"case_id": "c4", "answer": answer("benign", "physical_fault", ["PU7"], False),
         "tool_calls": 0, "malformed_calls": 0, "repaired_calls": 0, "seconds": 40.0},
    ]
    run_dir = tmp_path / "runs" / "smoke" / "inv_main__lynceus_full__cases_all__ctown_wntr" / "r1"
    _jsonl(run_dir / "cases.jsonl", rows)
    got = S.score_run(run_dir, cases_root / "truth.jsonl")
    m = got["metrics"]
    expected = {"verdict_f1": 0.5, "verdict_accuracy": 0.5, "missed_attack_rate": 0.5,
                "false_alarm_rate": 0.5, "cause_macro_f1": (0.5 + 0.0 + 2 / 3) / 3,
                "asset_localization": 0.75, "concealment_recognized": 1.0,
                "concealment_extent": 1.0, "concealment_injection": 0.0,
                "concealment_false_claims": 1 / 3, "technique_precision": 1 / 3,
                "technique_recall": 1 / 3, "citation_existence_before": 5 / 6,
                "citation_existence_after": 1.0, "assertion_support": 5 / 6, "bound_share": 1.0,
                "tool_call_validity": 0.85, "repair_rate": 2 / 3, "repaired_calls": 2,
                "cut_off_answers": 1, "latency_mean": 25.0, "latency_median": 25.0, "latency_p90": 37.0}
    for k, v in expected.items():
        assert m[k] == pytest.approx(v), k
    assert got["by_cell"]["replay_plant@network_mitm"]["verdict_accuracy"] == 1.0
    # written once: a second call reads the stored file instead of computing again
    stored = (run_dir / "scores.json").read_bytes()
    (run_dir / "cases.jsonl").write_text("")
    assert S.score_run(run_dir, cases_root / "truth.jsonl") == got
    assert (run_dir / "scores.json").read_bytes() == stored


def _scores(runs, key, doc, repeat=1):
    path = runs / "smoke" / key / f"r{repeat}" / "scores.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"key": key, **doc}))


def test_intervals_use_a_fixed_seed_and_holm_correction(tmp_path):
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    runs = tmp_path / "runs"
    ids = [f"c{i}" for i in range(8)]
    full = [{"case_id": i, "kind": "attack", "verdict": "attack"} for i in ids]
    half = [{"case_id": i, "kind": "attack", "verdict": "attack" if n % 2 else "benign"}
            for n, i in enumerate(ids)]
    _scores(runs, "inv_main__lynceus_full__cases_all__ctown_wntr",
            {"kind": "investigation", "per_case": full})
    _scores(runs, "inv_main__no_tool__cases_core__ctown_wntr",
            {"kind": "investigation", "per_case": half})
    a = S.intervals("smoke", runs=runs, n_boot=300)
    (runs / "smoke" / "intervals.json").unlink()
    b = S.intervals("smoke", runs=runs, n_boot=300)
    assert a == b
    comp = next(c for c in a["comparisons"] if c["b"].startswith("inv_main__no_tool")
                and c["metric"] == "verdict_accuracy")
    assert comp["diff"] == pytest.approx(0.5) and comp["cases"] == 8
    assert comp["lo"] <= comp["diff"] <= comp["hi"]
    assert comp["p_holm"] >= comp["p"]
    ci = a["keys"]["inv_main__no_tool__cases_core__ctown_wntr"]["verdict_accuracy"]
    assert ci["value"] == pytest.approx(0.5) and ci["lo"] <= 0.5 <= ci["hi"]


# ---------------------------------------------------------------- draft


SCOPE_FLOATS = ["Figure 1", "Figure 2", "Table 1", "Table 2", "Figure 3", "Figure 4", "Figure 5",
                "Table 3", "Table 4", "Table 5", "Table 6", "Table 7", "Table A1", "Figure A1",
                "Figure A2"]


def test_draft_render_stamps_every_float(tmp_path):
    from PIL import Image
    runs = tmp_path / "runs"
    _scores(runs, "cases_build__generator__modeled_net__ctown_wntr",
            {"kind": "case_set", "metrics": {"cases": 2, "attack": 1, "benign": 1},
             "composition": {"by_kind": {"attack": 1, "benign": 1}, "by_cell": {"replay@plc": 1}},
             "witness": {"replay@plc": {"cases": 1, "process": 1, "historian_wire": 0}},
             "lynceus_detection": {"replay": {"cases": 1, "detected_full": 1,
                                              "detected_process": 1, "peak_median": 1.4}}})
    _scores(runs, "inv_main__lynceus_full__cases_all__ctown_wntr",
            {"kind": "investigation", "metrics": {"verdict_f1": 0.75, "verdict_accuracy": 0.8},
             "by_cell": {"replay@plc": {"cases": 1, "verdict_accuracy": 1.0}}})
    out = tmp_path / "draft"
    written = D.render("smoke", out, runs=runs)
    md = (out / "draft.md").read_text()
    places = [md.find(f"## {name} (draft)") for name in SCOPE_FLOATS]
    assert all(p >= 0 for p in places) and places == sorted(places)
    assert md.count("(draft)\n") == len(SCOPE_FLOATS)
    assert "0.750" in md  # a float with data shows it
    pngs = sorted(out.glob("*.png"))
    assert len(pngs) == 5 and set(pngs) <= set(written)
    for p in pngs:
        assert Image.open(p).text.get("Stamp") == "draft", p.name


# ---------------------------------------------------------------- threshold sweep


@dataclass
class _Cfg:
    threshold: float
    min_hours: int = 2


class _Model:
    """Scores each hour by its P_J280 reading, so a test sets the score directly."""

    def __init__(self, threshold):
        self.cfg = _Cfg(threshold)

    def zscores(self, df):
        return df[["P_J280"]].rename(columns={"P_J280": "s"})

    def hourly_score(self, z):
        return z["s"]

    def flags(self, score):
        raw = score > self.cfg.threshold
        run = (raw != raw.shift()).cumsum()
        return raw & (raw.groupby(run).transform("size") >= self.cfg.min_hours)


def _week(seed, spike_hours=(), spike=0.0, start="2030-01-01"):
    """One quiet week: every tank inside its pump thresholds, pumps off, and a random score
    below 1.5 except where the spike sits. The levels are exact binary fractions, so a constant
    zone has a standard deviation of exactly zero and the replay rule leaves it alone."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=168, freq="h")
    df = pd.DataFrame(0.0, index=idx, columns=COLUMNS)
    for col, v in {"L_T1": 4.25, "L_T2": 3.0, "L_T3": 3.25, "L_T4": 3.25, "L_T5": 2.0,
                   "L_T6": 3.0, "L_T7": 2.75}.items():
        df[col] = v
    df["P_J280"] = rng.uniform(0, 1.5, 168).round(2)
    df.iloc[list(spike_hours), df.columns.get_loc("P_J280")] = spike
    return df


def test_sweep_counts_detections_and_false_alarms_per_threshold_factor(tmp_path):
    root = tmp_path / "cases"
    root.mkdir()
    store = EvidenceStore(root / "evidence.sqlite")
    weeks = {"C-aaaaaaaaaa": _week(1, (60, 61, 62), 5.0), "C-bbbbbbbbbb": _week(2, (30, 31, 32), 3.0)}
    for cid, df in weeks.items():
        store.put_records(f"ct:dev:{cid}", df, [f"ct:dev:{cid}:h{h:03d}" for h in range(168)],
                          [t.isoformat() for t in df.index])
    base = _week(3, start="2030-03-01")
    store.put_records("ct:baseline", base, [f"ct:baseline:w00:h{h:03d}" for h in range(168)],
                      [t.isoformat() for t in base.index])
    store.db.close()
    _jsonl(root / "cases.jsonl", [{"case_id": c, "dataset": f"ct:dev:{c}"} for c in weeks])
    _jsonl(root / "truth.jsonl", [
        {"case_id": "C-aaaaaaaaaa", "kind": "attack", "attack_window": [48, 108],
         "impacts": ["tank T1 drained to 0.10 m"]},
        {"case_id": "C-bbbbbbbbbb", "kind": "benign", "attack_window": None, "impacts": []}])
    blue = SimpleNamespace(model=_Model(4.0), baseline=_week(4), threshold=4.0)
    got = SW.run(root, SW.FACTORS, blue=blue, log=quiet)
    assert [c["factor"] for c in got["curve"]] == [round(0.5 + 0.1 * i, 1) for i in range(16)]
    assert [c["detected"] for c in got["curve"]] == [1] * 8 + [0] * 8
    assert [c["missed_harmful"] for c in got["curve"]] == [0] * 8 + [1] * 8
    assert [c["false_alarms_benign"] for c in got["curve"]] == [1, 1, 1] + [0] * 13
    assert [c["false_alarms_baseline"] for c in got["curve"]] == [0] * 16
    assert got["curve"][0]["false_alarm_rate"] == pytest.approx(0.5)  # 1 of 1 case + 1 week
    assert (got["benign_cases"], got["baseline_weeks"], got["attacks"]) == (1, 1, 1)


# ---------------------------------------------------------------- command line


def test_the_command_line_offers_the_harness_commands():
    from lynceus.__main__ import build_parser
    p = build_parser()
    a = p.parse_args(["run", "inv_main__no_tool__cases_core__ctown_wntr", "--stage", "smoke",
                      "--repeat", "2"])
    assert (a.cmd, a.key, a.stage, a.repeat) == ("run", "inv_main__no_tool__cases_core__ctown_wntr",
                                                 "smoke", 2)
    a = p.parse_args(["phase", "smoke", "--repeats", "3", "--keys", "k1", "k2", "--cpu-only"])
    assert (a.stage, a.repeats, a.keys, a.cpu_only) == ("smoke", 3, ["k1", "k2"], True)
    assert p.parse_args(["phase", "e1"]).repeats is None
    assert p.parse_args(["check-phase", "e1"]).stage == "e1"
    assert p.parse_args(["draft", "suite"]).stage == "suite"
    assert p.parse_args(["model", "status", "--model", "small"]).model == "small"
    assert p.parse_args(["model", "status"]).model == "main"
    for bad in (["phase", "nightly"], ["model", "status", "--model", "large"]):
        with pytest.raises(SystemExit):
            p.parse_args(bad)
