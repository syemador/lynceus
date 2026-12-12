import json

import pytest

from lynceus import manifest
from lynceus.fetch import DATASETS, ROOT
from lynceus.localmodel import load_server_config
from lynceus.reproduce import STEPS, reproduce


def test_reproduce_runs_steps_in_order_and_honors_skip(tmp_path):
    calls = []
    runners = {s: (lambda s=s: calls.append(s)) for s in STEPS}
    ran = reproduce(skip={"video"}, log=lambda s: None, runners=runners,
                    manifest_path=tmp_path / "manifest.json")
    expected = [s for s in STEPS if s != "video"]
    assert calls == ran == expected
    assert list(json.loads((tmp_path / "manifest.json").read_text())["steps"]) == expected


def test_reproduce_rejects_unknown_steps():
    with pytest.raises(ValueError, match="unknown steps"):
        reproduce(skip={"vidoe"}, log=lambda s: None, runners={})


def test_manifest_records_model_and_datasets():
    env = manifest.environment()
    assert env["model"]["sha256"] == load_server_config().sha256
    assert set(env["datasets"]) == {r.path for r in DATASETS if (ROOT / r.path).exists()}
    assert all(len(h) == 64 for h in env["datasets"].values())


def test_setup_scripts_install_the_lock_and_run_setup():
    for name in ("setup.bat", "setup.sh"):
        text = (ROOT / name).read_text()
        assert "requirements.lock" in text and "-m lynceus setup" in text


def test_reproduce_rejects_an_unknown_stage():
    with pytest.raises(ValueError, match="unknown stage"):
        reproduce(stage="final", log=lambda s: None, runners={})


def test_report_blocks_come_from_the_stage_results(tmp_path):
    from lynceus import report as R
    runs, results = tmp_path / "runs", tmp_path / "results"
    case_set = runs / "suite" / R.SWEEP_KEY / "r1"
    case_set.mkdir(parents=True)
    truth = [{"kind": "attack", "level": "replay_plant", "injection": "scada_server",
              "impacts": ["x"], "detected_full": True, "detected_process": False},
             {"kind": "attack", "level": "replay_plant", "injection": "plc",
              "impacts": ["x"], "detected_full": False, "detected_process": False},
             {"kind": "benign", "level": "none", "injection": None, "impacts": [],
              "detected_full": True, "detected_process": True}]
    (case_set / "truth.jsonl").write_text("\n".join(json.dumps(t) for t in truth) + "\n")
    agent = runs / "suite" / R.AGENT_KEYS["with the wire"] / "r1"
    agent.mkdir(parents=True)
    (agent / "scores.json").write_text(json.dumps({"cases": 3, "errors": 0,
                                                   "metrics": {"verdict_f1": 0.5}}))
    (agent / "manifest.json").write_text(json.dumps({"model_sha256": "ab" * 32, "platform": "p"}))
    assert R.collect("suite", runs, results) == ["sweep.json", "agents.json"]
    s = json.loads((results / "suite" / "sweep.json").read_text())
    assert s["cells"]["replay_plant@scada_server"] == {"harmful": 1, "detected_full": 1,
                                                       "detected_process": 0}
    assert s["benign_cases"] == 1 and s["benign_detected_full"] == 1
    a = json.loads((results / "suite" / "agents.json").read_text())
    assert a["with the wire"]["metrics"]["verdict_f1"] == 0.5
