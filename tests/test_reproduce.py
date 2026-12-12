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
