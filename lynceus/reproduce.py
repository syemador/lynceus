"""One command for the whole evaluation, from downloads to the README:

    python -m lynceus reproduce                  every step, in order
    python -m lynceus reproduce --skip video     every step except the video

Steps: verify (dataset hashes; no download), build (detectors and metrics), honeypot (scripted demo), redteam
(campaign on the simulated plant), agents (the three agents on every BATADAL test attack,
on the local model), figures (docs/*.png), video (demo/lynceus_redteam.mp4), report (README
result blocks). Each step records itself in eval/results/manifest.json when it finishes.
"""
from __future__ import annotations

import time
from typing import Callable

from . import manifest

STEPS = ["verify", "build", "honeypot", "redteam", "agents", "figures", "video", "report"]


def _verify():
    """Check the datasets without downloading: after setup, the rebuild stays on this machine."""
    from .fetch import verify
    bad = verify()
    if bad:
        raise RuntimeError("missing or changed dataset files: " + ", ".join(bad)
                           + "; download them with: python -m lynceus fetch")


def _build():
    from .pipeline import build
    build()


def _honeypot():
    from .honeypot.demo import run_demo
    run_demo()


def _redteam():
    from .redteam import blue as BT
    from .redteam.agent import Campaign
    from .redteam.view import export
    camp = Campaign(BT.load())
    camp.systematic()
    camp.save(planner="systematic")
    camp.save_results("systematic")
    export()


def _agents():
    from .eval_agents import run
    run()


def _figures():
    from .figures import render_figures
    render_figures()


def _video():
    from .redteam.video import record
    record()


def _report():
    from .report import render
    render()


RUNNERS: dict[str, Callable[[], None]] = {
    "verify": _verify, "build": _build, "honeypot": _honeypot, "redteam": _redteam,
    "agents": _agents, "figures": _figures, "video": _video, "report": _report}


def reproduce(skip=frozenset(), log=print, runners: dict | None = None,
              manifest_path=manifest.PATH) -> list[str]:
    """Run every step not in skip, in order. Returns the steps that ran."""
    unknown = set(skip) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps {sorted(unknown)}; the steps are {', '.join(STEPS)}")
    runners = runners or RUNNERS
    ran = []
    for step in STEPS:
        if step in skip:
            log(f"== {step}: skipped")
            continue
        log(f"== {step}")
        t0 = time.time()
        runners[step]()
        manifest.record(step, time.time() - t0, manifest_path)
        ran.append(step)
    log("== done: " + ", ".join(ran))
    return ran


def setup(model: bool = True, browser: bool = True, log=print) -> int:
    """Download the datasets, install the model server and the model file, make sure a
    browser for the figures exists, then run the setup check. Returns its exit code."""
    import subprocess
    import sys

    from . import localmodel as LM
    from .agents.llm import load_roles
    from .browser import find_browser
    from .doctor import print_checks, run_checks
    from .fetch import fetch

    fetch(log=log)
    cfg = LM.load_server_config()
    local = LM.uses_local_server(cfg, [r.base_url for r in load_roles().values()])
    if local and model:
        LM.install_runtime(cfg, log)
        LM.install_model(cfg, log)
    if browser and find_browser() is None:
        log("no browser starts for the figures; installing Playwright's Chromium")
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False)
    return print_checks(run_checks(model=model or not local, log=log))
