"""One command for the paper's results at one stage, from the dataset check to the README:

    python -m lynceus reproduce                  the suite: every run key three times, then the rest
    python -m lynceus reproduce --stage e1       the development run of every key
    python -m lynceus reproduce --skip video     every step except the video

Steps: verify (the datasets, without downloading), build (the BATADAL detectors and the evidence
store), phase (every key of eval/scope/run_keys.csv at the stage, resuming where it stopped),
draft (scores, intervals and every float of the paper stamped "draft"), figures (docs/*.png),
video (demo/lynceus_redteam.mp4 from the stage's case set), report (the README's result blocks).
Each step records itself in eval/results/manifest.json when it finishes.
"""
from __future__ import annotations

import time
from typing import Callable

from . import manifest

STEPS = ["verify", "build", "phase", "draft", "figures", "video", "report"]
STAGES = ("smoke", "e1", "suite")


def _verify():
    """Check the datasets without downloading: after setup, the rebuild stays on this machine."""
    from .dhalsim.fetch import verify as verify_dhalsim
    from .fetch import verify
    bad = verify() + verify_dhalsim()
    if bad:
        raise RuntimeError("missing or changed dataset files: " + ", ".join(bad)
                           + "; download them with: python -m lynceus fetch --dhalsim")


def _build():
    from .pipeline import build
    build()


def runners_for(stage: str) -> dict[str, Callable[[], None]]:
    """The step functions for one stage."""
    def phase():
        from .experiments.runner import phase as run_phase
        run_phase(stage)

    def draft():
        from .experiments.draft import render as render_draft
        from .experiments.runner import RUNS
        render_draft(stage, RUNS / stage / "draft")

    def figures():
        from .figures import render_figures
        from .redteam.view import CASES_KEY
        from .experiments.runner import RUNS
        render_figures(cases=_cases_of(stage, RUNS, CASES_KEY))

    def video():
        from .experiments.runner import RUNS
        from .redteam.video import record
        from .redteam.view import CASES_KEY, export
        export(_cases_of(stage, RUNS, CASES_KEY))
        record()

    def report():
        from .report import render
        render(stage=stage)
    return {"verify": _verify, "build": _build, "phase": phase, "draft": draft,
            "figures": figures, "video": video, "report": report}


def _cases_of(stage: str, runs, key: str):
    root = runs / stage / key / "r1"
    return root if (root / "truth.jsonl").exists() else None


def reproduce(skip=frozenset(), stage: str = "suite", log=print, runners: dict | None = None,
              manifest_path=manifest.PATH) -> list[str]:
    """Run every step not in skip, in order, for one stage. Returns the steps that ran."""
    unknown = set(skip) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps {sorted(unknown)}; the steps are {', '.join(STEPS)}")
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}; the stages are {', '.join(STAGES)}")
    runners = runners or runners_for(stage)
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


def setup(model: bool = True, browser: bool = True, dhalsim: bool = True, log=print) -> int:
    """Download the datasets, fit the blue team on simulated normal weeks and build the BATADAL
    evidence store unless the current code already produced them, install the model server with
    both model files, make sure a browser for the figures exists, then run the setup check.
    Returns its exit code."""
    import subprocess
    import sys

    from . import localmodel as LM
    from .agents.llm import load_roles
    from .browser import find_browser
    from .doctor import print_checks, run_checks
    from .fetch import fetch

    fetch(log=log)
    if dhalsim:
        from .dhalsim.fetch import fetch as fetch_dhalsim
        fetch_dhalsim(log=log)
    from . import pipeline, provenance
    from .redteam import blue
    from .store import DEFAULT_DB
    if not provenance.fresh(blue.MODEL, "blue"):
        log("fitting the blue team on 22 simulated normal weeks of C-Town; the fit prints "
            "nothing until it ends")
        blue.train()
    if not provenance.fresh(DEFAULT_DB, "batadal_store"):
        log("building the BATADAL evidence store")
        pipeline.build(results=False)
    cfg = LM.load_server_config()
    local = LM.uses_local_server(cfg, [r.base_url for r in load_roles().values()])
    if local and model:
        LM.install_runtime(cfg, log)
        LM.install_model(cfg, log)
        LM.install_model(LM.load_server_config("small"), log)
    if browser and find_browser() is None:
        log("no browser starts for the figures; installing Playwright's Chromium")
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False)
    return print_checks(run_checks(model=model or not local, log=log))
