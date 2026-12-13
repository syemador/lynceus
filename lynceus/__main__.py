"""Command line.

  python -m lynceus setup [--no-model] [--no-dhalsim]
                                              datasets, blue team, model server, both model files,
                                              browser, setup check
  python -m lynceus reproduce [--stage S] [--skip STEP ...]
                                              one stage of the paper's runs, its draft, the figures,
                                              the video and the README (stage suite by default)
  python -m lynceus fetch [--force] [--dhalsim] download the datasets into data/raw/ and check them
  python -m lynceus build                       fit the BATADAL detectors, fill the evidence store, write metrics
  python -m lynceus incidents [--dataset D]     list ranked incidents
  python -m lynceus investigate INCIDENT_ID     run triage, investigation and explanation
  python -m lynceus pcap BASELINE.pcap SUSPECT.pcap   Modbus/TCP detection on captures
  python -m lynceus demo                        write the live attack view to demo/lynceus_live.html
  python -m lynceus redteam [--cases DIR] [--video]
                                              the attack sweep of a case set as a page, and as a video
  python -m lynceus figures [--cases DIR]       photograph the pages into docs/*.png for the README
  python -m lynceus report [--stage S]          rebuild the README result blocks
  python -m lynceus doctor [--full]             check the setup, including a tool call to the model
  python -m lynceus model install|start|stop|status [--model main|small]
                                              a local model server (llama.cpp) and its model file
  python -m lynceus models --role ROLE          list model IDs the role's endpoint serves

The paper's experiments (eval/scope/run_keys.csv; stages smoke, e1 and suite):

  python -m lynceus run KEY --stage S --repeat N
                                              run one key into runs/S/KEY/rN/
  python -m lynceus phase S [--repeats N] [--keys KEY ...] [--cpu-only]
                                              run every key of a stage in CSV order, one run at a time
  python -m lynceus check-phase S [--keys KEY ...] [--cpu-only]
                                              check a stage against the scope's pass criteria
  python -m lynceus draft S [--out DIR]         score the stage, then draft every float stamped "draft"
  python -m lynceus cases --split dev|eval [--subset all|core] [--limit N]
                                              build a case set outside the harness
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("smoke", "e1", "suite")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lynceus")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("setup", help="install everything LYNCEUS needs on this machine")
    q.add_argument("--no-model", action="store_true", help="skip the model server and model file")
    q.add_argument("--no-browser", action="store_true", help="do not install a browser for figures")
    q.add_argument("--no-dhalsim", action="store_true",
                   help="skip the DHALSIM C-Town archive (8.1 GB), which only the DHALSIM keys need")
    q = sub.add_parser("reproduce", help="one stage of the paper's runs, then figures, video, README")
    q.add_argument("--stage", choices=STAGES, default="suite")
    q.add_argument("--skip", nargs="*", default=[], metavar="STEP",
                   help="steps to leave out: verify build phase draft figures video report")
    q = sub.add_parser("fetch", help="download the datasets and check their hashes")
    q.add_argument("--force", action="store_true", help="download every file again")
    q.add_argument("--dhalsim", action="store_true",
                   help="also download the DHALSIM C-Town archive (8.1 GB) and extract what the keys read")
    sub.add_parser("build")
    q = sub.add_parser("incidents")
    q.add_argument("--dataset", default=None)
    q.add_argument("--limit", type=int, default=20)
    q = sub.add_parser("investigate")
    q.add_argument("incident_id")
    q.add_argument("--force", action="store_true", help="investigate even if triage dismisses")
    q = sub.add_parser("pcap")
    q.add_argument("baseline")
    q.add_argument("suspect")
    sub.add_parser("demo")
    q = sub.add_parser("figures", help="photograph the live view and a case set's sweep for the README")
    q.add_argument("--browser", default=None, help="path to a Chromium-family browser")
    q.add_argument("--cases", default=None, help="case set folder; the newest one by default")
    q = sub.add_parser("report", help="rebuild the README result blocks")
    q.add_argument("--stage", choices=STAGES, default="suite")
    q = sub.add_parser("redteam", help="the attack sweep of a case set as a page, and as a video")
    q.add_argument("--cases", default=None, help="case set folder; the newest one by default")
    q.add_argument("--video", action="store_true", help="also render demo/lynceus_redteam.mp4")
    q.add_argument("--browser", default=None, help="path to a Chrome or Chromium binary for --video")
    q = sub.add_parser("doctor", help="check the setup, including a tool call to the model")
    q.add_argument("--full", action="store_true", help="recompute the model file's SHA-256")
    q.add_argument("--no-start", action="store_true", help="do not start the model server")
    q = sub.add_parser("model", help="install, start, stop or inspect a local model server")
    q.add_argument("action", choices=["install", "start", "stop", "status"])
    q.add_argument("--model", choices=["main", "small"], default="main",
                   help="the server of the agents' model (main) or of the smaller dense model (small)")
    q = sub.add_parser("models")
    q.add_argument("--role", default="triage")
    q = sub.add_parser("run", help="run one key of eval/scope/run_keys.csv into runs/STAGE/KEY/rN/")
    q.add_argument("key")
    q.add_argument("--stage", choices=STAGES, required=True)
    q.add_argument("--repeat", type=int, default=1, help="the repeat number, counted from 1")
    q = sub.add_parser("phase", help="run every key of a stage in CSV order, one run at a time")
    q.add_argument("stage", choices=STAGES)
    q.add_argument("--repeats", type=int, default=None,
                   help="runs per key; run_keys.csv gives 3 for smoke and suite and 1 for e1")
    q.add_argument("--keys", nargs="+", default=None, metavar="KEY", help="only these keys")
    q.add_argument("--cpu-only", action="store_true", help="only the keys that need no model server")
    q.add_argument("--in-process", action="store_true",
                   help="run every key in this process instead of one process per run")
    q = sub.add_parser("check-phase", help="check a stage against the scope's pass criteria")
    q.add_argument("stage", choices=STAGES)
    q.add_argument("--keys", nargs="+", default=None, metavar="KEY", help="only these keys")
    q.add_argument("--cpu-only", action="store_true", help="only the keys that need no model server")
    q = sub.add_parser("draft", help="score a stage and draft every float of the paper")
    q.add_argument("stage", choices=STAGES)
    q.add_argument("--out", default=None, help="the folder for draft.md; default runs/STAGE/draft")
    q = sub.add_parser("cases", help="build a case set outside the harness")
    q.add_argument("--split", choices=["dev", "eval"], required=True)
    q.add_argument("--subset", choices=["all", "core"], default="all")
    q.add_argument("--limit", type=int, default=None, help="only the first N cases")
    q.add_argument("--source", choices=["wntr", "dhalsim"], default="wntr",
                   help="the simulated plant (wntr) or DHALSIM's recorded scenarios")
    q.add_argument("--params", default=None, help="a network parameter file for the simulated plant")
    q.add_argument("--root", default=None, help="the folder of the DHALSIM archive's files")
    q.add_argument("--out", default=None, help="the case set folder; default data/processed/cases/")
    return p


def _model_server(LM, action: str, name: str, cfg):
    """Call a localmodel function for one server. A function that takes a server name gets it;
    one without the name argument serves only the main model."""
    import inspect
    fn = getattr(LM, action)
    if "name" in inspect.signature(fn).parameters:
        return fn(name=name)
    if name != "main":
        raise SystemExit("this LYNCEUS serves one model; the small model needs its config block")
    return fn() if action == "stop" else fn(cfg)


def main(argv=None):
    import sys
    for stream in (sys.stdout, sys.stderr):  # a Windows console or pipe may not encode every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = build_parser().parse_args(argv)

    if a.cmd == "setup":
        from . import reproduce
        try:
            code = reproduce.setup(model=not a.no_model, browser=not a.no_browser,
                                   dhalsim=not a.no_dhalsim)
        except RuntimeError as e:  # a step that cannot finish says why, without a traceback
            print(f"setup stopped: {e}", file=sys.stderr)
            raise SystemExit(1) from None
        raise SystemExit(code)

    elif a.cmd == "reproduce":
        from .reproduce import reproduce
        reproduce(skip=set(a.skip), stage=a.stage)

    elif a.cmd == "fetch":
        from .fetch import fetch
        fetch(force=a.force)
        if a.dhalsim:
            from .dhalsim.fetch import fetch as fetch_dhalsim
            fetch_dhalsim()

    elif a.cmd == "build":
        from .pipeline import build
        r = build()
        for split, v in r["batadal"].items():
            s = v["score"]
            print(f"BATADAL {split}: S={s['S']:.3f} (S_TTD={s['S_TTD']:.3f}, S_CM={s['S_CM']:.3f}), "
                  f"{v['n_alerts']} alerts, {v['n_incidents']} incidents")
        print("metrics: eval/results/metrics.json")

    elif a.cmd == "incidents":
        from .store import EvidenceStore
        for i in EvidenceStore().list_incidents(a.dataset, a.limit):
            dets = sorted({x["detector"] for x in i["alerts"]})
            print(f"{i['incident_id']}  {i['score']:7.2f}  {i['dataset']:<14} {i['asset']:<16} "
                  f"{i['t_start']} -> {i['t_end']}  layers={','.join(i['layers'])}  {','.join(dets)}")

    elif a.cmd == "investigate":
        from .agents.runner import investigate_incident, save_markdown
        from .localmodel import running
        with running():
            rep = investigate_incident(a.incident_id, force=a.force)
        path = save_markdown(rep, ROOT / "demo" / "reports")
        print(path.read_text(encoding="utf-8"))

    elif a.cmd == "pcap":
        from .detect.modbus_pcap import Baseline, detect, parse_pcap
        base = Baseline.learn(parse_pcap(a.baseline))
        recs = parse_pcap(a.suspect)
        for al in detect(recs, base, Path(a.suspect).stem):
            print(f"[{al.detector}] {al.asset} {al.t_start}..{al.t_end} score={al.score}: {al.detail}")

    elif a.cmd == "demo":
        from .demo import export
        print(f"live view written to {export()}; open it in a browser")

    elif a.cmd == "figures":
        from .figures import render_figures
        for path in render_figures(browser=a.browser, cases=Path(a.cases) if a.cases else None):
            print(f"figure: {path}")

    elif a.cmd == "report":
        from .report import render
        print("README blocks rendered: " + ", ".join(render(stage=a.stage)))

    elif a.cmd == "redteam":
        from .redteam.view import export as export_view
        page = export_view(Path(a.cases) if a.cases else None)
        print(f"sweep page: {page}")
        if a.video:
            from .redteam.video import record
            print(f"video: {record(browser=a.browser)}")

    elif a.cmd == "doctor":
        from .doctor import print_checks, run_checks
        raise SystemExit(print_checks(run_checks(full_hash=a.full, start_server=not a.no_start)))

    elif a.cmd == "model":
        import inspect

        from . import localmodel as LM
        named = "name" in inspect.signature(LM.load_server_config).parameters
        if a.model != "main" and not named:
            raise SystemExit("this LYNCEUS serves one model; the small model needs its config block")
        cfg = LM.load_server_config(name=a.model) if named else LM.load_server_config()
        if a.action == "install":
            LM.install_runtime(cfg)
            LM.install_model(cfg)
        elif a.action in ("start", "stop"):
            _model_server(LM, a.action, a.model, cfg)
        else:
            for k, v in _model_server(LM, "status", a.model, cfg).items():
                print(f"{k:<15} {v}")

    elif a.cmd == "models":
        from .agents.llm import client_for, load_roles
        for m in client_for(load_roles()[a.role]).models.list():
            print(m.id)

    elif a.cmd == "run":
        from .experiments.runner import RunFailed, run_key
        try:
            print(f"run written: {run_key(a.key, a.stage, a.repeat)}")
        except (RunFailed, FileExistsError, ValueError) as e:
            print(f"run not completed: {e}")
            raise SystemExit(1) from None

    elif a.cmd == "phase":
        from collections import Counter

        from .experiments.runner import phase
        rows = phase(a.stage, a.repeats, a.keys, cpu_only=a.cpu_only, isolate=not a.in_process)
        counts = Counter(r["status"] for r in rows)
        print(f"phase {a.stage}: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
        for r in rows:
            if r["status"] not in ("ok", "exists"):
                print(f"  {r['key']} r{r['repeat']}: {r['status']}")
        print(f"check it: python -m lynceus check-phase {a.stage}")
        raise SystemExit(0 if set(counts) <= {"ok", "exists"} else 1)

    elif a.cmd == "check-phase":
        from .experiments.runner import check
        failures = check(a.stage, keys=a.keys, cpu_only=a.cpu_only)
        for f in failures:
            print(f)
        print(f"stage {a.stage}: " + (f"{len(failures)} failed criteria" if failures else "passes"))
        raise SystemExit(1 if failures else 0)

    elif a.cmd == "draft":
        from .experiments import draft, score
        from .experiments.context import RUNS
        scored = score.score_stage(a.stage)
        score.intervals(a.stage)
        out = Path(a.out) if a.out else RUNS / a.stage / "draft"
        print(f"scored {len(scored)} run(s) that had no scores")
        for path in draft.render(a.stage, out):
            print(f"draft: {path}")

    elif a.cmd == "cases":
        out = Path(a.out) if a.out else ROOT / "data" / "processed" / "cases" / f"{a.source}-{a.split}-{a.subset}"
        if out.exists():
            raise SystemExit(f"{out} exists; delete it or choose another --out")
        if a.source == "wntr":
            from .cases.build import build
            from .ctnet.params import NetParams
            params = NetParams.load(Path(a.params)) if a.params else NetParams.default()
            r = build(a.split, a.subset, out, params, limit=a.limit)
        else:
            from .dhalsim.cases import build
            from .experiments.registry import DHALSIM_ROOT
            r = build(a.split, Path(a.root) if a.root else DHALSIM_ROOT, out, limit=a.limit)
        print(json.dumps(r, indent=2, default=str))
        print(f"case set: {out}")


if __name__ == "__main__":
    main()
