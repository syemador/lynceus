"""Command line.

  python -m lynceus setup [--no-model]          datasets, model server, model file, browser, setup check
  python -m lynceus reproduce [--skip STEP ...] every result, figure and the video, then the README
  python -m lynceus fetch [--force]             download the datasets into data/raw/ and check their hashes
  python -m lynceus build                       fit detectors, fill the evidence store, write metrics
  python -m lynceus incidents [--dataset D]     list ranked incidents
  python -m lynceus investigate INCIDENT_ID     run triage, investigation and explanation
  python -m lynceus eval-agents [--limit N]     run the agents on every BATADAL test attack
  python -m lynceus pcap BASELINE.pcap SUSPECT.pcap   Modbus/TCP detection on captures
  python -m lynceus demo                        write the live attack view to demo/lynceus_live.html
  python -m lynceus figures                     photograph the pages into docs/*.png for the README
  python -m lynceus report                      rebuild the README result tables from eval/results
  python -m lynceus honeypot serve|probe|ingest|demo
                                              decoy Modbus PLCs; every contact becomes an alert
  python -m lynceus redteam [--planner llm] [--video]
                                              red-team campaign on the simulated plant, played as a video
  python -m lynceus doctor [--full]             check the setup, including a tool call to the model
  python -m lynceus model install|start|stop|status
                                              the local model server (llama.cpp) and its model file
  python -m lynceus models --role ROLE          list model IDs the role's endpoint serves
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    import sys
    for stream in (sys.stdout, sys.stderr):  # a Windows console or pipe may not encode every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(prog="lynceus")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("setup", help="install everything LYNCEUS needs on this machine")
    q.add_argument("--no-model", action="store_true", help="skip the model server and model file")
    q.add_argument("--no-browser", action="store_true", help="do not install a browser for figures")
    q = sub.add_parser("reproduce", help="rebuild every result, figure and the video")
    q.add_argument("--skip", nargs="*", default=[], metavar="STEP",
                   help="steps to leave out: verify build honeypot redteam agents figures video report")
    q = sub.add_parser("fetch", help="download the datasets and check their hashes")
    q.add_argument("--force", action="store_true", help="download every file again")
    sub.add_parser("build")
    q = sub.add_parser("incidents")
    q.add_argument("--dataset", default=None)
    q.add_argument("--limit", type=int, default=20)
    q = sub.add_parser("investigate")
    q.add_argument("incident_id")
    q.add_argument("--force", action="store_true", help="investigate even if triage dismisses")
    q = sub.add_parser("eval-agents")
    q.add_argument("--limit", type=int, default=None,
                   help="only the first N attacks, as a smoke test; the stored result stays")
    q = sub.add_parser("pcap")
    q.add_argument("baseline")
    q.add_argument("suspect")
    sub.add_parser("demo")
    q = sub.add_parser("figures", help="render the README figures from the stored results")
    q.add_argument("--browser", default=None, help="path to a Chromium-family browser")
    sub.add_parser("report", help="rebuild the README result tables from eval/results")
    q = sub.add_parser("honeypot")
    hp = q.add_subparsers(dest="hp", required=True)
    h = hp.add_parser("serve", help="run the decoy PLCs until Ctrl+C")
    h.add_argument("--host", default="0.0.0.0")
    h.add_argument("--port", type=int, default=5020)
    h = hp.add_parser("probe", help="scripted self-test against a honeypot on this machine")
    h.add_argument("--port", type=int, default=5020)
    hp.add_parser("ingest", help="turn the honeypot log into alerts and incidents")
    hp.add_parser("demo", help="start the decoys, probe them, ingest, list incidents")
    q = sub.add_parser("redteam")
    q.add_argument("--planner", choices=["systematic", "llm"], default="systematic")
    q.add_argument("--video", action="store_true", help="also render demo/lynceus_redteam.mp4")
    q.add_argument("--browser", default=None, help="path to a Chrome or Chromium binary for --video")
    q.add_argument("--retrain", action="store_true", help="refit the blue team on fresh normal runs")
    q = sub.add_parser("doctor", help="check the setup, including a tool call to the model")
    q.add_argument("--full", action="store_true", help="recompute the model file's SHA-256")
    q.add_argument("--no-start", action="store_true", help="do not start the model server")
    q = sub.add_parser("model", help="install, start, stop or inspect the local model server")
    q.add_argument("action", choices=["install", "start", "stop", "status"])
    q = sub.add_parser("models")
    q.add_argument("--role", default="triage")
    a = p.parse_args(argv)

    if a.cmd == "setup":
        from .reproduce import setup
        raise SystemExit(setup(model=not a.no_model, browser=not a.no_browser))

    elif a.cmd == "reproduce":
        from .reproduce import reproduce
        reproduce(skip=set(a.skip))

    elif a.cmd == "fetch":
        from .fetch import fetch
        fetch(force=a.force)

    elif a.cmd == "build":
        from .pipeline import build
        r = build()
        for split, v in r["batadal"].items():
            s = v["score"]
            print(f"BATADAL {split}: S={s['S']:.3f} (S_TTD={s['S_TTD']:.3f}, S_CM={s['S_CM']:.3f}), "
                  f"{v['n_alerts']} alerts, {v['n_incidents']} incidents")
        g = r["gas"]
        print(f"Gas pipeline held-out: either-layer F1={g['either_layer_binary']['f1']:.3f}, "
              f"{g['n_alerts']} alerts, {g['n_incidents']} incidents "
              f"({g['incidents_with_both_layers']} cross-layer)")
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

    elif a.cmd == "eval-agents":
        from .eval_agents import run
        s = run(limit=a.limit)
        print(json.dumps({k: v for k, v in s.items() if k != "model"}, indent=2, default=str))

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
        for path in render_figures(browser=a.browser):
            print(f"figure: {path}")

    elif a.cmd == "report":
        from .report import render
        print("README blocks rendered: " + ", ".join(render()))

    elif a.cmd == "honeypot":
        from .honeypot import ingest as HI
        from .honeypot import probe as HP
        from .honeypot.server import LOG, Honeypot
        if a.hp == "serve":
            print(f"decoy PLCs on {a.host}:{a.port} (units {', '.join(map(str, Honeypot().decoys))}); "
                  f"log {LOG}; Ctrl+C to stop")
            try:
                Honeypot().serve(a.host, a.port)
            except KeyboardInterrupt:
                pass
        elif a.hp == "probe":
            for step, result in HP.run(a.port):
                print(f"{step:<45} {result}")
        elif a.hp == "demo":
            from .honeypot.demo import RESULTS, run_demo
            out = run_demo()
            for s_ in out["session"]:
                print(f"  {s_['step']:<45} {s_['answer']}")
            print(f"{len(out['incidents'])} honeypot incident(s) in the evidence store")
            for i in out["incidents"]:
                print(f"{i['incident_id']}  score {i['score']:5.1f}  source {i['source']}  "
                      f"{', '.join(i['detectors'])}")
                for d in i["alerts"]:
                    print(f"    {d}")
            print(f"results: {RESULTS}")
            if out["incidents"]:
                print(f"investigate with: python -m lynceus investigate {out['incidents'][0]['incident_id']}")
        else:
            incs = HI.ingest(LOG)
            print(f"{len(incs)} honeypot incident(s) in the evidence store")
            for i in incs:
                print(f"{i.incident_id}  score {i.score:5.1f}  source {i.asset}  "
                      f"{', '.join(sorted({x.detector for x in i.alerts}))}")
                for x in i.alerts:
                    print(f"    {x.detail}")
            if incs:
                print(f"investigate with: python -m lynceus investigate {incs[0].incident_id}")

    elif a.cmd == "redteam":
        from .redteam import blue as BT
        from .redteam.agent import Campaign
        from .redteam.view import export as export_view
        b = BT.train() if a.retrain else BT.load()
        camp = Campaign(b)
        if a.planner == "llm":
            from .agents.llm import client_for, load_roles
            from .localmodel import running
            role = load_roles()["redteam"]
            with running():
                s = camp.llm(role, client_for(role))
        else:
            s = camp.systematic()
        camp.save(planner=a.planner)
        print(f"results: {camp.save_results(a.planner)}")
        print(f"\n{s['episodes']} attacks run, {s['coverage']['actions_complete']}/{s['actions']} actions covered, "
              f"{s['vulnerabilities']} vulnerabilities, {s['gaps']} missed by LYNCEUS under some concealment")
        print(f"video page: {export_view()}")
        if a.video:
            from .redteam.video import record
            print(f"video: {record(browser=a.browser)}")

    elif a.cmd == "doctor":
        from .doctor import print_checks, run_checks
        raise SystemExit(print_checks(run_checks(full_hash=a.full, start_server=not a.no_start)))

    elif a.cmd == "model":
        from . import localmodel as LM
        cfg = LM.load_server_config()
        if a.action == "install":
            LM.install_runtime(cfg)
            LM.install_model(cfg)
        elif a.action == "start":
            LM.start(cfg)
        elif a.action == "stop":
            LM.stop()
        else:
            for k, v in LM.status(cfg).items():
                print(f"{k:<15} {v}")

    elif a.cmd == "models":
        from .agents.llm import client_for, load_roles
        for m in client_for(load_roles()[a.role]).models.list():
            print(m.id)


if __name__ == "__main__":
    main()
