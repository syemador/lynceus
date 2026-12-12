"""Run one key into its stage folder, run a phase of keys, and check a phase against the scope.

    python -m lynceus run KEY --stage smoke --repeat 1
    python -m lynceus phase smoke [--repeats 3] [--keys KEY ...] [--cpu-only]
    python -m lynceus check-phase smoke

A run writes only runs/<stage>/<key>/r<repeat>/: result.json (what the key's method returned),
cases.jsonl (one line per case), scores.json (the metrics against the held-out truth, computed
once), log.txt, and manifest.json (the commit, the files the run loaded with their hashes, the
case IDs, the model file's hash, the times and the platform). The harness never writes over a
run: delete the folder to run the key again.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from ..fetch import sha256_of
from .context import (KEYS_CSV, ROOT, RUNS, SMOKE_CAP_SECONDS, STAGES, Inputs, KeySpec,
                      RunContext, cases_root_of, load_keys, recording)

REQUIRED = ("key", "stage", "repeat", "git_commit", "dirty", "config_sha256", "model_sha256",
            "inputs", "case_ids_sha256", "started", "finished", "seconds", "platform")
COMPARED = ("result.json", "cases.jsonl", "scores.json")


class RunFailed(RuntimeError):
    """A key's method raised; the run folder keeps the manifest and the traceback."""

    def __init__(self, out: Path, error: str):
        super().__init__(f"{out}: {error}")
        self.out, self.error = out, error


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _git_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=60).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit or None, bool(status.strip()) if commit else None


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Size and modification time of every file under a stage folder."""
    out = {}
    for dirpath, _, files in os.walk(folder):
        for name in files:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            out[p.relative_to(folder).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


def _relative(obj, bases: list[tuple[str, str]]):
    """Paths inside the run folder or the project become relative, so the repeats of a key
    write the same bytes."""
    if isinstance(obj, dict):
        return {k: _relative(v, bases) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_relative(v, bases) for v in obj]
    if isinstance(obj, Path):
        obj = str(obj)
    if isinstance(obj, str):
        for base, prefix in bases:
            if obj == base:
                return prefix or "."
            if obj.startswith(base + os.sep):
                return prefix + obj[len(base) + 1:].replace(os.sep, "/")
    return obj


def truth_of(cases_root: Path | None, out: Path) -> Path | None:
    """The truth file of a run: the case set's, or one the run wrote for itself."""
    for folder in (cases_root, out):
        if folder is not None and (Path(folder) / "truth.jsonl").exists():
            return Path(folder) / "truth.jsonl"
    return None


def _spec_of(key: str, key_table) -> KeySpec:
    table = {k.key: k for k in (key_table if key_table is not None else load_keys())}
    if key not in table:
        raise ValueError(f"unknown run key {key}; the keys are listed in {KEYS_CSV}")
    return table[key]


def run_key(key: str, stage: str, repeat: int, log=print, *, methods: dict | None = None,
            key_table: list[KeySpec] | None = None, runs: Path = RUNS) -> Path:
    """Run one key into runs/<stage>/<key>/r<repeat>/ and return that folder. Raises
    FileExistsError when the folder exists and RunFailed when the key's method raises."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}; the stages are {', '.join(STAGES)}")
    if repeat < 1:
        raise ValueError("repeats count from 1")
    spec = _spec_of(key, key_table)
    if methods is None:
        from .registry import METHODS as methods
    if spec.method not in methods:
        raise ValueError(f"the registry has no method {spec.method}")
    runs = Path(runs)
    stage_dir = runs / stage
    out = stage_dir / key / f"r{repeat}"
    if out.exists():
        raise FileExistsError(f"{out} exists; LYNCEUS never writes over a run. Delete the folder "
                              "to run the key again.")
    before = _snapshot(stage_dir)
    out.mkdir(parents=True)

    def say(msg: str) -> None:
        log(msg)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    root = runs.parent
    ctx = RunContext(spec.key, spec.experiment, spec.method, spec.protocol, spec.domain, stage,
                     repeat, out, cases_root_of(spec, stage, out, runs), stage == "smoke", say,
                     inputs=Inputs(root, [out]))
    from ..agents.llm import config_path
    config = ctx.use(config_path())
    started, t0 = _now(), time.perf_counter()
    status, error, interrupt, scores_error = "ok", None, None, None
    say(f"== {key} {stage} r{repeat}")
    try:
        with recording(ctx.inputs):
            result = methods[spec.method](ctx)
        if not isinstance(result, dict):
            raise TypeError(f"the method of {key} returned {type(result).__name__}, not a dict")
        bases = [(str(out), ""), (os.path.abspath(out), ""), (str(root), ""),
                 (os.path.abspath(root), "")]
        (out / "result.json").write_text(json.dumps(_relative(result, bases), indent=2,
                                                    default=str) + "\n", encoding="utf-8")
        (out / "cases.jsonl").touch()
    except KeyboardInterrupt as e:
        status, error, interrupt = "interrupted", "KeyboardInterrupt", e
    except Exception as e:  # the key fails; the phase goes on with the next key
        status, error = "failed", f"{type(e).__name__}: {e}"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        say(f"failed: {error}")
    if status == "ok":
        from .score import score_run
        try:
            score_run(out, truth_of(ctx.cases_root, out))
        except Exception as e:  # the outputs stand; the scores can be computed again
            scores_error = f"{type(e).__name__}: {e}"
            (out / "scores_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            say(f"scoring failed: {scores_error}")
    seconds = round(time.perf_counter() - t0, 3)
    own = f"{key}/r{repeat}/"
    after = _snapshot(stage_dir)
    outside = sorted(p for p in set(before) | set(after)
                     if before.get(p) != after.get(p) and not p.startswith(own))
    commit, dirty = _git_state()
    ids = ctx.case_ids
    manifest = {
        "key": key, "stage": stage, "repeat": repeat, "status": status, "error": error,
        "git_commit": commit, "dirty": dirty, "config_sha256": sha256_of(config),
        "model_sha256": ctx.model_sha256, "inputs": ctx.inputs.entries(), "case_ids": ids,
        "case_ids_sha256": (hashlib.sha256("\n".join(ids).encode()).hexdigest()
                            if ids is not None else None),
        "started": started, "finished": _now(), "seconds": seconds,
        "platform": _platform(), "machine": platform.machine(), "python": platform.python_version(),
        "packages": _packages(), "outside_writes": outside, "scores_error": scores_error}
    produced = out / "manifest.json"  # a case builder writes the case set's own manifest here
    if produced.exists():
        try:
            manifest["producer_manifest"] = json.loads(produced.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest["producer_manifest"] = None
    produced.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    say(f"== {key} {stage} r{repeat}: {status} in {seconds:.1f} s")
    if interrupt is not None:
        raise interrupt
    if status != "ok":
        raise RunFailed(out, error)
    return out


def _platform() -> str:
    from ..manifest import platform_name
    return platform_name()


def _packages() -> dict:
    from ..manifest import PACKAGES, _version
    return {p: _version(p) for p in PACKAGES}


# ---------------------------------------------------------------- phases


def _server_of(spec: KeySpec) -> str | None:
    from .registry import ROUTES
    route = ROUTES.get((spec.experiment, spec.method, spec.protocol, spec.domain))
    return route.server if route else None


class _Server:
    """Keeps one model server running across consecutive runs that use it, so a run's time
    goes to the investigation, not to loading the model."""

    def __init__(self, log):
        self.log, self.name, self.cm = log, None, None

    def need(self, name: str | None) -> None:
        if name is None or name == self.name:
            return
        self.leave()
        self.name = name
        try:
            from .. import localmodel
            cm = localmodel.running(name=name, log=self.log)
            cm.__enter__()
            self.cm = cm
        except Exception as e:  # each run then reports its own failure to reach the model
            self.log(f"the {name} model server did not start: {type(e).__name__}: {e}")

    def leave(self) -> None:
        if self.cm is not None:
            self.cm.__exit__(None, None, None)
        self.name, self.cm = None, None


def _status_of(out: Path) -> str:
    try:
        return json.loads((out / "manifest.json").read_text(encoding="utf-8")).get("status", "?")
    except (OSError, json.JSONDecodeError):
        return "no manifest"


def phase(stage: str, repeats: int | None = None, keys: list[str] | None = None, *,
          cpu_only: bool = False, isolate: bool = True, log=print, methods: dict | None = None,
          key_table: list[KeySpec] | None = None, runs: Path = RUNS) -> list[dict]:
    """Run the keys in CSV order, every repeat of one key before the next key, one run at a
    time. Runs that exist are skipped, so a phase resumes where it stopped. With isolate, each
    run is its own process, so it opens its inputs afresh and exits with its own status."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}; the stages are {', '.join(STAGES)}")
    runs = Path(runs)
    if isolate and (methods is not None or key_table is not None or runs != RUNS):
        raise ValueError("a phase of separate processes runs the registry's keys into runs/ only")
    table = list(key_table if key_table is not None else load_keys())
    unknown = sorted(set(keys or []) - {k.key for k in table})
    if unknown:
        raise ValueError(f"unknown run keys: {', '.join(unknown)}")
    chosen = [k for k in table if (not keys or k.key in keys) and not (cpu_only and k.local_model)]
    server = _Server(log)
    rows = []
    try:
        for spec in chosen:
            for r in range(1, (repeats or spec.repeats[stage]) + 1):
                out = runs / stage / spec.key / f"r{r}"
                if out.exists():
                    log(f"== {spec.key} {stage} r{r}: exists ({_status_of(out)}), skipped")
                    rows.append({"key": spec.key, "repeat": r, "status": "exists", "out": out})
                    continue
                if methods is None:
                    server.need(_server_of(spec))
                t0 = time.perf_counter()
                if isolate:
                    code = subprocess.run([sys.executable, "-m", "lynceus", "run", spec.key,
                                           "--stage", stage, "--repeat", str(r)], cwd=ROOT).returncode
                    if code != 0 and not (out / "manifest.json").exists():
                        out.mkdir(parents=True, exist_ok=True)
                        (out / "manifest.json").write_text(json.dumps(
                            {"key": spec.key, "stage": stage, "repeat": r, "status": "crashed",
                             "error": f"the run process exited with status {code}"}, indent=2))
                    status = _status_of(out)
                else:
                    try:
                        run_key(spec.key, stage, r, log, methods=methods, key_table=table, runs=runs)
                        status = "ok"
                    except RunFailed:
                        status = "failed"
                rows.append({"key": spec.key, "repeat": r, "status": status, "out": out,
                             "seconds": round(time.perf_counter() - t0, 1)})
    finally:
        server.leave()
    return rows


# ---------------------------------------------------------------- the phase A pass criteria


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _manifest_gaps(m: dict, spec: KeySpec, stage: str, repeat: int) -> list[str]:
    gaps = [f"lacks the field {f}" for f in REQUIRED if f not in m]
    if (m.get("key"), m.get("stage"), m.get("repeat")) != (spec.key, stage, repeat):
        gaps.append(f"names {m.get('key')} {m.get('stage')} r{m.get('repeat')}")
    if not m.get("git_commit"):
        gaps.append("names no code commit")
    if not m.get("config_sha256"):
        gaps.append("names no config file hash")
    if spec.local_model and not m.get("model_sha256"):
        gaps.append("names no model file hash")
    if spec.loads_cases and not m.get("case_ids"):
        gaps.append("names no case IDs")
    return gaps


def _file_hash(path: Path) -> str | None:
    return sha256_of(path) if path.exists() else None


def _compare_results(spec: KeySpec, dirs: list[Path]) -> list[str]:
    out = []
    for name in COMPARED:
        hashes = [_file_hash(d / name) for d in dirs]
        if all(h is None for h in hashes):
            continue
        for d, h in zip(dirs[1:], hashes[1:], strict=True):
            if h != hashes[0]:
                out.append(f"2 identical results: {spec.key} {name} differs between "
                           f"{dirs[0].name} and {d.name}")
    return out


def _model_outputs(d: Path) -> dict:
    rows = {}
    for line in (d / "cases.jsonl").read_text(encoding="utf-8").splitlines() \
            if (d / "cases.jsonl").exists() else []:
        if line.strip():
            r = json.loads(line)
            rows[str(r.get("case_id"))] = (r.get("answer"), r.get("model_texts"), r.get("error"))
    return rows


def _compare_model_outputs(spec: KeySpec, dirs: list[Path]) -> list[str]:
    first = _model_outputs(dirs[0])
    out = []
    for d in dirs[1:]:
        other = _model_outputs(d)
        diff = sorted(c for c in set(first) | set(other) if first.get(c) != other.get(c))
        if diff:
            out.append(f"3 identical model outputs: {spec.key} {d.name} differs from "
                       f"{dirs[0].name} on {len(diff)} case(s), first {diff[0]}")
    return out


def _label_pattern():
    from ..cases.spec import LABEL_TOKENS
    return re.compile("|".join(re.escape(t) for t in sorted(LABEL_TOKENS, key=len, reverse=True)))


def _scan_lines(lines, pattern, limit: int = 20) -> list[str]:
    from ..cases.spec import scan_for_labels
    hits: list[str] = []
    chunk: list[str] = []

    def flush():
        if chunk and pattern.search("\n".join(chunk)):
            hits.extend(scan_for_labels([x for x in chunk if pattern.search(x)]))
        chunk.clear()
    for line in lines:
        chunk.append(line)
        if len(chunk) >= 5000:
            flush()
        if len(hits) >= limit:
            break
    flush()
    return hits[:limit]


def scan_store(path: Path, pattern=None) -> list[str]:
    """Label tokens in an evidence store's IDs, dataset names and payloads."""
    pattern = pattern or _label_pattern()
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        hits = []
        for table in ("records", "alerts", "incidents"):
            if table in tables:
                rows = db.execute(f"SELECT id, dataset, payload FROM {table}")
                hits += _scan_lines(("\t".join(str(v) for v in row) for row in rows), pattern)
        return hits
    finally:
        db.close()


def _token_scan(stage_dir: Path) -> list[str]:
    """Criterion 5: no label token in the stage's stores or in any case list an agent reads.
    The case lists are the cases.jsonl of the case-build keys and every case_list.jsonl; the
    cases.jsonl of any other key holds its answers, which are scored, not read."""
    pattern = _label_pattern()
    hits = []
    for db in sorted(stage_dir.glob("*/r*/*.sqlite")):
        hits += [f"5 label tokens: {db.relative_to(stage_dir).as_posix()}: {h}"
                 for h in scan_store(db, pattern)]
    lists = sorted(stage_dir.glob("cases_build__*/r*/cases.jsonl")) + \
        sorted(stage_dir.glob("*/r*/case_list.jsonl"))
    for p in lists:
        hits += [f"5 label tokens: {p.relative_to(stage_dir).as_posix()}: {h}"
                 for h in _scan_lines(p.read_text(encoding="utf-8").splitlines(), pattern)]
    return hits


def check(stage: str, *, keys: list[str] | None = None, cpu_only: bool = False,
          key_table: list[KeySpec] | None = None, runs: Path = RUNS) -> list[str]:
    """The failed pass criteria of the scope's phase A list, one line each; empty when the
    stage passes. 1: every run exited cleanly (a smoke run of a CPU key inside 2 minutes; one
    case is the smallest slice of a local-model key, so its time is the measured cost of one
    investigation) and wrote only its own folder; 2: the repeats of each CPU key wrote byte-identical result files; 3: the repeats
    of each local-model key gave identical answers and model texts; 4: each manifest names the
    key, the stage, the commit, the model file's hash and the case IDs; 5: no label token in
    the stage's stores. keys and cpu_only narrow the keys checked, as they narrow a phase; the
    token scan always covers the whole stage."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}; the stages are {', '.join(STAGES)}")
    table = [k for k in (key_table if key_table is not None else load_keys())
             if (not keys or k.key in keys) and not (cpu_only and k.local_model)]
    stage_dir = Path(runs) / stage
    fails: list[str] = []
    for spec in table:
        ok_dirs = []
        for r in range(1, spec.repeats[stage] + 1):
            d, tag = stage_dir / spec.key / f"r{r}", f"{spec.key} r{r}"
            m = _read_json(d / "manifest.json") if d.exists() else None
            if not d.exists():
                fails.append(f"1 exit: {tag} has not run")
                continue
            if m is None:
                fails.append(f"1 exit: {tag} has no manifest")
                continue
            if m.get("status") != "ok":
                fails.append(f"1 exit: {tag} ended {m.get('status')}: {m.get('error')}")
                continue
            if stage == "smoke" and not spec.local_model and (m.get("seconds") or 0) > SMOKE_CAP_SECONDS:
                fails.append(f"1 exit: {tag} took {m['seconds']:.1f} s, over the "
                             f"{SMOKE_CAP_SECONDS} s cap of a smoke run")
            fails += [f"1 isolation: {tag} wrote outside its folder: {p}"
                      for p in m.get("outside_writes") or []]
            fails += [f"4 manifest: {tag} {gap}" for gap in _manifest_gaps(m, spec, stage, r)]
            ok_dirs.append(d)
        if len(ok_dirs) > 1:
            fails += (_compare_model_outputs(spec, ok_dirs) if spec.local_model
                      else _compare_results(spec, ok_dirs))
    if stage_dir.exists():
        fails += _token_scan(stage_dir)
    return fails
