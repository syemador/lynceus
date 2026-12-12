"""The run key table, the context one run works in, and the record of what a run loaded.

A run key is experiment__method__protocol__domain, one row of eval/scope/run_keys.csv. The
harness runs one key at a time into runs/<stage>/<key>/r<repeat>/. While the key's method works,
a Python audit hook notes every file the process opens for reading under the project root, and
the glue notes the files it opens itself (the case set files, config.yaml, the model file). The
manifest then lists the files the run loaded with the SHA-256 of each, never a list kept by hand.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

from ..fetch import sha256_of

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
KEYS_CSV = ROOT / "eval" / "scope" / "run_keys.csv"
STAGES = ("smoke", "e1", "suite")
SMOKE_CAP_SECONDS = 120
DEFAULT_REPEATS = {"smoke": 3, "e1": 1, "suite": 3}
_PHASE_COLUMNS = {"smoke": "phase_A_runs", "e1": "phase_B_runs", "suite": "phase_C_runs"}

# the keys that write the case sets the other keys of a stage read (their first repeat)
WNTR_CASES = "cases_build__generator__modeled_net__ctown_wntr"
DHALSIM_CASES = "cases_build__ingest__recorded__ctown_dhalsim"


@dataclass(frozen=True)
class KeySpec:
    """One run key and how many runs each stage gives it."""
    key: str
    experiment: str
    method: str
    protocol: str
    domain: str
    local_model: bool
    repeats: dict = field(hash=False)

    @classmethod
    def from_key(cls, key: str, local_model: bool = False, repeats: dict | None = None) -> "KeySpec":
        parts = key.split("__")
        if len(parts) != 4:
            raise ValueError(f"a run key has four parts joined by '__', not {key}")
        return cls(key, *parts, local_model, dict(repeats or DEFAULT_REPEATS))

    @property
    def loads_cases(self) -> bool:
        """Every protocol except "std" reads or writes a case set, so its manifest names cases."""
        return self.protocol != "std"


def load_keys(path: Path = KEYS_CSV) -> list[KeySpec]:
    """The run keys in the order of the CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [KeySpec(r["key"], r["experiment"], r["method"], r["protocol"], r["domain"],
                    "local model" in r["runs_on"],
                    {s: int(r[c]) for s, c in _PHASE_COLUMNS.items()}) for r in rows]


def key_seed(key: str) -> int:
    """The seed of a key: the same in every repeat, so repeats can match exactly."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def cases_root_of(spec: KeySpec, stage: str, out: Path, runs: Path) -> Path | None:
    """The case set a key reads: its own folder for a case build, else the first repeat of the
    stage's case build for its domain, or None for keys that read no case set."""
    if spec.experiment == "cases_build":
        return out
    if spec.domain == "ctown_wntr" and spec.protocol != "std":
        return Path(runs) / stage / WNTR_CASES / "r1"
    if spec.domain == "ctown_dhalsim" and spec.protocol == "recorded":
        return Path(runs) / stage / DHALSIM_CASES / "r1"
    return None


# ---------------------------------------------------------------- what a run loaded

_SKIP_SUFFIXES = {".py", ".pyc", ".pyi", ".pyd", ".so", ".pth"}
_SKIP_DIRS = {".git", ".venv", "lynceus", "tests", "__pycache__"}
_ACTIVE: "Inputs | None" = None
_GUARD = threading.local()
_HOOKED = False


def _inside(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


class Inputs:
    """The files one run loaded. A file is noted when the run first opens it and hashed when
    the run ends; a file that changed in between is marked, since its hash then describes the
    later state."""

    def __init__(self, root: Path, exclude: list[Path]):
        self.root = os.path.abspath(root)
        self.exclude = [os.path.abspath(p) for p in exclude]
        self.seen: dict[str, tuple[int, int]] = {}
        self.known: dict[str, str] = {}

    def note(self, path, explicit: bool = False, sha256: str | None = None) -> None:
        p = os.path.abspath(os.fsdecode(path))
        if sha256:
            self.known[p] = sha256
        if p in self.seen or any(_inside(p, e) for e in self.exclude):
            return
        if not explicit and not self._wanted(p):
            return
        try:
            st = os.stat(p)
        except OSError:
            return
        if stat.S_ISREG(st.st_mode):
            self.seen[p] = (st.st_size, st.st_mtime_ns)

    def _wanted(self, p: str) -> bool:
        """Data files under the project root; code is named by the git commit instead."""
        if not _inside(p, self.root) or os.path.splitext(p)[1] in _SKIP_SUFFIXES:
            return False
        parts = Path(os.path.relpath(p, self.root)).parts
        if parts and parts[0] in _SKIP_DIRS or "__pycache__" in parts:
            return False
        return not os.path.basename(p).startswith("llama-server")  # the server's own state files

    def display(self, p: str) -> str:
        return Path(os.path.relpath(p, self.root)).as_posix() if _inside(p, self.root) else p

    def entries(self) -> list[dict]:
        out = []
        for p in sorted(self.seen, key=self.display):
            try:
                st = os.stat(p)
            except OSError:
                continue
            entry = {"path": self.display(p), "sha256": self.known.get(p) or sha256_of(Path(p))}
            if (st.st_size, st.st_mtime_ns) != self.seen[p]:
                entry["changed_during_run"] = True
            out.append(entry)
        return out


def _opened_for_reading(args) -> str | None:
    path, mode, flags = (tuple(args) + (None, None, None))[:3]
    if path is None or isinstance(path, int):
        return None
    if mode is None:
        writing = flags is not None and flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND
                                                 | os.O_CREAT | os.O_TRUNC)
    else:
        writing = any(c in str(mode) for c in "wax+")
    return None if writing else os.fsdecode(path)


def _connected(args) -> str | None:
    db = os.fsdecode(args[0]) if args and args[0] is not None else ""
    if db.startswith("file:"):
        db = unquote(urlparse(db).path)
    return db if db and db != ":memory:" else None


def _hook(event: str, args) -> None:
    rec = _ACTIVE
    if rec is None or getattr(_GUARD, "busy", False):
        return
    if event not in ("open", "sqlite3.connect"):
        return
    _GUARD.busy = True
    try:
        path = _opened_for_reading(args) if event == "open" else _connected(args)
        if path:
            rec.note(path)
    except Exception:  # a note that fails must never break the open it watches
        pass
    finally:
        _GUARD.busy = False


@contextmanager
def recording(inputs: Inputs):
    """Note every file the process opens for reading while the block runs."""
    global _ACTIVE, _HOOKED
    if not _HOOKED:
        sys.addaudithook(_hook)
        _HOOKED = True
    before, _ACTIVE = _ACTIVE, inputs
    try:
        yield inputs
    finally:
        _ACTIVE = before


# ---------------------------------------------------------------- the context of one run


@dataclass
class RunContext:
    """What a key's method knows about its run, and where it reports what it loaded."""
    key: str
    experiment: str
    method: str
    protocol: str
    domain: str
    stage: str
    repeat: int
    out_dir: Path
    cases_root: Path | None
    smoke: bool
    log: Callable[[str], None] = print
    inputs: Inputs | None = field(default=None, repr=False)
    case_ids: list[str] | None = None
    model_sha256: str | None = None

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        if self.inputs is None:
            self.inputs = Inputs(ROOT, [self.out_dir])

    @property
    def split(self) -> str:
        """Smoke and E1 runs read the development cases; the suite reads the evaluation cases."""
        return "eval" if self.stage == "suite" else "dev"

    @property
    def subset(self) -> str:
        return "core" if self.protocol == "cases_core" else "all"

    @property
    def seed(self) -> int:
        return key_seed(self.key)

    def use(self, path) -> Path:
        """Note a file the glue opens itself, then return its path."""
        self.inputs.note(path, explicit=True)
        return Path(path)

    def use_model_file(self, path, sha256: str | None = None) -> str | None:
        """Note the model file a server reads for this run. A hash checked at install time
        (the .verified marker) saves reading a file of many gigabytes again."""
        if path is not None:
            if sha256 is None and Path(path).exists():
                sha256 = sha256_of(Path(path))
            self.inputs.note(path, explicit=True, sha256=sha256)
        self.model_sha256 = sha256
        return sha256

    def loaded_cases(self, ids) -> None:
        self.case_ids = list(ids)

    def write_case(self, row: dict) -> None:
        """Append one case's output to cases.jsonl as soon as it exists."""
        with open(self.out_dir / "cases.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
