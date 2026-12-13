"""Setup check: is everything LYNCEUS needs on this machine, and does the model call tools?

    python -m lynceus doctor           check everything, starting the model server if needed
    python -m lynceus doctor --full    also recompute the model file's SHA-256 (takes a while)

Each failed check prints the command that fixes it.
"""
from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .agents.chat import complete
from .fetch import DATASETS, ROOT, sha256_of

LOCK = ROOT / "requirements.lock"
ADD = {"type": "function", "function": {
    "name": "add", "description": "Add two integers and return the sum.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                                     "b": {"type": "integer"}},
                   "required": ["a", "b"]}}}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def tool_call_smoke(client, role) -> Check:
    """Ask the model to call add(2, 3) and check that a parsed call comes back."""
    messages = [{"role": "system", "content": "You answer by calling the tools you are given."},
                {"role": "user", "content": "Call the add tool with a=2 and b=3."}]
    try:
        reply = complete(client, role, messages, [ADD], retries=1)
    except Exception as e:  # any transport or server error fails the check with its message
        return Check("tool call", False, f"request failed: {e}",
                     "check the server log: data/processed/llama-server.log")
    for c in reply.tool_calls:
        args = c.arguments or {}
        if c.name == "add" and str(args.get("a")) == "2" and str(args.get("b")) == "3":
            return Check("tool call", True, "the model called add(a=2, b=3)")
    return Check("tool call", False,
                 f"the model answered {reply.content[:80]!r} without the expected tool call",
                 "serve the model with llama-server --jinja (LYNCEUS's own server does), or enable "
                 "tool calling on the configured endpoint")


def _python() -> Check:
    v = sys.version_info
    return Check("python", v >= (3, 12), f"{v.major}.{v.minor}.{v.micro}",
                 "" if v >= (3, 12) else "install Python 3.12 or newer and rerun the setup script")


def _packages() -> Check:
    if not LOCK.exists():
        return Check("packages", True, "no requirements.lock to compare against")
    wrong = []
    for line in LOCK.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line or ";" in line:
            continue
        name, want = (x.strip() for x in line.split("=="))
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            have = "missing"
        if have != want:
            wrong.append(f"{name} {have} (pinned {want})")
    return Check("packages", not wrong, "; ".join(wrong) or "match requirements.lock",
                 "" if not wrong else "python -m pip install -r requirements.lock")


def _datasets(root: Path = ROOT) -> Check:
    from .fetch import verify
    bad = verify(root)
    return Check("datasets", not bad, "missing or changed: " + ", ".join(bad) if bad
                 else f"{len(DATASETS)} files, hashes verified",
                 "python -m lynceus fetch" if bad else "")


def _dhalsim() -> Check:
    from .dhalsim.fetch import verify
    bad = verify()
    return Check("dhalsim", not bad, f"missing: {bad[0]}" + (f" and {len(bad) - 1} more" if len(bad) > 1 else "")
                 if bad else "C-Town archive verified, needed members extracted",
                 "python -m lynceus fetch --dhalsim" if bad else "")


def _derived(name: str, path, kind: str, done: str, fix: str) -> Check:
    from . import provenance
    if provenance.fresh(path, kind):
        return Check(name, True, done, "")
    state = "made by another version of the code" if path.exists() else "not made yet"
    return Check(name, False, state, fix)


def _blue() -> Check:
    from .redteam import blue
    return _derived("blue team", blue.MODEL, "blue", "fitted on simulated normal weeks",
                    "python -m lynceus setup")


def _store() -> Check:
    from .store import DEFAULT_DB
    return _derived("store", DEFAULT_DB, "batadal_store", "BATADAL evidence store built",
                    "python -m lynceus build")


def run_checks(full_hash: bool = False, start_server: bool = True, model: bool = True,
               log=print) -> list[Check]:
    """All checks. model=False (setup --no-model) leaves the model server and file out."""
    from . import browser
    from . import localmodel as LM
    from .agents.llm import client_for, load_roles

    checks = [_python(), _packages(), _datasets(), _dhalsim(), _blue(), _store()]
    cfg = LM.load_server_config()
    roles = load_roles()
    local = LM.uses_local_server(cfg, [r.base_url for r in roles.values()])
    if local and not model:
        checks.append(Check("model", True, "skipped: setup ran with --no-model"))
    elif local:
        binary = LM.find_binary(cfg)
        if binary:
            r = subprocess.run([str(binary), "--version"], capture_output=True, text=True,
                               cwd=str(binary.parent), timeout=60)
            version = (r.stdout + r.stderr).strip().splitlines()
            checks.append(Check("llama-server", r.returncode == 0,
                                f"{binary} ({version[0] if version else 'no version output'})",
                                "" if r.returncode == 0 else "python -m lynceus model install"))
            if any("cuda" in a for a in (LM.installed_assets(cfg) or [])):
                d = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True,
                                   cwd=str(binary.parent), timeout=120)
                devices = [l.strip() for l in (d.stdout + d.stderr).splitlines()
                           if l.strip().startswith("CUDA")]
                checks.append(Check("gpu", bool(devices), devices[0] if devices else
                                    "the CUDA build of llama-server sees no CUDA device",
                                    "" if devices else "update the NVIDIA driver, or set model.variant to "
                                    "vulkan in config.yaml, delete tools/llama.cpp and run: "
                                    "python -m lynceus model install"))
        else:
            checks.append(Check("llama-server", False, "not installed", "python -m lynceus model install"))
        path = LM.model_file(cfg)
        if not path.exists():
            checks.append(Check("model file", False, f"{path} missing", "python -m lynceus model install"))
        elif full_hash:
            ok = sha256_of(path) == cfg.sha256
            checks.append(Check("model file", ok, f"{path.name}, SHA-256 recomputed",
                                "" if ok else "delete the file and run: python -m lynceus model install"))
        else:
            ok = LM.model_verified(cfg)
            checks.append(Check("model file", ok, f"{path.name}, {path.stat().st_size:,} bytes",
                                "" if ok else "python -m lynceus model install"))
    if local and not model:
        pass
    elif local and not all(c.ok for c in checks if c.name in ("llama-server", "model file")):
        checks.append(Check("tool call", False, "skipped: the model server is not installed",
                            "python -m lynceus model install"))
    elif local and not start_server and LM.health(cfg) != "ours":
        checks.append(Check("tool call", False, "skipped: the model server is not running",
                            "python -m lynceus model start"))
    else:
        try:
            with LM.running(cfg, log=log):
                checks.append(tool_call_smoke(client_for(roles["investigate"]), roles["investigate"]))
        except RuntimeError as e:
            checks.append(Check("tool call", False, str(e).splitlines()[0],
                                "see data/processed/llama-server.log"))
    name = browser.find_browser()
    checks.append(Check("browser", name is not None, name or "none starts",
                        "" if name else "python -m playwright install chromium"))
    try:
        checks.append(Check("ffmpeg", True, browser.ffmpeg_path()))
    except RuntimeError as e:
        checks.append(Check("ffmpeg", False, str(e), "python -m pip install imageio-ffmpeg"))
    return checks


def print_checks(checks: list[Check]) -> int:
    for c in checks:
        print(f"{'ok ' if c.ok else 'FIX'}  {c.name:<13} {c.detail}")
        if not c.ok and c.fix:
            print(f"     {'':<13} -> {c.fix}")
    failed = [c.name for c in checks if not c.ok]
    print("all checks passed" if not failed else f"{len(failed)} check(s) need attention: "
          + ", ".join(failed))
    return 1 if failed else 0
