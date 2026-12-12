"""What produced the stored results: platform, package versions, dataset and model hashes,
and the steps that ran. Written to eval/results/manifest.json by every step that stores a
result, so the README always sits next to a record of the machine and inputs behind it."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import time
from pathlib import Path

from .fetch import DATASETS, ROOT, sha256_of

PATH = ROOT / "eval" / "results" / "manifest.json"
PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "wntr", "networkx", "openai", "scapy",
            "PyYAML", "playwright", "imageio-ffmpeg"]


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def platform_name() -> str:
    if platform.system() == "Windows":
        build = int(platform.version().split(".")[-1] or 0)
        return f"Windows {'11' if build >= 22000 else platform.release()}"
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


def model_info() -> dict:
    """The model the agents use, from config.yaml (no server call)."""
    from .agents.llm import load_roles
    from .localmodel import load_server_config, uses_local_server
    roles = load_roles()
    role = roles["investigate"]
    server = load_server_config()
    local = uses_local_server(server, [role.base_url])
    info = {"alias": role.model, "base_url": role.base_url, "local": local,
            "temperature": role.temperature, "top_p": role.top_p,
            "presence_penalty": role.presence_penalty, "seed": role.seed,
            "extra_body": role.extra_body, "platform": platform_name()}
    if local:
        info.update(file=server.file, sha256=server.sha256, repo=server.repo,
                    revision=server.revision, runtime=server.runtime, context=server.context)
    return info


def environment() -> dict:
    return {"platform": platform_name(), "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": {p: _version(p) for p in PACKAGES},
            "datasets": {r.path: sha256_of(ROOT / r.path) for r in DATASETS
                         if (ROOT / r.path).exists()},
            "model": model_info()}


def record(step: str, seconds: float, path: Path = PATH) -> dict:
    """Refresh the environment record and note that `step` finished now."""
    try:
        old = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        old = {}
    steps = old.get("steps", {})
    steps[step] = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(seconds, 1)}
    out = {**environment(), "steps": steps}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out
