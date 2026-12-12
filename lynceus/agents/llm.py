"""Model routing: one OpenAI-compatible client per agent role.

config.yaml names, per role, a base URL and a model. By default every role talks to the
llama.cpp server LYNCEUS runs on this machine (lynceus/localmodel.py); any other
OpenAI-compatible endpoint is configured the same way. The `defaults` block applies to every
role, and each entry under `agents` overrides it. The environment variable LYNCEUS_CONFIG
points LYNCEUS at another config file.

The role `small` names the second model server (localmodel.py, port 8081), which serves a dense
model that fits an 8 GB GPU. It is not an agent of its own: under the small_model variant every
agent of the chain runs on it, through on_model(), and keeps its own round limit.
"""
from __future__ import annotations

import copy
import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


@dataclass
class RoleConfig:
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    # Some hosted reasoning models accept function tools on /v1/chat/completions only with a
    # given reasoning_effort. Left unset, the parameter is not sent.
    reasoning_effort: str | None = None
    extra_body: dict = field(default_factory=dict)  # server-specific fields, e.g. top_k
    max_tokens: int | None = None      # longest answer; a local server otherwise runs to the context limit
    max_tool_rounds: int = 8
    context_tokens: int | None = None  # the server's context window; long chats are trimmed
    max_tool_chars: int = 12000        # longest tool result passed to the model
    timeout: float = 900.0             # seconds per request


SMALL = "small"  # the role of the second model server in config.yaml


def on_model(role: RoleConfig, model: RoleConfig) -> RoleConfig:
    """A chain role's settings moved onto another model's role: the model, the endpoint, the
    sampling and the context come from `model`; the round limit stays the chain role's."""
    return dataclasses.replace(model, max_tool_rounds=role.max_tool_rounds)


def config_path() -> Path:
    return Path(os.environ.get("LYNCEUS_CONFIG") or CONFIG)


def load_config(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or config_path()).read_text(encoding="utf-8"))


def load_roles(path: Path | None = None) -> dict[str, RoleConfig]:
    cfg = load_config(path)
    defaults = cfg.get("defaults") or {}
    return {role: RoleConfig(**copy.deepcopy({**defaults, **(spec or {})}))
            for role, spec in cfg["agents"].items()}


LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def _bypass_proxy_for_local(base_url: str | None) -> None:
    """Requests to the model server on this machine must not go through a proxy that the
    environment or Windows' settings configure for the internet."""
    from urllib.parse import urlparse
    if urlparse(base_url or "").hostname not in LOCAL_HOSTS:
        return
    for var in ("NO_PROXY", "no_proxy"):
        have = [h for h in os.environ.get(var, "").split(",") if h]
        os.environ[var] = ",".join(have + [h for h in LOCAL_HOSTS if h not in have])


def client_for(role: RoleConfig):
    from openai import OpenAI

    _bypass_proxy_for_local(role.base_url)
    key = os.environ.get(role.api_key_env) or "not-needed-for-local"
    return OpenAI(base_url=role.base_url, api_key=key, timeout=role.timeout, max_retries=0)
