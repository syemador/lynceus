"""The local model server: install the pinned llama.cpp build and model file, then start,
reuse and stop llama-server on this machine.

    python -m lynceus model install    download the llama.cpp build and the model file
    python -m lynceus model start      start the server, or reuse one already serving the model
    python -m lynceus model status     show what is installed and running
    python -m lynceus model stop       stop the server LYNCEUS started

The server listens on 127.0.0.1 only. With `offload: fit` in config.yaml, llama.cpp decides
how much of the model goes on the GPU. If that start fails for lack of GPU memory, LYNCEUS keeps
the experts of the first N layers in system RAM, trying N = 16, 24, 28, 32, 36, 40, and stores
the first setting that loads, so the next start goes straight to it.

Two servers can run side by side. "main" serves the model of the `model:` block on port 8080;
"small" serves the dense model of the `small_model:` block on port 8081, for the small_model
variant, with its own state, fit and log files. The small block shares the llama.cpp build of
the main block. Every function here takes the server's name or its ServerConfig.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .agents.llm import config_path, load_config
from .fetch import DownloadError, download, sha256_of

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"
STATE = PROCESSED / "llama-server.json"
FIT = PROCESSED / "llama-server-fit.json"
LOG = PROCESSED / "llama-server.log"

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
LADDER = [16, 24, 28, 32, 36, 40]
_CHILDREN: dict = {}  # servers started by this process, so stop() can wait on them
OOM = re.compile(r"out of memory|failed to allocate|cudaMalloc failed|unable to allocate"
                 r"|ErrorOutOfDeviceMemory|not enough memory", re.I)


@dataclass
class ServerConfig:
    runtime: str
    variant: str
    repo: str
    revision: str
    file: str
    sha256: str
    size: int
    layers: int
    alias: str
    host: str
    port: int
    context: int
    offload: str | int = "fit"
    extra_args: list[str] = field(default_factory=list)
    binary: str | None = None
    model_path: str | None = None
    name: str = "main"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


BLOCKS = {"main": "model", "small": "small_model"}
SHARED = ("runtime", "variant", "host", "binary")  # what the small block takes from the main one


def load_server_config(name: str = "main", path: Path | None = None) -> ServerConfig:
    """The server `name` (main or small) from config.yaml: the `model:` block for main, the
    `small_model:` block for small, which shares the llama.cpp build and host of the main one."""
    if name not in BLOCKS:
        raise ValueError(f"unknown model server {name!r}; use one of {', '.join(BLOCKS)}")
    cfg = load_config(path)
    block = dict(cfg[BLOCKS[name]])
    if name != "main":
        block = {**{k: cfg["model"][k] for k in SHARED if k in cfg["model"]}, **block}
    return ServerConfig(**block, name=name)


def _server(name: "str | ServerConfig") -> ServerConfig:
    return name if isinstance(name, ServerConfig) else load_server_config(name)


def _files(name: str) -> tuple[Path, Path, Path]:
    """The state, fit and log files of one server."""
    if name == "main":
        return STATE, FIT, LOG
    return (PROCESSED / f"llama-server-{name}.json", PROCESSED / f"llama-server-{name}-fit.json",
            PROCESSED / f"llama-server-{name}.log")


# ---------------------------------------------------------------- install


def pick_assets(names: list[str], system: str, machine: str, variant: str,
                driver_cuda: tuple[int, int] | None) -> list[str]:
    """The release assets to install: the server build, plus the CUDA runtime it needs."""
    arch = "x64" if machine.lower() in ("amd64", "x86_64", "x64") else "arm64"
    if system == "Darwin":
        return _one(names, rf"^llama-.+-bin-macos-{arch}\.tar\.gz$")
    os_tag, ext = ("win", r"\.zip") if system == "Windows" else ("ubuntu", r"\.tar\.gz")
    cuda = {}
    for n in names:
        m = re.match(rf"^llama-.+-bin-{os_tag}-cuda-(\d+)\.(\d+)-{arch}{ext}$", n)
        if m:
            cuda[(int(m.group(1)), int(m.group(2)))] = n
    if variant in ("auto", "cuda-12", "cuda-13") and cuda:
        ok = [v for v in cuda if (driver_cuda is None or v <= driver_cuda)
              and (variant == "auto" or v[0] == int(variant[-2:]))]
        if ok and (driver_cuda is not None or variant != "auto"):
            v = max(ok)
            rt = [n for n in names if re.match(
                rf"^cudart-llama-.*{os_tag}-cuda-{v[0]}\.{v[1]}-{arch}{ext}$", n)]
            return [cuda[v]] + rt[:1]
        if variant != "auto":
            raise RuntimeError(f"no {variant} build of llama.cpp suits the driver's CUDA "
                               f"{driver_cuda}; set model.variant to auto, vulkan or cpu")
    if variant in ("auto", "vulkan") and (system == "Windows" or variant == "vulkan"):
        found = [n for n in names if re.match(rf"^llama-.+-bin-{os_tag}-vulkan-{arch}{ext}$", n)]
        if found:
            return found[:1]
    cpu = rf"^llama-.+-bin-win-cpu-{arch}\.zip$" if system == "Windows" \
        else rf"^llama-.+-bin-ubuntu-{arch}\.tar\.gz$"
    return _one(names, cpu)


def _one(names: list[str], pattern: str) -> list[str]:
    found = [n for n in names if re.match(pattern, n)]
    if not found:
        raise RuntimeError(f"no llama.cpp release asset matches {pattern}")
    return found[:1]


def driver_cuda_version() -> tuple[int, int] | None:
    """Highest CUDA version the installed NVIDIA driver supports, from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _server_name() -> str:
    return "llama-server.exe" if platform.system() == "Windows" else "llama-server"


def runtime_dir(cfg: ServerConfig) -> Path:
    return TOOLS / "llama.cpp" / cfg.runtime


def installed_assets(cfg: ServerConfig) -> list[str] | None:
    """Assets of a completed install; written last, so a broken install has none."""
    try:
        return json.loads((runtime_dir(cfg) / "lynceus-assets.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


def find_binary(cfg: ServerConfig) -> Path | None:
    if cfg.binary:
        p = Path(cfg.binary)
        return p if p.exists() else None
    if installed_assets(cfg) is None:
        return None
    found = sorted(runtime_dir(cfg).rglob(_server_name()))
    return found[0] if found else None


def _release_assets(tag: str) -> list[dict]:
    req = urllib.request.Request(RELEASES.format(tag=tag), headers={
        "Accept": "application/vnd.github+json", "User-Agent": "lynceus"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["assets"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"llama.cpp release {tag} is not on GitHub; set model.runtime in "
                               "config.yaml to a release that lists its builds at "
                               "https://github.com/ggml-org/llama.cpp/releases") from e
        raise RuntimeError(f"cannot read llama.cpp release {tag} from GitHub ({e})") from e
    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as e:
        raise RuntimeError(f"cannot read llama.cpp release {tag} from GitHub ({e})") from e


def _unpack(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")


def install_runtime(cfg: ServerConfig, log=print) -> Path:
    """Install the pinned llama.cpp build into tools/llama.cpp/<tag>/ and return llama-server."""
    found = find_binary(cfg)
    if found:
        log(f"llama-server present: {found}")
        return found
    if cfg.binary:
        raise RuntimeError(f"model.binary points to {cfg.binary}, which does not exist")
    assets = {a["name"]: a for a in _release_assets(cfg.runtime)}
    chosen = pick_assets(list(assets), platform.system(), platform.machine(), cfg.variant,
                         driver_cuda_version())
    dest = runtime_dir(cfg)
    shutil.rmtree(dest, ignore_errors=True)  # a broken earlier install starts over
    downloads = TOOLS / "downloads"
    server = None
    for i, name in enumerate(chosen):
        a = assets[name]
        digest = (a.get("digest") or "").removeprefix("sha256:") or None
        archive = downloads / name
        if not (archive.exists() and (digest is None or sha256_of(archive) == digest)):
            log(f"downloading {name}")
            download(a["browser_download_url"], archive, digest, a.get("size"), log)
        if i == 0:
            _unpack(archive, dest)
            found = sorted(dest.rglob(_server_name()))
            if not found:
                raise RuntimeError(f"{name} holds no {_server_name()}")
            server = found[0]
        else:  # the CUDA runtime libraries go next to the server binary
            _unpack(archive, server.parent)
    if platform.system() != "Windows":
        server.chmod(0o755)
    (dest / "lynceus-assets.json").write_text(json.dumps(chosen, indent=1))
    log(f"llama-server installed: {server}")
    return server


def model_file(cfg: ServerConfig) -> Path:
    return Path(cfg.model_path) if cfg.model_path else MODELS / cfg.file


def _marker(path: Path) -> Path:
    return path.with_name(path.name + ".verified")


def model_verified(cfg: ServerConfig) -> bool:
    p, m = model_file(cfg), _marker(model_file(cfg))
    return (p.exists() and p.stat().st_size == cfg.size and m.exists()
            and m.read_text().strip() == cfg.sha256)


def install_model(cfg: ServerConfig, log=print) -> Path:
    """Download the pinned model file into models/ (or model.model_path) and check its hash."""
    path = model_file(cfg)
    if model_verified(cfg):
        log(f"model present, hash verified: {path}")
        return path
    if path.exists() and path.stat().st_size == cfg.size:
        log(f"checking the SHA-256 of {path.name}")
        if sha256_of(path) == cfg.sha256:
            _marker(path).write_text(cfg.sha256)
            return path
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    need = cfg.size - (part.stat().st_size if part.exists() else 0)
    free = shutil.disk_usage(path.parent).free
    if free < need + (1 << 30):
        raise RuntimeError(f"{path.parent} has {free / 2**30:.1f} GiB free; the model needs "
                           f"{need / 2**30:.1f} GiB more (plus 1 GiB of room). Free space or "
                           f"set model.model_path in {config_path()} to another drive")
    url = f"https://huggingface.co/{cfg.repo}/resolve/{cfg.revision}/{cfg.file}"
    log(f"downloading {cfg.file} ({cfg.size / 2**30:.1f} GiB) from {cfg.repo}")
    download(url, path, cfg.sha256, cfg.size, log)
    _marker(path).write_text(cfg.sha256)
    return path


# ---------------------------------------------------------------- run


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def server_command(cfg: ServerConfig, binary: Path, model: Path, offload: str | int) -> list[str]:
    """The llama-server command line. The settings LYNCEUS relies on come after model.extra_args,
    so the extra arguments cannot override them (llama-server keeps the last value)."""
    if cfg.host not in LOOPBACK:
        raise RuntimeError(f"model.host is {cfg.host}; LYNCEUS serves the model on this machine only, "
                           f"so it must be one of {', '.join(LOOPBACK)}")
    cmd = [str(binary), "-m", str(model)] + [str(x) for x in cfg.extra_args]
    cmd += ["--host", cfg.host, "--port", str(cfg.port), "-c", str(cfg.context),
            "--alias", cfg.alias, "--jinja", "--offline", "--no-slots", "--cors-origins", "localhost"]
    if offload == "fit":
        cmd += ["--fit", "on"]
    else:
        cmd += ["--fit", "off", "-ngl", "all", "--n-cpu-moe", str(offload)]
    return cmd


def child_env() -> dict:
    """The server's environment without LLAMA_ARG_* variables, which llama-server would read
    as extra settings (one of them, for example, opens a network tunnel)."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}


def offload_candidates(cfg: ServerConfig, stored: str | int | None) -> list[str | int]:
    if cfg.offload != "fit":
        return [int(cfg.offload)]
    order: list[str | int] = ["fit"] + [n for n in LADDER if n <= cfg.layers]
    if stored is not None and stored in order:
        order.remove(stored)
        order.insert(0, stored)
    return order


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy


def _get(url: str, timeout: float) -> tuple[int, dict | None]:
    try:
        with _DIRECT.open(url, timeout=timeout) as r:
            body = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        body, status = e.read(), e.code
    try:
        return status, json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return status, None


def health(cfg: ServerConfig, timeout: float = 2.0) -> str:
    """'ours' when the server answers with the configured model, 'loading' while llama-server
    loads it, 'foreign' when some other program holds the port, 'down' otherwise."""
    try:
        status, body = _get(f"{cfg.url}/health", timeout)
    except (urllib.error.URLError, OSError):
        return "down"
    if status == 503 and body and "loading" in json.dumps(body).lower():
        return "loading"
    if status != 200:
        return "foreign"
    try:
        status, body = _get(f"{cfg.url}/v1/models", timeout)
    except (urllib.error.URLError, OSError):
        return "foreign"
    ids = [m.get("id") for m in (body or {}).get("data", []) if isinstance(m, dict)]
    return "ours" if cfg.alias in ids else "foreign"


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def read_fit(cfg: ServerConfig) -> str | int | None:
    return _read(_files(cfg.name)[1]).get(cfg.file)


def _spawn_kwargs() -> dict:
    if platform.system() == "Windows":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def _wait_ready(cfg: ServerConfig, proc, wait: float, sleep) -> str:
    log_file = _files(cfg.name)[2]
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            text = log_file.read_text(errors="replace") if log_file.exists() else ""
            return "oom" if OOM.search(text) else "failed"
        h = health(cfg)
        if h == "ours":
            return "ready"
        if h == "foreign":
            return "failed"
        sleep(1.0)
    return "timeout"


def _log_tail(log_file: Path, n: int = 15) -> str:
    lines = log_file.read_text(errors="replace").splitlines() if log_file.exists() else []
    return "\n".join(lines[-n:])


def _wait_loaded(cfg: ServerConfig, wait: float, sleep) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        h = health(cfg)
        if h == "ours":
            return True
        if h != "loading":
            return False
        sleep(1.0)
    return False


def start(name: str | ServerConfig = "main", log=print, launcher=subprocess.Popen,
          wait: float = 900.0, sleep=time.sleep) -> dict:
    """Start the llama-server of one server (main or small, or its ServerConfig) and wait until
    it serves the model. Returns the stored state, with "launched" true when this call started
    the server."""
    cfg = _server(name)
    state_file, fit_file, log_file = _files(cfg.name)
    block = BLOCKS.get(cfg.name, "model")
    h = health(cfg)
    if h == "loading":
        log(f"model server at {cfg.url} is loading the model; waiting")
        h = "ours" if _wait_loaded(cfg, wait, sleep) else health(cfg)
    if h == "ours":
        log(f"model server already running at {cfg.url}")
        return {**(_read(state_file) or {"port": cfg.port}), "launched": False}
    if h == "foreign":
        raise RuntimeError(f"another program answers on {cfg.host}:{cfg.port}. Stop it, or set "
                           f"{block}.port and the base_url of the agent roles that use it in "
                           f"{config_path()} to a free port")
    binary, model = find_binary(cfg), model_file(cfg)
    if not binary or not model.exists():
        raise RuntimeError("the model server is not installed; run: python -m lynceus model install"
                           + ("" if cfg.name == "main" else f" --model {cfg.name}"))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for offload in offload_candidates(cfg, read_fit(cfg)):
        cmd = server_command(cfg, binary, model, offload)
        how = ("llama.cpp sizes the GPU share" if offload == "fit"
               else f"experts of the first {offload} layers stay in system RAM")
        log(f"starting llama-server on {cfg.url} ({how}); log: {log_file}")
        with open(log_file, "wb") as out:
            proc = launcher(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            cwd=str(binary.parent), env=child_env(), **_spawn_kwargs())
        state = {"pid": proc.pid, "port": cfg.port, "offload": offload, "model": cfg.file,
                 "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "ready": False}
        state_file.write_text(json.dumps(state))  # recorded at once, so `model stop` can find it
        _CHILDREN[proc.pid] = proc
        try:
            outcome = _wait_ready(cfg, proc, wait, sleep)
        except BaseException:  # Ctrl+C or any error while loading: leave no server behind
            _stop_child(proc.pid, state_file)
            raise
        if outcome == "ready":
            state["ready"] = True
            state_file.write_text(json.dumps(state))
            fits = _read(fit_file)
            fits[cfg.file] = offload
            fit_file.write_text(json.dumps(fits))
            log(f"model server ready ({cfg.alias})")
            return {**state, "launched": True}
        _stop_child(proc.pid, state_file)
        if outcome == "oom":
            log("not enough GPU memory at this setting; moving more of the model to system RAM")
            continue
        raise RuntimeError(f"llama-server did not start ({outcome}). Last lines of {log_file}:\n"
                           + _log_tail(log_file))
    raise RuntimeError(f"the model did not fit in memory at any setting; see {log_file}")


def _stop_child(pid: int, state_file: Path) -> None:
    _kill(pid)
    child = _CHILDREN.pop(pid, None)
    if child is not None and hasattr(child, "wait"):
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
    state_file.unlink(missing_ok=True)


def _cmdline(pid: int) -> str:
    """The command line of a running process, or "" when it is gone or unreadable."""
    try:
        if platform.system() == "Windows":
            ps = (f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine")
            return subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                  text=True, timeout=30).stdout.strip()
        if platform.system() == "Linux":
            raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
            return raw.replace(b"\0", b" ").decode(errors="replace").strip()
        return subprocess.run(["ps", "-o", "command=", "-p", str(int(pid))], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _is_lynceus_server(pid: int, state: dict) -> bool:
    """True only when the process is llama-server serving the recorded model on the recorded
    port, so a reused process ID never makes LYNCEUS stop another program."""
    cmd = _cmdline(pid)
    return ("llama-server" in cmd and f"--port {state.get('port')}" in cmd
            and str(state.get("model", "")) in cmd)


def _kill(pid: int) -> None:
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def stop(name: str | ServerConfig = "main", log=print) -> bool:
    """Stop the server LYNCEUS started under this name. A process LYNCEUS did not start is left
    alone."""
    state_file = _files(name.name if isinstance(name, ServerConfig) else name)[0]
    state = _read(state_file)
    pid = state.get("pid")
    if not pid or not _is_lynceus_server(pid, state):
        state_file.unlink(missing_ok=True)
        log("no model server started by LYNCEUS is running")
        return False
    _stop_child(pid, state_file)
    log(f"model server stopped (pid {pid})")
    return True


def status(name: str | ServerConfig = "main") -> dict:
    cfg = _server(name)
    return {"server": health(cfg), "url": cfg.url, "binary": str(find_binary(cfg) or "not installed"),
            "model": str(model_file(cfg)) if model_file(cfg).exists() else "not downloaded",
            "model_verified": model_verified(cfg), "stored_offload": read_fit(cfg),
            "running": _read(_files(cfg.name)[0]) or None}


def uses_local_server(cfg: ServerConfig, base_urls) -> bool:
    local = {f"http://{h}:{cfg.port}/v1" for h in (cfg.host, "127.0.0.1", "localhost")}
    return any((u or "").rstrip("/") in local for u in base_urls)


@contextmanager
def running(name: str | ServerConfig = "main", log=print):
    """Make sure the server `name` (main or small, or its ServerConfig) runs for the duration of
    the block when an agent role uses it. A server this block started is stopped at the end; one
    that was already up keeps running."""
    from .agents import llm
    cfg = _server(name)
    started = False
    if uses_local_server(cfg, [r.base_url for r in llm.load_roles().values()]) and health(cfg) != "ours":
        started = start(cfg, log).get("launched", False)
    try:
        yield cfg
    finally:
        if started:
            stop(cfg, log)
