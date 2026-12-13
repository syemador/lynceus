import http.server
import json
import threading
from types import SimpleNamespace

import pytest

from lynceus import localmodel as L

B12939 = """llama-b12939-bin-win-cpu-x64.zip llama-b12939-bin-win-cpu-arm64.zip
llama-b12939-bin-win-cuda-12.4-x64.zip cudart-llama-bin-win-cuda-12.4-x64.zip
llama-b12939-bin-win-cuda-13.5-x64.zip cudart-llama-bin-win-cuda-13.5-x64.zip
llama-b12939-bin-win-cuda-13.5-arm64.zip cudart-llama-bin-win-cuda-13.5-arm64.zip
llama-b12939-bin-win-vulkan-x64.zip llama-b12939-bin-win-vulkan-arm64.zip
llama-b12939-bin-win-sycl-x64.zip llama-b12939-bin-ubuntu-x64.tar.gz
llama-b12939-bin-ubuntu-vulkan-x64.tar.gz llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz
cudart-llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz llama-b12939-bin-macos-arm64.tar.gz
llama-b12939-bin-macos-x64.tar.gz""".replace("b12939", "b13209").split()


def _cfg(tmp_path, **kw):
    base = dict(runtime="b13209", variant="auto", repo="r/m", revision="abc", file="m.gguf",
                sha256="ab" * 32, size=4, layers=40, alias="qwen3.6-35b-a3b",
                host="127.0.0.1", port=8080, context=65536, offload="fit",
                extra_args=["-np", "1"])
    base.update(kw)
    return L.ServerConfig(**base)


def test_pick_assets_prefers_cuda_matching_driver():
    win = lambda drv: L.pick_assets(B12939, "Windows", "AMD64", "auto", drv)
    assert win((13, 0)) == ["llama-b13209-bin-win-cuda-12.4-x64.zip",
                            "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert win((13, 5)) == ["llama-b13209-bin-win-cuda-13.5-x64.zip",
                            "cudart-llama-bin-win-cuda-13.5-x64.zip"]
    assert win(None) == ["llama-b13209-bin-win-vulkan-x64.zip"]
    assert L.pick_assets(B12939, "Windows", "AMD64", "cpu", (13, 0)) == \
        ["llama-b13209-bin-win-cpu-x64.zip"]
    assert L.pick_assets(B12939, "Linux", "x86_64", "auto", None) == \
        ["llama-b13209-bin-ubuntu-x64.tar.gz"]
    assert L.pick_assets(B12939, "Linux", "x86_64", "auto", (12, 9)) == \
        ["llama-b13209-bin-ubuntu-cuda-12.8-x64.tar.gz",
         "cudart-llama-b13209-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    assert L.pick_assets(B12939, "Darwin", "arm64", "auto", None) == \
        ["llama-b13209-bin-macos-arm64.tar.gz"]


def test_server_command_binds_localhost_and_offloads_experts(tmp_path):
    model = tmp_path / "my models" / "m.gguf"
    cmd = L.server_command(_cfg(tmp_path), tmp_path / "llama-server", model, 28)
    assert cmd[cmd.index("-m") + 1] == str(model)
    pairs = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd) - 1)}
    assert pairs["--host"] == "127.0.0.1" and pairs["--port"] == "8080"
    assert pairs["-c"] == "65536" and pairs["--n-cpu-moe"] == "28"
    assert pairs["--alias"] == "qwen3.6-35b-a3b" and "--jinja" in cmd
    assert "--n-cpu-moe" not in L.server_command(_cfg(tmp_path), tmp_path / "s", model, "fit")


@pytest.fixture
def state(tmp_path, monkeypatch):
    for name, value in (("PROCESSED", tmp_path), ("STATE", tmp_path / "state.json"),
                        ("FIT", tmp_path / "fit.json"), ("LOG", tmp_path / "server.log")):
        monkeypatch.setattr(L, name, value)
    for f in ("server", "m.gguf"):
        (tmp_path / f).write_bytes(b"x")
    return _cfg(tmp_path, binary=str(tmp_path / "server"), model_path=str(tmp_path / "m.gguf"))


def test_start_walks_the_offload_ladder_on_out_of_memory(state, monkeypatch):
    loaded = {}

    def launcher(cmd, stdout, **kw):
        offload = int(cmd[cmd.index("--n-cpu-moe") + 1]) if "--n-cpu-moe" in cmd else "fit"
        if offload == "fit" or offload < 28:
            stdout.write(b"ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory\n")
            return SimpleNamespace(pid=11, poll=lambda: 1)
        loaded["offload"] = offload
        return SimpleNamespace(pid=12, poll=lambda: None)

    monkeypatch.setattr(L, "health", lambda cfg, timeout=2.0: "ours" if loaded else "down")
    monkeypatch.setattr(L, "_kill", lambda pid: None)
    st = L.start(state, log=lambda s: None, launcher=launcher, sleep=lambda s: None)
    assert st["offload"] == 28 and st["pid"] == 12
    assert L.read_fit(state) == 28
    assert L.offload_candidates(state, L.read_fit(state))[0] == 28


def test_start_refuses_foreign_server_on_port(state, monkeypatch):
    monkeypatch.setattr(L, "health", lambda cfg, timeout=2.0: "foreign")
    with pytest.raises(RuntimeError, match=r"127\.0\.0\.1:8080.*model\.port"):
        L.start(state, log=lambda s: None)


def test_install_model_skips_verified_file(state, monkeypatch):
    (L.model_file(state).with_name("m.gguf.verified")).write_text(state.sha256)
    cfg = L.ServerConfig(**{**state.__dict__, "size": 1})

    def no_download(*a, **k):
        raise AssertionError("downloaded a verified model")
    monkeypatch.setattr(L, "download", no_download)
    assert L.install_model(cfg, log=lambda s: None) == L.model_file(cfg)


class _Fake(http.server.BaseHTTPRequestHandler):
    mode = "ours"

    def do_GET(self):
        if self.path == "/health" and _Fake.mode == "loading":
            code, body = 503, {"error": {"message": "Loading model", "code": 503}}
        elif self.path == "/health":
            code, body = 200, {"status": "ok"}
        else:
            alias = "qwen3.6-35b-a3b" if _Fake.mode == "ours" else "other-model"
            code, body = 200, {"object": "list", "data": [{"id": alias}]}
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_health_tells_our_server_from_others(tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = _cfg(tmp_path, port=srv.server_address[1])
    try:
        for mode in ("ours", "foreign", "loading"):
            _Fake.mode = mode
            assert L.health(cfg) == mode
    finally:
        srv.shutdown()
        srv.server_close()
    assert L.health(cfg, timeout=0.5) == "down"


def test_start_cleans_up_when_interrupted(state, monkeypatch):
    killed = []
    calls = {"n": 0}

    def health(cfg, timeout=2.0):
        calls["n"] += 1
        if calls["n"] > 1:  # the first call checks the port; the next ones wait for the load
            raise KeyboardInterrupt
        return "down"
    monkeypatch.setattr(L, "health", health)
    monkeypatch.setattr(L, "_kill", killed.append)
    launcher = lambda cmd, **kw: SimpleNamespace(pid=77, poll=lambda: None)
    with pytest.raises(KeyboardInterrupt):
        L.start(state, log=lambda s: None, launcher=launcher, sleep=lambda s: None)
    assert killed == [77] and not L.STATE.exists()


def test_stop_leaves_other_programs_alone(state, monkeypatch):
    L.STATE.write_text(json.dumps({"pid": 4242, "port": 8080, "model": "m.gguf"}))
    killed = []
    monkeypatch.setattr(L, "_kill", killed.append)
    monkeypatch.setattr(L, "_cmdline", lambda pid: "C:\\Windows\\notepad.exe")
    assert L.stop(log=lambda s: None) is False and killed == []
    L.STATE.write_text(json.dumps({"pid": 4242, "port": 8080, "model": "m.gguf"}))
    monkeypatch.setattr(L, "_cmdline", lambda pid: "llama-server -m C:\\x\\m.gguf --port 8080 --host 127.0.0.1")
    assert L.stop(log=lambda s: None) is True and killed == [4242]


def test_server_command_keeps_the_server_on_this_machine(tmp_path):
    cfg = _cfg(tmp_path, extra_args=["--host", "0.0.0.0", "--port", "9999"])
    cmd = L.server_command(cfg, tmp_path / "s", tmp_path / "m.gguf", "fit")
    last = {flag: cmd[len(cmd) - 1 - cmd[::-1].index(flag) + 1] for flag in ("--host", "--port")}
    assert last == {"--host": "127.0.0.1", "--port": "8080"}
    assert "--offline" in cmd and "--no-slots" in cmd
    with pytest.raises(RuntimeError, match="this machine only"):
        L.server_command(_cfg(tmp_path, host="0.0.0.0"), tmp_path / "s", tmp_path / "m.gguf", "fit")


def test_child_environment_drops_llama_arg_variables(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("PATH_FOR_TEST", "kept")
    env = L.child_env()
    assert "LLAMA_ARG_HOST" not in env and env["PATH_FOR_TEST"] == "kept"


def test_find_binary_needs_a_completed_install(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "TOOLS", tmp_path)
    cfg = _cfg(tmp_path)
    exe = tmp_path / "llama.cpp" / "b13209" / L._server_name()
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"x")
    assert L.find_binary(cfg) is None  # the archive unpacked, but the install never finished
    (exe.parent / "lynceus-assets.json").write_text('["llama-b13209-bin-win-cuda-12.4-x64.zip"]')
    assert L.find_binary(cfg) == exe


def test_windows_process_handling_uses_taskkill_and_powershell(monkeypatch):
    runs = []

    def run(args, **kw):
        runs.append(args)
        return SimpleNamespace(stdout="llama-server.exe -m m.gguf --port 8080", returncode=0)
    monkeypatch.setattr(L.platform, "system", lambda: "Windows")
    monkeypatch.setattr(L.subprocess, "run", run)
    assert "llama-server" in L._cmdline(12)
    L._kill(12)
    assert runs[0][0] == "powershell" and "ProcessId=12" in runs[0][-1]
    assert runs[1] == ["taskkill", "/PID", "12", "/T", "/F"]


def test_the_small_server_reads_its_own_block_and_shares_the_runtime(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "model: {runtime: b1, variant: auto, repo: r/big, revision: a, file: big.gguf, sha256: x,\n"
        "        size: 9, layers: 40, alias: big, host: 127.0.0.1, port: 8080, context: 65536}\n"
        "small_model: {repo: r/small, revision: b, file: small.gguf, sha256: y, size: 5,\n"
        "              layers: 32, alias: small, port: 8081, context: 32768}\n")
    main, small = L.load_server_config("main", cfg), L.load_server_config("small", cfg)
    assert (main.name, main.port, main.file) == ("main", 8080, "big.gguf")
    assert (small.name, small.port, small.file, small.runtime, small.host) == \
        ("small", 8081, "small.gguf", "b1", "127.0.0.1")


def test_each_server_keeps_its_own_state_files(state, monkeypatch):
    small = L.ServerConfig(**{**state.__dict__, "name": "small", "port": 8081, "alias": "small"})
    monkeypatch.setattr(L, "health", lambda cfg, timeout=2.0: "ours" if cfg.port in up else "down")
    up = set()

    def launcher(cmd, **kw):
        port = int(cmd[cmd.index("--port") + 1])
        up.add(port)
        return SimpleNamespace(pid=port, poll=lambda: None)
    L.start(state, log=lambda s: None, launcher=launcher, sleep=lambda s: None)
    L.start(small, log=lambda s: None, launcher=launcher, sleep=lambda s: None)
    assert json.loads(L.STATE.read_text())["pid"] == 8080
    assert L.status(small)["running"]["pid"] == 8081
    killed = []
    monkeypatch.setattr(L, "_kill", killed.append)
    monkeypatch.setattr(L, "_cmdline", lambda pid: f"llama-server -m m.gguf --port {pid}")
    assert L.stop("small", log=lambda s: None) is True and killed == [8081]
    assert json.loads(L.STATE.read_text())["pid"] == 8080  # the main server's record stays
    assert L.status(small)["running"] is None


def test_running_starts_only_the_named_server(state, monkeypatch):
    from lynceus.agents import llm
    small = L.ServerConfig(**{**state.__dict__, "name": "small", "port": 8081, "alias": "small"})
    roles = {"investigate": llm.RoleConfig(model="big", base_url="http://127.0.0.1:8080/v1"),
             "small": llm.RoleConfig(model="small", base_url="http://127.0.0.1:8081/v1")}
    monkeypatch.setattr(llm, "load_roles", lambda path=None: roles)
    monkeypatch.setattr(L, "health", lambda cfg, timeout=2.0: "down")
    started, stopped = [], []
    monkeypatch.setattr(L, "start", lambda cfg, log=print: started.append(cfg.port) or {"launched": True})
    monkeypatch.setattr(L, "stop", lambda cfg="main", log=print: stopped.append(cfg) or True)
    with L.running(small, log=lambda s: None) as cfg:
        assert cfg.port == 8081
    assert started == [8081] and [getattr(c, "name", c) for c in stopped] == ["small"]


def test_the_small_role_points_at_the_pinned_small_server():
    from lynceus.agents.llm import load_roles
    small = L.load_server_config("small")
    role = load_roles()["small"]
    assert small.host == "127.0.0.1" and small.port == 8081
    assert role.base_url == f"http://{small.host}:{small.port}/v1" and role.model == small.alias
    assert len(small.revision) == 40 and len(small.sha256) == 64 and small.size > 0
    assert small.file.endswith("Q4_K_M.gguf")


def test_a_missing_release_names_the_setting_to_change(monkeypatch):
    import urllib.error
    import urllib.request

    def gone(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", gone)
    with pytest.raises(RuntimeError) as e:
        L._release_assets("b1")
    assert "model.runtime" in str(e.value) and "github.com/ggml-org/llama.cpp/releases" in str(e.value)


def test_setup_stops_with_a_message_instead_of_a_traceback(monkeypatch, capsys):
    from lynceus import __main__ as M
    from lynceus import reproduce

    def broken(**kw):
        raise RuntimeError("llama.cpp release b1 is not on GitHub")
    monkeypatch.setattr(reproduce, "setup", broken)
    with pytest.raises(SystemExit) as e:
        M.main(["setup"])
    assert e.value.code == 1
    assert "setup stopped: llama.cpp release b1 is not on GitHub" in capsys.readouterr().err
