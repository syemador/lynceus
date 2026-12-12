import hashlib
import http.server
import os
import threading

import pytest

from lynceus import fetch as F

PAYLOAD = os.urandom(3 * (1 << 20))
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    ranges: list[str] = []

    def do_GET(self):
        rng = self.headers.get("Range")
        _RangeHandler.ranges.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = PAYLOAD[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _RangeHandler.ranges = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/blob"
    srv.shutdown()


def test_download_resumes_and_verifies(server, tmp_path):
    dest = tmp_path / "blob.bin"
    (tmp_path / "blob.bin.part").write_bytes(PAYLOAD[: 1 << 20])
    F.download(server, dest, SHA, len(PAYLOAD))
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "blob.bin.part").exists()
    assert _RangeHandler.ranges == ["bytes=1048576-"]


def test_download_rejects_hash_mismatch(server, tmp_path):
    dest = tmp_path / "blob.bin"
    with pytest.raises(F.DownloadError, match="does not match"):
        F.download(server, dest, "0" * 64, len(PAYLOAD))
    assert not dest.exists()
    assert not (tmp_path / "blob.bin.part").exists()


def test_fetch_skips_verified_files(tmp_path, monkeypatch):
    remotes = [F.Remote("http://unused.invalid/a", "data/raw/a.bin", SHA, len(PAYLOAD))]
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/a.bin").write_bytes(PAYLOAD)

    def no_network(*args, **kwargs):
        raise AssertionError("fetch made a request for a verified file")
    monkeypatch.setattr(F, "download", no_network)
    assert F.fetch(log=lambda s: None, root=tmp_path, remotes=remotes) == [tmp_path / "data/raw/a.bin"]


def test_dataset_list_covers_every_file_the_loaders_read():
    paths = {r.path for r in F.DATASETS} | {
        (F.ROOT / r.path).with_name(r.member).relative_to(F.ROOT).as_posix() for r in F.DATASETS if r.member}
    for name in ("BATADAL_dataset03.csv", "BATADAL_dataset04.csv", "BATADAL_test_dataset.csv",
                 "CTOWN.INP"):
        assert f"data/raw/batadal/{name}" in paths
    assert "data/raw/gas/IanArffDataset.arff" in paths


class _FlakyHandler(http.server.BaseHTTPRequestHandler):
    """First request: promises the whole payload but stops after 1 MiB (clean close or reset).
    Later requests: serve the requested range properly."""
    mode = "close"
    calls = 0

    def do_GET(self):
        _FlakyHandler.calls += 1
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = PAYLOAD[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if _FlakyHandler.calls == 1:
            self.wfile.write(body[: 1 << 20])
            self.wfile.flush()
            if _FlakyHandler.mode == "reset":
                import socket
                import struct
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("mode", ["close", "reset"])
def test_download_resumes_after_the_connection_drops(tmp_path, mode):
    _FlakyHandler.mode, _FlakyHandler.calls = mode, 0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "blob.bin"
        F.download(f"http://127.0.0.1:{srv.server_address[1]}/blob", dest, SHA, len(PAYLOAD),
                   sleep=lambda s: None)
        assert dest.read_bytes() == PAYLOAD and _FlakyHandler.calls == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_verify_lists_missing_and_changed_files(tmp_path):
    remotes = [F.Remote("http://unused.invalid/a", "a.bin", SHA), F.Remote("http://unused.invalid/b", "b.bin", SHA)]
    (tmp_path / "a.bin").write_bytes(PAYLOAD)
    (tmp_path / "b.bin").write_bytes(b"changed")
    assert F.verify(tmp_path, remotes) == ["b.bin"]
