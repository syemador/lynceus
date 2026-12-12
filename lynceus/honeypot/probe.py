"""Self-test for the honeypot: a short scripted session against the decoys on this machine.

The probe connects to localhost only. It sweeps a few unit IDs with device-identification
requests, reads a decoy's registers and coils, writes a new pump stop level, switches a pump
coil, and sends one unsupported function code, so every log category and alert type shows up.
"""
from __future__ import annotations

import socket
import struct

LOCAL = {"127.0.0.1", "localhost", "::1"}


class _Client:
    def __init__(self, host: str, port: int):
        if host not in LOCAL:
            raise ValueError("the probe only talks to a honeypot on this machine")
        self.sock = socket.create_connection((host, port), timeout=5)
        self.tid = 0

    def ask(self, unit: int, pdu: bytes) -> bytes:
        self.tid += 1
        self.sock.sendall(struct.pack(">HHHB", self.tid, 0, len(pdu) + 1, unit) + pdu)
        hdr = self._read(7)
        _, _, length, _ = struct.unpack(">HHHB", hdr)
        return self._read(length - 1)

    def _read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("honeypot closed the connection")
            buf += chunk
        return buf

    def close(self):
        self.sock.close()


def _describe(resp: bytes) -> str:
    if resp[0] & 0x80:
        return f"exception {resp[1]}"
    if resp[0] in (3, 4):
        n = resp[1] // 2
        return "registers " + ", ".join(str(v) for v in struct.unpack(f">{n}H", resp[2:2 + n * 2]))
    if resp[0] == 43:
        out, i = [], 7
        for _ in range(resp[6]):
            ln = resp[i + 1]
            out.append(resp[i + 2:i + 2 + ln].decode(errors="replace"))
            i += 2 + ln
        return "device " + " / ".join(out)
    return "ok"


def run(port: int = 5020, host: str = "127.0.0.1") -> list[tuple[str, str]]:
    c = _Client(host, port)
    steps = []
    try:
        for unit in (1, 5, 10, 11):
            steps.append((f"unit {unit}: read device identification",
                          _describe(c.ask(unit, bytes([43, 0x0E, 0x01, 0x00])))))
        steps.append(("unit 10: read holding registers 0-6",
                      _describe(c.ask(10, struct.pack(">BHH", 3, 0, 7)))))
        steps.append(("unit 10: read pump coils 0-1", _describe(c.ask(10, struct.pack(">BHH", 1, 0, 2)))))
        steps.append(("unit 10: write pump A stop level 900 cm",
                      _describe(c.ask(10, struct.pack(">BHH", 6, 6, 900)))))
        steps.append(("unit 10: switch pump B on", _describe(c.ask(10, struct.pack(">BHH", 5, 1, 0xFF00)))))
        steps.append(("unit 11: unsupported function code 90", _describe(c.ask(11, bytes([90, 0, 0])))))
    finally:
        c.close()
    return steps
