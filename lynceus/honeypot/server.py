"""Modbus/TCP honeypot: decoy PLCs on the control network.

No legitimate system is configured to talk to the decoys, so every request they receive is
either an attacker or a misconfiguration. Each decoy answers like a pumping-station PLC:
its registers carry a tank level, two pump flows and two pressures taken from normal C-Town
operation (BATADAL training set 1, advancing one row per wall-clock hour), its coils carry
the pump run states, and it accepts writes so an attacker sees the change it asked for.
Every connection and request goes to a JSON-lines log that `lynceus honeypot ingest` turns
into alerts and incidents.

Register map of each decoy (holding and input registers share it):
  0 tank level (cm)          1 pump A flow (0.1 L/s)    2 pump B flow (0.1 L/s)
  3 discharge pressure (dm)  4 suction pressure (dm)
  5 pump A start level (cm)  6 pump A stop level (cm)   7-15 spare
Coils: 0 pump A run, 1 pump B run.
"""
from __future__ import annotations

import asyncio
import json
import struct
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "processed" / "honeypot.jsonl"
N_REGISTERS = 16
N_COILS = 8

FC_NAMES = {1: "Read Coils", 2: "Read Discrete Inputs", 3: "Read Holding Registers",
            4: "Read Input Registers", 5: "Write Single Coil", 6: "Write Single Register",
            8: "Diagnostics", 15: "Write Multiple Coils", 16: "Write Multiple Registers",
            17: "Report Server ID", 22: "Mask Write Register",
            23: "Read/Write Multiple Registers", 43: "Read Device Identification"}
READ_FCS, WRITE_FCS, DISCOVERY_FCS = {1, 2, 3, 4}, {5, 6, 15, 16, 22, 23}, {8, 17, 43}

# what a decoy says about itself when asked; a generic product, not an existing vendor
DEVICE_ID = {0: "C-Town Water", 1: "FC-200 field controller", 2: "2.1.4"}


@dataclass
class Decoy:
    unit: int
    name: str
    zone: str  # C-Town zone whose normal readings the decoy replays
    pumps: tuple[str, str]
    pressures: tuple[str, str]  # discharge, suction
    overrides: dict = field(default_factory=dict)
    coil_overrides: dict = field(default_factory=dict)


DECOYS = {
    10: Decoy(10, "PLC10", "T3", ("PU4", "PU5"), ("P_J256", "P_J300")),
    11: Decoy(11, "PLC11", "T5", ("PU8", "PU9"), ("P_J306", "P_J302")),
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProcessValues:
    """Normal-operation readings, one row per hour of the honeypot's clock."""

    def __init__(self, clock: Callable[[], datetime] = utc_now):
        self.clock = clock
        try:
            from ..data import batadal
            self.df = batadal.load("train1")
        except Exception:  # dataset not downloaded: fall back to fixed plausible values
            self.df = None

    def row(self) -> dict:
        if self.df is None:
            return {}
        i = int(self.clock().timestamp() // 3600) % len(self.df)
        return self.df.iloc[i].to_dict()

    def registers(self, d: Decoy) -> list[int]:
        r = self.row()
        level = r.get(f"L_{d.zone}", 3.5)
        regs = [int(level * 100), int(r.get(f"F_{d.pumps[0]}", 0) * 10),
                int(r.get(f"F_{d.pumps[1]}", 0) * 10), int(r.get(d.pressures[0], 60) * 10),
                int(r.get(d.pressures[1], 25) * 10), 300, 530] + [0] * (N_REGISTERS - 7)
        for k, v in d.overrides.items():
            regs[k] = v
        return [max(0, min(65535, v)) for v in regs]

    def coils(self, d: Decoy) -> list[int]:
        r = self.row()
        c = [int(r.get(f"S_{d.pumps[0]}", 0)), int(r.get(f"S_{d.pumps[1]}", 0))] + [0] * (N_COILS - 2)
        for k, v in d.coil_overrides.items():
            c[k] = v
        return c


class Honeypot:
    def __init__(self, log_path: Path = LOG, decoys: dict[int, Decoy] | None = None,
                 clock: Callable[[], datetime] = utc_now):
        self.clock = clock
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.decoys = decoys or {u: Decoy(d.unit, d.name, d.zone, d.pumps, d.pressures)
                                 for u, d in DECOYS.items()}
        self.values = ProcessValues(clock)
        self._lock = threading.Lock()

    # ---------- logging ----------
    def log(self, peer, **event):
        event = {"t": self.clock().isoformat(timespec="milliseconds"),
                 "src_ip": peer[0], "src_port": peer[1], **event}
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    # ---------- Modbus ----------
    @staticmethod
    def _exc(fc: int, code: int) -> bytes:
        return bytes([fc | 0x80, code])

    def respond(self, peer, unit: int, fc: int, data: bytes) -> bytes:
        name = FC_NAMES.get(fc, f"function {fc}")
        kind = ("read" if fc in READ_FCS else "write" if fc in WRITE_FCS
                else "discovery" if fc in DISCOVERY_FCS else "invalid")
        d = self.decoys.get(unit)
        ev = {"unit": unit, "function": fc, "function_name": name, "kind": kind,
              "decoy": d.name if d else None}
        if d is None:  # a unit the honeypot does not answer for: part of a unit sweep
            self.log(peer, **{**ev, "kind": "discovery"}, response="exception 11")
            return self._exc(fc, 0x0B)
        try:
            resp, extra = self._dispatch(d, fc, data)
        except ValueError as e:
            self.log(peer, **ev, response=f"exception {e.args[0]}")
            return self._exc(fc, e.args[0])
        self.log(peer, **ev, **extra, response="ok")
        return resp

    def _dispatch(self, d: Decoy, fc: int, data: bytes) -> tuple[bytes, dict]:
        if fc in (1, 2):
            start, count = struct.unpack(">HH", data[:4])
            if not 1 <= count <= 2000 or start + count > N_COILS:
                raise ValueError(2)
            bits = self.values.coils(d)[start:start + count]
            packed = bytearray((count + 7) // 8)
            for i, b in enumerate(bits):
                packed[i // 8] |= b << (i % 8)
            return bytes([fc, len(packed)]) + bytes(packed), {"address": start, "count": count}
        if fc in (3, 4):
            start, count = struct.unpack(">HH", data[:4])
            if not 1 <= count <= 125 or start + count > N_REGISTERS:
                raise ValueError(2)
            regs = self.values.registers(d)[start:start + count]
            return (bytes([fc, 2 * count]) + struct.pack(f">{count}H", *regs),
                    {"address": start, "count": count})
        if fc == 5:
            addr, val = struct.unpack(">HH", data[:4])
            if addr >= N_COILS or val not in (0x0000, 0xFF00):
                raise ValueError(2 if addr >= N_COILS else 3)
            d.coil_overrides[addr] = 1 if val == 0xFF00 else 0
            return bytes([fc]) + data[:4], {"address": addr, "values": [d.coil_overrides[addr]]}
        if fc == 6:
            addr, val = struct.unpack(">HH", data[:4])
            if addr >= N_REGISTERS:
                raise ValueError(2)
            d.overrides[addr] = val
            return bytes([fc]) + data[:4], {"address": addr, "values": [val]}
        if fc == 15:
            start, count, nbytes = struct.unpack(">HHB", data[:5])
            if start + count > N_COILS:
                raise ValueError(2)
            vals = [(data[5 + i // 8] >> (i % 8)) & 1 for i in range(count)]
            for i, v in enumerate(vals):
                d.coil_overrides[start + i] = v
            return bytes([fc]) + data[:4], {"address": start, "count": count, "values": vals}
        if fc == 16:
            start, count, nbytes = struct.unpack(">HHB", data[:5])
            if start + count > N_REGISTERS or nbytes != 2 * count:
                raise ValueError(2)
            vals = list(struct.unpack(f">{count}H", data[5:5 + nbytes]))
            for i, v in enumerate(vals):
                d.overrides[start + i] = v
            return bytes([fc]) + data[:4], {"address": start, "count": count, "values": vals}
        if fc == 8:  # diagnostics: echo the query data back
            return bytes([fc]) + data, {"subfunction": struct.unpack(">H", data[:2])[0] if len(data) >= 2 else None}
        if fc == 43 and data[:1] == b"\x0e":
            objs = b"".join(bytes([k, len(v)]) + v.encode() for k, v in DEVICE_ID.items())
            return bytes([fc, 0x0E, data[1] if len(data) > 1 else 1, 0x01, 0, 0, len(DEVICE_ID)]) + objs, {}
        raise ValueError(1)

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        peer = writer.get_extra_info("peername")[:2]
        self.log(peer, kind="connect", unit=None, function=None, function_name="TCP connect",
                 decoy=None, response="accepted")
        try:
            while True:
                hdr = await reader.readexactly(7)
                tid, pid, length, unit = struct.unpack(">HHHB", hdr)
                if pid != 0 or not 2 <= length <= 254:
                    self.log(peer, kind="invalid", unit=unit, function=None,
                             function_name="malformed MBAP header", decoy=None, response="closed")
                    break
                pdu = await reader.readexactly(length - 1)
                resp = self.respond(peer, unit, pdu[0], pdu[1:])
                writer.write(struct.pack(">HHHB", tid, 0, len(resp) + 1, unit) + resp)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    # ---------- running ----------
    async def _serve(self, host: str, port: int, ready: threading.Event | None = None):
        self.server = await asyncio.start_server(self.handle, host, port)
        self.port = self.server.sockets[0].getsockname()[1]
        if ready:
            ready.set()
        async with self.server:
            await self.server.serve_forever()

    def serve(self, host: str = "0.0.0.0", port: int = 5020):
        asyncio.run(self._serve(host, port))

    def start_in_thread(self, host: str = "127.0.0.1", port: int = 0) -> int:
        """Run in a background thread (demo and tests); returns the bound port."""
        ready = threading.Event()
        self.loop = asyncio.new_event_loop()

        def run():
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self._serve(host, port, ready))
            except asyncio.CancelledError:
                pass
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        ready.wait(5)
        return self.port

    def stop(self):
        if getattr(self, "loop", None):
            self.loop.call_soon_threadsafe(self.server.close)
            for task in asyncio.all_tasks(self.loop):
                self.loop.call_soon_threadsafe(task.cancel)
            self.thread.join(5)
