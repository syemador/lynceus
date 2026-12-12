"""Polling period, packet loss and delay of the modeled control network.

`NetParams` holds what the renderer draws from:

  poll_seconds  how often the SCADA server polls each PLC; the period must divide the hour, so
                one poll falls on the top of every hour and feeds the hourly historian
  loss          per PLC link, the probability that one SCADA poll frame (request or reply)
                crossing the link between the PLC and the switch is dropped; a poll fails when
                either frame is dropped
  delay_ms      per PLC link, the one-way latency in milliseconds
  jitter_ms     the standard deviation of the normal jitter added to every one-way delay; a
                delay never falls below 0.1 ms

The defaults (0.5 percent loss, 5 ms delay, 1 ms jitter, a five-minute poll) hold until the
calibration from DHALSIM's normal batches replaces them: that step writes the file with `save`,
and `load` reads it back. The keys of `loss` and `delay_ms` are the PLC names PLC1 to PLC9 of
`redteam/plant.py`, which DHALSIM's C-Town topology uses as well; a file that misses one of them,
or names another, is rejected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

PLC_NAMES = [f"PLC{i}" for i in range(1, 10)]
DEFAULT_LOSS = 0.005
DEFAULT_DELAY_MS = 5.0
DEFAULT_JITTER_MS = 1.0
FIELDS = ("poll_seconds", "loss", "delay_ms", "jitter_ms")


@dataclass
class NetParams:
    poll_seconds: int = 300
    loss: dict[str, float] = field(default_factory=lambda: {p: DEFAULT_LOSS for p in PLC_NAMES})
    delay_ms: dict[str, float] = field(
        default_factory=lambda: {p: DEFAULT_DELAY_MS for p in PLC_NAMES})
    jitter_ms: float = DEFAULT_JITTER_MS

    def __post_init__(self):
        if (int(self.poll_seconds) != self.poll_seconds or self.poll_seconds < 1
                or 3600 % int(self.poll_seconds)):
            raise ValueError("poll_seconds must be a whole divisor of 3600, "
                             f"got {self.poll_seconds}")
        self.poll_seconds = int(self.poll_seconds)
        for name in ("loss", "delay_ms"):
            values = dict(getattr(self, name))
            missing = [p for p in PLC_NAMES if p not in values]
            extra = sorted(set(values) - set(PLC_NAMES))
            if missing or extra:
                raise ValueError(f"{name} must name PLC1 to PLC9 exactly; missing {missing}, "
                                 f"unknown {extra}")
            setattr(self, name, {p: float(values[p]) for p in PLC_NAMES})
        if any(not 0.0 <= v < 1.0 for v in self.loss.values()):
            raise ValueError("loss values are probabilities in [0, 1)")
        if any(v < 0 for v in self.delay_ms.values()) or self.jitter_ms < 0:
            raise ValueError("delays and jitter must not be negative")
        self.jitter_ms = float(self.jitter_ms)

    @classmethod
    def default(cls) -> "NetParams":
        return cls()

    @classmethod
    def from_measured(cls, poll_seconds: float, loss: dict[str, float], delay_ms: dict[str, float],
                      jitter_ms: float) -> "NetParams":
        """Renderer parameters from measured link values (the DHALSIM calibration).

        The measured poll period need not divide the hour, so it snaps to the nearest divisor of
        3600 that keeps a poll on the top of every hour. A measured `scada` link joins each PLC
        link, because every poll frame crosses both: the drop probabilities combine as
        independent losses and the one-way delays add."""
        divisors = [d for d in range(1, 3601) if 3600 % d == 0]
        poll = min(divisors, key=lambda d: (abs(d - float(poll_seconds)), d))
        s_loss, s_delay = float(loss.get("scada", 0.0)), float(delay_ms.get("scada", 0.0))
        return cls(poll_seconds=poll,
                   loss={p: 1.0 - (1.0 - float(loss[p])) * (1.0 - s_loss) for p in PLC_NAMES},
                   delay_ms={p: float(delay_ms[p]) + s_delay for p in PLC_NAMES},
                   jitter_ms=float(jitter_ms))

    @classmethod
    def load(cls, path: str | Path) -> "NetParams":
        """Read a parameter file. Keys other than the four fields (a note on the source, for
        example) are ignored. A measured file, with a `scada` link or a poll period that does not
        divide the hour, goes through `from_measured`."""
        data = json.loads(Path(path).read_text())
        fields = {k: data[k] for k in FIELDS if k in data}
        measured = ("scada" in fields.get("loss", {}) or "scada" in fields.get("delay_ms", {})
                    or 3600 % int(round(float(fields.get("poll_seconds", 300)))))
        return cls.from_measured(**fields) if measured else cls(**fields)

    def to_dict(self) -> dict:
        return {"poll_seconds": self.poll_seconds, "loss": dict(self.loss),
                "delay_ms": dict(self.delay_ms), "jitter_ms": self.jitter_ms}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path
