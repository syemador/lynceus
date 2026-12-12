"""Network calibration of the modeled control network against DHALSIM's normal batches.

    loss       per link, the median over the 53 normal batches of network_loss_data.csv. DHALSIM
               documents these values as percentages (0 to 100) and hands them to Mininet's
               TCLink, which applies them with netem; NetParams holds them as fractions.
    delay_ms   per link, the median over the batches of network_delay_data.csv (milliseconds of
               netem delay on the link).
    poll_seconds
               the SCADA server's poll period in plant seconds, measured on the SCADA capture of
               normal batch 0: per PLC, the median interval between successive polls (one poll is
               one TCP connection carrying the server's Read Tag requests to that PLC), in
               wall-clock seconds; the median over the PLCs, converted to plant time with the
               median wall-clock length of one 300-second iteration from the same batch's
               historian timestamps. DHALSIM's SCADA server polls on its own wall-clock timer, so
               the period in plant time follows from how fast the emulation ran.
    jitter_ms  the spread of the SCADA server's request-to-reply time on the same capture: per
               PLC, 1.4826 times the median absolute deviation, then the median over the PLCs.
               DHALSIM configures no jitter of its own; this is what the emulation showed.

The links are named as in DHALSIM's tables: PLC1 to PLC9 and scada (the SCADA server's link).
`run` writes exactly the four NetParams fields to `out`, and every intermediate value to a
second file next to it (`<name>.detail.json`) for the calibration figure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import enip, plant as P
from .cases import Clock

CAPTURE_BATCH = P.CAPTURE_BATCH
MAD_SCALE = 1.4826


@dataclass
class _NetParams:
    """Stand-in with the shared field names, used while lynceus.ctnet.params is absent."""
    poll_seconds: int = 300
    loss: dict = field(default_factory=dict)
    delay_ms: dict = field(default_factory=dict)
    jitter_ms: float = 0.0


def _netparams_class():
    try:
        from ..ctnet.params import NetParams
        return NetParams
    except ImportError:
        return _NetParams


def _robust_spread(x: np.ndarray) -> float:
    return float(MAD_SCALE * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def run(root: Path, out: Path):
    """Calibrate from the archive under root, write the NetParams JSON to out, return NetParams."""
    root, out = Path(root), Path(out)
    base = root / P.NORMAL_DIR
    loss = pd.read_csv(base / "network_loss_data.csv")
    delay = pd.read_csv(base / "network_delay_data.csv")
    loss_frac = {c: round(float(loss[c].median()) / 100.0, 10) for c in loss.columns}
    delay_ms = {c: round(float(delay[c].median()), 6) for c in delay.columns}

    bdir = base / "output" / f"batch_{CAPTURE_BATCH}"
    stamps = (pd.read_csv(bdir / "scada_values.csv", usecols=["iteration", "timestamp"])
              .drop_duplicates("iteration", keep="last").set_index("iteration").sort_index()["timestamp"])
    cap = enip.read_capture(bdir / "scada-eth0.pcap")
    clock = Clock.from_historian(stamps, cap.start)
    wall_step = float(np.median(np.diff(clock.wall)))

    polls = cap.connections[(cap.connections.client == P.LOCAL_IP)
                            & cap.connections.server.isin(P.PLC_OF_IP)
                            & (cap.connections.server != P.PUBLIC_IP["SCADA"])]
    m = cap.messages
    req = m[m.is_request & (m.src == P.LOCAL_IP) & (m.pair >= 0)]
    latency = (m.time.to_numpy()[req.pair.to_numpy()] - req.time.to_numpy()) * 1000.0
    lat = pd.Series(latency, index=req.dst.map(P.PLC_OF_IP).to_numpy())
    poll_wall, poll_plant, spread, lat_median, unanswered = {}, {}, {}, {}, {}
    for ip, g in polls.groupby("server", sort=True):
        plc = P.PLC_OF_IP[ip]
        gaps = np.diff(np.sort(g.time.to_numpy()))
        if len(gaps) == 0:
            continue
        poll_wall[plc] = float(np.median(gaps))
        poll_plant[plc] = poll_wall[plc] / wall_step * P.STEP_SECONDS
        unanswered[plc] = float((g.replies == 0).mean())
        x = lat[lat.index == plc].to_numpy()
        spread[plc] = _robust_spread(x)
        lat_median[plc] = float(np.median(x)) if len(x) else float("nan")
    if not poll_wall:
        raise ValueError(f"{bdir / 'scada-eth0.pcap'}: no polls of the SCADA server to measure")
    poll_seconds = int(round(float(np.median(list(poll_wall.values()))) / wall_step * P.STEP_SECONDS))
    jitter = round(float(np.nanmedian(list(spread.values()))), 4)

    fields = {"poll_seconds": poll_seconds, "loss": loss_frac, "delay_ms": delay_ms, "jitter_ms": jitter}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fields, indent=2) + "\n")
    q = lambda s: {"median": float(s.median()), "p10": float(s.quantile(0.1)),
                   "p90": float(s.quantile(0.9)), "min": float(s.min()), "max": float(s.max())}
    detail = {
        "batches": int(len(loss)),
        "loss_percent": {c: q(loss[c]) for c in loss.columns},
        "delay_ms": {c: q(delay[c]) for c in delay.columns},
        "capture": (bdir / "scada-eth0.pcap").relative_to(root).as_posix(),
        "capture_frames": cap.frames,
        "wall_seconds_per_iteration": round(wall_step, 6),
        "poll_wall_seconds": {k: round(v, 6) for k, v in poll_wall.items()},
        "poll_plant_seconds": {k: round(v, 3) for k, v in poll_plant.items()},
        "reply_ms_median": {k: round(v, 4) for k, v in lat_median.items()},
        "reply_ms_spread": {k: round(v, 4) for k, v in spread.items()},
        "unanswered_poll_fraction": {k: round(v, 6) for k, v in unanswered.items()},
    }
    out.with_name(out.stem + ".detail.json").write_text(json.dumps(detail, indent=2) + "\n")
    cls = _netparams_class()  # the file keeps the measured values; the renderer snaps and folds them
    return cls.from_measured(**fields) if hasattr(cls, "from_measured") else cls(**fields)
