"""Mississippi State gas pipeline dataset (Morris, Turnipseed), IanArffDataset.arff.

Each row is one Modbus transaction captured on the pipeline's serial link, carrying the
network fields (slave address, function code, length, CRC rate, command/response, time)
and, for commands and responses that hold them, the process fields (setpoint, PID
parameters, control mode and scheme, pump, solenoid, pressure measurement).

Source: http://www.ece.uah.edu/~thm0009/icsdatasets/IanArffDataset.arff
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "gas" / "IanArffDataset.arff"

# categorized result codes, from the dataset's documentation (Turnipseed 2015)
CLASSES = {
    0: ("Normal", "normal operation"),
    1: ("NMRI", "naive malicious response injection"),
    2: ("CMRI", "complex malicious response injection"),
    3: ("MSCI", "malicious state command injection"),
    4: ("MPCI", "malicious parameter command injection"),
    5: ("MFCI", "malicious function code injection"),
    6: ("DoS", "denial of service"),
    7: ("Recon", "reconnaissance"),
}

NETWORK = ["address", "function", "length", "crc rate", "command response"]
PROCESS = ["setpoint", "gain", "reset rate", "deadband", "cycle time", "rate",
           "system mode", "control scheme", "pump", "solenoid", "pressure measurement"]


def load() -> pd.DataFrame:
    lines = RAW.read_text().splitlines()
    cols, start = [], 0
    for i, line in enumerate(lines):
        low = line.lower()
        if low.startswith("@attribute"):
            cols.append(line.split("'")[1] if "'" in line else line.split()[1])
        if low.startswith("@data"):
            start = i + 1
            break
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), header=None, names=cols,
                     na_values="?")
    df = df.rename(columns={"categorized result": "label"})
    df["label"] = df["label"].astype(int)
    return df.drop(columns=["binary result", "specific result"])


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Add features that need the previous transactions: timing and last-known state."""
    out = df.copy()
    out["dt"] = out["time"].diff().fillna(0).clip(lower=0)
    out["dt_roll"] = out["dt"].rolling(20, min_periods=1).mean()
    out["prev_function"] = out["function"].shift().fillna(-1)
    out["prev_address"] = out["address"].shift().fillna(-1)
    out["prev_length"] = out["length"].shift().fillna(-1)
    out["last_pressure"] = out["pressure measurement"].ffill()
    out["last_setpoint"] = out["setpoint"].ffill()
    out["pressure_gap"] = out["last_pressure"] - out["last_setpoint"]
    return out


NETWORK_CTX = NETWORK + ["dt", "dt_roll", "prev_function", "prev_address", "prev_length"]
PROCESS_CTX = PROCESS + ["last_pressure", "last_setpoint", "pressure_gap"]
