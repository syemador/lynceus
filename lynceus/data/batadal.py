"""BATADAL (C-Town water distribution) loaders and attack labels.

Files come from https://www.batadal.net/data.html (see scripts/fetch_data.sh):
  dataset03: one year of normal operation (training set 1)
  dataset04: six months with seven attacks, partially labeled (training set 2)
  test:      three months with seven attacks, unlabeled in the file

The attack windows below are transcribed from the tables published on the
BATADAL site (Attacks_TrainingDataset2.png and Attacks_TestDataset.png).
Start and end hours are inclusive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "batadal"

FILES = {
    "train1": "BATADAL_dataset03.csv",
    "train2": "BATADAL_dataset04.csv",
    "test": "BATADAL_test_dataset.csv",
}


@dataclass(frozen=True)
class Attack:
    attack_id: int
    split: str
    start: str  # "dd/mm/YYYY HH"
    end: str
    description: str
    targets: tuple[str, ...]  # tanks, pumps, valves physically affected
    concealed: tuple[str, ...] = field(default_factory=tuple)  # readings spoofed

    @property
    def t_start(self) -> pd.Timestamp:
        return pd.to_datetime(self.start, format="%d/%m/%Y %H")

    @property
    def t_end(self) -> pd.Timestamp:
        return pd.to_datetime(self.end, format="%d/%m/%Y %H")


ATTACKS: list[Attack] = [
    Attack(1, "train2", "13/09/2016 23", "16/09/2016 00",
           "Attacker changes L_T7 thresholds (which control PU10/PU11) by altering SCADA transmission to PLC9. Low levels in T7.",
           ("T7", "PU10", "PU11"), ("L_T7",)),
    Attack(2, "train2", "26/09/2016 11", "27/09/2016 10", "Like attack 1.",
           ("T7", "PU10", "PU11"), ("L_T7", "F_PU10", "S_PU10", "F_PU11", "S_PU11")),
    Attack(3, "train2", "09/10/2016 09", "11/10/2016 20",
           "Attack alters L_T1 readings sent by PLC2 to PLC1, which reads a constant low level and keeps pumps PU1/PU2 ON. Overflow in T1.",
           ("T1", "PU1", "PU2"), ("L_T1",)),
    Attack(4, "train2", "29/10/2016 19", "02/11/2016 16", "Like attack 3.",
           ("T1", "PU1", "PU2"), ("L_T1", "F_PU1", "S_PU1", "F_PU2", "S_PU2")),
    Attack(5, "train2", "26/11/2016 17", "29/11/2016 04",
           "Working speed of PU7 reduced to 0.9 of nominal speed causes lower water levels in T4.",
           ("PU7", "T4")),
    Attack(6, "train2", "06/12/2016 07", "10/12/2016 04", "Like attack 5, but speed reduced to 0.7.",
           ("PU7", "T4"), ("L_T4",)),
    Attack(7, "train2", "14/12/2016 15", "19/12/2016 04", "Like attack 6.",
           ("PU7", "T4"), ("L_T1", "F_PU1", "S_PU1", "F_PU2", "S_PU2")),
    Attack(8, "test", "16/01/2017 09", "19/01/2017 06",
           "Attacker changes L_T3 thresholds (which control PU4/PU5) by gaining control of PLC3. Low levels in T3.",
           ("T3", "PU4", "PU5"), ("L_T3", "F_PU4", "S_PU4", "F_PU5", "S_PU5")),
    Attack(9, "test", "30/01/2017 08", "02/02/2017 00",
           "Attack alters L_T2 readings arriving to PLC3, which reads a low level and keeps valve V2 OPEN, leading T2 to overflow.",
           ("T2", "V2"), ("L_T2",)),
    Attack(10, "test", "09/02/2017 03", "10/02/2017 09", "Malicious activation of pump PU3.", ("PU3",)),
    Attack(11, "test", "12/02/2017 01", "13/02/2017 07", "Like attack 10.", ("PU3",)),
    Attack(12, "test", "24/02/2017 05", "28/02/2017 08", "Like attack 9.",
           ("T2", "V2"), ("L_T2", "F_V2", "S_V2", "P_J14", "P_J422")),
    Attack(13, "test", "10/03/2017 14", "13/03/2017 21",
           "Attacker changes L_T7 thresholds (which control PU10/PU11) by gaining control of PLC5, causing the pumps to switch ON/OFF continuously.",
           ("T7", "PU10", "PU11"), ("L_T7", "F_PU10", "S_PU10", "F_PU11", "S_PU11", "P_J14", "P_J422")),
    Attack(14, "test", "25/03/2017 20", "27/03/2017 01",
           "Alteration of T4 signal arriving to PLC6. Overflow in T6.", ("T4", "T6")),
]


def load(split: str) -> pd.DataFrame:
    """Return the split indexed by hourly timestamp, sensor columns only plus `label`.

    `label` is 1 inside a published attack window and 0 elsewhere (train1 is all 0).
    """
    df = pd.read_csv(RAW / FILES[split], skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    ts = pd.to_datetime(df.pop("DATETIME").str.strip(), format="%d/%m/%y %H")
    df.index = pd.DatetimeIndex(ts, name="time")
    df = df.drop(columns=[c for c in ("ATT_FLAG",) if c in df.columns])
    # training set 1 has full float precision, the other files two decimals:
    # round everything to two decimals so the splits share one resolution
    df = df.astype(float).round(2)
    df["label"] = 0
    for a in ATTACKS:
        if a.split == split:
            df.loc[a.t_start:a.t_end, "label"] = 1
    return df


def attacks(split: str) -> list[Attack]:
    return [a for a in ATTACKS if a.split == split]


def sensors(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "label"]
