"""Alert and incident records shared by every detector, the fusion step and the agents.

Evidence IDs are stable strings that resolve in the EvidenceStore:
  batadal:<split>:<ISO hour>          one hourly SCADA row
  gas:<row index>                     one gas pipeline Modbus transaction
  modbus:<capture>:<packet index>     one Modbus/TCP packet from a pcap
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class Alert:
    dataset: str
    layer: str  # "network" or "process"
    detector: str
    asset: str  # zone, host pair, or device address
    t_start: str  # ISO timestamp
    t_end: str
    score: float
    evidence: list[str]
    features: list[str] = field(default_factory=list)  # sensors or fields that drove the score
    detail: str = ""
    alert_id: str = ""

    def __post_init__(self):
        if not self.alert_id:
            key = f"{self.dataset}|{self.layer}|{self.detector}|{self.asset}|{self.t_start}|{self.t_end}"
            self.alert_id = "A-" + hashlib.sha1(key.encode()).hexdigest()[:10]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Incident:
    incident_id: str
    dataset: str
    asset: str
    t_start: str
    t_end: str
    layers: list[str]
    score: float
    alerts: list[Alert]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alerts"] = [a.to_dict() for a in self.alerts]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
