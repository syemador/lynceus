"""Reference knowledge the agents may retrieve: MITRE ATT&CK for ICS techniques that the
detected behaviors map to, and the plant context for each dataset.

Technique IDs and names follow https://attack.mitre.org/techniques/ics/ .
"""
from __future__ import annotations

TECHNIQUES = {
    "T0856": ("Spoof Reporting Message",
              "False telemetry is sent so operators or controllers see a wrong process state; "
              "replayed sensor readings are one form."),
    "T0832": ("Manipulation of View",
              "The operator's view of the process is altered to hide what the process is doing."),
    "T0836": ("Modify Parameter",
              "Controller parameters such as setpoints, thresholds or PID gains are changed."),
    "T0831": ("Manipulation of Control",
              "Physical control is changed: pumps or valves are driven against plant logic."),
    "T0855": ("Unauthorized Command Message",
              "Commands are sent to a controller by an unauthorized party or outside "
              "the expected operating context."),
    "T0830": ("Adversary-in-the-Middle",
              "The attacker sits between controller and field device or HMI and alters traffic."),
    "T0814": ("Denial of Service",
              "Traffic floods or malformed messages stop devices from responding."),
    "T0846": ("Remote System Discovery",
              "Network scanning to find controllers and field devices."),
    "T0888": ("Remote System Information Discovery",
              "Querying devices for identity, function support and configuration."),
    "T0861": ("Point & Tag Identification",
              "Reading a controller's registers and tags to learn what each value controls."),
    "T0801": ("Monitor Process State", "Collecting process values to understand the plant."),
    "T0827": ("Loss of Control", "Operators can no longer command the process."),
    "T0879": ("Damage to Property", "Physical damage such as tank overflow or equipment wear."),
}

# which techniques a detector's finding is evidence for
DETECTOR_TECHNIQUES = {
    "replay": ["T0856", "T0832"],
    "control_rule": ["T0831", "T0836", "T0856"],
    "novel_state": ["T0855", "T0831"],
    "residual": ["T0856", "T0831", "T0836"],
    "unknown_master": ["T0855"],
    "new_pair": ["T0855", "T0846"],
    "unusual_function": ["T0855", "T0888"],
    "rate_burst": ["T0814"],
    "exception_storm": ["T0846", "T0888"],
    "honeypot_discovery": ["T0846", "T0888"],
    "honeypot_read": ["T0861", "T0801"],
    "honeypot_write": ["T0855", "T0836"],
}

GAS_CLASS_TECHNIQUES = {
    "NMRI": ["T0856"], "CMRI": ["T0856", "T0832"], "MSCI": ["T0855", "T0831"],
    "MPCI": ["T0836", "T0855"], "MFCI": ["T0855"], "DoS": ["T0814"], "Recon": ["T0846", "T0888"],
}

PLANT_CONTEXT = {
    "batadal": (
        "C-Town water distribution network (BATADAL). Seven tanks T1-T7, eleven pumps PU1-PU11 "
        "and the flow-control valve V2. Each pump or valve switches on the level of one tank "
        "(rules in CTOWN.INP [CONTROLS]): PU1/PU2/PU3 at T1, V2 at T2, PU4/PU5 at T3, PU6/PU7 at "
        "T4, PU8/PU9 at T5, PU10/PU11 at T7. Readings are hourly. Columns: L_ tank level (m), "
        "F_ flow (L/s), S_ status (0/1), P_J junction pressure (m) at pump suction and discharge."),
    "gas": (
        "Mississippi State laboratory gas pipeline: an airtight pipe with a compressor (pump), a "
        "pressure meter and a solenoid relief valve under PID control, polled over Modbus by the "
        "HMI. Each record is one Modbus command or response with its network fields and, where "
        "present, setpoint, PID parameters, control mode, pump, solenoid and pressure."),
    "modbus": "Modbus/TCP packet capture parsed into one record per request or response.",
    "honeypot": (
        "Modbus/TCP honeypot: decoy PLCs (PLC10 on unit 10, PLC11 on unit 11) placed on the "
        "control network. No legitimate system is configured to contact them, so every request "
        "comes from an attacker or a misconfigured host. Each record is one connection or request "
        "with the source address, unit, function code, register address and written values."),
}
