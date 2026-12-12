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
    "T0804": ("Block Reporting Message",
              "Stopping reporting messages, such as a PLC's replies to the SCADA server's polls, "
              "from reaching their destination."),
    "T0815": ("Denial of View",
              "Keeping operators from seeing the process, for example by cutting the readings a "
              "station reports."),
    "T0889": ("Modify Program",
              "Changing or adding a program on a controller so that it drives the process "
              "differently."),
}

# which techniques a detector's finding is evidence for
DETECTOR_TECHNIQUES = {
    "replay": ["T0856", "T0832"],
    "control_rule": ["T0831", "T0836", "T0856"],
    "novel_state": ["T0855", "T0831"],
    "residual": ["T0856", "T0831", "T0836"],
    "replay_corr": ["T0856", "T0832"],
    "historian_wire": ["T0856", "T0832", "T0830"],
    "modbus_write": ["T0855", "T0836"],
    "ip_mac_change": ["T0830"],
    "unknown_master": ["T0855"],
    "new_pair": ["T0855", "T0846"],
    "unusual_function": ["T0855", "T0888"],
    "rate_burst": ["T0814"],
    "exception_storm": ["T0846", "T0888"],
}

PLANT_CONTEXT = {
    "batadal": (
        "C-Town water distribution network (BATADAL). Seven tanks T1-T7, eleven pumps PU1-PU11 "
        "and the flow-control valve V2. Each pump or valve switches on the level of one tank "
        "(rules in CTOWN.INP [CONTROLS]): PU1/PU2/PU3 at T1, V2 at T2, PU4/PU5 at T3, PU6/PU7 at "
        "T4, PU8/PU9 at T5, PU10/PU11 at T7. Readings are hourly. Columns: L_ tank level (m), "
        "F_ flow (L/s), S_ status (0/1), P_J junction pressure (m) at pump suction and discharge."),
    "modbus": "Modbus/TCP packet capture parsed into one record per request or response.",
}
