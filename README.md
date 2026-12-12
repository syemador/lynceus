# LYNCEUS

LYNCEUS detects attacks on industrial control systems in two layers at once: the network traffic between controllers and supervisory hosts, and the physical process values the controllers report (pressure, flow, tank level). Every incident goes to AI agents that triage it, investigate it by pivoting through the evidence, and explain it to the operator with every claim tied to a record. A red-team agent attacks a hydraulic simulation of the plant until it has tried every attack on the plant's attack surface, so the detection gaps show up before an attacker finds them, and a Modbus/TCP honeypot of decoy controllers turns any contact from an intruder into an alert.

LYNCEUS runs on one machine. The agents use an open-weight model that LYNCEUS serves on the same machine through llama.cpp, so plant telemetry never leaves it, and one setup script plus one command rebuild every table, figure and video in this README.

The name comes from Lynceus, the Argonaut whose sight reached beneath the earth and who spotted Castor and Pollux waiting in ambush inside a hollow oak. LYNCEUS looks past the readings an attacker replays to the operator and checks them against the network traffic and the sensors the attacker does not control.

## Contents

- [What LYNCEUS does](#what-lynceus-does)
- [How it works](#how-it-works)
  - [Data sources](#data-sources)
  - [Detection](#detection)
  - [Alerts, fusion and the evidence store](#alerts-fusion-and-the-evidence-store)
  - [Investigation agents](#investigation-agents)
  - [Local model](#local-model)
  - [Live attack view](#live-attack-view)
  - [Red-team campaign](#red-team-campaign)
  - [Honeypot](#honeypot)
- [Results](#results)
- [Quick start](#quick-start)
- [Command reference](#command-reference)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Repository layout](#repository-layout)
- [Current reach of the design](#current-reach-of-the-design)
- [Glossary](#glossary)
- [References](#references)

## What LYNCEUS does

An attack on a water utility leaves traces in two places. The network carries the attacker's commands and reconnaissance. The process carries the physical effect: a pump that runs when it should not, a tank that drains, a pressure that no longer matches the pump's reported state. Attackers who know this hide the physical effect by replaying old sensor readings to the operator's screen, so a monitor that watches only one layer misses the attack.

LYNCEUS covers both layers and the work an analyst does after an alarm:

1. **Detect.** Process detectors read the plant's sensor values; network detectors read Modbus traffic and the honeypot's request log.
2. **Fuse.** Alerts on the same asset and overlapping time join one incident, and an incident with alerts from both layers ranks higher.
3. **Investigate.** Three agents triage the incident, pivot through telemetry, baselines and controller logic, and write a report mapped to MITRE ATT&CK for ICS. A validator rejects any claim that cites a record the evidence store does not hold. The agents run on a local open-weight model.
4. **Attack itself.** A red-team agent runs every attack on a hydraulic simulation of the plant, escalates how it hides each harmful attack, and records which ones LYNCEUS misses.
5. **Deceive.** Decoy PLCs answer like pumping-station controllers; no legitimate system talks to them, so every request they receive is an alert.

```mermaid
flowchart LR
  subgraph Sources["Data sources"]
    B["BATADAL C-Town<br/>hourly SCADA readings"]
    S["C-Town hydraulic simulation<br/>EPANET through WNTR"]
    G["Mississippi State gas pipeline<br/>Modbus transactions"]
    P["Modbus/TCP packet captures"]
    H["Honeypot<br/>decoy PLC request log"]
  end
  subgraph Detect["Detection"]
    D1["Process detectors<br/>residual, control rule,<br/>never-seen state, replay"]
    D2["Cross-layer classifiers<br/>network fields and<br/>process fields"]
    D3["Modbus rules<br/>unknown master, new pair,<br/>unusual function code"]
    D4["Honeypot contacts<br/>discovery, read, write"]
  end
  B --> D1
  S --> D1
  G --> D2
  P --> D3
  H --> D4
  D1 & D2 & D3 & D4 --> A["Common alert record"]
  A --> F["Fusion<br/>same asset, overlapping time"]
  F --> E[("Evidence store<br/>records, alerts, incidents")]
  E --> T["Triage agent"] --> I["Investigation agent"] --> X["Explanation agent"]
  Q["Local model<br/>Qwen3.6-35B-A3B on llama.cpp<br/>127.0.0.1 only"] -.-> T & I & X
  X --> R["Incident report<br/>every claim cited"]
  E --> L["Live attack view"]
  R --> L
```

## How it works

### Data sources

| Source | Layer | What LYNCEUS does with it |
|---|---|---|
| [BATADAL](https://www.batadal.net/data.html) (C-Town water network) | Process: 7 tank levels, 11 pumps, 1 valve, 12 junction pressures, hourly | Fits the process detectors on the attack-free year, tunes them on training set 2, scores them once on the test set |
| [Mississippi State gas pipeline](https://sites.google.com/a/uah.edu/tommy-morris-uah/ics-data-sets) | Network and process in the same Modbus transaction | Trains one classifier on the network fields and one on the process fields of each transaction |
| Modbus/TCP packet captures | Network | Learns which hosts act as masters and which function codes each pair uses, then flags departures |
| C-Town hydraulic simulation | Process | Runs the red-team campaign: the EPANET model of C-Town (CTOWN.INP) simulated with WNTR, week by week, with and without each attack |
| Honeypot log | Network | Records every connection and request the decoy PLCs receive |

`python -m lynceus fetch` downloads BATADAL and the gas pipeline set into `data/raw/`, resumes a broken download and checks every file against its SHA-256 hash; the setup script runs it for you.

### Detection

**Process detectors (BATADAL and the simulation).** Four detectors read the hourly sensor values. All four are fitted on attack-free data only.

- *Residual model.* One gradient-boosted regressor per continuous sensor predicts the sensor from every other sensor and the hour of day. A sustained prediction error means the readings no longer agree with each other, the pattern that manipulated pumps and spoofed or replayed readings produce. Smoothing, threshold and minimum duration were tuned on BATADAL training set 2, never on the test set.
- *Control rule.* Each pump and the valve switch on the level of one tank, with the thresholds written in the `[CONTROLS]` section of CTOWN.INP. A reported pump state that contradicts the reported tank level raises an alarm.
- *Never-seen state.* A pump that never ran during the attack-free year raises an alarm when it runs.
- *Replay.* A 12-hour block of a zone's readings that repeats an earlier block exactly is the signature of a replay attack.

**Cross-layer classifiers (gas pipeline).** Each Modbus transaction carries network fields (slave address, function code, length, CRC rate, command or response) and, where present, process fields (setpoint, PID gains, control mode, pump, solenoid, pressure). One classifier reads the network fields plus the timing between transactions; a second reads the process fields plus the last known pressure and setpoint. The first 70% of the capture trains both; the last 30% is held out.

**Modbus/TCP rules (packet captures).** From attack-free traffic LYNCEUS learns the master hosts, the master-to-slave pairs, the function codes each pair uses and each master's peak request rate. LYNCEUS then flags an unknown master, a new pair, an unusual function code (a write or a diagnostic on a pair that only ever read), a request-rate burst and a storm of exception responses.

**Honeypot contacts.** Any request to a decoy PLC is an alert: a write scores 10, a read 7 and discovery (device identification, diagnostics, unit sweeps, unsupported function codes, bare TCP connects) 6.

### Alerts, fusion and the evidence store

Every detector emits the same alert record: dataset, layer (network or process), detector, asset, start and end time, score, the IDs of the evidence records, the sensors or fields that drove the score, and a sentence of detail. Fusion joins alerts on the same asset whose windows overlap or sit within a gap (6 hours for hourly SCADA data, 30 seconds for gas pipeline transactions, 60 seconds for network data) into one incident. An incident that holds both layers scores 1.5 times higher, and each additional independent detector adds 10%.

The evidence store is a SQLite file (`data/processed/evidence.sqlite`) holding every record an alert cites, every alert, every incident and every agent report. Record IDs name their source: `batadal:test:2017-01-16T11:00:00`, `gas:235467`, `modbus:capture:42`, `honeypot:17`. Ground-truth labels never enter the store, so the agents cannot read them.

### Investigation agents

Three agents work each incident in turn. Each one calls read-only tools and answers with a JSON object, and every claim in it lists the IDs that support it.

```mermaid
sequenceDiagram
  participant F as Fusion
  participant T as Triage agent
  participant I as Investigation agent
  participant S as Evidence store
  participant X as Explanation agent
  participant V as Citation check
  F->>T: incident
  T->>S: get_incident, concurrent_alerts, plant_context
  T->>V: severity, verdict, cited rationale
  V-->>T: unknown IDs get one repair round
  T->>I: verdict investigate
  loop pivots
    I->>S: telemetry_window, baseline_profile, nearest_baseline_states,<br/>control_logic, pump_pressure_agreement, concurrent_alerts
  end
  I->>V: hypothesis, pivots, findings
  I->>X: triage and investigation results
  X->>S: lookup_techniques, get_records
  X->>V: report with ATT&CK for ICS techniques
  V-->>X: pass
```

| Tool | What it returns |
|---|---|
| `get_incident`, `get_alert`, `get_records` | The incident, its alerts and the records they cite |
| `telemetry_window` | Readings of one dataset between two times, evenly sampled |
| `concurrent_alerts` | Alerts on any asset in the same window |
| `baseline_profile` | Mean, spread and percentiles of a sensor over the attack-free year |
| `nearest_baseline_states` | The closest normal hours to a given hour, and how unusual the distance is |
| `control_logic` | A pump's or the valve's switching thresholds from CTOWN.INP |
| `pump_pressure_agreement` | Whether a station's discharge pressure still follows its reported pump state; the pressure sensor is a separate device, so it shows the actual pump state when the status readings are replayed |
| `plant_context` | The plant, its zones, and the gas pipeline's attack classes |
| `lookup_techniques` | MITRE ATT&CK for ICS techniques for a detector or an attack class |

The investigation prompt tells the agent that replay attacks make concealed signals look normal, so the one signal that deviates may be the only honest witness, and that it has to test both explanations before choosing. On BATADAL test attack 8, `pump_pressure_agreement` reports that the correlation between the T3 station's reported pump state and its discharge pressure falls from 0.96 in the baseline year to 0.31 during the incident. For 8 hours the pumps read off while the pressure stays high, and for 15 hours they read on while it stays low. The attacker replayed the PU4 readings in that attack, and the pressure sensor is the one witness the replay does not cover.

### Local model

Every agent role sends its requests to a model server on the same machine, bound to 127.0.0.1, so no incident data, telemetry or report leaves the machine.

| Part | Choice |
|---|---|
| Model | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (Apache 2.0): a mixture-of-experts model with 35B parameters, 3B of them active per token |
| File | `Qwen3.6-35B-A3B-Q4_K_M.gguf` from [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) at revision `52f9f9b8`, 19.1 GiB, SHA-256 `f4ffe03c...ed8c8` |
| Server | [llama.cpp](https://github.com/ggml-org/llama.cpp) build `b13209`, `llama-server` with the model's own chat template (`--jinja`), a 65,536-token context and one request slot, started with `--offline` and with its monitoring endpoint off |
| Sampling | Qwen's settings for non-thinking mode (temperature 0.7, top-p 0.8, top-k 20, thinking off) without Qwen's presence penalty, because the penalty pushes the model away from repeating the digits of the record IDs it cites; seed 7 on every request; at most 4,096 tokens per answer |
| Reference machine | Windows 11 laptop with an 8 GB NVIDIA GeForce RTX 4060 and 32 GB of RAM |

The model file is larger than the GPU's memory. A mixture-of-experts model reads only a few of its experts for each token, so llama.cpp keeps attention, the shared weights and the context cache on the GPU and leaves expert weights in system RAM. Only 10 of the model's 40 layers use full attention, so the 65,536-token context costs little GPU memory. LYNCEUS starts the server, waits until it serves the model, and stops it when the command that needed it finishes; a server that was already running keeps running.

```mermaid
flowchart TD
  C["investigate, eval-agents, doctor<br/>or reproduce needs the model"] --> H{"Server on 127.0.0.1:8080?"}
  H -- "serves the configured model" --> U["Use it"]
  H -- "another program" --> E["Stop with an error naming<br/>model.port in config.yaml"]
  H -- "nothing" --> S["Start llama-server with the setting<br/>that last loaded on this machine"]
  S --> F{"Loaded?"}
  F -- yes --> K["Store the setting, run the agents,<br/>stop the server afterwards"]
  F -- "out of GPU memory" --> N["Keep the experts of more layers<br/>in system RAM: 16, 24 ... 40"]
  N --> S
```

On the first start, llama.cpp sizes the GPU's share of the model itself (`--fit`). If that start runs out of GPU memory, LYNCEUS keeps the experts of the first 16, 24, 28, 32, 36 and then all 40 layers in system RAM until the model loads, and stores the setting that worked.

A model served locally does not always return its tool calls in the structured form the agent loop expects, so the chat layer (`lynceus/agents/chat.py`) repairs each case before the loop sees it:

- reasoning text in an answer is removed;
- a tool call written as text, in either of Qwen's formats (JSON inside `<tool_call>`, or `<function=...>` with `<parameter=...>` blocks), becomes a normal tool call;
- malformed arguments are repaired when the fix is mechanical (a code fence, a trailing comma) and otherwise sent back to the model with what was wrong;
- a call to a tool the role does not have comes back with the list of valid tools;
- each tool result is clipped, and the oldest tool results give way when a conversation outgrows the context window;
- a request that fails on the connection is retried.

`python -m lynceus doctor` checks the whole chain, including a test request that asks the model to call a tool and checks the parsed call. A hosted OpenAI-compatible endpoint still works through `config.yaml` ([configuration](#configuration)); nothing in the pipeline needs one.

### Live attack view

`python -m lynceus demo` writes `demo/lynceus_live.html`, one page that replays the BATADAL test set hour by hour. The page needs no server and no network access: the fonts are embedded in it.

- The C-Town schematic, drawn from CTOWN.INP, rings a zone in red when LYNCEUS raises an alarm there and in dashed amber while an attack runs undetected. Tanks, pumps and pressure sensors turn violet while the attacker replays their readings.
- The compromise graph shows each attack's path from the attacker through the controller it took over to the pumps and tank it drives, the replayed readings that reach the operator's screen, and the hour LYNCEUS detected it.
- The zone trend plots the tank level, the pumps' reported state and the discharge pressure, so the disagreement between replayed readings and the pressure sensor is visible as it happens.
- The alarm feed lists alerts as they open, and the incident panel shows the agents' finding once an investigation has run.

"Show what the attacker did" switches the published attack descriptions on and off, so the same replay shows the attacker's view or only what an operator with LYNCEUS sees.

![LYNCEUS live view during BATADAL attack 8](docs/live-view.png)

### Red-team campaign

`python -m lynceus redteam` runs an attack agent against the hydraulic simulation of C-Town while LYNCEUS watches the simulated SCADA data. Every action runs only inside the simulation. The plant's attack surface holds 54 actions:

- changing a pump's or the valve's switching thresholds through a program download to its PLC (MITRE ATT&CK for ICS T0843 Program Download, T0836 Modify Parameter);
- commanding a pump or the valve on or off from the SCADA server (T0855 Unauthorized Command Message);
- falsifying a tank level on the link between two PLCs (T0830 Adversary-in-the-Middle).

```mermaid
flowchart TD
  S["Attack surface<br/>54 actions"] --> N{"Untried action left?"}
  N -- no --> D["Coverage complete<br/>results file, video page"]
  N -- yes --> R["Simulate the week with and without the attack<br/>one seed per action"]
  R --> L0["Concealment: none"]
  L0 --> J["LYNCEUS reads what SCADA reports"]
  J --> H{"Did the attack harm the process?"}
  H -- no --> N
  H -- yes --> Q{"Alarm during the attack?"}
  Q -- "no: detection gap" --> N
  Q -- yes --> M{"Stronger concealment left?"}
  M -- yes --> L1["Next level: replay, noisy replay,<br/>zone replay, plant-wide replay"]
  L1 --> J
  M -- no --> N
```

An attack counts as harmful when, compared with the same week without the attack, a tank drains to 0.3 m or less, a tank fills to within 5 cm of its overflow level, the network gains more than 50 junction-hours below 10 m of service pressure (and more than 20% over the attack-free week), or a pump switches more than 10 times in the 60-hour attack window and more than three times as often as in the attack-free week. The five concealment levels are:

| Level | What the attacker replays to SCADA |
|---|---|
| `none` | Nothing |
| `replay` | A 24-hour recording of the attacked tank's level and its pumps' flow and status |
| `replay_noisy` | The same recording with added noise, so exact-repeat checks fail |
| `replay_all` | Every reading of the attacked zone, pressures included |
| `replay_plant` | Every reading in the plant, sent from the compromised SCADA server |

The attacked week and the attack-free week of each action share one random seed, and every concealment level of an action reuses the same simulated week, so the only thing that changes between tests is the data SCADA reports. The blue team for the campaign is the same set of LYNCEUS process detectors, fitted on 16 attack-free simulated weeks; its alarm threshold is the highest score seen on 6 further attack-free weeks plus 15%.

`demo/lynceus_redteam.html` plays the campaign like a video. The vulnerability graph runs from the attacker through the entry points (remote-access VPN, corporate network), the control center (SCADA server, operator HMI, engineering workstation, historian), the nine PLCs and the field devices to the seven tanks. Each attack's path lights up hop by hop with its ATT&CK technique ID, harmed tanks turn red, and the PLC, pumps and tank of every missed attack get a violet outline. Beside the graph, the tank gauges compare the actual level with the level the operator sees, the zone chart marks LYNCEUS's alarms, and the findings table records which concealment levels LYNCEUS caught. `--video` also renders a highlight reel to `demo/lynceus_redteam.mp4`, and `--planner llm` lets the local model (role `redteam` in `config.yaml`) choose each next attack through tool calls instead of the systematic walk.

```mermaid
flowchart LR
  ATK(["Attacker"]) -->|"T0822 External Remote Services"| VPN["Remote-access VPN"]
  ATK -->|"T0817 Drive-by Compromise"| CORP["Corporate network"]
  VPN -->|"T0886 Remote Services"| EWS["Engineering workstation"]
  VPN -->|"T0886 Remote Services"| SCADA["SCADA server"]
  EWS -->|"T0843 Program Download"| PLC["PLC1, PLC3, PLC5<br/>pump and valve controllers"]
  SCADA -->|"T0855 Unauthorized Command Message"| PLC
  CORP -->|"T0830 Adversary-in-the-Middle"| LINK["Level links between PLCs<br/>PLC2 to PLC1, PLC4 to PLC3,<br/>PLC6, PLC7, PLC9 to PLC5"]
  LINK --> PLC
  PLC -->|"T0836 Modify Parameter"| ACT["Pumps PU1 to PU11, valve V2"]
  ACT --> TANK["Tanks T1 to T7<br/>service pressure"]
  SCADA -->|"T0856 Spoof Reporting Message"| HMI["Operator HMI and LYNCEUS"]
  SCADA -.->|"discovery, reads, writes"| HP{{"Decoy PLC10, PLC11<br/>honeypot"}}
  HP -.->|"every contact is an alert"| J["LYNCEUS"]
```

The PLC map in `lynceus/redteam/plant.py` follows the controller roles named in the BATADAL attack descriptions (PLC1 drives PU1 and PU2 on the T1 level sent by PLC2; PLC3 drives V2, PU4 and PU5; PLC5 drives PU10 and PU11). Roles the descriptions do not name are marked as inferred.

![Red-team campaign: PU4 forced on through PLC3 overfills tank T3](docs/redteam.png)

### Honeypot

A honeypot is a decoy system that no legitimate user or process is configured to contact, so anything that touches it is an intruder or a misconfiguration. The LYNCEUS honeypot puts two decoy PLCs on the control network. Each decoy answers Modbus/TCP like a pumping-station controller, so a scan or a probe finds a plausible device and the log records what the visitor asked for:

- device identification returns a generic product (`C-Town Water / FC-200 field controller / 2.1.4`);
- holding and input registers carry a tank level, two pump flows and two pressures taken from normal C-Town operation, advancing one row per hour of the honeypot's clock;
- coils carry the pump run states;
- writes take effect, so an attacker reads back the value it wrote;
- unit IDs the honeypot does not serve answer with exception 11, and unsupported function codes with exception 1; the log records both as discovery.

| Decoy | Unit ID | Replays the readings of |
|---|---|---|
| PLC10 | 10 | Zone T3: pumps PU4 and PU5, pressures P_J256 and P_J300 |
| PLC11 | 11 | Zone T5: pumps PU8 and PU9, pressures P_J306 and P_J302 |

Register map of each decoy: 0 tank level (cm), 1 pump A flow (0.1 L/s), 2 pump B flow (0.1 L/s), 3 discharge pressure (dm), 4 suction pressure (dm), 5 pump A start level (cm), 6 pump A stop level (cm), 7 to 15 spare. Coils: 0 pump A run, 1 pump B run.

```mermaid
sequenceDiagram
  participant A as Attacker host
  participant D as Decoy PLC10, unit 10
  participant L as Honeypot log
  participant J as LYNCEUS
  A->>D: Read Device Identification
  D-->>A: C-Town Water / FC-200 field controller
  D->>L: discovery
  A->>D: Read Holding Registers 0-6
  D-->>A: level, flows, pressures, setpoints
  D->>L: read
  A->>D: Write Single Register 6 = 900
  D-->>A: echo, and register 6 now reads 900
  D->>L: write
  L->>J: ingest: one incident per source host and burst
```

`python -m lynceus honeypot demo` starts the decoys on this machine, runs a scripted probe against them, ingests the log and stores the session and the incident in `eval/results/honeypot.json`:

<!-- lynceus:honeypot -->
| Probe step | The decoy's answer |
|---|---|
| unit 1: read device identification | exception 11 |
| unit 5: read device identification | exception 11 |
| unit 10: read device identification | device C-Town Water / FC-200 field controller / 2.1.4 |
| unit 11: read device identification | device C-Town Water / FC-200 field controller / 2.1.4 |
| unit 10: read holding registers 0-6 | registers 504, 0, 0, 721, 331, 300, 530 |
| unit 10: read pump coils 0-1 | ok |
| unit 10: write pump A stop level 900 cm | ok |
| unit 10: switch pump B on | ok |
| unit 11: unsupported function code 90 | exception 1 |

The session raises incident `I-70d5a81df5` (score 12.0) from 127.0.0.1, with the detectors `honeypot_discovery`, `honeypot_read`, `honeypot_write`:

- 127.0.0.1 probed the honeypot 6 time(s) on decoy PLC10, PLC11: Read Device Identification, TCP connect, function 90
- 127.0.0.1 read from the honeypot 2 time(s) on decoy PLC10: Read Coils, Read Holding Registers
- 127.0.0.1 wrote to the honeypot 2 time(s) on decoy PLC10: Write Single Coil, Write Single Register; PLC10 address 6 <- [900]; PLC10 address 1 <- [1]

The decoys run on a clock that starts at 2026-01-05 00:00 UTC and advances one second per reading, so every run gives the same log, register values and incident ID.
<!-- /lynceus:honeypot -->

For a deployment, `python -m lynceus honeypot serve --port 502` runs the decoys until stopped (port 502 is the Modbus default and needs administrator rights on Linux), and `python -m lynceus honeypot ingest` turns the log into incidents the agents can investigate. The probe refuses any address other than this machine.

The honeypot covers the network path the red-team campaign showed LYNCEUS cannot see in process data: an attacker who controls the SCADA server and replays the whole plant. Such an attacker still has to find and command the controllers, and a sweep of the field network or a command to the wrong unit reaches a decoy. An attacker who reads the controller list from the SCADA server's configuration and never touches a decoy stays out of the honeypot's view; network monitoring of the SCADA server's own commands is the control for that case.

## Results

Every result block below is rendered from the result files in `eval/results/` by `python -m lynceus report`.

### Process detection on BATADAL

BATADAL scores a detector with S = 0.5 × S_TTD + 0.5 × S_CM, where S_TTD rewards early detection and S_CM is the mean of the true positive and true negative rates.

<!-- lynceus:batadal -->
| Split | S | S_TTD | S_CM | True positive rate | True negative rate |
|---|---|---|---|---|---|
| Training set 2 (tuning) | 0.965 | 0.980 | 0.950 | 0.945 | 0.955 |
| Test set (scored once) | 0.958 | 0.956 | 0.961 | 0.966 | 0.955 |

On the test set LYNCEUS detects 7 of 7 attacks. Hours from each attack's start to the first alarm: attack 8: 2 h, attack 9: 1 h, attack 10: 0 h, attack 11: 0 h, attack 12: 0 h, attack 13: 0 h, attack 14: 8 h.
<!-- /lynceus:batadal -->

The replay detector finds the concealment in test attacks 12 and 13 directly, and the never-seen-state detector finds the pump PU3 activation in attacks 10 and 11 in their first hour.

### Cross-layer detection on the gas pipeline

<!-- lynceus:gas -->
| Attack class | Network-layer recall | Process-layer recall |
|---|---|---|
| Reconnaissance (Recon) | 1.000 | 0.000 |
| Malicious function code injection (MFCI) | 1.000 | 0.005 |
| Denial of service (DoS) | 0.389 | 0.000 |
| Naive malicious response injection (NMRI) | 0.000 | 0.453 |
| Complex malicious response injection (CMRI) | 0.005 | 0.581 |
| Malicious state command injection (MSCI) | 0.003 | 0.182 |
| Malicious parameter command injection (MPCI) | 0.004 | 0.405 |

With either layer flagging, held-out binary detection reaches recall 0.625 at precision 0.690 (F1 0.656). The 82,389 held-out transactions produce 3,837 alerts and 453 incidents, 173 of them with alerts from both layers.
<!-- /lynceus:gas -->

The two layers catch different attack classes: the network fields expose reconnaissance and function-code injection, the process fields expose response and command injection. Neither layer covers the attack set alone, and that split is why LYNCEUS fuses them.

### Investigation agents

<!-- lynceus:agents -->
<!-- /lynceus:agents -->

### Red-team campaign

<!-- lynceus:redteam -->
The systematic planner ran 198 attacks and completed 54 of 54 actions on the attack surface. 36 actions harm the process. Each harmful action was repeated under every concealment level against the same simulated week, so only the data SCADA reports changes between tests.

| Concealment | Harmful attacks | Detected during the attack | Missed | Median hours to first alarm |
|---|---|---|---|---|
| No concealment | 36 | 36 | 0 | 3 |
| Replay of the zone's level and pump readings | 36 | 36 | 0 | 1 |
| Same replay with added noise | 36 | 36 | 0 | 1 |
| Replay of every reading in the zone, pressures included | 36 | 36 | 0 | 1 |
| Replay of every reading in the plant from the SCADA server | 36 | 22 | 14 | 33 |

LYNCEUS missed 14 harmful actions under some concealment: `PU1-force_off`, `PU2-thresholds-drain`, `L_T1-spoof_high`, `PU5-thresholds-overflow`, `L_T3-spoof_low`, `PU6-thresholds-overflow`, `PU8-force_on`, `PU8-force_off`, `PU10-force_on`, `PU11-thresholds-overflow`, `L_T4-spoof_low`, `L_T4-spoof_high`, `L_T5-spoof_low`, `L_T7-spoof_low`.

The highest anomaly score during each attack, divided by the alarm threshold, shows how firmly LYNCEUS sees the attack. Under plant-wide replay the ratio runs from 0.90 to 1.10 (median 1.02); under the other levels its median runs from 6.5 to 15.0. Plant-wide replays sit at the threshold, so whether each one lands in the detected or the missed column turns on small numerical differences, and another machine splits that row differently. Process data alone does not reliably catch plant-wide replay.

Measured on Linux 6.18.44-fc-v1607 with Python 3.12.3, WNTR 1.5.0 and scikit-learn 1.10.0; the blue team's alarm threshold was 3.65. Hydraulic and gradient-boosting numerics differ slightly between platforms, and the differences move attacks whose peak score sits near the threshold between the detected and missed columns.
<!-- /lynceus:redteam -->

### What the campaign shows

Replaying readings inside one zone leaves those readings disagreeing with the rest of the plant, and that disagreement is what the residual model looks for. Replaying every reading in the plant from the SCADA server removes the disagreement: the process data LYNCEUS sees is a normal week, so a plant-wide replay that hides an attack's physical effect can only be caught outside the SCADA data stream. Three controls cover that path:

- the honeypot, raising an alert when the attacker probes or commands a decoy controller;
- network monitoring of the SCADA server's and engineering workstation's commands to the PLCs, where LYNCEUS's Modbus rules flag new pairs and unusual function codes;
- an independent measurement path, such as pressure loggers that report outside the SCADA server, so replayed values can be checked against readings the attacker does not control.

![Red-team campaign: an attack hidden by plant-wide replay and missed by LYNCEUS](docs/redteam-missed.png)

## Quick start

You need Python 3.12 or newer and about 25 GB of free disk space; the model file alone is 19.1 GiB. The reference machine has an NVIDIA GPU with 8 GB of memory and 32 GB of system RAM. Without an NVIDIA GPU, setup installs llama.cpp's Vulkan build on Windows and its CPU build on Linux, and the agents take longer.

**Windows (Command Prompt), in the project folder**

```
setup.bat
.venv\Scripts\activate
python -m lynceus reproduce
```

**Linux and macOS**

```bash
./setup.sh
. .venv/bin/activate
python -m lynceus reproduce
```

`setup.bat` and `setup.sh` create the virtual environment in `.venv`, install the pinned packages from `requirements.lock` and run `python -m lynceus setup`. Setup downloads the datasets, the llama.cpp build and the model file, checks each one against its SHA-256 hash and resumes a download that breaks off. Setup then makes sure a browser can render the figures (on Windows, Edge does) and ends with `python -m lynceus doctor`. After setup, no LYNCEUS command sends a request to any host other than the machine itself: the rebuild only verifies the datasets, the model server runs with `--offline`, and Playwright starts the browser for the figures with its background networking switched off.

`python -m lynceus reproduce` runs the whole evaluation in order: verify (the dataset hashes, with no download), build, honeypot demo, red-team campaign, agent evaluation on the local model, figures, video and the README report. `--skip` leaves steps out, for example `--skip video`.

To explore one part at a time:

```
python -m lynceus incidents --dataset batadal:test
python -m lynceus investigate I-feee54560f    # triage, investigation and explanation of attack 8
python -m lynceus demo                        # live attack view in demo/lynceus_live.html
python -m lynceus redteam --video             # red-team campaign, video page and MP4
python -m lynceus honeypot demo               # decoy PLCs, scripted probe, honeypot incident
python -m lynceus model status                # what is installed and running
pytest -q
```

Setup also installs a `lynceus` command, so `lynceus reproduce` works in place of `python -m lynceus reproduce`.

## Command reference

| Command | What it does |
|---|---|
| `setup [--no-model] [--no-browser]` | Downloads the datasets, the llama.cpp build and the model file, makes sure a browser can render the figures, then runs `doctor`; `--no-model` leaves out the model server and the model file |
| `reproduce [--skip STEP ...]` | Runs verify, build, honeypot, redteam, agents, figures, video and report in order; records each step in `eval/results/manifest.json` |
| `fetch [--force]` | Downloads the datasets into `data/raw/` and checks their SHA-256 hashes |
| `doctor [--full] [--no-start]` | Checks Python, the packages, the datasets, the model server and model file, a test tool call, the browser and ffmpeg, and prints the fix for each failure; `--full` recomputes the model file's hash |
| `model install\|start\|stop\|status` | Installs the llama.cpp build and the model file, starts or stops the server, or shows what is installed and running |
| `build` | Fits the BATADAL and gas pipeline detectors, fills the evidence store, writes `eval/results/metrics.json` |
| `incidents [--dataset D] [--limit N]` | Lists incidents ranked by score |
| `investigate ID [--force]` | Runs triage, investigation and explanation on one incident and saves the report to `demo/reports/`; starts the model server for the run when it is not running |
| `eval-agents [--limit N]` | Runs the agents on the top incident of each BATADAL test attack and writes `eval/results/agents_test.json`; `--limit N` runs the first N attacks as a smoke test and leaves the stored result alone |
| `pcap BASELINE SUSPECT` | Learns normal Modbus/TCP behavior from one capture and flags departures in another |
| `demo` | Writes the live attack view to `demo/lynceus_live.html` |
| `figures [--browser PATH]` | Renders `docs/live-view.png`, `docs/redteam.png` and `docs/redteam-missed.png` from the stored results |
| `redteam [--planner systematic\|llm] [--video] [--browser PATH] [--retrain]` | Runs the red-team campaign; writes `eval/results/redteam.json`, `eval/results/campaign.json` and `demo/lynceus_redteam.html` |
| `honeypot serve [--host H] [--port P]` | Runs the decoy PLCs until stopped; logs to `data/processed/honeypot.jsonl` |
| `honeypot probe [--port P]` | Sends the scripted probe to a honeypot on this machine |
| `honeypot ingest` | Turns the honeypot log into records, alerts and incidents |
| `honeypot demo` | Starts the decoys, probes them, ingests the log and stores the session and the incident in `eval/results/honeypot.json` |
| `report` | Rebuilds the README result blocks from `eval/results/` |
| `models [--role R]` | Lists the model IDs the role's endpoint serves |

## Configuration

`config.yaml` has three blocks. `model` describes the local server LYNCEUS installs and runs, `defaults` holds the settings every agent role inherits, and `agents` holds what differs per role (`triage`, `investigate`, `explain`, `redteam`).

```yaml
model:
  runtime: b13209                   # llama.cpp release
  file: Qwen3.6-35B-A3B-Q4_K_M.gguf
  sha256: f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8
  port: 8080
  context: 65536
  offload: fit                      # or N: keep the experts of the first N layers in system RAM
defaults:
  model: qwen3.6-35b-a3b
  base_url: http://127.0.0.1:8080/v1
  temperature: 0.7
  seed: 7
agents:
  investigate: {max_tool_rounds: 10}
```

- To keep the model on another drive, set `model.model_path` to the file's location; `model install` downloads it there.
- To use a llama-server you already have, set `model.binary`.
- When another program holds port 8080, change `model.port` and `defaults.base_url` together.
- To send a role to a hosted endpoint, give the role `base_url`, `model` and, when the endpoint needs a key, `api_key_env` with the name of the environment variable that holds it. Some hosted reasoning models accept tool calls only with a given `reasoning_effort`, and the role can set it too. LYNCEUS leaves the local server off for roles that do not use it.
- `LYNCEUS_CONFIG=/path/to/other.yaml` points every command at another config file.

## Reproducibility

```mermaid
flowchart LR
  F["verify<br/>dataset hashes"] --> B["build"] --> M[("metrics.json")]
  F --> HP["honeypot demo<br/>fixed clock"] --> H[("honeypot.json")]
  F --> R["redteam<br/>one seed per action"] --> T[("redteam.json<br/>campaign.json")]
  B --> A["agents<br/>pinned model, seed 7"] --> AG[("agents_test.json")]
  B & T & AG --> FG["figures and video"] --> D[("docs/*.png<br/>lynceus_redteam.mp4")]
  M & H & T & AG --> P["report"] --> RM["README result blocks"]
  P -.->|"every step records itself"| MAN[("manifest.json<br/>platform, packages,<br/>dataset and model hashes")]
```

- Every expensive computation runs once into a result file under `eval/results/`; the report, the figures and the video only render from stored files. `manifest.json` records the platform, the Python and package versions, the SHA-256 of every dataset file, the model file with its hash and revision, the llama.cpp build, the sampling settings and when each step finished. `redteam.json` also records the blue team's alarm threshold.
- Inputs are pinned: the datasets by SHA-256, the Python packages by `requirements.lock`, llama.cpp by release tag and the model by repository revision and SHA-256.
- Detector settings are tuned on BATADAL training set 2 and the test set is scored once. The simulation blue team's threshold comes from attack-free weeks only.
- Seeds are fixed: the gas pipeline split follows capture order, the residual model and the classifiers use seed 0, each red-team action has its own seed, every model request carries seed 7, and the honeypot demo runs on a fixed clock.
- Ground-truth labels never enter the evidence store, so the agents' accuracy is measured against labels they cannot read.
- Hydraulic and gradient-boosting numerics differ slightly between platforms. Attacks whose peak anomaly score sits near the alarm threshold (in the red-team campaign, the plant-wide replays) can land on either side of it on another machine. llama.cpp's GPU and CPU backends also round differently, so the agents' wording can change between machines despite the fixed seed. Each result file names the platform that produced it.

## Repository layout

```
lynceus/
  data/              BATADAL and gas pipeline loaders, BATADAL attack windows
  fetch.py           dataset download with resume and hash checks
  assets.py          C-Town zones and controller rules from CTOWN.INP
  network.py         C-Town schematic parsed from CTOWN.INP
  detect/            process, gas pipeline and Modbus/TCP detectors
  fusion.py          alerts to incidents
  store.py           evidence store
  agents/            tools, prompts, model routing, chat layer, citation check, agent loop
  localmodel.py      llama.cpp install, start, stop and offload fitting
  doctor.py          setup check
  knowledge.py       MITRE ATT&CK for ICS techniques and plant context
  redteam/           attack surface, hydraulic simulation, blue team, campaign, video page
  honeypot/          decoy PLC server, scripted probe, log ingestion, reproducible demo
  demo.py            live attack view
  figures.py         README figures from the stored results
  browser.py         browser and ffmpeg for the figures and the video
  htmlkit.py         fonts embedded in the pages (lynceus/fonts/, SIL Open Font License)
  report.py          README result blocks
  manifest.py        record of the machine, inputs and steps behind the results
  pipeline.py        the build step
  reproduce.py       setup and the one-command rebuild
eval/results/        stored results and the manifest
docs/                design document and figures
tests/               unit and integration tests
config.yaml          model server and agent settings
requirements.lock    pinned package versions
setup.bat, setup.sh  setup for Windows and for Linux and macOS
tools/, models/      llama.cpp build and model file, created by setup, outside version control
```

## Current reach of the design

LYNCEUS works on recorded data today: BATADAL and the gas pipeline set as files, Modbus/TCP traffic as pcap files, and the honeypot's own log. The detectors and the agents read through one alert record and one evidence store, so a live capture of the control network or a historian feed enters through the same interfaces as the recorded data. The agents' accuracy is measured on the seven BATADAL test attacks. The HAI dataset records network traffic and process values together and is the next source for both layers.

## Glossary

| Term | Meaning |
|---|---|
| ICS / OT | Industrial control system / operational technology: the computers and networks that run physical processes |
| PLC | Programmable logic controller: the field computer that reads sensors and drives pumps and valves |
| SCADA | Supervisory control and data acquisition: the servers that poll PLCs and present the plant to operators |
| HMI | Human-machine interface: the operator's screen |
| Historian | The database that stores the plant's readings over time |
| Engineering workstation | The computer used to program PLCs |
| Modbus/TCP | The request-response protocol PLCs and SCADA servers use; a request names a unit ID and a function code |
| Unit ID | The address of a device behind a Modbus/TCP endpoint |
| Function code | The Modbus operation: 3 reads holding registers, 6 writes one register, 43 reads device identification |
| Replay attack | Sending recorded sensor readings to SCADA so the operator sees normal values while the process is attacked |
| Honeypot | A decoy system no legitimate user or process contacts, so every contact with it is an alert |
| Decoy PLC | A honeypot that answers like a controller |
| EPANET / WNTR | EPANET is the US EPA's hydraulic model format and solver for water distribution networks; WNTR is a Python package from Sandia National Laboratories and the US EPA that runs EPANET models |
| MITRE ATT&CK for ICS | A public catalog of attacker techniques against industrial control systems, with IDs such as T0856 |
| Residual | The difference between a sensor's reading and the value the other sensors predict for it |
| BATADAL S score | The competition score combining time to detection (S_TTD) and classification performance (S_CM) |
| Red team / blue team | The attacker side and the defender side of an exercise; running both against the same plant is a purple-team exercise |
| Concealment level | How much of the plant's reported data the red-team agent replays to hide an attack |
| Open-weight model | A model whose weights are published, so anyone can run it on their own hardware |
| Mixture of experts | A model built from many expert sub-networks; only a few of them run for each token, so it computes like a much smaller model |
| GGUF | The model file format llama.cpp reads; Q4_K_M names one of its 4-bit quantization schemes |
| llama.cpp, llama-server | An open-source inference engine for GGUF models; llama-server serves a model over an OpenAI-compatible HTTP API |
| Tool call | A structured request from the model to run one of the functions it was given; LYNCEUS runs the function and returns the result |

## References

- R. Taormina, S. Galelli, N. O. Tippenhauer, E. Salomons, A. Ostfeld, D. G. Eliades et al., "Battle of the Attack Detection Algorithms: Disclosing cyber attacks on water distribution networks," *Journal of Water Resources Planning and Management*, vol. 144, no. 8, 04018048, 2018. https://doi.org/10.1061/(ASCE)WR.1943-5452.0000969
- T. Morris and W. Gao, "Industrial Control System Traffic Data Sets for Intrusion Detection Research," in *Critical Infrastructure Protection VIII*, Springer, 2014, pp. 65-78. https://doi.org/10.1007/978-3-662-45355-1_5
- I. P. Turnipseed, "A New SCADA Dataset for Intrusion Detection System Research," M.S. thesis, Mississippi State University, 2015. https://scholarsjunction.msstate.edu/td/209
- K. A. Klise, R. Murray and T. Haxton, "An Overview of the Water Network Tool for Resilience (WNTR)," *1st International WDSA/CCWI Joint Conference*, Kingston, Ontario, Canada, 2018. https://www.osti.gov/biblio/1513660
- Qwen Team, "Qwen3.6-35B-A3B," model card, 2026. https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- G. Gerganov and contributors, "llama.cpp." https://github.com/ggml-org/llama.cpp
- MITRE ATT&CK for ICS. https://attack.mitre.org/techniques/ics/
