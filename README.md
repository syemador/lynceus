# LYNCEUS

LYNCEUS investigates concealed attacks on the control system of a water distribution network, on the plant's own hardware. Process detectors and network detectors raise incidents. Three LLM agents, served on the same machine by llama.cpp from an open-weight model, then work each incident: they triage it, investigate it through read-only tools and explain it to the operator, mapped to MITRE ATT&CK for ICS. Every claim the agents make carries a typed assertion, and a validator checks each assertion against the stored plant records it cites. No claim reaches the operator unchecked.

LYNCEUS targets one kind of attacker above all: an attacker who drives pumps and valves while replaying recorded readings, so the SCADA server shows normal operation. LYNCEUS looks for witnesses the attacker does not control:

- the values on the wire between the PLCs and the SCADA server;
- the write commands and address changes the attack leaves on the network;
- the physical relations between sensors in zones the replay does not cover.

An evaluation harness measures how well the agents investigate as the replay grows from one zone to the whole plant, and as its injection point moves from the SCADA server into the network and into the PLC firmware.

The name comes from Lynceus, the Argonaut whose sight reached beneath the earth and who spotted Castor and Pollux waiting in ambush inside a hollow oak. LYNCEUS looks past the readings an attacker replays to the operator and checks them against the network traffic and the sensors the attacker does not control.

## Contents

- [What LYNCEUS does](#what-lynceus-does)
- [Threat model](#threat-model)
- [How it works](#how-it-works)
  - [Plant and control network](#plant-and-control-network)
  - [Detection](#detection)
  - [Fusion and the evidence store](#fusion-and-the-evidence-store)
  - [Investigation agents](#investigation-agents)
  - [Local model](#local-model)
  - [Case sets](#case-sets)
  - [Attack sweep page and live view](#attack-sweep-page-and-live-view)
- [Experiments](#experiments)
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

1. **Detect.**
   - Process detectors read the readings the SCADA server stores in its historian.
   - Network detectors read packet captures at two points: the PLC side and the SCADA side of the control network.
2. **Fuse.** Alerts on the same zone and overlapping time join one incident. The incidents enter an evidence store together with every record the alerts cite. Ground truth never enters the store.
3. **Investigate.** Three agents work through the incident with read-only tools:
   - the triage agent decides whether the incident goes to investigation;
   - the investigation agent pivots through telemetry, normal-operation baselines, controller logic and the wire;
   - the explanation agent writes the operator's report.
4. **Check.** A validator checks every claim before the report is accepted:
   - every cited ID must belong to the incident's own records;
   - every typed assertion must hold on the records it cites;
   - every claim must carry an assertion or bind to a finding that does.

   An answer that fails gets one repair round.
5. **Evaluate.** A case builder simulates sealed sets of attacks and benign events on the plant. A harness runs the agents and the baselines on them, one run key at a time, and scores the answers against ground truth the agents never see.

```mermaid
flowchart LR
  subgraph Plant["C-Town plant and control network"]
    S["Hydraulic simulation<br/>EPANET through WNTR"]
    N["Modeled Modbus/TCP network<br/>PLC-side and SCADA-side captures"]
    H["SCADA historian<br/>hourly readings"]
  end
  subgraph Detect["Detection"]
    D1["Process detectors<br/>residual, control rule,<br/>never-seen state, replay"]
    D2["Network detectors<br/>historian against wire,<br/>Modbus writes, IP-to-MAC changes"]
  end
  S --> N --> H
  H --> D1
  N --> D2
  H --> D2
  D1 & D2 --> F["Fusion<br/>same zone, overlapping time"]
  F --> E[("Evidence store<br/>records, alerts, incidents<br/>no labels")]
  E --> T["Triage agent"] --> I["Investigation agent"] --> X["Explanation agent"]
  Q["Local model<br/>Qwen3.6-35B-A3B on llama.cpp<br/>127.0.0.1 only"] -.-> T & I & X
  V["Validator<br/>IDs, typed assertions, binding"] -.-> T & I & X
  X --> R["Incident report<br/>every claim checked"]
```

## Threat model

The attacker reaches the plant through the remote-access VPN or the corporate network. It then drives actuators in one of three ways:

- changing a pump's thresholds from the engineering workstation;
- forcing a pump or valve on or off;
- falsifying a tank level on a link between two PLCs.

To hide the effect, the attacker replays readings it recorded the previous week. It plays back one contiguous stretch, as long as the attack. The stretch starts at the takeover's hour of the day, on the recorded day whose readings best match the plant's at the moment of takeover. The replayed readings therefore carry the plant's ordinary day-to-day variation and do not jump when the replay begins.

| Coverage level | Readings the attacker replays |
|---|---|
| `none` | none |
| `replay` | the zone's tank level and its pumps' flows and states |
| `replay_noisy` | the same readings, with sensor noise added |
| `replay_all` | every sensor of the zone, pressures included |
| `replay_plant` | every reading in the plant |

| Injection point | Where the replay happens | PLC-side capture | SCADA-side capture |
|---|---|---|---|
| `scada_server` | software on the compromised SCADA server rewrites the historian | true values | true values |
| `network_mitm` | a host between the PLCs and the SCADA server answers the SCADA polls | true values | replayed values |
| `plc` | compromised PLC firmware reports replayed values | replayed values | replayed values |

A witness is a record the replay does not reach:

- **Wire values:** the PLC side of the wire, when the replay happens on the SCADA server or in the network.
- **Network traces of the attack:**
  - the write command a forced pump needs;
  - the relay host's MAC address on a falsified level transfer or on the SCADA polls.
- **Physical relations:** the relations between replayed readings and the readings outside the replay, when the replay covers less than the plant.

A plant-wide replay injected in the PLCs leaves only the network traffic of the attack itself: its write commands, or the relay host's MAC address on the level transfers it falsifies. The plant-wide PLC cell is the bound of passive investigation.

## How it works

### Plant and control network

**The simulation**
- LYNCEUS simulates C-Town, the network of the BATADAL competition, in EPANET through WNTR.
- Each case is one week of hourly readings: 7 tanks, 11 pumps, 1 valve and 12 junction pressures, with the column names of BATADAL.
- Attacks and benign events act between hours 48 and 108.
- Every simulated week runs the controller logic of `CTOWN.INP` as rules, so an attacked week equals the normal week of its seed until the attack window opens.

**The control network** (`lynceus/ctnet/`)
- The SCADA server polls each of the nine PLCs over Modbus/TCP. The PLCs pass tank levels to each other as their controller map requires.
- A renderer writes the traffic into two packet captures per case: one at the PLC side and one at the SCADA side.
- Polling period, packet loss and delay come from the normal batches of DHALSIM's emulated C-Town network (`python -m lynceus run net_calibration__...`). The polling period is rounded to a divisor of the hour, so a poll falls on the top of every hour and feeds the historian.
- Attacks leave their own traces:
  - the engineering workstation writes thresholds and commands;
  - a relay host forwards falsified level transfers, and in the network injection the SCADA polls, from its own MAC address.

### Detection

| Layer | Detector | What it flags |
|---|---|---|
| Process | `residual` | A gradient-boosted regressor per sensor predicts each level, flow and pressure from the other sensors and the hour of the day; the hourly score is the smoothed largest standardized prediction error |
| Process | `control_rule` | A reported pump or valve state contradicts the tank-level thresholds of the controller logic |
| Process | `novel_state` | A pump runs that never ran in normal operation |
| Process | `replay_corr` | A zone's tank level and at least one other reading track their own values of 24 or 48 hours earlier more closely than they ever did in normal operation (a looped replay, as BATADAL's replays are built) |
| Network | `historian_wire` | The historian differs from the PLC-side wire for two consecutive hours, except hours whose poll was lost |
| Network | `modbus_write` | A write whose source, destination and register never appear in the normal weeks |
| Network | `ip_mac_change` | An IP address appears with a MAC address other than its normal one |

Every threshold comes from normal operation only: the highest score on held-out normal weeks, times 1.15.

### Fusion and the evidence store

- Alerts on the same zone within six hours of each other join one incident. An incident with alerts from both layers ranks higher.
- The evidence store (`lynceus/store.py`, SQLite) holds every record an alert cites:
  - hourly historian rows (`ct:<split>:<case>:hHHH`);
  - wire records (`ctw:<split>:<case>:<capture>:<n>`): reads on the hour, writes, IP-to-MAC claims and lost polls;
  - the alerts and the incidents.
- Case IDs are hashes, and a scan rejects any store that holds an action name, a concealment level, an injection point or a benign event type.

### Investigation agents

| Role | Reads | Returns |
|---|---|---|
| Triage | the incident, its alerts, concurrent alerts, telemetry, the plant description | severity, verdict (investigate or dismiss), rationale with assertions |
| Investigation | telemetry windows, normal-operation baselines, the nearest normal states, controller logic, pump-pressure agreement, wire values at either capture point, historian-wire agreement, write commands, IP-to-MAC changes, lost polls, ATT&CK techniques | verdict, cause, hypothesis, affected assets, concealment (falsified readings, extent, injection point), findings with typed assertions, pivots, confidence |
| Explanation | the incident and the triage and investigation answers | title, summary, narrative bound to findings, ATT&CK for ICS techniques, physical impact, recommended actions |

A typed assertion names:

- a signal and a source (`historian`, `wire_plc` or `wire_scada`);
- a relation: `above`, `below`, `rises`, `falls`, `constant`, `repeats_24h`, `equals_other`, `differs_from_other`, `correlates_with`, `uncorrelated_with`, `event_present` or `event_absent`;
- a time window, a value where the relation needs one, and the record IDs it cites.

`lynceus/agents/support.py` evaluates each relation on the cited records, with a tolerance per kind of reading: 0.05 m for levels, 1 L/s for flows, 0.5 m for pressures and none for states. An absence claim is checked against all of the case's wire events in the window, not only the cited ones.

The prompts the model reads never contain a label token. Causes appear to the model as `equipment_fault`, `instrument_fault`, `demand_change` and `communication_fault`, and the answer maps them back.

The variants of the evaluation switch parts off one at a time:

| Variant | What changes |
|---|---|
| `process_only` | No wire tools, no network alerts |
| `no_hint` | No prompt paragraph about replay |
| `no_ppa` | No pump-pressure agreement tool |
| `no_validator` | No citation and support check |
| `no_repair` | No repair of malformed tool calls |
| `no_grammar` | No grammar-constrained tool calls; the tools are described in the prompt and parsed from text |
| `small_model` | A dense 9B model in place of the 35B mixture-of-experts model |
| `react_single` | One agent with every tool, no validator |
| `no_tool` | The incident alone, one request |

```mermaid
flowchart TD
  C["Case: incident, or a tip naming only the time window"] --> T["Triage<br/>one to four tool rounds"]
  T --> I["Investigation<br/>up to ten tool rounds"]
  I --> X["Explanation"]
  T & I & X --> V{"Validator<br/>own IDs, assertions hold,<br/>claims bound"}
  V -- pass --> A["Answer"]
  V -- fail --> R["One repair round<br/>with the errors listed"] --> V
```

### Local model

Every agent role sends its requests to a model server on the same machine, bound to 127.0.0.1, so no incident data, telemetry or report leaves the machine.

| Part | Choice |
|---|---|
| Model | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (Apache 2.0): a mixture-of-experts model with 35B parameters, 3B of them active per token |
| File | `Qwen3.6-35B-A3B-Q4_K_M.gguf` from [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) at revision `52f9f9b8`, 19.1 GiB, SHA-256 `f4ffe03c...ed8c8` |
| Second model | `Qwen3.5-9B-Q4_K_M.gguf` from [lmstudio-community/Qwen3.5-9B-GGUF](https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF) at revision `1379f25c`, 5.2 GiB, SHA-256 `cd76ec20...f2a13`, served on port 8081 for the `small_model` key only |
| Server | [llama.cpp](https://github.com/ggml-org/llama.cpp) build `b13171`, `llama-server` with the model's own chat template (`--jinja`), one request slot, started with `--offline` and with its monitoring endpoint off |
| Sampling | Qwen's settings for non-thinking mode (temperature 0.7, top-p 0.8, top-k 20, thinking off) without Qwen's presence penalty, because the penalty pushes the model away from repeating the digits of the record IDs it cites; seed 7 on every request; at most 8,192 tokens per answer, enough for a complete answer from every variant |
| Reference machine | Windows 11 laptop with an 8 GB NVIDIA GeForce RTX 4060 and 32 GB of RAM |

The model file is larger than the GPU's memory. A mixture-of-experts model reads only a few of its experts for each token, so llama.cpp keeps attention, the shared weights and the context cache on the GPU and leaves expert weights in system RAM. LYNCEUS starts the server, waits until it serves the model, and stops it when the command that needed it finishes; a server that was already running keeps running.

```mermaid
flowchart TD
  C["A command needs the model"] --> H{"Server on its port?"}
  H -- "serves the configured model" --> U["Use it"]
  H -- "another program" --> E["Stop with an error naming<br/>the port in config.yaml"]
  H -- "nothing" --> S["Start llama-server with the setting<br/>that last loaded on this machine"]
  S --> F{"Loaded?"}
  F -- yes --> K["Store the setting, run the agents,<br/>stop the server afterwards"]
  F -- "out of GPU memory" --> N["Keep the experts of more layers<br/>in system RAM: 16, 24 ... 40"]
  N --> S
```

A model served locally does not always return its tool calls in the structured form the agent loop expects, so the chat layer (`lynceus/agents/chat.py`) repairs each case before the loop sees it, and counts it:

- reasoning text in an answer is removed;
- a tool call written as text, in either of Qwen's formats, becomes a normal tool call;
- malformed arguments are repaired when the fix is mechanical and otherwise sent back to the model with what was wrong;
- a call to a tool the role does not have comes back with the list of valid tools;
- each tool result is clipped, and the oldest tool results give way when a conversation outgrows the context window;
- an answer written as several JSON objects in a row is merged into one, the first value of each key winning;
- an answer cut off at the answer limit goes back to the model with the limit named, in the same repair round the validator uses.

### Case sets

The sealed split sits in `eval/scope/case_split.json`. The case builder writes each case set into the run folder of its key.

| Set | Attack cases | Benign cases | Total |
|---|---|---|---|
| C-Town, development | 6 actions, one per attack kind, x 13 concealment variants | 6 event types x 5 | 108 |
| C-Town, evaluation | 30 actions x 13 variants | 6 event types x 10 | 450 |
| C-Town, evaluation core | 12 of those actions, two per kind, x 13 variants | 60 | 216 |
| DHALSIM recorded, development | 1 scenario | 1 network-event scenario, 6 normal windows | 8 |
| DHALSIM recorded, evaluation | 5 scenarios | 1 network-event scenario, 12 normal windows | 18 |
| BATADAL, development (training set 2) | 7 attacks | every incident outside the attack windows (11 on the reference build) | 18 |
| BATADAL, evaluation (test set) | 7 attacks | every incident outside the attack windows (3 on the reference build) | 10 |

**C-Town variants and benign events**
- The 13 variants are no concealment, plus four coverage levels at each of three injection points.
- The benign events are:
  - a trip of a pump that runs in normal weeks;
  - a pipe leak;
  - a stuck sensor;
  - a drifting sensor;
  - a demand surge;
  - a burst of packet loss on one PLC's link.

**What an investigation starts from**
- An incident, when detectors fire inside the case window.
- Otherwise, a tip that names only the time window. Attack cases and benign cases receive the same tip text.

**DHALSIM's recorded scenarios**
- The scenarios come from the C-Town dataset generated with DHALSIM (Zenodo record 7957058, CC BY 4.0): two naive MITM attacks on PLC4, two device attacks on pump PU4, two DoS attacks on PLC4 and two network events.
- They carry EtherNet/IP traffic; `lynceus/dhalsim/enip.py` decodes it.
- LYNCEUS leaves out zones T5 and T7 of DHALSIM. DHALSIM ran its scenarios on a network file whose control rules for PU8, PU10 and PU11 differ from the normal batches'. The difference shifts those zones before any attack and would separate scenarios from normal windows by itself. Every DHALSIM scenario targets zone T3.

### Attack sweep page and live view

`python -m lynceus redteam --cases DIR --video` turns the attack cases of a case set into a page that plays like a video, `demo/lynceus_redteam.html`, and records it as `demo/lynceus_redteam.mp4`. For each case, the page shows:

- the attack's path from the attacker to the actuator;
- the zone's actual readings next to the readings the historian reports;
- the residual score, and the hour each detector fired.

`python -m lynceus demo` writes the live view of the BATADAL test attacks, with each incident's alerts and the agents' report, to `demo/lynceus_live.html`.

![LYNCEUS live view during BATADAL attack 8](docs/live-view.png)

![A plant-wide replay on the SCADA server: the historian-wire detector catches the replay at takeover, and the process detectors fire only when the replay ends](docs/sweep-wire.png)

![A plant-wide replay in the PLC firmware: historian and wire agree, so only the relay host's MAC address on the falsified transfers gives the attack away before the replay ends](docs/sweep-bound.png)

## Experiments

`docs/design/2026-12-12-lynceus-paper-scope.md` fixes the experiments behind the LYNCEUS paper.

**The run keys**
- `eval/scope/run_keys.csv` lists the 29 run keys, written `experiment__method__protocol__domain`. 15 run on the local model and 14 on the CPU.
- `eval/scope/run_keys.py` generates the keys, the counts and the sealed split.

**The stages**

| Stage | Runs | Data | What it shows |
|---|---|---|---|
| `smoke` | 29 keys x 3; CPU runs within 2 minutes, one case per local-model key | development slices | every key starts, writes only its folder, stops and repeats exactly; the cost of one investigation |
| `e1` | 29 keys x 1 | full development sets | calibration; prompts are frozen after it |
| `suite` | 29 keys x 3 | sealed evaluation sets | the paper's numbers |

**What every run writes** (into `runs/<stage>/<key>/r<repeat>/`)
- `result.json`, `cases.jsonl` and `scores.json`;
- `manifest.json`, naming the code commit, the config hash, the model file's hash, the case IDs, and every input file the run opened, with its SHA-256.

The scores are computed once. `draft` renders every table and figure of the paper from the stored scores, stamped "draft".

```
python -m lynceus phase smoke --repeats 3
python -m lynceus check-phase smoke
python -m lynceus draft smoke
python -m lynceus phase e1
python -m lynceus phase suite
python -m lynceus report --stage suite
```

The baselines:

- **Process detectors:**
  - PASAD (Aoudi et al., CCS 2018);
  - the reconstruction autoencoder Erba et al. attacked (ACSAC 2020);
  - CUSUM (Urbina et al., CCS 2016).

  PASAD and the autoencoder are judged by the alarm rules of their own publications, with the blue team's rule reported next to them.
- **HydroJEV** (arXiv 2610.02048):
  - its R1 rule tree, run offline;
  - its frozen LLM question, put to the local model with HydroJEV's sampling options, answer schema and label-free prior.

  HydroJEV's screen itself is a hosted proprietary model and cannot run on the plant's machine.
- **Agent baselines:** a single ReAct agent, and the same model without tools.

## Results

### Process detection on BATADAL

The detectors are fitted on training set 1, tuned on training set 2, and the test set is scored once.

<!-- lynceus:batadal -->
| Split | S | S_TTD | S_CM | True positive rate | True negative rate |
|---|---|---|---|---|---|
| Training set 2 (tuning) | 0.969 | 0.980 | 0.958 | 0.961 | 0.955 |
| Test set (scored once) | 0.958 | 0.956 | 0.961 | 0.966 | 0.955 |

On the test set LYNCEUS detects 7 of 7 attacks. Hours from each attack's start to the first alarm: attack 8: 2 h, attack 9: 1 h, attack 10: 0 h, attack 11: 0 h, attack 12: 0 h, attack 13: 0 h, attack 14: 8 h.
<!-- /lynceus:batadal -->

### Detection across the concealment grid

<!-- lynceus:sweep -->
The suite's case set fills the block: `python -m lynceus report --stage suite`.
<!-- /lynceus:sweep -->

### Investigation

<!-- lynceus:agents -->
The suite's scores of LYNCEUS with and without the wire fill the block: `python -m lynceus report --stage suite`.
<!-- /lynceus:agents -->

## Quick start

**What you need**
- Python 3.12 or newer.
- About 45 GB of free disk space for setup and the smoke stage: 26 GB for the two model files and 16.5 GB for the DHALSIM archive with the members the keys read. The later stages add about 23 GB of case sets: each simulated week takes about 15 MB with its packet captures, and the suite builds the 450 evaluation cases three times.
- The reference machine has an NVIDIA GPU with 8 GB of memory and 32 GB of system RAM. Without an NVIDIA GPU, setup installs llama.cpp's Vulkan build on Windows and its CPU build on Linux, and the agents take longer.

**Windows (Command Prompt), in the project folder**

```
setup.bat
.venv\Scripts\activate
python -m lynceus phase smoke --repeats 3
python -m lynceus check-phase smoke
```

**Linux and macOS**

```bash
./setup.sh
. .venv/bin/activate
python -m lynceus phase smoke --repeats 3
python -m lynceus check-phase smoke
```

`setup.bat` and `setup.sh` create the virtual environment in `.venv`, install the pinned packages from `requirements.lock` and run `python -m lynceus setup`. Setup then:

- downloads the BATADAL files and the DHALSIM archive;
- fits the blue team on simulated normal weeks and builds the BATADAL evidence store, unless the current code already made them;
- installs the llama.cpp build and both model files.

Setup checks every download against its hash, resumes a download that breaks off, makes sure a browser can render the figures, and ends with `python -m lynceus doctor`. After setup, no LYNCEUS command sends a request to any host other than the machine itself.

To explore one part at a time:

```
python -m lynceus incidents --dataset batadal:test
python -m lynceus investigate I-feee54560f    # triage, investigation and explanation of BATADAL attack 8
python -m lynceus demo                        # live view in demo/lynceus_live.html
python -m lynceus redteam --video             # sweep page and MP4 of the newest case set
python -m lynceus model status                # what is installed and running
pytest -q
```

## Command reference

| Command | What it does |
|---|---|
| `setup [--no-model] [--no-dhalsim] [--no-browser]` | Downloads the datasets, fits the blue team and builds the BATADAL evidence store when the current code has not made them, installs the llama.cpp build and both model files, makes sure a browser can render the figures, then runs `doctor` |
| `reproduce [--stage S] [--skip STEP ...]` | For one stage (the suite by default): verify, build, phase, draft, figures, video and report, each recorded in `eval/results/manifest.json` |
| `fetch [--force] [--dhalsim]` | Downloads the BATADAL files and, with `--dhalsim`, the DHALSIM archive, and checks them |
| `doctor [--full] [--no-start]` | Checks Python, the packages, the datasets, the DHALSIM archive, the blue team, the BATADAL evidence store, the model server and model file, a test tool call, the browser and ffmpeg, and prints the fix for each failure |
| `model install\|start\|stop\|status [--model main\|small]` | Installs the llama.cpp build and a model file, starts or stops a server, or shows what is installed and running |
| `build` | Fits the BATADAL detectors, fills the evidence store, writes `eval/results/metrics.json` |
| `incidents [--dataset D] [--limit N]` | Lists incidents ranked by score |
| `investigate ID [--force]` | Runs triage, investigation and explanation on one incident and saves the report to `demo/reports/` |
| `run KEY --stage S --repeat N` | Runs one key into `runs/S/KEY/rN/` |
| `phase S [--repeats N] [--keys KEY ...] [--cpu-only]` | Runs every key of a stage in CSV order, one run at a time, resuming where it stopped |
| `check-phase S [--keys KEY ...] [--cpu-only]` | Checks a stage against the five pass criteria of the scope |
| `draft S [--out DIR]` | Scores a stage once, then drafts every table and figure stamped "draft" |
| `cases --split dev\|eval [--subset all\|core] [--limit N] [--source wntr\|dhalsim]` | Builds a case set outside the harness |
| `pcap BASELINE SUSPECT` | Learns normal Modbus/TCP behavior from one capture and flags departures in another |
| `demo` | Writes the live view to `demo/lynceus_live.html` |
| `redteam [--cases DIR] [--video]` | Writes the attack sweep page of a case set, and its video |
| `figures [--cases DIR]` | Photographs the live view and the sweep page into `docs/*.png` |
| `report [--stage S]` | Rebuilds the README result blocks from `eval/results/` and the stage's runs |
| `models [--role R]` | Lists the model IDs the role's endpoint serves |

## Configuration

`config.yaml` has four blocks:

- `model` describes the main model server LYNCEUS installs and runs;
- `small_model` describes the second server, for the `small_model` key;
- `defaults` holds the settings every agent role inherits;
- `agents` holds what differs per role (`triage`, `investigate`, `explain`, `small`).

```yaml
model:
  runtime: b13171                   # llama.cpp release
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

- To keep a model on another drive, set `model_path` to the file's location; `model install` downloads it there.
- To use a llama-server you already have, set `binary`.
- When another program holds port 8080, change `model.port` and `defaults.base_url` together.
- `LYNCEUS_CONFIG=/path/to/other.yaml` points every command at another config file.

## Reproducibility

```mermaid
flowchart LR
  V["verify<br/>dataset hashes"] --> C["case builds<br/>sealed split, fixed seeds"]
  V --> N["calibration<br/>DHALSIM normal batches"] --> C
  C --> K["run keys<br/>one at a time, three repeats"]
  K --> S[("scores.json per run<br/>intervals.json per stage")]
  S --> D["draft<br/>tables and figures"]
  S --> R["report<br/>README blocks"]
  K -.->|"every run"| M[("manifest.json<br/>commit, config, model hash,<br/>case IDs, inputs with SHA-256")]
```

- **Inputs are pinned:**
  - the datasets by SHA-256 (the DHALSIM archive by its MD5);
  - the Python packages by `requirements.lock`;
  - llama.cpp by release tag;
  - each model file by repository revision and SHA-256.
- **Seeds are fixed:**
  - every case has its own simulation seed, and every concealment variant of one action shares its week;
  - the split was drawn once with seed 20261212;
  - every model request carries seed 7;
  - each agent conversation starts with its whole prompt computed afresh, because llama.cpp does not promise identical logits when it reuses an earlier request's cache, so the repeats of a run return the same model text.
- **Development data and evaluation data stay apart:**
  - the development stages read development cases and BATADAL's training set 2;
  - the suite alone reads the evaluation cases and the BATADAL test set;
  - HydroJEV's prior in the suite comes from the development answers.
- **Derived files record what made them.** The blue team and the BATADAL evidence store each carry a fingerprint of the code and data that produced them; setup remakes a file whose fingerprint no longer matches, and a run refuses such a file instead of reading it.
- **The scorer reads ground truth from `truth.jsonl`.** The file lives next to the evidence store and never inside it.
- **Numerics differ slightly between platforms.** Hydraulic and gradient-boosting numerics, and the rounding of llama.cpp's GPU and CPU backends, vary from machine to machine. Each manifest names the platform that produced its run.

## Repository layout

```
lynceus/
  data/              BATADAL loaders and attack windows
  fetch.py           dataset download with resume and hash checks
  assets.py          C-Town zones and controller rules from CTOWN.INP
  network.py         C-Town schematic parsed from CTOWN.INP
  ctnet/             modeled control network: register map, views, packet renderer, wire records
  cases/             sealed case specifications, benign events, case detectors, case builder
  dhalsim/           DHALSIM archive fetch, EtherNet/IP reader, calibration, detectors, cases
  detect/            process detectors and the Modbus/TCP capture parser and rules
  baselines/         PASAD, the Erba et al. autoencoder, CUSUM, the HydroJEV adapter
  fusion.py          alerts to incidents
  store.py           evidence store
  agents/            prompts, output contract, tools, typed-assertion support, validator, variants
  localmodel.py      llama.cpp install, start, stop and offload fitting, for both servers
  experiments/       run keys, runner, manifests, scoring, draft, renamed BATADAL, threshold sweep
  redteam/           attack surface, hydraulic simulation, blue team, impact, sweep page and video
  knowledge.py       MITRE ATT&CK for ICS techniques and plant context
  doctor.py          setup check
  demo.py            live view
  figures.py         README figures from the pages
  report.py          README result blocks
  manifest.py        record of the machine and inputs behind the results
  pipeline.py        the BATADAL build step
  reproduce.py       setup and the one-command rebuild of a stage
third_party/hydrojev/  vendored HydroJEV subset (MIT license, upstream commit 891d390)
eval/scope/          the paper's run keys, experiment list and sealed split
eval/results/        stored results and the manifest
docs/                design documents and figures
tests/               unit and integration tests
config.yaml          model servers and agent settings
requirements.lock    pinned package versions
setup.bat, setup.sh  setup for Windows and for Linux and macOS
runs/, tools/, models/, data/raw/   run folders, llama.cpp build, model files and datasets, outside version control
```

## Current reach of the design

**Data sources today**
- simulated C-Town weeks with a modeled control network;
- DHALSIM's recorded emulation of the same plant;
- BATADAL as files.

**Live deployment.** The detectors and the agents read through one alert record and one evidence store, so a live historian feed and a live capture of the control network enter through the same interfaces as the recorded data.

**Results so far**
- The BATADAL detection numbers above come from the repository's current code.
- The concealment grid and the agents' accuracy come from the suite, run on the reference laptop.

## Glossary

| Term | Meaning |
|---|---|
| ICS / OT | Industrial control system / operational technology: the computers and networks that run physical processes |
| PLC | Programmable logic controller: the field computer that reads sensors and drives pumps and valves |
| SCADA | Supervisory control and data acquisition: the servers that poll PLCs and present the plant to operators |
| Historian | The database that stores the plant's readings over time |
| Engineering workstation | The computer used to program PLCs |
| Modbus/TCP | The request-response protocol PLCs and SCADA servers use; a request names a unit ID and a function code |
| EtherNet/IP, CIP | The industrial protocol DHALSIM's emulated PLCs speak; CIP services read and write named tags |
| MITM, adversary-in-the-middle | A host that places itself between two devices, here by claiming another device's IP address with its own MAC address |
| Replay attack | Sending recorded sensor readings to SCADA so the operator sees normal values while the process is attacked |
| Coverage level | How much of the plant's reported data the attacker replays |
| Injection point | Where the replay happens: the SCADA server, the network or the PLC firmware |
| Witness | A record outside the replay's reach, able to contradict the replayed readings |
| Typed assertion | A machine-checkable form of a claim: signal, source, relation, time window, value and the cited record IDs |
| EPANET / WNTR | EPANET is the US EPA's hydraulic model format and solver for water distribution networks; WNTR is a Python package from Sandia National Laboratories and the US EPA that runs EPANET models |
| DHALSIM | A co-simulator that couples WNTR with an emulated control network (MiniCPS on Mininet) |
| MITRE ATT&CK for ICS | A public catalog of attacker techniques against industrial control systems, with IDs such as T0856 |
| Residual | The difference between a sensor's reading and the value the other sensors predict for it |
| BATADAL S score | The competition score combining time to detection (S_TTD) and classification performance (S_CM) |
| Open-weight model | A model whose weights are published, so anyone can run it on their own hardware |
| Mixture of experts | A model built from many expert sub-networks; only a few of them run for each token, so it computes like a much smaller model |
| GGUF | The model file format llama.cpp reads; Q4_K_M names one of its 4-bit quantization schemes |
| Tool call | A structured request from the model to run one of the functions it was given; LYNCEUS runs the function and returns the result |

## References

- R. Taormina, S. Galelli, N. O. Tippenhauer, E. Salomons, A. Ostfeld, D. G. Eliades et al., "Battle of the Attack Detection Algorithms: Disclosing cyber attacks on water distribution networks," *Journal of Water Resources Planning and Management*, vol. 144, no. 8, 04018048, 2018. https://doi.org/10.1061/(ASCE)WR.1943-5452.0000969
- A. Murillo, R. Taormina, N. O. Tippenhauer, D. Salaorni, R. van Dijk, L. Jonker, S. Vos, M. Weyns and S. Galelli, "High-Fidelity Cyber and Physical Simulation of Water Distribution Systems. I: Models and Data," *Journal of Water Resources Planning and Management*, vol. 149, no. 5, 04023009, 2023. https://doi.org/10.1061/JWRMD5.WRENG-5853
- A. Murillo, R. Taormina, N. O. Tippenhauer and S. Galelli, "High-Fidelity Cyber and Physical Simulation of Water Distribution Systems. II: Enabling Cyber-Physical Attack Localization," *Journal of Water Resources Planning and Management*, vol. 149, no. 5, 04023010, 2023. https://doi.org/10.1061/JWRMD5.WRENG-5854
- A. Murillo, R. Taormina, N. O. Tippenhauer and S. Galelli, "C-Town dataset generated with DHALSIM," Zenodo, version 1.1. https://doi.org/10.5281/zenodo.7957058
- K. A. Klise, R. Murray and T. Haxton, "An Overview of the Water Network Tool for Resilience (WNTR)," *1st International WDSA/CCWI Joint Conference*, Kingston, Ontario, Canada, 2018. https://www.osti.gov/biblio/1513660
- W. Aoudi, M. Iturbe and M. Almgren, "Truth Will Out: Departure-Based Process-Level Detection of Stealthy Attacks on Control Systems," *ACM CCS*, 2018, pp. 817-831. https://doi.org/10.1145/3243734.3243781
- A. Erba, R. Taormina, S. Galelli, M. Pogliani, M. Carminati, S. Zanero and N. O. Tippenhauer, "Constrained Concealment Attacks against Reconstruction-based Anomaly Detectors in Industrial Control Systems," *ACSAC*, 2020, pp. 480-495. https://doi.org/10.1145/3427228.3427660
- D. I. Urbina, J. Giraldo, A. A. Cardenas, N. O. Tippenhauer, J. Valente, M. Faisal, J. Ruths, R. Candell and H. Sandberg, "Limiting the Impact of Stealthy Attacks on Industrial Control Systems," *ACM CCS*, 2016, pp. 1092-1105. https://doi.org/10.1145/2976749.2978388
- T. Mu, S. Jiang, M. Yuan, Q. Luo, M. Xiao, W. Wang, J. Li and M. Huang, "HydroJEV: A one-second, training-free screen for cyber-attack and fault attribution in water distribution networks," arXiv:2610.02048, 2026. https://arxiv.org/abs/2610.02048
- Qwen Team, "Qwen3.6-35B-A3B," model card, 2026. https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- G. Gerganov and contributors, "llama.cpp." https://github.com/ggml-org/llama.cpp
- MITRE ATT&CK for ICS. https://attack.mitre.org/techniques/ics/
