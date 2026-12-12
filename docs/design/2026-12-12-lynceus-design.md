# LYNCEUS: Design

Date: 2026-12-12

## 1. Intent

LYNCEUS detects attacks on an industrial control system in two layers at once: the Modbus/TCP traffic between controllers and supervisory hosts, and the physical process values the controllers report (pressure, flow, tank level). LYNCEUS fuses alerts on the same asset and time into one incident, and AI agents triage each incident, pivot through the evidence and write an explanation an operator can act on. An analyst receives one incident with its evidence already gathered and explained, instead of separate network and process alarms that someone has to reconcile by hand.

Two further components test and extend the detection. A red-team agent attacks a hydraulic simulation of the plant until it has tried every action on the plant's attack surface, and reports which attacks LYNCEUS misses. A Modbus/TCP honeypot of decoy PLCs turns any contact from an intruder into a network-layer alert.

LYNCEUS runs on one machine. The agents use an open-weight model served on the same machine, so plant telemetry never leaves it, and the whole evaluation rebuilds from one command.

## 2. Goals, non-goals, anti-goals

Goals:

- Detect attacks in process values and in network traffic, and fuse alerts on the same asset and time into one incident.
- Run three agents on each incident (triage, investigation with pivots, explanation), with every claim citing a record.
- Run every agent on an open-weight model served on the same machine, with no hosted service and no external platform.
- Measure detection on labeled attacks, and measure whether the agents name an asset the attack touched.
- Find the attacks LYNCEUS misses with a red-team campaign that covers the whole attack surface of the simulated plant.
- Give the network layer a high-confidence signal with decoy controllers.
- Rebuild every table, figure and video on a clean machine with one setup script and one command.

Non-goals:

- Training or fine-tuning models.
- Automated response. The agents recommend actions; they never write to a controller, a capture or a dataset.
- Attacking anything outside the simulation. Red-team actions run only inside the hydraulic simulation, and the honeypot probe talks only to a honeypot on the same machine.

Anti-goals (failure even if every command runs):

- An agent states a fact no evidence record supports.
- A reported number that the pipeline did not compute into a result file.
- A detector tuned on test labels.
- A request to any network host other than the machine itself once setup has finished.

## 3. Constraints

- Reference machine: a Windows 11 laptop with an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) and 32 GB of RAM. Linux and macOS run the same code.
- Setup may download the two public datasets, the pinned llama.cpp build, the pinned model file, a browser for the figures when the machine has none, and the pinned Python packages. Every later step stays on the machine.
- The model server listens on 127.0.0.1 only.
- Commits carry no AI attribution and use type-tagged messages (`dev:`, `exp:`, `docs:`).

## 4. Approaches considered

Data backbone:

- A. BATADAL as the single backbone, with Modbus/TCP traffic synthesized from its rows. Rejected: synthetic packets weaken the network-detection results.
- B. Each dataset used for the layer it records, with the Mississippi State gas pipeline set as the cross-layer backbone. **Chosen.** Each gas pipeline record holds the Modbus transaction fields and the process values for the same instant, so cross-layer incidents come from recorded data.
- C. Separate per-layer detectors with no fusion. Rejected: the agents would never see an incident that spans both layers.

Model serving:

- A. llama.cpp's `llama-server` with a pinned model file. **Chosen.** It runs natively on Windows with CUDA, every setting stays fixed between runs, it keeps the expert tensors of a mixture-of-experts model in system RAM when the GPU is too small, and it parses Qwen tool calls through the model's own chat template. LYNCEUS starts and stops it, so one command covers the model too.
- B. Ollama. Rejected: it cuts prompts longer than its context setting without an error, and a model tag can point to different weights over time.
- C. A hosted API. Rejected: plant telemetry would leave the machine, and a reviewer could not rerun the agents on the same weights.

Packaging:

- A. A setup script with pinned package versions, run natively. **Chosen.**
- B. A Docker container. Rejected: on Windows it needs Docker Desktop and GPU passthrough for the model.

## 5. Components

| Component | Code | Data |
|---|---|---|
| Dataset download with hash checks | `lynceus/fetch.py` | BATADAL, gas pipeline |
| Process detectors: residual model, control rule, never-seen state, replay | `lynceus/detect/process_batadal.py` | BATADAL; simulated C-Town weeks |
| Cross-layer classifiers | `lynceus/detect/gas.py` | Gas pipeline, first 70% trains, last 30% held out |
| Modbus/TCP rules | `lynceus/detect/modbus_pcap.py` | Any pcap pair (baseline, suspect) |
| Honeypot: decoy PLC10 and PLC11, request log, ingestion, reproducible demo | `lynceus/honeypot/` | Requests to the decoys |
| Alert record, fusion, evidence store | `lynceus/schema.py`, `lynceus/fusion.py`, `lynceus/store.py` | All of the above |
| Agents: tools, prompts, model routing, chat layer, citation check | `lynceus/agents/` | Evidence store |
| Local model runtime: install, start, stop, offload fitting | `lynceus/localmodel.py` | Pinned llama.cpp build and model file |
| Setup check | `lynceus/doctor.py` | The machine |
| Live attack view | `lynceus/demo.py` | BATADAL test set, CTOWN.INP |
| Red-team campaign: attack surface, simulation, blue team, video page | `lynceus/redteam/` | CTOWN.INP through WNTR |
| Figures and video from stored results; fonts embedded for offline pages | `lynceus/figures.py`, `lynceus/redteam/video.py`, `lynceus/browser.py`, `lynceus/htmlkit.py` | `demo/*.html` |
| Record of the machine, inputs and steps behind the results | `lynceus/manifest.py` | `eval/results/manifest.json` |
| One-command rebuild | `lynceus/reproduce.py`, `setup.bat`, `setup.sh` | Everything above |
| README result rendering | `lynceus/report.py` | `eval/results/*.json` |

## 6. Local model

- Model: Qwen3.6-35B-A3B (Apache 2.0), a mixture-of-experts model with 35B parameters in 40 layers; 3B parameters are active per token. File: `Qwen3.6-35B-A3B-Q4_K_M.gguf` from `ggml-org/Qwen3.6-35B-A3B-GGUF` at revision `52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a`, 20,542,732,576 bytes, SHA-256 `f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8`.
- Fit on the reference machine: the file does not fit in 8 GB of GPU memory, so the server keeps attention, the shared weights and the KV cache on the GPU and leaves expert tensors in system RAM. Only 10 of the 40 layers use full attention, so a 65,536-token context costs little GPU memory.
- Offload fitting: the server starts with the setting that last loaded on this machine. Without a stored setting, llama.cpp sizes the GPU's share itself (`--fit on`); if that start runs out of GPU memory, LYNCEUS keeps the experts of the first N layers in system RAM, trying N = 16, 24, 28, 32, 36, 40, and stores the first setting that loads.
- Server: llama.cpp build `b13209`, `llama-server` with the Jinja chat template, flash attention, a 65,536-token context and one request slot, bound to 127.0.0.1:8080, started with `--offline`, without its slot-monitoring endpoint and with cross-origin requests limited to the same origin. LYNCEUS refuses any host other than 127.0.0.1, localhost or ::1, places its own flags after `model.extra_args` so they cannot be overridden, and starts the server without `LLAMA_ARG_*` environment variables.
- Sampling: Qwen's settings for non-thinking mode (temperature 0.7, top-p 0.8, top-k 20, min-p 0, thinking off) without Qwen's presence penalty of 1.5, because the penalty applies to recently generated tokens and pushes the model away from repeating the digits of the record IDs it cites. Every request carries seed 7, and each answer stops at 4,096 tokens, since a local server otherwise keeps generating until the context is full.
- Hardening for open-weight models: the chat layer removes reasoning text from answers, reads tool calls written as text in either Qwen format (JSON inside `<tool_call>`, or `<function=...>` with `<parameter=...>` blocks), repairs or rejects malformed arguments and tells the model what was wrong, answers a call to an unknown tool with the list of valid tools, clips each tool result, drops the oldest tool results when the conversation outgrows the context, and retries a failed request.
- A hosted endpoint still works through `config.yaml`; nothing in the pipeline needs one.

## 7. One command

- `setup.bat` (Windows) or `setup.sh` (Linux, macOS) creates the virtual environment, installs the pinned packages and runs `python -m lynceus setup`: download the datasets, install the llama.cpp build and the model file, find or install a browser for the figures, and run `python -m lynceus doctor`.
- `python -m lynceus reproduce` runs, in order: verify (dataset hashes, no download), build (detectors and metrics), honeypot demo, red-team campaign, agent evaluation on the local model, figures, video, README report. The command records a manifest of the platform, the package versions, the dataset and model hashes, the llama.cpp build and the steps it ran.
- Downloads resume after an interruption and fail on a hash mismatch.

## 8. Decisions

- Agents are read-only, and every claim must cite an existing record ID; a validator gives one repair round.
- Ground-truth labels never enter the evidence store.
- Incidents with both layers rank 1.5 times higher; each extra independent detector adds 10%.
- The investigation agent has `pump_pressure_agreement`, because a replay attack makes the concealed signals look normal and the independent pressure sensor witnesses the pump's actual state.
- Red-team campaign: every concealment level of an action reuses the same simulated week (one seed per action), so only the reported data changes between tests. The simulation blue team's threshold comes from attack-free weeks only.
- The honeypot demo runs on a fixed clock, so its log, alerts and incident ID are the same on every run.
- Results are computed once into `eval/results/` (the red-team campaign included) and into the evidence store the build writes; the README's result blocks, the figures and the video are rendered from those files.

## 9. Evaluation

- BATADAL: competition score S on the test set, scored once after tuning on training set 2.
- Gas pipeline: per-class recall for each layer and either-layer binary precision, recall and F1 on the held-out 30%.
- Agents: asset hit rate over the seven BATADAL test attacks and the share of claims fully cited, recorded with the model file, its hash, the llama.cpp build and the sampling settings.
- Red team: harmful attacks, detections during the attack, misses and median time to first alarm, per concealment level, with each attack's peak detector score relative to the alarm threshold.
- Honeypot: the scripted session and the incident it raises.

## 10. Findings that shape the next step

The campaign shows that replay inside one zone does not hide an attack from the process detectors, while replay of every reading in the plant from the SCADA server can: under plant-wide replay the peak detector score sits at the alarm threshold. That path needs controls outside the SCADA data stream: the honeypot, monitoring of the commands the SCADA server and the engineering workstation send, and an independent measurement path. The HAI dataset records network traffic and process values together and is the next data source.

## 11. Left to the builder

- Wording of progress output, retry counts and timeouts within the limits above.
- The layout of `tools/` and `models/` inside the project folder, both outside version control.
