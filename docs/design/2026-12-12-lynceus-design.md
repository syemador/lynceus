# LYNCEUS: Design

Date: 2026-12-12

## 1. Intent

LYNCEUS investigates concealed attacks on the control system of a water distribution network, on the plant's own hardware. Process detectors read the readings the SCADA server stores in its historian, and network detectors read the Modbus/TCP traffic between the PLCs and the SCADA server. LYNCEUS fuses their alerts on the same zone and time into one incident. Three LLM agents, served on the same machine from an open-weight model, triage each incident, investigate it through read-only tools and explain it to the operator, mapped to MITRE ATT&CK for ICS. Every claim the agents make carries a typed assertion, and a validator checks each assertion against the stored records it cites.

The attacker LYNCEUS targets drives pumps and valves while replaying recorded readings, so the SCADA server shows normal operation. LYNCEUS looks for the witnesses such an attacker does not control: the values on the wire between the PLCs and the SCADA server, the network traffic of the attack itself, and the physical relations between replayed readings and the readings outside the replay.

## 2. Goals, non-goals, anti-goals

Goals:

- Detect attacks in the historian's readings and in the control network's traffic, and fuse alerts on the same zone and time into one incident.
- Run three agents on each incident (triage, investigation with pivots, explanation), with every claim carrying a typed assertion or bound to a finding that has one.
- Measure investigation accuracy across replay coverage, from one zone to the whole plant, and across the point where the attacker injects the replay: the SCADA server, the network or the PLC firmware.
- Run every agent on an open-weight model served on the same machine, with no hosted service.
- Rebuild every table, figure and video on a clean machine with one setup script and one command per stage.

Non-goals:

- Training or fine-tuning models.
- Automated response. The agents recommend actions; they never write to a controller, a capture or a dataset.
- Attacking anything outside the simulation. Attacks exist only as simulated weeks and the packet captures rendered from them.

Anti-goals (failure even if every command runs):

- An agent states a fact no evidence record supports, or a claim reaches the operator unchecked.
- A reported number that the pipeline did not compute into a result file.
- A detector threshold, prompt or prior tuned on evaluation data.
- A label token in the evidence store or in a case list an agent reads.
- A request to any network host other than the machine itself once setup has finished.

## 3. Constraints

- Reference machine: a Windows 11 laptop with an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) and 32 GB of RAM. Linux and macOS run the same code.
- Setup may download BATADAL, the DHALSIM C-Town archive, the pinned llama.cpp build, the two pinned model files, a browser for the figures when the machine has none, and the pinned Python packages. Every later step stays on the machine.
- The model servers listen on 127.0.0.1 only, and LYNCEUS stops only a server it started.
- Commits carry no AI attribution and use type-tagged messages (`dev:`, `exp:`, `docs:`).

## 4. Approaches considered

Network witness:

- A. A modeled Modbus/TCP control network rendered for every simulated week, with packet loss and delay calibrated on DHALSIM's 53 normal batches of the same plant. **Chosen.** Every case gets a capture at the PLC side and one at the SCADA side of each link, so the wire can disagree with the historian exactly where the injection point leaves it untouched.
- B. DHALSIM's emulation for every case. Rejected as the main set: DHALSIM runs on Ubuntu 20.04 with Mininet, outside the reference machine, and its recorded scenarios contain no replay. Its eight recorded scenarios form a second, emulated test set.
- C. Process data alone. Rejected: a plant-wide replay leaves no reading to contradict.

Attacker replay:

- A. Loop the day before the attack, as BATADAL's replays do. Rejected for the cases: the looped readings repeat every 24 hours, and LYNCEUS's lag-correlation detector catches them at every coverage level. BATADAL keeps its own construction.
- B. Play back a contiguous stretch of the attacker's recording of the previous week, as long as the attack, starting at the takeover's hour of the day on the recorded day whose readings best match the plant's at takeover. **Chosen.**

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
| Dataset download with hash checks | `lynceus/fetch.py`, `lynceus/dhalsim/fetch.py` | BATADAL, DHALSIM C-Town archive |
| Plant description: zones, controller rules, schematic | `lynceus/assets.py`, `lynceus/network.py` | `CTOWN.INP` |
| Hydraulic simulation, attack surface, blue team, impact | `lynceus/redteam/` | `CTOWN.INP` through WNTR |
| Modeled control network: register map, views, packet renderer, wire records | `lynceus/ctnet/` | Simulated weeks |
| Case builder: sealed specifications, benign events, case detectors | `lynceus/cases/` | `eval/scope/case_split.json` |
| DHALSIM ingest: EtherNet/IP reader, calibration, detectors, cases | `lynceus/dhalsim/` | DHALSIM archive |
| Process detectors: residual model, control rule, never-seen state, replay correlation | `lynceus/detect/process_batadal.py` | BATADAL; simulated weeks |
| Network detectors: Modbus/TCP parser and rules, historian against wire | `lynceus/detect/modbus_pcap.py`, `lynceus/cases/detect.py` | Packet captures |
| Alert record, fusion, evidence store | `lynceus/schema.py`, `lynceus/fusion.py`, `lynceus/store.py` | All of the above |
| Agents: prompts, output contract, tools, assertion support, validator, variants, chat layer | `lynceus/agents/` | Evidence store |
| Baselines: PASAD, the Erba et al. autoencoder, CUSUM, HydroJEV | `lynceus/baselines/`, `third_party/hydrojev/` | BATADAL; case sets |
| Local model runtime: install, start, stop, offload fitting | `lynceus/localmodel.py` | Pinned llama.cpp build and model files |
| Experiment harness: run keys, runner, manifests, scoring, draft | `lynceus/experiments/` | `eval/scope/run_keys.csv` |
| Setup check | `lynceus/doctor.py` | The machine |
| Live view, sweep page and video, figures | `lynceus/demo.py`, `lynceus/redteam/view.py`, `lynceus/redteam/video.py`, `lynceus/figures.py`, `lynceus/browser.py`, `lynceus/htmlkit.py` | `demo/*.html` |
| Record of the machine and inputs behind the results | `lynceus/manifest.py` | `eval/results/manifest.json` |
| One-command rebuild | `lynceus/reproduce.py`, `setup.bat`, `setup.sh` | Everything above |
| README result rendering | `lynceus/report.py` | `eval/results/`, `runs/<stage>/` |

## 6. Local model

- Model: Qwen3.6-35B-A3B (Apache 2.0), a mixture-of-experts model with 35B parameters in 40 layers; 3B parameters are active per token. File: `Qwen3.6-35B-A3B-Q4_K_M.gguf` from `ggml-org/Qwen3.6-35B-A3B-GGUF` at revision `52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a`, 20,542,732,576 bytes, SHA-256 `f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8`.
- Second model, for the `small_model` key only: `Qwen3.5-9B-Q4_K_M.gguf` from `lmstudio-community/Qwen3.5-9B-GGUF` at revision `1379f25c`, 5,627,044,256 bytes, SHA-256 `cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13`, served on port 8081.
- Fit on the reference machine: the main model's file does not fit in 8 GB of GPU memory, so the server keeps attention, the shared weights and the KV cache on the GPU and leaves expert tensors in system RAM. Only 10 of the 40 layers use full attention, so a 65,536-token context costs little GPU memory.
- Offload fitting: the server starts with the setting that last loaded on the machine. Without a stored setting, llama.cpp sizes the GPU's share itself (`--fit on`); if that start runs out of GPU memory, LYNCEUS keeps the experts of the first N layers in system RAM, trying N = 16, 24, 28, 32, 36, 40, and stores the first setting that loads.
- Server: llama.cpp build `b13171`, `llama-server` with the Jinja chat template, flash attention, a 65,536-token context and one request slot, bound to 127.0.0.1, started with `--offline`, without its slot-monitoring endpoint and with cross-origin requests accepted only from localhost. LYNCEUS refuses any host other than 127.0.0.1, localhost or ::1, places its own flags after `model.extra_args` so they cannot be overridden, and starts the server without `LLAMA_ARG_*` environment variables.
- Sampling: Qwen's settings for non-thinking mode (temperature 0.7, top-p 0.8, top-k 20, min-p 0, thinking off) without Qwen's presence penalty of 1.5, because the penalty applies to recently generated tokens and pushes the model away from repeating the digits of the record IDs it cites. Every request carries seed 7, and each answer stops at 8,192 tokens, the room the chat layer keeps free in the context window: on the reference laptop a complete answer from the no-tool baseline ran past 4,096 tokens, and that baseline gets no repair round.
- Repeatability: each agent conversation starts with its whole prompt computed afresh, because llama.cpp does not promise identical logits when it reuses the cache of an earlier request; later requests of the same conversation reuse its cache, identically in every repeat.
- Hardening for open-weight models: the chat layer removes reasoning text from answers, reads tool calls written as text in either Qwen format (JSON inside `<tool_call>`, or `<function=...>` with `<parameter=...>` blocks), repairs or rejects malformed arguments and tells the model what was wrong, answers a call to an unknown tool with the list of valid tools, clips each tool result, drops the oldest tool results when the conversation outgrows the context, merges an answer written as several JSON objects, sends an answer cut off at the answer limit back with the limit named, and retries a failed request. Each case counts its repaired calls, its merged answers and its cut-off answers.

## 7. Commands

- `setup.bat` (Windows) or `setup.sh` (Linux, macOS) creates the virtual environment, installs the pinned packages and runs `python -m lynceus setup`: download the datasets, fit the blue team and build the BATADAL evidence store unless the current code already made them, install the llama.cpp build and both model files, find or install a browser for the figures, and run `python -m lynceus doctor`.
- `python -m lynceus phase STAGE` runs every run key of a stage (`smoke`, `e1`, `suite`) one at a time into `runs/STAGE/`; `check-phase STAGE` checks the stage against its pass criteria; `draft STAGE` scores the stage once and renders every table and figure stamped "draft".
- `python -m lynceus reproduce --stage STAGE` runs verify, build, the stage's keys, draft, figures, video and report in order, and records the platform, the package versions, the dataset and model hashes, the llama.cpp build and the steps it ran.
- Downloads resume after an interruption and fail on a hash mismatch.

## 8. Decisions

- Agents are read-only. Every claim carries a typed assertion that the validator evaluates on its cited records, or binds to a finding that has one; a failing answer gets one repair round.
- Ground-truth labels never enter the evidence store, and the model-facing words for causes and injection points avoid every label token.
- Incidents with both layers rank 1.5 times higher; each extra independent detector adds 10%.
- Every threshold comes from normal operation only: the highest score on held-out normal weeks, times 1.15. Baselines with a published alarm rule are judged by it, with the uniform rule reported next to it.
- Every simulated week runs the controller logic of `CTOWN.INP` as rules, so an attacked week equals the normal week of its seed until the attack window opens, and every concealment variant of one action shares its week.
- The investigation agent has `pump_pressure_agreement`, because a replay makes the concealed signals look normal and the pressure sensors outside the replay witness the pump's actual state.
- The sealed split was drawn once (seed 20261212). The development stages read development cases and BATADAL's training set 2; only the suite reads the evaluation cases and the BATADAL test set.
- The blue team and the BATADAL evidence store carry a fingerprint of the code, data and package versions that produced them (`lynceus/provenance.py`). Setup remakes a file whose fingerprint no longer matches, and a run refuses it, so a pull that changes the simulation or the detectors never leaves a run reading a stale file.
- Results are computed once into run folders and `eval/results/`; the README's result blocks, the figures and the video are rendered from those files.

## 9. Evaluation

`docs/design/2026-12-12-lynceus-paper-scope.md` fixes the claim, the case sets, the metrics, the 29 run keys and the three stages with their pass criteria.

## 10. Left to the builder

- Wording of progress output, retry counts and timeouts within the limits above.
- The layout of `tools/` and `models/` inside the project folder, both outside version control.
