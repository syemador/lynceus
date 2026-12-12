# HydroJEV, vendored subset

Source: https://github.com/mutianwei521/hydrojev at commit
`891d39037f20035dfdc586d87102d090121bac7c`, MIT license (see `LICENSE`, copied unchanged).
Paper: T. Mu, "A One-Second, Training-Free Screen for Cyber-Attack and Fault Attribution in Water
Distribution Networks", arXiv 2610.02048.

LYNCEUS uses this subset through `lynceus/baselines/hydrojev.py`, which builds HydroJEV's
evidence state on a window of the LYNCEUS historian, asks HydroJEV's frozen question, reads the
answers, and applies HydroJEV's label-free prior correction.

## Files

Each file copies functions and constants verbatim from the upstream file of the same name.
The header of each file lists the upstream line ranges. Every change carries a comment that
starts with `LYNCEUS change`.

| File | Upstream file | What it holds |
|---|---|---|
| `hydrojev_detector.py` | `hydrojev/methods/hydrojev_detector.py` | the ground-truth key guard and the JSON and probability validators |
| `jev_pilot_p1.py` | `hydrojev/benchmarks/jev_pilot_p1.py` | `canonical_bytes`, the byte form of a Jev request |
| `jev_pilot_p2.py` | `hydrojev/benchmarks/jev_pilot_p2.py` | the network description, the digital twin, the window statistics and checks, the calibration statistics, the evidence state (format 1) and the Jev answer parser |
| `jev_pilot_p2v2.py` | `hydrojev/benchmarks/jev_pilot_p2v2.py` | the neutral system text, the question revisions 1 to 4 with their criteria, the request builder, the signed summary, the evidence state (format 2), the leak scan and the prior estimate |
| `llm_baselines.py` | `hydrojev/benchmarks/llm_baselines.py` | the system prompt, answer schema, user message and answer parser that HydroJEV's LLM baselines received |
| `jev_cascade.py` | `hydrojev/benchmarks/jev_cascade.py` | the prior correction used for Jev and for the LLMs in HydroJEV's rounds 5 to 7 |

## Changes

- Imports between the vendored files are relative.
- `jev_pilot_p2.net_spec` takes the loaded network model and the junctions that carry pressure
  sensors. Upstream loads the model through its configuration and places sensors at every pump
  suction and discharge junction plus eight monitoring junctions chosen by farthest-point
  sampling; a plant historian has a fixed set of sensors, so that selection is left out.
- `jev_pilot_p2.twin_channels` takes a fresh copy of the model and the hour of the demand
  patterns at which the reported arrays start, because LYNCEUS windows need not start at hour 0.
- `jev_pilot_p2.raw_statistics` and `calibrate` leave out the tank mass balance and the system
  demand check when the historian has no tank inflow meters (`Fin_`) and no source outflow meter
  (`Fsrc_`). `calibrate` takes pairs of a window end and a reported and twin record from normal
  operation of the plant instead of simulating upstream's own event-free scenarios.
- `jev_pilot_p2.evaluate_window` and `build_state` list only the checks that were computed, and
  count anomalous channels only for channel kinds the historian has.
- `jev_pilot_p2v2.signed_summary` leaves out the system demand block when the demand check is
  absent.

## Left out

The Jev client and every network call (`hydrojev/arbiter/`, `jev_pilot_p1.call_live`), the
offline mock arbiter (`hydrojev/simulation/mock_jev_server.py`, which answers a different
three-question contract), upstream's scenario generator, the state format 2 source-meter check
(it needs the source outflow meter the LYNCEUS historian lacks), the format 3 physics checks
(the screen of HydroJEV's rounds 5 to 7 uses state format 2), the rule tree R1, the logistic
regression R2, and all evaluation scripts.
