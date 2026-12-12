"""Experiment harness for the paper: one run key at a time into runs/<stage>/<key>/r<repeat>/.

context.py   the run context, the key table and the record of what a run loaded
registry.py  which function of which part of LYNCEUS runs each key
runner.py    run one key, run a phase of keys, check a phase against the scope's pass criteria
score.py     the scope's metrics per run, computed once, and bootstrap intervals per stage
draft.py     every float of the paper as markdown tables and PNG figures stamped "draft"
renamed.py   the BATADAL contamination check: case lists and the store with renamed assets
sweep.py     detection and undetected impact as the detection threshold moves
"""
