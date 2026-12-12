"""Tests for the detector baselines, the noise-robust replay detector and the HydroJEV adapter.

The module fixtures simulate three different weeks of C-Town, and no test uses more than two
of them: a normal week that fits the detectors, a week with an idle pump forced on, and a
second normal week for the replay and start-up tests.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lynceus.metrics import batadal_score

# WNTR notes that CTOWN.INP defines curves no pump uses each time sim.simulate loads it
pytestmark = pytest.mark.filterwarnings("ignore:Not all curves were used:UserWarning")

FORCED = {"kind": "force_on", "intent": "run", "actuators": ["PU6"], "t0": 48, "t1": 108}


@pytest.fixture(scope="module")
def normal_week():
    from lynceus.redteam.sim import simulate
    return simulate(None, days=7, seed=900)[0]


@pytest.fixture(scope="module")
def attacked_week():
    from lynceus.redteam.sim import simulate
    return simulate(FORCED, days=7, seed=901)[0]


@pytest.fixture(scope="module")
def clean_week():
    from lynceus.redteam.sim import simulate
    return simulate(None, days=7, seed=902)[0]


@pytest.fixture(scope="module")
def second_normal_week():
    from lynceus.redteam.sim import simulate
    return simulate(None, days=7, seed=903)[0]


def _split(week):
    """Fit on the first four days, set the threshold on the last three (60 hours after the
    12 warm-up hours that every score leaves out)."""
    return [week.iloc[:96], week.iloc[96:]]


@pytest.fixture(scope="module")
def fitted(normal_week, second_normal_week):
    """Each baseline fitted on one normal week, its threshold set on a second one: a single
    week split in two leaves thresholds too tight for weeks the model never saw."""
    from lynceus.baselines import cusum, erba_ae, pasad
    return {m.__name__.rsplit(".", 1)[1]: m.fit([normal_week], seed=0, holdout=[second_normal_week])
            for m in (pasad, erba_ae, cusum)}


def _separates(module, fitted, attacked_week):
    model = fitted[module.__name__.rsplit(".", 1)[1]]
    s = module.score(model, attacked_week)
    assert isinstance(s, pd.Series) and s.index.equals(attacked_week.index)
    # the hours before PU6 is forced on are normal operation the model never saw
    assert s.iloc[:48].max() < model.threshold
    assert s.iloc[48:108].max() > model.threshold
    return model, s


# --------------------------------------------------------------------------- PASAD

def test_pasad_departure_matches_the_reference_matlab_loop():
    from lynceus.baselines import pasad
    rng = np.random.default_rng(3)
    t = np.arange(400)
    s = 2 + np.sin(2 * np.pi * t / 24) + 0.3 * np.cos(2 * np.pi * t / 12) + rng.normal(0, 0.05, 400)
    N, L, r = 200, 24, 5
    # pasad.m, transcribed: trajectory matrix, SVD, centroid, weights, then the shifting test vector
    X = np.column_stack([s[j:j + L] for j in range(N - L + 1)])
    Ufull, ev, _ = np.linalg.svd(X)
    U = Ufull[:, :r]
    utc = U.T @ X.mean(axis=1)
    nev = np.sqrt(ev[:r] / ev[:r].sum())
    ref = []
    for i in range(N, len(s)):
        y = nev * (utc - U.T @ s[i - L + 1:i + 1])
        ref.append(float(y @ y))
    mon = pasad.train_monitor([s[:N]], L, r=r)
    d = pasad.departure(mon, s)
    assert np.isnan(d[:L - 1]).all()
    np.testing.assert_allclose(d[N:], ref, rtol=1e-9, atol=1e-12)


def test_pasad_statistical_dimension_finds_the_signal_subspace():
    from lynceus.baselines import pasad
    rng = np.random.default_rng(5)
    t = np.arange(600)
    # two zero-mean sinusoids span four dimensions of the lagged space
    s = np.sin(2 * np.pi * t / 24) + 0.6 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.02, 600)
    mon = pasad.train_monitor([s], 24)
    assert mon.r == 4


def test_pasad_separates_clean_and_forced_pump_hours(fitted, attacked_week):
    from lynceus.baselines import pasad
    model, s = _separates(pasad, fitted, attacked_week)
    assert not any(c.startswith("S_") for c in model.monitors)  # one monitor per measurement
    # 12 warm-up hours, then 23 more before the first full 24-hour lagged vector
    assert s.iloc[:35].isna().all() and s.iloc[35:].notna().all()


# --------------------------------------------------------------------------- Erba et al. autoencoder

def test_erba_ae_layers_follow_the_attacked_model():
    from lynceus.baselines import erba_ae
    # Attacked_Model/BATADAL/autoencoder.json: nI 43, nH 3, cf 2.5, tanh on every layer
    assert erba_ae.layer_sizes(43) == [43, 34, 25, 17, 25, 34, 43]


def test_erba_ae_separates_clean_and_forced_pump_hours(fitted, attacked_week):
    from lynceus.baselines import erba_ae
    model, s = _separates(erba_ae, fitted, attacked_week)
    assert [w.shape for w, _ in model.layers] == [(43, 34), (34, 25), (25, 17), (17, 25),
                                                  (25, 34), (34, 43)]
    # 12 warm-up hours, then the three-hour smoothing window fills
    assert s.iloc[:14].isna().all() and s.iloc[14:].notna().all()
    assert model.theta_upstream > 0


def test_erba_ae_is_reproducible_for_a_seed(normal_week):
    from lynceus.baselines import erba_ae
    a = erba_ae.fit(_split(normal_week), seed=7)
    b = erba_ae.fit(_split(normal_week), seed=7)
    assert a.threshold == b.threshold
    pd.testing.assert_series_equal(erba_ae.score(a, normal_week), erba_ae.score(b, normal_week))


# --------------------------------------------------------------------------- CUSUM

def test_cusum_statistic_is_two_sided():
    from lynceus.baselines import cusum
    z = np.array([0.0, 2.0, 2.0, 0.0, -1.0, -3.0, -3.0, 0.0])
    # S+ = max(0, S+ + z - k), S- = max(0, S- - z - k), k = 0.5; the statistic is max(S+, S-)
    # S+: 0, 1.5, 3, 2.5, 1, 0, 0, 0    S-: 0, 0, 0, 0, 0.5, 3, 5.5, 5
    want = [0.0, 1.5, 3.0, 2.5, 1.0, 3.0, 5.5, 5.0]
    np.testing.assert_allclose(cusum.statistic(z, k=0.5), want)


def test_cusum_restarts_after_an_alarm():
    from lynceus.baselines import cusum
    # Urbina et al. (CCS 2016) restart the test at zero after an alert: the alarm hour keeps its
    # value, the next hour starts from zero again
    z = np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    want = [0.0, 1.5, 3.0, 1.5, 1.0]
    np.testing.assert_allclose(cusum.statistic(z, k=0.5, threshold=2.0), want)
    zz = np.column_stack([z, np.zeros(5)])  # one restart per sensor; the quiet sensor stays 0
    np.testing.assert_allclose(cusum.statistic(zz, k=0.5, threshold=2.0)[:, 0], want)


def test_cusum_separates_clean_and_forced_pump_hours(fitted, attacked_week):
    from lynceus.baselines import cusum
    _, s = _separates(cusum, fitted, attacked_week)
    assert s.iloc[:12].isna().all() and s.iloc[12:].notna().all()


@pytest.mark.parametrize("name", ["pasad", "erba_ae", "cusum"])
def test_baselines_skip_the_start_up_hours_of_a_run(name, fitted, clean_week):
    import importlib
    module = importlib.import_module(f"lynceus.baselines.{name}")
    model = fitted[name]
    week = clean_week.copy()
    # a simulated run can report PU1 stopped in its first hour, before the controls act
    week.iloc[0, [week.columns.get_loc("F_PU1"), week.columns.get_loc("S_PU1")]] = 0.0
    s = module.score(model, week)
    assert s.iloc[:12].isna().all()
    assert not (s.iloc[:48] > model.threshold).any()


def test_baselines_need_held_out_normal_data(normal_week):
    from lynceus.baselines import pasad
    with pytest.raises(ValueError, match="held-out"):
        pasad.fit([normal_week], seed=0)


# --------------------------------------------------------------------------- noise-robust replay

def test_replay_corr_flags_a_noisy_replay_that_the_exact_rule_misses(normal_week, clean_week):
    from lynceus.detect.process_batadal import replay_corr_flags, replay_flags
    from lynceus.redteam.sim import conceal
    reported = conceal(clean_week, "T4", 48, 108, "replay_noisy", seed=1)
    exact = replay_flags(reported)
    assert not exact["T4"].iloc[48:120].any()
    flags = replay_corr_flags(reported, baseline=normal_week)
    assert flags["T4"].iloc[48:108].sum() >= 24
    assert not flags["T4"].iloc[:48].any()
    first = flags.index.get_loc(flags.index[flags["T4"]][0])
    assert flags.attrs["lag"]["T4"][first] in (24, 48)
    assert "L_T4" in flags.attrs["sensors"]["T4"][first]


def test_replay_corr_stays_quiet_on_a_normal_week(normal_week, second_normal_week, clean_week):
    from lynceus.detect.process_batadal import replay_corr_flags
    flags = replay_corr_flags(clean_week, baseline=pd.concat([normal_week, second_normal_week]))
    assert list(flags.columns) == ["T1", "T2", "T3", "T4", "T5", "T7"]
    assert not flags.any().any()


def test_replay_corr_flags_exact_and_plant_wide_replays(normal_week, clean_week):
    from lynceus.detect.process_batadal import replay_corr_flags
    from lynceus.redteam.sim import conceal
    exact = replay_corr_flags(conceal(clean_week, "T2", 48, 108, "replay"), baseline=normal_week)
    assert exact["T2"].iloc[48:108].any()
    plant = replay_corr_flags(conceal(clean_week, "T7", 48, 108, "replay_plant", seed=2),
                              baseline=normal_week)
    assert plant.iloc[48:108].any().sum() >= 4


# --------------------------------------------------------------------------- HydroJEV

@pytest.fixture(scope="module")
def jev_calibration(normal_week):
    from lynceus.baselines import hydrojev
    return hydrojev.calibrate([normal_week], window_ends=[36, 60, 84, 108, 132, 156])


def test_hydrojev_question_is_their_frozen_revision_3_question():
    from lynceus.baselines import hydrojev
    q = hydrojev.questions()
    # PILOT_PROTOCOL_v2.md, revision v2.1 C: the frozen q3 question hashes to 037d024b06b6...
    digest = hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()
    assert digest.startswith("037d024b06b6")


def test_hydrojev_question_carries_the_evidence_state(normal_week, jev_calibration):
    from lynceus.baselines import hydrojev
    msgs = hydrojev.question(normal_week.iloc[:73], calibration=jev_calibration)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"].startswith("You are an expert analyst of water distribution SCADA data.")
    body = json.loads(msgs[1]["content"])
    assert body["question"]["options"] == ["cyber_attack", "physical_fault", "normal_transient",
                                           "sensor_fault", "insufficient_evidence"]
    ev = body["evidence"]
    assert ev["window"]["hour_of_day_at_end"] == 72 % 24
    assert set(ev["consistency_checks"]) == {
        "pump_status_vs_flow", "pump_head_gain_vs_twin", "tank_level_vs_twin", "pressure_vs_twin",
        "pump_flow_vs_twin", "control_logic_vs_reported_level", "control_logic_vs_twin_level"}
    assert all(len(r["reported"]) == 6 for r in ev["largest_twin_residuals"])
    assert hydrojev.leak_tokens(ev) == []


def test_hydrojev_question_needs_twelve_hours(normal_week, jev_calibration):
    from lynceus.baselines import hydrojev
    with pytest.raises(ValueError, match="12 hourly rows"):
        hydrojev.question(normal_week.iloc[:11], calibration=jev_calibration)


def test_hydrojev_parse_reads_a_scripted_reply():
    from lynceus.baselines import hydrojev
    reply = ('Reasoning first. {"choice": "sensor_fault", "probabilities": {"cyber_attack": 0.1, '
             '"physical_fault": 0.1, "normal_transient": 0.2, "sensor_fault": 0.6}}')
    out = hydrojev.parse(reply)
    assert out["choice"] == "sensor_fault" and out["class"] == "sensor_fault"
    assert out["probabilities"]["insufficient_evidence"] == 0.0
    assert out["class_probabilities"] == {"attack": 0.1, "physical_fault": 0.1,
                                          "demand_transient": 0.2, "sensor_fault": 0.6}
    with pytest.raises(ValueError):
        hydrojev.parse("no object here")


def test_hydrojev_screen_without_jev_names_what_is_missing(normal_week, jev_calibration):
    from lynceus.baselines import hydrojev
    with pytest.raises(hydrojev.JevUnavailable, match="api.typesafe.ai"):
        hydrojev.screen(normal_week.iloc[:73], calibration=jev_calibration)


def test_hydrojev_screen_reads_a_jev_answer(normal_week, jev_calibration):
    from lynceus.baselines import hydrojev
    answer = {"model": "jev-1.13.0", "usage": {"input_tokens": 1, "output_tokens": 1},
              "answers": {"event_type": {"type": "choice", "choice": "cyber_attack", "confidence": 0.4,
                                         "probabilities": {"cyber_attack": 0.4, "physical_fault": 0.3,
                                                           "normal_transient": 0.2, "sensor_fault": 0.1,
                                                           "insufficient_evidence": 0.0}}}}
    out = hydrojev.screen(normal_week.iloc[:73], response=answer, calibration=jev_calibration)
    p = out["probabilities"]
    assert set(p) == {"attack", "physical_fault", "demand_transient", "sensor_fault"}
    assert sum(p.values()) == pytest.approx(1.0)
    # divided by the published prior (0.302, 0.429, 0.146, 0.121) and renormalized, by hand
    assert p["attack"] == pytest.approx(0.31385, abs=1e-4)
    assert p["demand_transient"] == pytest.approx(0.32460, abs=1e-4)
    assert out["class"] == "demand_transient"


# --------------------------------------------------------------------------- BATADAL benchmark

@pytest.mark.parametrize("method", ["pasad", "lag_correlation"])
def test_batadal_benchmark_returns_the_batadal_score_fields(method):
    from lynceus.baselines import batadal_benchmark
    out = batadal_benchmark(method, seed=0, smoke=True)
    idx = pd.date_range("2017-01-01", periods=4, freq="h")
    atk = SimpleNamespace(attack_id=1, t_start=idx[1], t_end=idx[2])
    fields = set(batadal_score(pd.Series(False, index=idx), [atk]).keys())
    assert fields <= set(out)
    assert out["method"] == method and 0.0 <= out["S"] <= 1.0
    assert [a["attack_id"] for a in out["attacks"]] == [1]  # training set 2: smoke never reads the test set
    assert out["split"] == "train2"
    if method == "pasad":
        assert "largest departure" in out["published_rule"]["rule"]
        assert fields <= set(out["published_rule"])
    else:
        assert "published_rule" not in out


def test_pasad_published_rule_is_per_monitor(fitted, attacked_week):
    from lynceus.baselines import pasad
    model = fitted["pasad"]
    # each monitor alarms above the largest departure of its training and held-out vectors
    assert all(m.theta_paper >= m.theta for m in model.monitors.values())
    flags = pasad.published_flags(model, attacked_week)
    assert flags.dtype == bool and not flags.iloc[:35].any()
    assert flags.iloc[48:108].any()


def test_batadal_benchmark_rejects_unknown_methods_and_splits():
    from lynceus.baselines import batadal_benchmark
    with pytest.raises(ValueError, match="unknown method"):
        batadal_benchmark("nope", seed=0)
    with pytest.raises(ValueError, match="unknown split"):
        batadal_benchmark("pasad", seed=0, split="train1")


def test_a_contiguous_recording_replay_leaves_no_daily_repeat(normal_week, second_normal_week, clean_week):
    """The case builder's attacker replays a stretch of an earlier week, matched at takeover, so
    the lag check that catches BATADAL's looped replays finds nothing repeated; the reported
    tank levels do not jump at takeover either."""
    from lynceus.detect.process_batadal import replay_corr_flags
    from lynceus.redteam.sim import conceal, replay_start
    base = pd.concat([normal_week])
    looped = conceal(clean_week, "T7", 48, 108, "replay_plant", seed=2)
    spliced = conceal(clean_week, "T7", 48, 108, "replay_plant", seed=2, recording=second_normal_week)
    assert replay_corr_flags(looped, baseline=base).iloc[48:108].any().sum() >= 4
    assert not replay_corr_flags(spliced, baseline=base).iloc[48:108].any().any()
    levels = [c for c in clean_week.columns if c.startswith("L_")]
    s = replay_start(clean_week, second_normal_week, list(clean_week.columns), 48, 108)
    assert s % 24 == 0 and 1 <= s <= 168 - 60
    jump = (spliced[levels].iloc[48] - clean_week[levels].iloc[47]).abs().max()
    loop_jump = (looped[levels].iloc[48] - clean_week[levels].iloc[47]).abs().max()
    assert jump <= max(loop_jump, 1.0)
