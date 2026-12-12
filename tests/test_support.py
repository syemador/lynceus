"""Typed assertions: the support check of each relation, and the validator that checks every
claim of an agent's answer for existence, support and binding."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from lynceus.agents import support, validate
from lynceus.store import EvidenceStore

H = "ct:dev:C-1a2b3c4d5e"
W = "ctw:dev:C-1a2b3c4d5e"
OTHER = "ct:dev:C-9f8e7d6c5b"
T0 = datetime(2030, 1, 1)


def t(hours: float) -> str:
    return (T0 + timedelta(hours=hours)).isoformat()


def hist(dataset: str = H, **series) -> dict[str, dict]:
    """Historian records keyed by ID; series maps a column to {hour: value}."""
    recs: dict[str, dict] = {}
    for col, values in series.items():
        for h, v in values.items():
            rid = f"{dataset}:h{h:03d}"
            recs.setdefault(rid, {"id": rid, "t": t(h)})[col] = v
    return recs


def wire(n: int, capture: str, hours: float, tag: str, value, kind: str = "read",
         plc: str = "PLC4", src: str = "192.168.1.14", dst: str = "192.168.1.2",
         src_mac: str = "02:00:00:00:00:14") -> dict[str, dict]:
    rid = f"{W}:{capture}:{n}"
    return {rid: {"id": rid, "t": t(hours), "capture": capture, "kind": kind, "src": src,
                  "dst": dst, "src_mac": src_mac, "dst_mac": "02:00:00:00:00:02", "plc": plc,
                  "unit": 1, "function": 16 if kind == "write" else 3, "address": 7, "tag": tag,
                  "value": value, "detail": ""}}


def A(signal, relation, h0, h1, records, source="historian", value=None, other_signal=None,
      other_source=None) -> dict:
    return {"signal": signal, "source": source, "relation": relation, "window": [t(h0), t(h1)],
            "value": value, "other_signal": other_signal, "other_source": other_source,
            "evidence": sorted(records)}


def level(values, h0=48):
    return hist(L_T3={h0 + i: v for i, v in enumerate(values)})


# ---------------------------------------------------------------- support.check


@pytest.mark.parametrize("relation,value,good,bad", [
    ("above", 5.0, [5.4, 5.5, 5.6], [5.4, 4.2, 5.6]),
    ("below", 1.0, [0.4, 0.5, 0.6], [0.4, 1.6, 0.6]),
    ("rises", None, [1.0, 1.5, 2.2], [2.2, 1.5, 1.0]),
    ("falls", None, [2.2, 1.5, 1.0], [1.0, 1.5, 2.2]),
    ("constant", None, [2.00, 2.03, 1.98], [2.0, 2.3, 2.0]),
])
def test_one_signal_relations_pass_on_support_and_fail_on_contradiction(relation, value, good, bad):
    for values, expected in ((good, True), (bad, False)):
        recs = level(values)
        ok, why = support.check(A("L_T3", relation, 48, 50, recs, value=value), recs)
        assert ok is expected, why
        assert why


def test_states_are_compared_exactly():
    recs = hist(S_PU4={48: 1.0, 49: 1.0, 50: 0.0})
    assert support.check(A("S_PU4", "constant", 48, 50, recs), recs)[0] is False
    recs = hist(S_PU4={48: 1.0, 49: 1.0, 50: 1.0})
    assert support.check(A("S_PU4", "constant", 48, 50, recs, value=1.0), recs)[0] is True


def test_readings_outside_the_window_do_not_count():
    recs = level([5.4, 5.5, 5.6, 2.0])  # hour 51 holds 2.0, outside the window 48..50
    assert support.check(A("L_T3", "above", 48, 50, recs, value=5.0), recs)[0] is True


def test_repeats_24h_compares_each_hour_with_the_day_before():
    day1 = {24: 3.1, 25: 3.4, 26: 3.8, 27: 4.0}
    copy = {48: 3.11, 49: 3.4, 50: 3.79, 51: 4.0}
    fresh = {48: 2.0, 49: 2.2, 50: 2.4, 51: 2.6}
    for day2, expected in ((copy, True), (fresh, False)):
        recs = hist(L_T3={**day1, **day2})
        ok, why = support.check(A("L_T3", "repeats_24h", 48, 51, recs), recs)
        assert ok is expected, why
    only_day2 = hist(L_T3=copy)  # the day before is not cited, so nothing shows the repeat
    assert support.check(A("L_T3", "repeats_24h", 48, 51, only_day2), only_day2)[0] is False


def test_wire_values_are_compared_with_the_historian_at_the_same_hour():
    h = hist(L_T3={48: 2.0, 49: 2.5, 50: 3.0, 51: 3.5})
    # the poll at the top of each hour carries the hourly value; the half-hour poll does not,
    # and an hour whose top-of-hour poll was lost (hour 51) has no wire value to compare
    same = {**wire(1, "plc", 48.00001, "L_T3", 2.0), **wire(2, "plc", 48.5, "L_T3", 2.25),
            **wire(3, "plc", 49.00001, "L_T3", 2.51), **wire(4, "plc", 50.00001, "L_T3", 3.0),
            **wire(5, "plc", 51.5, "L_T3", 3.75)}
    moved = {**wire(1, "plc", 48.00001, "L_T3", 3.0), **wire(3, "plc", 49.00001, "L_T3", 3.6),
             **wire(4, "plc", 50.00001, "L_T3", 4.1)}
    for rel, wire_recs, expected in (("equals_other", same, True), ("equals_other", moved, False),
                                     ("differs_from_other", moved, True),
                                     ("differs_from_other", same, False)):
        recs = {**h, **wire_recs}
        a = A("L_T3", rel, 48, 51, recs, other_signal="L_T3", other_source="wire_plc")
        ok, why = support.check(a, recs)
        assert ok is expected, (rel, why)


def test_the_two_capture_points_are_kept_apart():
    h = hist(L_T3={48: 2.0})
    recs = {**h, **wire(1, "scada", 48.00001, "L_T3", 2.0), **wire(2, "plc", 48.00001, "L_T3", 4.0)}
    a = A("L_T3", "differs_from_other", 48, 48, recs, other_signal="L_T3", other_source="wire_plc")
    assert support.check(a, recs)[0] is True
    a = A("L_T3", "differs_from_other", 48, 48, recs, other_signal="L_T3", other_source="wire_scada")
    assert support.check(a, recs)[0] is False


def test_correlation_relations():
    state = {48 + i: v for i, v in enumerate([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])}
    follows = {48 + i: v for i, v in enumerate([30.0, 90.0, 31.0, 89.0, 30.5, 90.5])}
    flat = {48 + i: v for i, v in enumerate([90.0, 89.9, 90.1, 90.0, 89.9, 90.1])}
    for pressure, rel, expected in ((follows, "correlates_with", True),
                                    (flat, "correlates_with", False),
                                    (flat, "uncorrelated_with", True),
                                    (follows, "uncorrelated_with", False)):
        recs = hist(P_J256=pressure, S_PU4=state)
        a = A("P_J256", rel, 48, 53, recs, other_signal="S_PU4", other_source="historian")
        ok, why = support.check(a, recs)
        assert ok is expected, (rel, why)


def test_a_claimed_coefficient_must_match_the_records():
    recs = hist(P_J256={48 + i: v for i, v in enumerate([30.0, 90.0, 31.0, 89.0, 30.5, 90.5])},
                S_PU4={48 + i: v for i, v in enumerate([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])})
    a = A("P_J256", "correlates_with", 48, 53, recs, value=0.2, other_signal="S_PU4",
          other_source="historian")
    assert support.check(a, recs)[0] is False


def test_event_relations_read_the_wire_records():
    reads = wire(1, "plc", 48.00001, "S_PU4", 1.0, plc="PLC3", src="192.168.1.13")
    write = wire(9, "plc", 48.02, "S_PU4", 1, kind="write", plc="PLC3", src="192.168.1.3",
                 dst="192.168.1.13", src_mac="02:00:00:00:00:03")
    with_write = {**reads, **write}
    present = A("PLC3", "event_present", 48, 48, with_write, source="wire_plc")
    assert support.check(present, with_write)[0] is True
    assert support.check({**present, "evidence": sorted(reads)}, reads)[0] is False
    absent = A("PLC3", "event_absent", 48, 48, reads, source="wire_plc")
    assert support.check(absent, reads)[0] is True
    assert support.check(absent, with_write)[0] is False
    assert support.check(absent, {})[0] is False  # nothing shows the capture covered the window
    by_kind = A("192.168.1.3", "event_present", 48, 48, with_write, source="wire_plc",
                other_signal="arp")
    assert support.check(by_kind, with_write)[0] is False  # the record is a write, not an ARP reply


def test_malformed_assertions_fail_with_a_reason():
    recs = level([5.4, 5.5, 5.6])
    for bad in ({**A("L_T3", "above", 48, 50, recs), "value": None},
                {**A("L_T3", "goes_up", 48, 50, recs)},
                {**A("L_T3", "rises", 48, 50, recs), "source": "hmi"},
                {**A("L_T3", "rises", 48, 50, recs), "window": ["yesterday"]},
                {**A("L_T3", "equals_other", 48, 50, recs), "other_source": None}):
        ok, why = support.check(bad, recs)
        assert ok is False and why


# ---------------------------------------------------------------- validator


def _store(tmp_path) -> EvidenceStore:
    store = EvidenceStore(tmp_path / "e.sqlite")
    for ds, values in ((H, [5.4, 5.5, 5.6]), (OTHER, [5.5, 5.5, 5.5])):
        ids = [f"{ds}:h{h:03d}" for h in (48, 49, 50)]
        store.put_records(ds, pd.DataFrame({"L_T3": values}), ids, [t(h) for h in (48, 49, 50)])
    rows = [*wire(1, "plc", 48.00001, "S_PU4", 1.0, plc="PLC3", src="192.168.1.13").values(),
            *wire(9, "plc", 48.02, "S_PU4", 1, kind="write", plc="PLC3", src="192.168.1.3",
                  dst="192.168.1.13").values()]
    store.put_records(W, pd.DataFrame([{k: v for k, v in r.items() if k not in ("id", "t")}
                                       for r in rows]),
                      [r["id"] for r in rows], [r["t"] for r in rows])
    return store


def _hist_ids(ds=H):
    return [f"{ds}:h{h:03d}" for h in (48, 49, 50)]


def _above(ids, value=5.0):
    return {"signal": "L_T3", "source": "historian", "relation": "above", "window": [t(48), t(50)],
            "value": value, "other_signal": None, "other_source": None, "evidence": ids}


def _investigation(findings, pivots=()):
    return {"verdict": "attack", "cause": "attack", "hypothesis": "h", "affected_assets": ["T3"],
            "concealment": {"present": False, "falsified_signals": [], "extent": "none",
                            "injection": "unknown"},
            "findings": list(findings), "pivots": list(pivots), "confidence": "medium"}


def _explanation(narrative, techniques=()):
    return {"title": "x", "summary": "s", "narrative": list(narrative),
            "techniques": list(techniques), "physical_impact": "p", "recommended_actions": []}


def test_validator_accepts_supported_bound_claims(tmp_path):
    store = _store(tmp_path)
    known = store.known_ids_for([H, W])
    ids = _hist_ids()
    finding = {"text": "T3 stayed high", "assertions": [_above(ids)], "evidence": ids}
    pivot = {"question": "q", "tool": "telemetry_window", "finding": "high", "evidence": ids[:2],
             "supports": 0}
    assert validate.validate("investigate", _investigation([finding], [pivot]), known,
                             store.records_by_ids) == []
    narrative = {"text": "The level of T3 stayed high.", "finding": 0, "evidence": ids[:1]}
    assert validate.validate("explain", _explanation([narrative]), known, store.records_by_ids,
                             findings=[finding]) == []


def test_validator_rejects_an_id_from_another_case(tmp_path):
    store = _store(tmp_path)
    known = store.known_ids_for([H, W])
    other = _hist_ids(OTHER)
    finding = {"text": "T3 stayed high", "assertions": [_above(other)], "evidence": other}
    errors = validate.validate("investigate", _investigation([finding]), known, store.records_by_ids)
    assert any(other[0] in e for e in errors), errors
    # the store holds the other case's records, so only the case's own IDs keep them out
    finding = {"text": "T3 stayed high", "assertions": [_above(other)], "evidence": _hist_ids()}
    errors = validate.validate("investigate", _investigation([finding]), known, store.records_by_ids)
    assert any("assertions[0]" in e and other[0] in e for e in errors), errors


def test_validator_rejects_a_finding_without_assertions(tmp_path):
    store = _store(tmp_path)
    ids = _hist_ids()
    finding = {"text": "T3 stayed high", "assertions": [], "evidence": ids}
    errors = validate.validate("investigate", _investigation([finding]),
                               store.known_ids_for([H, W]), store.records_by_ids)
    assert any("findings[0]" in e and "assertion" in e for e in errors), errors


def test_validator_rejects_an_unsupported_assertion(tmp_path):
    store = _store(tmp_path)
    ids = _hist_ids()
    finding = {"text": "T3 stayed above 6 m", "assertions": [_above(ids, value=6.0)], "evidence": ids}
    errors = validate.validate("investigate", _investigation([finding]),
                               store.known_ids_for([H, W]), store.records_by_ids)
    assert any("findings[0].assertions[0]" in e for e in errors), errors


def test_validator_checks_the_binding_of_narrative_items(tmp_path):
    store = _store(tmp_path)
    known = store.known_ids_for([H, W])
    ids = _hist_ids()
    finding = {"text": "T3 stayed high", "assertions": [_above(ids[:2])], "evidence": ids[:2]}
    missing = {"text": "n", "finding": 3, "evidence": ids[:1]}
    errors = validate.validate("explain", _explanation([missing]), known, store.records_by_ids,
                               findings=[finding])
    assert any("narrative[0]" in e and "3" in e for e in errors), errors
    wider = {"text": "n", "finding": 0, "evidence": [ids[2]]}  # cited by no assertion of finding 0
    errors = validate.validate("explain", _explanation([wider]), known, store.records_by_ids,
                               findings=[finding])
    assert any(ids[2] in e for e in errors), errors
    unbound = {"text": "n", "evidence": ids[:1]}
    errors = validate.validate("explain", _explanation([unbound]), known, store.records_by_ids,
                               findings=[finding])
    assert any("narrative[0]" in e for e in errors), errors


def test_triage_items_carry_their_own_assertions(tmp_path):
    store = _store(tmp_path)
    ids = _hist_ids()
    out = {"severity": "high", "verdict": "investigate",
           "rationale": [{"text": "T3 high", "finding": 0, "evidence": ids}]}
    assert validate.validate("triage", out, store.known_ids_for([H, W]), store.records_by_ids)
    out["rationale"][0] = {"text": "T3 high", "assertions": [_above(ids)], "evidence": ids}
    assert validate.validate("triage", out, store.known_ids_for([H, W]), store.records_by_ids) == []


def test_answers_that_are_not_json_fail_validation(tmp_path):
    store = _store(tmp_path)
    errors = validate.validate("investigate", {"_unparsed": "it is an attack"},
                               store.known_ids_for([H, W]), store.records_by_ids)
    assert errors and "JSON" in errors[0]


def test_claim_stats_count_cited_supported_and_bound_claims(tmp_path):
    store = _store(tmp_path)
    known = store.known_ids_for([H, W])
    ids, other = _hist_ids(), _hist_ids(OTHER)
    findings = [{"text": "high", "assertions": [_above(ids), _above(ids, value=6.0)], "evidence": ids},
                {"text": "other case", "assertions": [_above(other)], "evidence": other},
                {"text": "no check", "assertions": [], "evidence": ids}]
    pivots = [{"question": "q", "tool": "t", "finding": "f", "evidence": ids[:1], "supports": 0},
              {"question": "q", "tool": "t", "finding": "f", "evidence": ids[:1]}]
    stats = validate.claim_stats("investigate", _investigation(findings, pivots), known,
                                 store.records_by_ids)
    assert stats == {"claims": 5, "cited": 4, "assertions": 3, "supported": 1, "bound": 3}


def test_absence_claims_are_checked_against_the_case_wire_records(tmp_path):
    store = _store(tmp_path)
    known = store.known_ids_for([H, W])
    read_id = f"{W}:plc:1"
    absent = {"signal": "PLC3", "source": "wire_plc", "relation": "event_absent",
              "window": [t(48), t(48)], "value": None, "other_signal": None, "other_source": None,
              "evidence": [read_id]}
    finding = {"text": "no write reached PLC3", "assertions": [absent], "evidence": [read_id]}
    out = _investigation([finding])
    # the cited read alone shows no write, but the store holds one inside the window
    assert validate.validate("investigate", out, known, store.records_by_ids) == []
    errors = validate.validate("investigate", out, known, validate.CaseRecords(store, [H, W]))
    assert any("findings[0].assertions[0]" in e for e in errors), errors
