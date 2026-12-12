from lynceus.cases import spec as S
from lynceus.store import EvidenceStore


def test_case_counts_match_the_scope():
    assert len(S.enumerate_cases("eval", "all")) == 450
    assert len(S.enumerate_cases("eval", "core")) == 216
    assert len(S.enumerate_cases("dev", "all")) == 108
    assert len(S.enumerate_cases("dev", "core")) == 108


def test_case_ids_are_unique_stable_and_label_free():
    a = S.enumerate_cases("eval", "all")
    assert a == S.enumerate_cases("eval", "all")
    ids = [c.case_id for c in a]
    assert len(set(ids)) == len(ids)
    assert S.scan_for_labels(ids) == []
    dev = {c.case_id for c in S.enumerate_cases("dev")}
    assert not dev & set(ids)


def test_core_cases_are_the_same_cases_as_in_all():
    core = {c.case_id for c in S.enumerate_cases("eval", "core")}
    assert core <= {c.case_id for c in S.enumerate_cases("eval", "all")}


def test_every_variant_of_an_action_shares_one_week():
    cases = [c for c in S.enumerate_cases("dev") if c.kind == "attack"]
    by_action = {}
    for c in cases:
        by_action.setdefault(c.action, set()).add(c.seed)
    assert all(len(s) == 1 for s in by_action.values())
    assert len({next(iter(s)) for s in by_action.values()}) == len(by_action)


def test_label_scan_finds_labels_and_passes_detector_text():
    assert S.scan_for_labels(["incident on PU4-force_on"])
    assert S.scan_for_labels(["level replay_plant"])
    assert S.scan_for_labels(["historian_wire alert on PLC4: L_T3 differs from the wire"]) == []


def test_store_ids_for_one_case_only(tmp_path):
    import pandas as pd
    store = EvidenceStore(tmp_path / "e.sqlite")
    for ds in ("ct:dev:C-aaaaaaaaaa", "ct:dev:C-bbbbbbbbbb", "ctw:dev:C-aaaaaaaaaa"):
        store.put_records(ds, pd.DataFrame([{"x": 1}]), [f"{ds}:h000"], ["2030-01-01T00:00:00"])
    ids = store.known_ids_for(["ct:dev:C-aaaaaaaaaa", "ctw:dev:C-aaaaaaaaaa"])
    assert ids == {"ct:dev:C-aaaaaaaaaa:h000", "ctw:dev:C-aaaaaaaaaa:h000"}
    recs = store.records_by_ids(["ct:dev:C-aaaaaaaaaa:h000", "nope"])
    assert list(recs) == ["ct:dev:C-aaaaaaaaaa:h000"] and recs["ct:dev:C-aaaaaaaaaa:h000"]["x"] == 1
