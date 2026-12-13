import pytest

from lynceus import provenance as P


def _tree(tmp_path, text=b"a = 1\n"):
    (tmp_path / "src.py").write_bytes(text)
    return {"thing": ("src.py", "absent.csv")}


def test_a_stamped_file_stays_fresh_until_a_source_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SOURCES", _tree(tmp_path))
    out = tmp_path / "derived.pkl"
    out.write_bytes(b"x")
    assert not P.fresh(out, "thing", root=tmp_path)  # no record of what produced it
    P.stamp(out, "thing", root=tmp_path)
    assert P.fresh(out, "thing", root=tmp_path)
    (tmp_path / "src.py").write_bytes(b"a = 2\n")
    assert not P.fresh(out, "thing", root=tmp_path)


def test_line_endings_do_not_change_the_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SOURCES", _tree(tmp_path, b"a = 1\nb = 2\n"))
    unix = P.fingerprint("thing", root=tmp_path)
    (tmp_path / "src.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert P.fingerprint("thing", root=tmp_path) == unix


def test_a_missing_derived_file_is_never_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SOURCES", _tree(tmp_path))
    out = tmp_path / "derived.pkl"
    out.write_bytes(b"x")
    P.stamp(out, "thing", root=tmp_path)
    out.unlink()
    assert not P.fresh(out, "thing", root=tmp_path)


def test_every_named_code_source_exists():
    for rels in P.SOURCES.values():
        for rel in rels:
            if rel.startswith("lynceus/"):
                assert (P.ROOT / rel).exists(), rel


def test_a_blue_team_fitted_by_other_code_is_refused(tmp_path):
    from lynceus.cases.build import load_blue
    from lynceus.redteam import blue as BT
    with pytest.raises(FileNotFoundError, match="python -m lynceus setup"):
        BT.require(tmp_path / "sim_blue.pkl")
    stale = tmp_path / "sim_blue.pkl"
    stale.write_bytes(b"fitted by code nobody recorded")
    with pytest.raises(RuntimeError, match="python -m lynceus setup"):
        load_blue(stale)


def test_a_store_built_by_other_code_is_refused(tmp_path):
    from lynceus import pipeline
    db = tmp_path / "evidence.sqlite"
    with pytest.raises(FileNotFoundError, match="python -m lynceus build"):
        pipeline.require_store(db)
    db.write_bytes(b"")
    with pytest.raises(RuntimeError, match="python -m lynceus build"):
        pipeline.require_store(db)


def test_setup_refits_the_blue_team_and_rebuilds_the_store_when_stale(monkeypatch):
    from lynceus import doctor, pipeline
    from lynceus import fetch as F
    from lynceus import reproduce as RP
    from lynceus.redteam import blue
    calls = []
    monkeypatch.setattr(F, "fetch", lambda log: calls.append("fetch"))
    monkeypatch.setattr(blue, "train", lambda: calls.append("blue"))
    monkeypatch.setattr(pipeline, "build", lambda results=True: calls.append(("build", results)))
    monkeypatch.setattr(P, "fresh", lambda path, kind, root=P.ROOT: False)
    monkeypatch.setattr(doctor, "run_checks", lambda **kw: [])
    monkeypatch.setattr(doctor, "print_checks", lambda checks: 0)
    assert RP.setup(model=False, browser=False, dhalsim=False, log=lambda s: None) == 0
    assert calls == ["fetch", "blue", ("build", False)]  # setup leaves eval/results alone
