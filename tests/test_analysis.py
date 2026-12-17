import pytest

from zerolabel import analysis
from zerolabel.analysis import run_agreement


def d(i, x, y, r=5.0):
    return {"id": i, "x": x, "y": y, "r": r}


def test_identical_runs_agree_fully():
    a = [[d(0, 10, 10), d(1, 50, 50)], []]
    r = run_agreement(a, [list(f) for f in a])
    assert r["agreement"] == 1.0 and r["identical_output"] is True
    assert r["center_diff_mean"] == 0.0


def test_partial_agreement_counts_both_sides():
    a = [[d(0, 10, 10), d(1, 50, 50)]]
    b = [[d(0, 11, 10), d(5, 200, 200)]]
    r = run_agreement(a, b)
    assert (r["matched"], r["only_first"], r["only_second"]) == (1, 1, 1)
    assert r["agreement"] == pytest.approx(1 / 3, abs=1e-4)
    assert r["center_diff_mean"] == pytest.approx(1.0)
    assert r["identical_output"] is False


def test_empty_runs():
    assert run_agreement([[]], [[]])["agreement"] is None


def test_variability_without_any_sam_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "OUT", tmp_path)      # like a fresh clone
    assert analysis.sam_variability() == []


def test_summary_by_level_pools_seeds(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(analysis, "OUT", tmp_path / "out")
    monkeypatch.setattr(analysis, "DATA", tmp_path / "data")
    (tmp_path / "out" / "cv_tracks").mkdir(parents=True)
    vids = []
    for seed, pred in enumerate([[d(0, 10, 10)], [d(0, 300, 300)]]):
        name = f"v{seed}"
        (tmp_path / "data" / name).mkdir(parents=True)
        (tmp_path / "data" / name / "truth.json").write_text(json.dumps({"frames": [[d(0, 10, 10)]]}))
        (tmp_path / "out" / "cv_tracks" / f"{name}.json").write_text(json.dumps({"frames": [pred]}))
        vids.append({"name": name, "level": 1, "seed": seed})
    rows = analysis.summary_by_level(vids)
    assert len(rows) == 1                               # no SAM tracks: no SAM row
    assert (rows[0]["recall_mean"], rows[0]["precision_pooled"]) == (0.5, 0.5)
