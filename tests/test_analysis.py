import pytest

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
