import math

import numpy as np
import pandas as pd
import pytest

from scorecraft import metrics as m


def test_gini_perfect_and_reversed():
    assert m.gini([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert m.gini([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(-1.0)


def test_ks_perfect_separation():
    assert m.ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_ks_partial():
    # bads at 0.3, 0.9; goods at 0.1, 0.5 -> best split below 0.3: F_good 0.5, F_bad 0 -> 0.5
    assert m.ks([0, 1, 0, 1], [0.1, 0.3, 0.5, 0.9]) == pytest.approx(0.5)


def test_brier():
    assert m.brier([0, 1], [0.0, 0.5]) == pytest.approx(0.125)


def test_single_class_raises():
    with pytest.raises(ValueError, match="both classes"):
        m.gini([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="both classes"):
        m.ks([1, 1], [0.1, 0.2])


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).random(1000)
    assert m.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_known_value():
    expected = np.array([0.0] * 50 + [1.0] * 50)
    actual = np.array([0.0] * 60 + [1.0] * 40)
    want = (0.6 - 0.5) * math.log(0.6 / 0.5) + (0.4 - 0.5) * math.log(0.4 / 0.5)
    assert m.psi(expected, actual, bins=2) == pytest.approx(want)


def test_calibration_table():
    y = [0, 0, 1, 1]
    p = [0.1, 0.1, 0.9, 0.9]
    t = m.calibration_table(y, p, bins=2)
    assert list(t["n"]) == [2, 2]
    assert list(t["observed_rate"]) == [0.0, 1.0]
    assert t["mean_pd"].tolist() == pytest.approx([0.1, 0.9])


def test_strategy_table_profit_by_hand():
    # PDs 0.05 (good, ead 100), 0.10 (bad, ead 200), 0.30 (good, ead 100), 0.60 (bad, ead 50)
    y, p, ead = [0, 1, 0, 1], [0.05, 0.10, 0.30, 0.60], [100, 200, 100, 50]
    t = m.strategy_table(y, p, ead, lgd=0.5, margin=0.2, cutoffs=[0.05, 0.10, 0.30, 0.60])
    t = t.set_index("cutoff")
    assert t.loc[0.05, "profit"] == pytest.approx(20)  # +0.2*100
    assert t.loc[0.10, "profit"] == pytest.approx(20 - 100)  # -0.5*200
    assert t.loc[0.30, "profit"] == pytest.approx(-80 + 20)
    assert t.loc[0.60, "profit"] == pytest.approx(-60 - 25)
    assert t.loc[0.30, "approval_rate"] == pytest.approx(0.75)
    assert t.loc[0.30, "bad_rate"] == pytest.approx(1 / 3)


def test_choose_cutoff_tie_prefers_higher_approval():
    t = pd.DataFrame(
        {"cutoff": [0.1, 0.2, 0.3], "approval_rate": [0.5, 0.7, 0.9], "profit": [5, 10, 10]}
    )
    assert m.choose_cutoff(t) == 0.3


def test_all_bad_portfolio_gives_finite_lowest_cutoff():
    y, p, ead = [1, 1, 1], [0.2, 0.3, 0.4], [100, 100, 100]
    t = m.strategy_table(y, p, ead, cutoffs=[0.1, 0.2, 0.3, 0.4])
    c = m.choose_cutoff(t)
    assert c == 0.1
    row = t.set_index("cutoff").loc[c]
    assert row["approval_rate"] == 0
    assert np.isfinite(row["profit"])
    assert np.isnan(row["bad_rate"])  # nobody approved: bad rate undefined, not 0


def test_fairness_table():
    approved = np.array([True, True, False, True, False, False])
    y = np.array([0, 1, 0, 0, 0, 1])
    group = np.array(["A", "A", "A", "B", "B", "B"])
    t = m.fairness_table(approved, y, group).set_index("group")
    assert t.loc["A", "approval_rate"] == pytest.approx(2 / 3)
    assert t.loc["B", "approval_rate"] == pytest.approx(1 / 3)
    assert t.loc["A", "adverse_impact_ratio"] == pytest.approx(1.0)
    assert t.loc["B", "adverse_impact_ratio"] == pytest.approx(0.5)
    assert t.loc["A", "bad_rate_approved"] == pytest.approx(0.5)
    assert t.loc["B", "n"] == 3


def test_psi_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        m.psi([], [0.1])
    with pytest.raises(ValueError, match="empty"):
        m.psi([0.1], [])


def test_strategy_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        m.strategy_table([], [], [])


def test_strategy_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        m.strategy_table([0, 1, 0], [0.1, 0.2], [1.0, 1.0, 1.0])
