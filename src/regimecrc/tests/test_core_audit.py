"""Small synthetic tests for the R1 additions (plug-in rule, status, weighted summary, paired test).

    python -m pytest src/regimecrc/tests -q
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pytest
from regimecrc import (crc_threshold, plugin_threshold, time_forward, time_forward_nested, min_units, step_curve, has_loss,
                       effective_target, unit_status, summarise, summarise_weighted, holm, paired_test, above_alpha_test)

GRID = np.linspace(0, 1, 101)


def _curves(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([step_curve(rng.uniform(0, 1, 50) ** 2, GRID) for _ in range(n)])


def test_plugin_not_above_crc():
    for n in (9, 15, 40, 200):
        C = _curves(n, n)
        for a in (0.1, 0.2, 0.3):
            lc, lp = crc_threshold(C, GRID, a, infeasible="conservative"), plugin_threshold(C, GRID, a)
            assert np.isnan(lc) or lp <= lc + 1e-12


def test_crc_approaches_plugin():
    C = _curves(20000, 1)
    assert abs(crc_threshold(C, GRID, 0.2) - plugin_threshold(C, GRID, 0.2)) <= GRID[1] - GRID[0] + 1e-12


def test_deferred_vs_non_informative():
    floor = min_units(0.1)
    ones = np.ones((floor, len(GRID))); ones[:, -1] = 0.5          # never feasible, even at the end of the grid
    assert np.isnan(crc_threshold(ones[:floor - 1], GRID, 0.1, infeasible="conservative"))      # below floor: deferral
    assert np.isnan(crc_threshold(ones, GRID, 0.1))                                              # legacy: NaN
    assert crc_threshold(ones, GRID, 0.1, infeasible="conservative") == GRID[-1]                 # non-informative
    assert plugin_threshold(ones[:1], GRID, 0.1) == GRID[-1] and np.isnan(plugin_threshold(ones[:0], GRID, 0.1))
    st = unit_status([np.nan, GRID[-1], 0.3], GRID[-1])
    assert list(st) == ["deferred", "non_informative", "certified"]


def test_time_forward_defaults_unchanged():
    C = _curves(30, 3); t = np.repeat(np.arange(15), 2); reg = np.tile(["a", "b"], 15)
    l1, x1 = time_forward(t, reg, C, GRID, 0.2)
    l2, x2 = time_forward(t, reg, C, GRID, 0.2, rule="crc", infeasible="defer")
    assert np.array_equal(l1, l2, equal_nan=True) and np.array_equal(x1, x2, equal_nan=True)
    lp, _ = time_forward(t, reg, C, GRID, 0.2, rule="plugin")
    ok = np.isfinite(l1)
    assert np.all(lp[ok] <= l1[ok] + 1e-12) and np.isfinite(lp[t > 0]).all()


def test_nested_avail():
    C = _curves(20, 4); t = np.arange(20); child = np.zeros(20, int); parent = np.zeros(20, int)
    a0, _, _ = time_forward_nested(t, child, parent, C, t, parent, C, GRID, 0.2)
    a1, _, _ = time_forward_nested(t, child, parent, C, t, parent, C, GRID, 0.2, avail=t, p_avail=t)
    assert np.array_equal(a0, a1, equal_nan=True)
    a2, _, _ = time_forward_nested(t, child, parent, C, t, parent, C, GRID, 0.2, avail=t + 1, p_avail=t + 1)
    assert np.isnan(a2[4]) and np.isfinite(a0[4])                   # floor 4 at alpha 0.2: a one-year lag leaves 3 past units


def test_effective_target():
    assert np.isclose(effective_target(0.1, 9), 0.0) and np.isclose(effective_target(0.3, 12), (0.3 * 13 - 1) / 12)


def test_weighted_summary_by_hand():
    df = pd.DataFrame({"reg": ["A"] * 4 + ["B"] * 2, "year": [1, 1, 2, 2, 1, 2], "loss": [0.0, 1.0, 0.5, np.nan, 0.2, 0.4],
                       "w": [1, 3, 2, 5, 1, 1]})
    s = summarise_weighted(df, "reg", "year", "loss", "w").set_index("reg")
    assert np.isclose(s.loc["A", "mean_loss"], (0.75 + 0.5) / 2)      # year 1: (0*1 + 1*3)/4; year 2: deferred piece left out
    assert np.isclose(s.loc["B", "mean_loss"], 0.3) and s.loc["A", "deferred"] == 0


def test_paired_and_holm():
    rng = np.random.default_rng(5)
    a = pd.DataFrame({"reg": np.repeat(["A", "B"], 12), "year": np.tile(np.arange(12), 2), "loss": rng.uniform(0.3, 0.6, 24)})
    b = a.assign(loss=np.r_[a.loss[:12] - 0.25, a.loss[12:]])
    r = paired_test(a, b, "reg", "year").set_index("reg")
    assert r.loc["A", "p_wilcoxon"] < 0.01 and r.loc["B", "p_wilcoxon"] == 1.0 and np.isclose(r.loc["A", "diff"], 0.25)
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


# ---- R6 X4 (R2 CODE-1 to CODE-4) ----

def test_nan_curves_are_refused_and_excluded_on_purpose():
    C = _curves(12, 7); C[[2, 8]] = np.nan                            # units without a loss (region-years without floods)
    assert list(has_loss(C)) == [i not in (2, 8) for i in range(12)]
    with pytest.raises(ValueError):
        crc_threshold(C, GRID, 0.2)
    with pytest.raises(ValueError):
        plugin_threshold(C, GRID, 0.2)
    t = np.arange(12); reg = np.zeros(12, int)
    with pytest.raises(ValueError):
        time_forward(t, reg, C, GRID, 0.2)                            # NaN units left in calib: error, not silent NaN
    ok = has_loss(C)
    lam, loss = time_forward(t, reg, C, GRID, 0.2, calib=ok)
    ref, _ = time_forward(t[ok], reg[ok], C[ok], GRID, 0.2)
    assert np.array_equal(lam[ok], ref, equal_nan=True)               # the same thresholds as without those units
    assert np.isfinite(lam[8]) and np.isnan(loss[8])                  # still a threshold (and a cost), but no loss
    assert np.isnan(lam[4]) and np.isfinite(lam[5])                   # the floor (4 at alpha 0.2) counts units with a loss


def test_unit_status_exact_grid_end():
    fire = np.unique(np.r_[np.linspace(0, 0.99, 991), 1 - np.geomspace(1e-2, 1e-5, 200), 1.0])
    st = unit_status([fire[-2], fire[-1], np.nan], fire[-1])
    assert fire[-2] == 1 - 1e-5 and list(st) == ["certified", "non_informative", "deferred"]


def test_weighted_summary_pooled_row():
    df = pd.DataFrame({"reg": ["A", "A", "B", "B", "C"], "year": [1, 2, 1, 2, 2], "loss": [0.1, 0.3, np.nan, 0.5, 0.2]})
    s = summarise_weighted(df, "reg", "year", "loss").set_index("reg")
    assert np.isclose(s.loc["ALL", "mean_loss"], np.mean([0.1, 0.3, 0.5, 0.2]))
    assert s.loc["ALL", "time_units"] == 5 and s.loc["ALL", "deferred"] == 1
    assert s.loc["ALL", "ci_lo"] <= s.loc["ALL", "mean_loss"] <= s.loc["ALL", "ci_hi"]


def test_above_alpha_test():
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"reg": np.repeat(["hi", "lo", "nan"], 15),
                       "loss": np.r_[rng.uniform(0.4, 0.6, 15), rng.uniform(0.0, 0.2, 15), [np.nan] * 14 + [0.9]]})
    t = above_alpha_test(df, "reg", 0.3).set_index("reg")
    assert t.loc["hi", "p_t_holm"] < 0.001 and t.loc["lo", "p_t"] > 0.99
    assert t.loc["nan", "n"] == 1 and np.isnan(t.loc["nan", "p_t"])   # NaN losses dropped; one unit gives no test
    assert np.isclose(t.loc["hi", "mean_loss"], df.loss[:15].mean())


def test_nested_level_from_counts_only():
    """CODE-4: a child with enough units whose threshold is infeasible is deferred, never handed to the parent."""
    n = 12; t = np.arange(n); child = np.zeros(n, int); parent = np.zeros(n, int)
    bad = np.ones((n, len(GRID)))                                     # child curves never meet alpha
    good = np.zeros((n, len(GRID))); pt = t - n                       # parent units: all earlier, always enough
    lam, _, level = time_forward_nested(t, child, parent, bad, pt, parent, good, GRID, 0.2, infeasible="defer")
    floor = min_units(0.2)
    assert (level[floor:] == 0).all() and np.isnan(lam[floor:]).all()
    assert (level[1:floor] == 2).all() and np.isfinite(lam[1:floor]).all()   # too few child units: parent (count rule)
    lam_c, _, lev_c = time_forward_nested(t, child, parent, bad, pt, parent, good, GRID, 0.2, infeasible="conservative")
    assert (lev_c[floor:] == 1).all() and (lam_c[floor:] == GRID[-1]).all()


def test_nested_plugin_rule():
    C = _curves(30, 9); t = np.repeat(np.arange(15), 2); child = np.tile([0, 1], 15); parent = np.zeros(30, int)
    lc, _, _ = time_forward_nested(t, child, parent, C, t, parent, C, GRID, 0.2, rule="crc", infeasible="conservative")
    lp, _, lvp = time_forward_nested(t, child, parent, C, t, parent, C, GRID, 0.2, rule="plugin")
    ok = np.isfinite(lc)
    assert np.all(lp[ok] <= lc[ok] + 1e-12)                           # plug-in never more cautious than CRC
    assert (lvp[t >= min_units(0.2)] == 1).all()                      # level still chosen by the unit count
