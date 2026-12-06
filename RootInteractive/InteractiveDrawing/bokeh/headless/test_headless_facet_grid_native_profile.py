"""PHASE_5_3 stage 2, step 1: the statistics of the one shared histogram's profile, checked without the grid.

In plain words. Stage 1 wrote the tests of the facet grid before the code; they read the numbers through the grid
page (facet_by, group_by), which comes only in step 2. These tests read the same numbers from the same histogram and
its profile along Y, on a page WITHOUT facet_by and group_by, so that step 1 (the profile statistics) can be checked
on its own (the Architect's decision a, 2026-12-06). The reference is the same: dfdraw's statistics written in numpy
(facet_grid_native.dfdraw_profile; proposal v0.9, section 3.3).

What they check, for every bin of X, the facet and the group axes:
- P1  no weight: entries, count, mean, std with n - 1, sem = std / sqrt(n), sum_w2, the median by numpy's "linear";
      the projection's bin_index_j columns (the histogram's own axis numbering);
- P2  one weight column, both weighted median rules ("inverted_cdf", "linear");
- P3  three curves (a weights vector [None, w, w*w2]) and a selection vector (side == 0, side == 1);
- P4  signed weights (decision F5 a): every kind of bin, each compared on its own;
- P5  weights computed in the browser: negative in some rows (median NaN there), NaN and +-inf (rows dropped);
- P6  one row in a bin gives std 0 and sem 0 (decision A1); two rows of weights 1 and 1e-18 use the formulas;
- P7  a selection change and its reset with three curves;
- P8  the same page in Chromium: the browser's columns equal the reference too.
- P0  (runs today and always) the checks refuse wrong numbers: std with n, sem with entries, the other median
      rule, a NaN where a number belongs, a count of weights instead of rows.

Today each P test fails with one named reason (strict expected failures): the profile has no count, sum_w2 and sem,
or a median rule per series is not accepted. Step 1 makes them pass.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import (KnownDefect, STRICT, UNIT, ROWS, ROWS_SMALL, STATS, _node, _browser,
                                              _table, _dict_rule_refusal, _assert_projection, _expected_bin_index,
                                              _curve_refs, _signed_table, _signed_kinds, _check_signed_fixtures,
                                              _set_range, _probes, _mask, _open, _idle, known_defect)

# the figure's grid keys, and its filter "count >= minEntries" (the minimum of rows per line, tested with the grid in
# step 2: N4, W2); today a page with that filter stops loading in Chromium ("Column not defined: count")
GRID_KEYS = ("facet_by", "group_by", "group_shown", "curve_shown", "facetGrid", "filter")
NEW_COLUMNS = ("count", "sum_w2", "sem")


def _profile_arrays(grid, **kw):
    """The native page's arrays (one histogram, dfdraw's statistics) with the figure's grid keys and filter removed:
    one figure on the profile, so that the profile is checked without the grid."""
    arrays = F.native_arrays(grid, **kw)
    options = arrays["figures"][0][2]
    for k in GRID_KEYS:
        options.pop(k, None)
    return arrays


def _profile_page(tmp_path, df, grid, name="profile", compression="none", html=False, **kw):
    """The page; KnownDefect only for today's exact refusal of a median rule per series."""
    arrays = _profile_arrays(grid, **kw)
    err = F.build_error(df, arrays, compression)
    if err is not None:
        qm = arrays["histograms"][0].get("quantile_method")
        known_defect(isinstance(qm, dict) and err == _dict_rule_refusal(qm),
                     f"a median rule per series is not accepted yet (PHASE_5_3 stage 2, step 1): {err[1]}")
        raise AssertionError(f"the page does not build: {err}")
    obj = F.from_array(df, arrays, compression)
    return F.write_html(obj, tmp_path / f"{name}.html") if html else F.write_json(obj, tmp_path / f"{name}.json")


def _columns(grid, series, quantiles=True):
    n = len(F.axes(grid))
    stats = [k for k in STATS if quantiles or not k.startswith("quantile_")]
    return (stats + [f"bin_center_{j}" for j in range(1, n)] + [f"bin_index_{j}" for j in range(1, n)]
            + (["weights"] if series else []))


def _decode_profile(got, series):
    """KnownDefect only when all three new columns are missing (today's exact state); any other missing column fails."""
    known_defect(all(got.get(k) is None for k in NEW_COLUMNS),
                 "the profile has no count, sum_w2 and sem yet (PHASE_5_3 stage 2, step 1)")
    missing = [k for k, v in got.items() if v is None]
    assert not missing, f"the profile has no column {missing}"
    if series is None:
        return {k: F.decode_numbers(v) for k, v in got.items()}
    keep = np.asarray([str(x) for x in got["weights"]]) == series
    assert keep.any(), f"no rows of the series {series}"
    return {k: F.decode_numbers(v)[keep] for k, v in got.items() if k != "weights"}


def _read(session, grid, series=None, quantiles=True):
    """The profile's columns (quantiles=False: a page without quantiles has no quantile_0)."""
    return _decode_profile(F.node_eval(session, F.PROJECTION_JS,
                                       [f"{F.HIST}_0", _columns(grid, series is not None, quantiles)]), series)


def _check_bin_index(got, grid):
    for j, idx in _expected_bin_index(got, grid).items():
        np.testing.assert_array_equal(got[f"bin_index_{j}"], idx, err_msg=f"bin_index_{j}")


def _check_curves(session, df, grid, curves, mask=None, what="", medians=None):
    for c, ref in _curve_refs(df, grid, curves, mask, medians).items():
        _assert_projection(_read(session, grid, series=c), ref, f"{what} curve {c}",
                           weighted=F.CURVES[c]["kind"] == "weighted")


# ============================================================================== P0: the checks refuse wrong numbers
WRONG = ["std with n instead of n - 1", "sem with entries instead of n_eff", "the other weighted median rule",
         "NaN where a number belongs", "count of weights instead of rows", "a number where NaN belongs"]


@UNIT
@pytest.mark.parametrize("wrong", WRONG)
def test_p0_the_comparison_refuses_wrong_numbers(wrong):
    """P0, negative controls (run today and always): _assert_projection, the comparison of every P test, refuses a
    profile that differs from dfdraw's reference in one way; the reference itself passes."""
    df, g = _table(ROWS_SMALL, sparse=True), F.GRIDS["16x5"]     # sparse: some bins are empty (NaN there)
    weighted = wrong in ("sem with entries instead of n_eff", "the other weighted median rule",
                         "count of weights instead of rows")
    w = df["w"].to_numpy() if weighted else None
    ref = F.dfdraw_profile(df, g, weights=w, kind="weighted" if weighted else "unweighted")
    _assert_projection(copy.deepcopy(ref), ref, "the reference itself", weighted=weighted)
    bad = {k: np.array(v, dtype=float, copy=True) for k, v in ref.items()}
    n, ok = bad["count"], np.isfinite(bad["std"]) & (bad["count"] > 1)
    if wrong == "std with n instead of n - 1":
        bad["std"][ok] = bad["std"][ok] * np.sqrt((n[ok] - 1) / n[ok])
    elif wrong == "sem with entries instead of n_eff":
        bad["sem"][ok] = bad["std"][ok] / np.sqrt(np.abs(bad["entries"][ok]))
    elif wrong == "the other weighted median rule":
        bad["quantile_0"] = np.asarray(F.dfdraw_profile(df, g, weights=w, kind="weighted", median="linear")
                                       ["quantile_0"], float)
    elif wrong == "NaN where a number belongs":
        bad["mean"][np.flatnonzero(np.isfinite(bad["mean"]))[7]] = np.nan
    elif wrong == "count of weights instead of rows":
        bad["count"] = np.where(bad["count"] > 0, np.round(bad["entries"]), 0)
    elif wrong == "a number where NaN belongs":
        bad["quantile_0"] = np.where(np.isfinite(bad["quantile_0"]), bad["quantile_0"], 0.0)
    assert any(not np.array_equal(bad[k], np.asarray(ref[k], float), equal_nan=True) for k in ref), "not vacuous"
    with pytest.raises(AssertionError):
        _assert_projection(bad, ref, wrong, weighted=weighted)


@UNIT
def test_p0_the_expected_failure_is_taken_only_for_its_own_state():
    """P0, negative controls (run today and always): the expected failure "no count, sum_w2 and sem" is raised only
    when all three columns are missing; one missing column, or a missing other column, is a real failure."""
    full = {k: [1.0] for k in ("entries", "mean", "std", "quantile_0") + NEW_COLUMNS}
    with pytest.raises(KnownDefect):
        _decode_profile({**full, "count": None, "sum_w2": None, "sem": None}, None)
    for k in ("count", "sem", "mean"):
        with pytest.raises(AssertionError) as e:
            _decode_profile({**full, k: None}, None)
        assert not isinstance(e.value, KnownDefect), k
    assert _decode_profile(full, None)["sem"].tolist() == [1.0]


# ============================================================================== P1-P7: Node
@_node()
@pytest.mark.parametrize("grid,rows", [("16x5", ROWS), ("4x3x5", ROWS_SMALL), ("codes", ROWS_SMALL)])
@pytest.mark.xfail(**STRICT)
def test_p1_no_weight(node_session, tmp_path, grid, rows):
    """P1: no weight, dfdraw's statistics: entries and count exact; mean, std with n - 1, sem = std / sqrt(n), sum_w2
    and the median by numpy's "linear" to 1e-9; the bin_index_j columns number the histogram's own bins."""
    df, g = _table(rows), F.GRIDS[grid]
    F.node_open(node_session, _profile_page(tmp_path, df, g))
    got = _read(node_session, g)
    _assert_projection(got, F.dfdraw_profile(df, g), grid)
    _check_bin_index(got, g)


@_node()
@pytest.mark.parametrize("rule", ["inverted_cdf", "linear"])
@pytest.mark.xfail(**STRICT)
def test_p2_one_weight_column(node_session, tmp_path, rule):
    """P2: one weight column w (about 5 % of the rows weight 0): entries = sum w, count = rows of weight not 0, the
    weighted mean, std = sqrt(sum w (y - mean)^2 / W), sum_w2, sem = std / sqrt(n_eff), and the weighted median by
    each of dfdraw's two rules, given per series."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _profile_page(tmp_path, df, g, weight="w", quantile_method={"w": rule}))
    ref = F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted", median=rule)
    _assert_projection(_read(node_session, g), ref, f"weight w, {rule}", weighted=True)


@_node()
@pytest.mark.parametrize("curves", [["cOne", "cW", "cWW2"], ["cSide0", "cSide1"]], ids=["weights", "selections"])
@pytest.mark.xfail(**STRICT)
def test_p3_curves(node_session, tmp_path, curves):
    """P3: a weights vector [None, w, w*w2] (one unweighted and two weighted curves, the last an expression) and a
    selection vector [side == 0, side == 1] (two unweighted curves of weight 0 or 1): each curve's rows equal its
    reference."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _profile_page(tmp_path, df, g, curves=curves))
    _check_curves(node_session, df, g, curves, what="curves")


@_node()
@pytest.mark.xfail(**STRICT)
def test_p4_signed_weights(node_session, tmp_path):
    """P4 (decision F5 a, reviews C1, C7): a signed weight column without a median: mean, std and sem by dfdraw's
    signed formulas; every kind of bin present (checked first) and compared on its own: a sum <= 0 gives NaN (also
    for one row), one row of positive weight gives 0, a negative variance gives NaN."""
    df, g = _signed_table(), F.GRIDS["16x5"]
    _check_signed_fixtures(df, g)
    ref = F.dfdraw_profile(df, g, weights=df["wSigned"].to_numpy(), kind="weighted")
    del ref["quantile_0"]
    F.node_open(node_session, _profile_page(tmp_path, df, g, weight="wSigned", y_stat="mean",
                                            hist_extra={"quantiles": []}))
    got = _read(node_session, g, quantiles=False)
    _assert_projection(got, ref, "signed weights", weighted=True)
    for kind, bins in _signed_kinds(ref).items():
        for k in ("mean", "std", "sem"):
            F.assert_close(got[k][bins], ref[k][bins], f"{kind}: {k}")


@_node()
@pytest.mark.xfail(**STRICT)
def test_p5_weights_computed_in_the_browser(node_session, tmp_path):
    """P5 (decision F5 a, review C2): cWNegSome (negative in about 1 % of the rows): the median NaN exactly in the
    bins with a negative weight, finite in the others; cWNotFinite (NaN, +inf, -inf): those rows are dropped."""
    df, g = _signed_table(), F.GRIDS["16x5"]
    _check_signed_fixtures(df, g)
    curves = ["cWNegSome", "cWNotFinite"]
    F.node_open(node_session, _profile_page(tmp_path, df, g, curves=curves))
    _check_curves(node_session, df, g, curves, what="browser weights")


@_node()
@pytest.mark.xfail(**STRICT)
def test_p6_one_row_and_two_unequal_rows(node_session, tmp_path):
    """P6 (decision A1, review F7, C4): a small table where many bins hold one row: std 0 and sem 0 there, for an
    unweighted and a weighted curve; and a table of two rows of weights 1 and 1e-18 in one bin: n_eff is exactly 1,
    but std and sem follow the formulas, not 0."""
    df, g = _table(ROWS_SMALL).iloc[:300].reset_index(drop=True), F.GRIDS["16x5"]
    curves = ["cOne", "cW"]
    refs = _curve_refs(df, g, curves)
    assert (refs["cOne"]["count"] == 1).sum() > 20 and (refs["cOne"]["count"] == 2).sum() > 5, "not vacuous"
    F.node_open(node_session, _profile_page(tmp_path, df, g, curves=curves, name="one"))
    _check_curves(node_session, df, g, curves, what="one row")
    for c in curves:
        got = _read(node_session, g, series=c)
        one = refs[c]["count"] == 1
        assert (got["std"][one] == 0).all() and (got["sem"][one] == 0).all(), c
    two = _table(ROWS_SMALL).iloc[:2].copy()                  # as W11: two rows in one bin
    two["qMaxExpR0"] = np.array([1.0, 1.1], np.float32)
    for col in ("fFt0Occ", "fHadronicRate", "aTgl", "mdEdxExp"):
        two[col] = np.full(2, two[col].iloc[0], two[col].dtype)
    two["w"] = np.array([1.0, 1e-18], np.float32)
    two = two.reset_index(drop=True)
    ref = F.dfdraw_profile(two, g, weights=two["w"].to_numpy(), kind="weighted")
    b = int(np.nanargmax(ref["count"]))
    assert ref["count"][b] == 2 and ref["entries"][b] ** 2 / ref["sum_w2"][b] == 1.0 and ref["std"][b] > 0
    F.node_open(node_session, _profile_page(tmp_path, two, g, weight="w", name="two"))
    got = _read(node_session, g)
    _assert_projection(got, ref, "two unequal rows", weighted=True)
    assert got["std"][b] > 0 and got["sem"][b] > 0, "a zero error bar for two rows"


@_node()
@pytest.mark.xfail(**STRICT)
def test_p7_a_selection_change_with_three_curves(node_session, tmp_path):
    """P7: three curves (cOne, cW, cSide1); a cut on fCutVar and its reset: every curve equals its reference each
    time."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cOne", "cW", "cSide1"]
    F.node_open(node_session, _profile_page(tmp_path, df, g, curves=curves))
    _check_curves(node_session, df, g, curves, what="at load")
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    _check_curves(node_session, df, g, curves, _mask(df, {"fCutVar": (0.2, 0.7)}), "cut")
    _set_range(node_session, "fCutVar", "full", _probes())
    _check_curves(node_session, df, g, curves, what="reset")


# ============================================================================== P8: Chromium
@_browser
@pytest.mark.parametrize("compression", F.COMPRESSIONS)
@pytest.mark.xfail(**STRICT)
def test_p8_the_browser_computes_the_same(headless_session, tmp_path, compression):
    """P8: the page of P3 (three curves) in Chromium, the data sent both ways: each curve's profile, computed by the
    browser, equals its reference; no page error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cOne", "cW", "cWW2"]
    ctx, page, errors = _open(headless_session, _profile_page(tmp_path, df, g, curves=curves, html=True,
                                                              compression=compression))
    try:
        _idle(page)
        import json
        raw = page.evaluate(F.PROJECTION_JS, [f"{F.HIST}_0", _columns(g, True)])
        raw = json.loads(raw, parse_constant=float) if isinstance(raw, str) else raw
        for c, ref in _curve_refs(df, g, curves).items():
            _assert_projection(_decode_profile(raw, c), ref, f"Chromium curve {c}",
                               weighted=F.CURVES[c]["kind"] == "weighted")
        assert not errors, errors
    finally:
        ctx.close()
