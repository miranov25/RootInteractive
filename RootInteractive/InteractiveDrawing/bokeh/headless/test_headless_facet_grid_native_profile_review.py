"""PHASE_5_3 stage 2, step 1, after the review of the first version: the cases the reviewers showed to be wrong.

In plain words. The full panel (GPT35, GPT38, GPT42, GPT43; consolidated by GPT42, 2026-12-06) found that the first
version of step 1 gives wrong numbers or accepts wrong options in five situations. Each test below is one of them,
with the reviewers' own counterexample and a larger table where it helps. The review's names are in brackets.

- Q1 [R1] The rows and the squared weights of a classic profile: `count` must be the rows whose weight is finite and
      not 0 (the Architect's decision F2 a), and `sum_w2` the sum of their squared weights, with and without a
      selection. For a binned histogram they counted rows of weight 0, and added w instead of w * w under a selection;
      the histogram's own sum of transformed weights (here w * w) ignored the transform under a selection.
- Q2 [R2] dfdraw's weighted median of equal values must not depend on the order of the rows: dfdraw orders equal
      values by their weight. With values 0, 0, 10 and weights 9, 1, 9 the "linear" median was 4.44, with 1, 9, 9 it
      was 0; dfdraw gives 0 for both.
- Q3 [R3] dfdraw's statistics with the sub-bin median: the Architect's decision (2026-12-06) is to refuse this
      combination by name, because dfdraw means exact statistics. It was accepted, and its median ignored the
      signed-weight rules.
- Q4 [R4] The rows' bins after JavaScript changes the histogram directly (the number of bins, or a variable, then
      change_selection()): the bins must be computed again. They were kept, so the histogram was wrong.
- Q5 [R5] Python's checks of the options must use the series and median rules in effect: a weighted median rule for
      an unweighted series given as one rule for all, a kind for a series the histogram does not have, a weight
      column with negative values among the options of the weight control, a list of weights where a name belongs.
      They were accepted, or refused by an error that did not name them.

Before the correction each test fails with one named reason (strict expected failure, KnownDefect); the correction
makes them pass and removes the markers. Positive controls (the right options still build) run always.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import (KnownDefect, STRICT, UNIT, ROWS_SMALL, _node, _table, _set_range,
                                              known_defect)
from .test_headless_facet_grid_native_profile import _profile_page, _read

TINY = "hTiny"


def _tiny_arrays(h, widgets=("cut",), params=None):
    """A page with one histogram `h` and one figure on its profile along its first variable."""
    figures = [[["bin_center_1"], ["mean"], {"source": f"{h['name']}_0", "visualization_type": "line",
                                             "name": "tinyFigure"}]]
    return {"figures": figures, "widgets": [["range", [w]] for w in widgets], "histograms": [h],
            "parameters": params or [], "aliases": [], "layout": [["tinyFigure"]],
            "widgetLayout": [list(range(len(widgets)))]}


def _tiny_page(tmp_path, df, h, name="tiny", **kw):
    obj = F.from_array(df, _tiny_arrays(h, **kw))
    return F.write_json(obj, tmp_path / f"{name}.json")


def _profile(session, columns, hist=TINY):
    got = F.node_eval(session, F.PROJECTION_JS, [f"{hist}_0", list(columns)])
    missing = [k for k, v in got.items() if v is None]
    assert not missing, f"the profile has no column {missing}"
    return {k: F.decode_numbers(v) for k, v in got.items()}


# ============================================================================== Q1 [R1]: classic binned count, sum_w2
Q1_RANGES = [[0.0, 12.0], [0.0, 1.0]]
Q1_NBINS = [4, 3]


def _q1_table(rows=3000, seed=11):
    """Y in [0, 12), X in [0, 1), a cut column; weights: 0, positive, negative and not a number, mixed in every bin."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.2, 3.0, rows)
    kind = rng.integers(0, 10, rows)
    w[kind == 0] = 0.0
    w[kind == 1] = -rng.uniform(0.1, 1.0, (kind == 1).sum())
    w[kind == 2] = np.nan
    return pd.DataFrame({"y": rng.uniform(0, 12, rows), "x": rng.uniform(0, 1, rows), "cut": rng.uniform(0, 1, rows),
                         "w": w})


def _q1_reference(df, weights, mask):
    """Per X bin (the profile's rows): the rows of finite weight not 0, the sum of their squared weights, and the
    legacy classic entries (the plain sum of the weights; not a number when a weight is)."""
    sel = df[mask]
    xb = np.floor(sel["x"].to_numpy() * Q1_NBINS[1]).astype(int)
    inside = (sel["y"].to_numpy() >= 0) & (sel["y"].to_numpy() < 12)
    w = sel["w"].to_numpy() if weights else np.ones(len(sel))
    good = np.isfinite(w) & (w != 0)
    out = {"count": np.zeros(Q1_NBINS[1]), "sum_w2": np.zeros(Q1_NBINS[1]), "entries": np.zeros(Q1_NBINS[1]),
           "rows_any_weight": np.zeros(Q1_NBINS[1]), "sum_w": np.zeros(Q1_NBINS[1])}
    for b in range(Q1_NBINS[1]):
        m = inside & (xb == b)
        out["count"][b] = (m & good).sum()
        out["sum_w2"][b] = np.sum(w[m & good] ** 2)
        out["entries"][b] = np.sum(w[m])
        out["rows_any_weight"][b] = m.sum()                       # the first version's count
        out["sum_w"][b] = np.sum(w[m & np.isfinite(w)])           # the first version's sum_w2 under a selection
    return out


# the histogram's own loop over the rows (its path over the rows sorted by bin, used by unbinned profiles, is set aside
# for the call and restored); the transform w * w, and 0 for a weight that is not a number, so that every bin's sum is a
# number and a wrong sum cannot hide behind NaN
HIST_W2_JS = r"""() => {
  const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS' && m.name === 'hTiny')[0];
  const sorted = h._sorted_indices;
  h._sorted_indices = null;
  try { return window.__riH.encode(Array.from(h.histogram('w', (w) => (w === w ? w * w : 0)))); }
  finally { h._sorted_indices = sorted; }
  }"""


def _q1_hist_sum(df, mask, power):
    """The histogram's sum per bin (Y bins fastest) over the selected rows. power 2: of w * w, 0 for a weight that is
    not a number (what HIST_W2_JS must give); power 1: of w itself (the first version under a selection, NaN in a bin
    with such a weight)."""
    sel = df[mask]
    yb = np.floor(sel["y"].to_numpy() / 3).astype(int)
    xb = np.floor(sel["x"].to_numpy() * Q1_NBINS[1]).astype(int)
    w = sel["w"].to_numpy()
    out = np.zeros(Q1_NBINS[0] * Q1_NBINS[1])
    np.add.at(out, yb + Q1_NBINS[0] * xb, np.where(np.isnan(w), 0.0, w * w) if power == 2 else w)
    return out


@_node()
@pytest.mark.parametrize("weights,unbinned,widget",
                         [pytest.param("w", False, True, marks=pytest.mark.xfail(**STRICT)),
                          pytest.param("w", False, False, marks=pytest.mark.xfail(**STRICT)),
                          pytest.param("w", True, True, marks=pytest.mark.xfail(**STRICT)), (None, False, True)],
                         ids=["weight w", "weight w, no selection widget", "weight w unbinned", "no weight"])
def test_q1_classic_count_and_squared_weights(node_session, tmp_path, weights, unbinned, widget):
    """Q1 [R1]: a classic profile, of a binned histogram (today's default way) and with unbinned projections:
    count = rows of finite weight not 0, sum_w2 = the sum of their squared weights, at load, with a cut, and after the
    cut is set back; also on a page without any selection widget (the histogram has no selection); the legacy entries
    (the plain sum of weights) are unchanged; with a weight, the histogram's own sum of w * w per bin is right in every
    state. Without a weight, count = sum_w2 = the rows (positive control)."""
    df = _q1_table()
    h = {"name": TINY, "variables": ["y", "x"], "nbins": list(Q1_NBINS), "range": [list(r) for r in Q1_RANGES],
         "quantiles": [0.5], "unbinned_projections": unbinned}
    if weights:
        h["weights"] = weights
    F.node_open(node_session, _tiny_page(tmp_path, df, h, widgets=("cut",) if widget else ()))
    probes = [[f"{TINY}_0", "entries", ["HistoNdProfile"]]]
    states = (("at load", None), ("cut 0.2 to 0.7", (0.2, 0.7)), ("set back", "full")) if widget else \
        (("at load, no selection widget", None),)
    for state, cut in states:
        if cut is not None:
            _set_range(node_session, "cut", cut, probes)
        mask = np.ones(len(df), bool) if cut in (None, "full") else \
            (df["cut"].to_numpy() >= cut[0]) & (df["cut"].to_numpy() <= cut[1])
        ref = _q1_reference(df, weights, mask)
        got = _profile(node_session, ["count", "sum_w2", "entries"])
        wrong_count = np.array_equal(got["count"], ref["rows_any_weight"]) and \
            not np.array_equal(ref["count"], ref["rows_any_weight"])
        wrong_w2 = np.allclose(got["sum_w2"], ref["sum_w"]) and not np.allclose(ref["sum_w2"], ref["sum_w"])
        known_defect(wrong_count or wrong_w2, f"{state}: the classic binned count includes rows of weight 0 or not "
                                              f"finite, or sum_w2 adds w instead of w * w under a selection [R1]")
        np.testing.assert_array_equal(got["count"], ref["count"], err_msg=f"{state}: count")
        np.testing.assert_allclose(got["sum_w2"], ref["sum_w2"], rtol=1e-12, err_msg=f"{state}: sum_w2")
        np.testing.assert_allclose(got["entries"], ref["entries"], rtol=1e-12, equal_nan=True,
                                   err_msg=f"{state}: the legacy entries")
        if weights:
            hw2 = F.decode_numbers(F.node_eval(node_session, HIST_W2_JS))
            ref_w2 = _q1_hist_sum(df, mask, 2)
            assert np.isfinite(ref_w2).all() and (ref_w2 > 0).all(), "not vacuous: every bin has a finite sum"
            known_defect(np.allclose(hw2, _q1_hist_sum(df, mask, 1), equal_nan=True) and
                         not np.allclose(hw2, ref_w2, equal_nan=True),
                         f"{state}: the histogram's sum of w * w adds w under a selection [R1]")
            np.testing.assert_allclose(hw2, ref_w2, rtol=1e-12, equal_nan=True,
                                       err_msg=f"{state}: the histogram's sum of w * w")


# ============================================================================== Q2 [R2]: ties in the weighted median
def _index_order_median(x, w, method):
    """The first version's rule (equal values in row order), for the expected-failure signature only."""
    keep = w > 0
    x, w = x[keep], w[keep]
    if x.size == 0:
        return np.nan
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    if method == "inverted_cdf":
        cdf = np.cumsum(w) / np.sum(w)
        return float(x[min(int(np.searchsorted(cdf, 0.5, side="left")), x.size - 1)])
    if x.size == 1:
        return float(x[0])
    cum = np.cumsum(w)
    return float(np.interp(0.5 * (cum[-1] - w[0]) + w[0], cum, x))


@_node()
@pytest.mark.xfail(**STRICT)
def test_q2_the_weighted_median_of_equal_values_does_not_depend_on_the_row_order(node_session, tmp_path):
    """Q2 [R2]: dfdraw's statistics, one weight, both weighted median rules. (a) The reviewers' case: values 0, 0, 10
    in one cell, weights 9, 1, 9 and 1, 9, 9 (the two equal values exchanged): the same median as dfdraw, 0 for
    both. (b) A table with Y rounded to 0.05 (many equal values): every cell equals dfdraw's reference, which orders
    equal values by weight."""
    for rule in ("linear", "inverted_cdf"):
        medians = []
        for i, w in enumerate(([9.0, 1.0, 9.0], [1.0, 9.0, 9.0])):
            df = pd.DataFrame({"y": [0.0, 0.0, 10.0], "x": [0.5] * 3, "cut": [0.5] * 3, "w": w})
            h = {"name": TINY, "variables": ["y", "x"], "nbins": [2, 1], "range": [[-1.0, 11.0], [0.0, 1.0]],
                 "quantiles": [0.5], "unbinned_projections": True, "statistics": "dfdraw", "weights": "w",
                 "series_kind": {"w": "weighted"}, "quantile_method": {"w": rule}}
            F.node_open(node_session, _tiny_page(tmp_path, df, h, name=f"q2_{rule}_{i}"))
            medians.append(float(_profile(node_session, ["quantile_0"])["quantile_0"][0]))
        ref = F.dfdraw_weighted_median(np.array([0.0, 0.0, 10.0]), np.array([9.0, 1.0, 9.0]), rule)
        known_defect(medians[0] != medians[1], f"{rule}: the median of 0, 0, 10 depends on which equal value comes "
                                               f"first: {medians} [R2]")
        assert medians == [ref, ref], f"{rule}: {medians}, dfdraw {ref}"
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    df["qMaxExpR0"] = np.round(df["qMaxExpR0"].to_numpy() / 0.05) * 0.05
    F.node_open(node_session, _profile_page(tmp_path, df, g, name="q2_rounded", weight="w",
                                            quantile_method={"w": "linear"}))
    got = _read(node_session, g)["quantile_0"]
    ref = np.asarray(F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted", median="linear")
                     ["quantile_0"], float)
    fine = np.isclose(got, ref, rtol=1e-9, atol=0) | (np.isnan(got) & np.isnan(ref))
    if not fine.all():
        import RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.facet_grid_native as FF
        saved = FF.dfdraw_weighted_median
        try:
            FF.dfdraw_weighted_median = _index_order_median
            old = np.asarray(F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted", median="linear")
                             ["quantile_0"], float)
        finally:
            FF.dfdraw_weighted_median = saved
        known_defect(np.allclose(got, old, rtol=1e-9, equal_nan=True),
                     f"rounded Y: {(~fine).sum()} cells take equal values in row order, not by weight [R2]")
    np.testing.assert_allclose(got, ref, rtol=1e-9, equal_nan=True, err_msg="rounded Y, weighted linear median")


# ============================================================================== Q3 [R3]: dfdraw with the sub-bin median
@UNIT
@pytest.mark.parametrize("given", [pytest.param("subbin", marks=pytest.mark.xfail(**STRICT)),
                                   pytest.param({"w": "subbin"}, marks=pytest.mark.xfail(**STRICT)),
                                   "classic"], ids=["one rule", "rule of the series", "classic"])
def test_q3_dfdraw_with_the_subbin_median_is_refused_by_name(given):
    """Q3 [R3]: with dfdraw's statistics the sub-bin median is refused, by name, whether given as one rule or as the
    rule of the series (the Architect's decision of 2026-12-06: dfdraw means exact statistics). Positive control: the
    classic statistics with the sub-bin median (today's default) still build."""
    df, g = _table(2000), F.GRIDS["16x5"]
    if given == "classic":
        arrays = F.native_arrays(g, weight="w", statistics="classic", quantile_method="subbin")
    else:
        arrays = F.native_arrays(g, weight="w", quantile_method=given)
    for k in ("facet_by", "group_by", "group_shown", "facetGrid", "filter"):
        arrays["figures"][0][2].pop(k, None)
    err = F.build_error(df, arrays)
    if given == "classic":
        assert err is None, err
        return
    known_defect(err is None, f"dfdraw with the sub-bin median {given!r} is not refused yet [R3]")
    assert err[0] == "ValueError" and "subbin" in err[1] and "dfdraw" in err[1], err


# ============================================================================== Q4 [R4]: bins after direct changes
DIRECT_JS = r"""([how]) => {
  const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS' && m.name === 'hTiny');
  if (h.length !== 1) throw Error('expected one HistoNdCDS hTiny, found ' + h.length);
  const before = Array.from(h[0].get_column('bin_count'));
  if (how === 'nbins') h[0].nbins[0] = 3;
  if (how === 'variable') h[0].sample_variables[0] = 'yy';
  h[0].change_selection();
  return {before: before, after: Array.from(h[0].get_column('bin_count'))}; }"""


@_node()
@pytest.mark.parametrize("how,expected", [("nbins", [1, 1, 1]), ("variable", [0, 3]), ("nothing", [2, 1])])
def test_q4_a_direct_change_of_the_binning_computes_the_bins_again(node_session, tmp_path, request, how, expected):
    """Q4 [R4]: Y = 1, 4, 10 (range 0 to 12, two bins: 2 and 1 rows). JavaScript changes the histogram directly and
    calls change_selection(), as pages written by hand may: three bins give 1, 1, 1; the variable yy (10, 10, 10)
    gives 0, 3. Positive control: change_selection() alone keeps 2, 1."""
    if how != "nothing":
        request.applymarker(pytest.mark.xfail(**STRICT))
    df = pd.DataFrame({"y": [1.0, 4.0, 10.0], "yy": [10.0] * 3, "x": [0.5] * 3, "cut": [0.5] * 3})
    h = {"name": TINY, "variables": ["y", "x"], "nbins": [2, 1], "range": [[0.0, 12.0], [0.0, 1.0]]}
    # the range widget on yy only makes the page send that column
    F.node_open(node_session, _tiny_page(tmp_path, df, h, name=f"q4_{how}", widgets=("cut", "yy")))
    r = F.node_eval(node_session, DIRECT_JS, [how])
    assert r["before"] == [2, 1], r
    stale = {"nbins": [2, 1, 0], "variable": [2, 1]}.get(how)
    known_defect(r["after"] == stale, f"after a direct change of the {how}, the rows keep their old bins: "
                                      f"{r['after']} [R4]")
    assert r["after"] == expected, r


# ============================================================================== Q5 [R5]: checks on the options in effect
def _q5_table(rows=2000):
    df = _table(rows)
    df["wNeg"] = df["w"].to_numpy() - 0.5
    return df


def _q5_arrays(case):
    g = F.GRIDS["16x5"]
    arrays = F.native_arrays(g)                                    # dfdraw's statistics, a median (quantile 0.5)
    for k in ("facet_by", "group_by", "group_shown", "facetGrid", "filter"):
        arrays["figures"][0][2].pop(k, None)
    h = arrays["histograms"][0]
    if case == "one rule inverted_cdf, no weight":
        h["quantile_method"] = "inverted_cdf"
    elif case == "rule inverted_cdf for the series None, kind not given":
        h["quantile_method"] = {"None": "inverted_cdf"}
    elif case == "a kind for a series the histogram does not have":
        h["series_kind"] = {"None": "unweighted", "ghost": "weighted"}
    elif case in ("a negative column among the weight options", "positive control: weight options all >= 0"):
        h["weights"] = "weightSel"
        options = ["w", "wNeg"] if case.startswith("a negative") else ["w"]
        h["series_kind"] = {o: "weighted" for o in options}
        arrays["parameters"].append({"name": "weightSel", "value": "w", "options": options})
    elif case == "an empty list of weights":
        h["weights"] = []
    elif case == "a list of weights":
        h["weights"] = [None, "w"]
    elif case == "positive control: linear without weight":
        h["quantile_method"] = "linear"
    elif case == "positive control: classic, inverted_cdf without weight":
        h["statistics"] = "classic"
        h["quantile_method"] = "inverted_cdf"
    return arrays


Q5_REFUSED = {"one rule inverted_cdf, no weight": ("inverted_cdf", "unweighted"),
              "rule inverted_cdf for the series None, kind not given": ("inverted_cdf", "unweighted"),
              "a kind for a series the histogram does not have": ("ghost",),
              "a negative column among the weight options": ("wNeg", "negative"),
              "an empty list of weights": ("weights",),
              "a list of weights": ("weights",)}
Q5_BUILDS = ["positive control: linear without weight", "positive control: classic, inverted_cdf without weight",
             "positive control: weight options all >= 0"]


@UNIT
@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.xfail(**STRICT)) for c in Q5_REFUSED] + Q5_BUILDS)
def test_q5_the_checks_use_the_series_and_rules_in_effect(case):
    """Q5 [R5]: refused by name, each: a weighted median rule ("inverted_cdf") for the series without weight, given
    as one rule for all or as its rule with its kind not given (dfdraw's statistics); a kind for a series the
    histogram does not have; a column with negative values among the options of the weight control (a median asked
    for), not only the selected one; a list of weights where a column or parameter name belongs. Positive controls:
    "linear" without weight (dfdraw), "inverted_cdf" without weight with the classic statistics (as before), and a
    weight control whose options are all >= 0 still build."""
    err = F.build_error(_q5_table(), _q5_arrays(case))
    if case in Q5_BUILDS:
        assert err is None, err
        return
    known_defect(err is None or (err[0] == "TypeError" and "unhashable" in err[1]),
                 f"{case}: accepted, or refused by an error that does not name it: {err} [R5]")
    assert err[0] == "ValueError" and all(word in err[1] for word in Q5_REFUSED[case]), err
