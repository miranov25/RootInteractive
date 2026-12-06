"""PHASE_5_3 stage 2, step 1, after the focused review of the corrections: three more cases.

In plain words. The focused review of the corrections of step 1 (GPT42 consolidated, 2026-12-06, "revision
requested") asked for one more check, one runtime error and two missing tests. Each test below is one of them; the
review's names are in brackets.

- F1 [C1] Python checks the weight series a page can show: the options of the weight control, and also the value it
      starts with when that value is not among the options. A column with negative values given only as the starting
      value, with dfdraw's median, was accepted.
- F2 [C2] A dfdraw profile reads the rows of a cell, so it needs the unbinned projections. When JavaScript written by
      hand switches it to binned (p.unbinned = false), the profile stops with an error naming the problem (the
      Architect's decision of 2026-12-06 on C2: option a). It gave a mean of 0 and a short count column.
- F3 [C3, P5] The rows' bins follow a computed column: a histogram with a fixed range on ys = y * scale, after the
      parameter scale changes, puts the rows in their new bins.
- F4 [C3, P6] A dfdraw profile given the sub-bin median by JavaScript (Python refuses it) uses the exact median.

Not tested here, a known limit (the Architect's decision of 2026-12-06 on C4: option a): after Bokeh's
source.patch() the histogram keeps the rows' old bins. RootInteractive never calls patch().

F1 and F2 failed before the correction with one named reason (strict expected failure, KnownDefect; the tests
commit); the correction removes the markers. F3 and F4 and the positive controls pass on both.
"""
from __future__ import annotations

import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import STRICT, UNIT, _node, known_defect
from .test_headless_facet_grid_native_profile_review import TINY, _q5_table, _tiny_arrays

ROWS_Y = [1.0, 4.0, 10.0]                     # Y range 0 to 12 in two bins: 2 and 1 rows; mean 5, exact median 4


def _three_rows():
    return pd.DataFrame({"y": ROWS_Y, "x": [0.5] * 3, "cut": [0.5] * 3})


def _profile_model_js(body):
    """A JavaScript function on the profile hTiny_0 (`p`) and its histogram (`h`)."""
    return r"""(arg) => {
  const ps = window.__riH.models().filter(m => m.type === 'HistoNdProfile' && m.name === 'hTiny_0');
  if (ps.length !== 1) throw Error('expected one HistoNdProfile hTiny_0, found ' + ps.length);
  const p = ps[0], h = p.source;
  const read = () => ({mean: Array.from(p.get_column('mean')), entries: Array.from(p.get_column('entries')),
                       quantile_0: Array.from(p.get_column('quantile_0'))});
""" + body + "}"


# ============================================================================== F1 [C1]: the starting value of the weights
F1_REFUSED = {"a negative column as the starting value only": ("wNeg", "negative"),
              "a starting value without a kind (series_kind given)": ("wNeg", "series_kind")}
F1_BUILDS = ["positive control: the starting value among the options",
             "positive control: classic, a negative starting value outside the options"]


def _f1_arrays(case):
    arrays = _f1_base()
    h = arrays["histograms"][0]
    h["weights"] = "weightSel"
    value = "w" if case == "positive control: the starting value among the options" else "wNeg"
    arrays["parameters"].append({"name": "weightSel", "value": value, "options": ["w"]})
    if case == "a starting value without a kind (series_kind given)":
        h["series_kind"] = {"w": "weighted"}
    if case.startswith("positive control: classic"):
        h["statistics"] = "classic"
    return arrays


def _f1_base():
    g = F.GRIDS["16x5"]
    arrays = F.native_arrays(g)                                    # dfdraw's statistics, a median (quantile 0.5)
    for k in ("facet_by", "group_by", "group_shown", "facetGrid", "filter"):
        arrays["figures"][0][2].pop(k, None)
    return arrays


@UNIT
@pytest.mark.xfail(**STRICT)
@pytest.mark.parametrize("case", list(F1_REFUSED))
def test_f1_the_starting_value_of_the_weights_is_checked(case):
    """F1 [C1]: the weight control starts at "wNeg" (negative values), which is not among its options ["w"]; with
    dfdraw's median it is refused by name, as an option would be; with a kind given for the options only, the missing
    kind of "wNeg" is refused by name."""
    err = F.build_error(_q5_table(), _f1_arrays(case))
    known_defect(err is None, f"{case}: accepted [C1]")
    assert err[0] == "ValueError" and all(word in err[1] for word in F1_REFUSED[case]), err


@UNIT
@pytest.mark.parametrize("case", F1_BUILDS)
def test_f1_positive_controls_still_build(case):
    """F1 [C1], positive controls: the starting value among the options builds; with the classic statistics (no
    median check) a negative starting value outside the options builds, as before."""
    assert F.build_error(_q5_table(), _f1_arrays(case)) is None


# ============================================================================== F2 [C2]: dfdraw switched to binned
F2_JS = _profile_model_js(r"""
  const [statistics, switchToBinned] = arg;
  p.statistics = statistics;
  p._stale = true;
  const before = read();
  if (switchToBinned) p.unbinned = false;
  p._stale = true;
  try { p.update(); } catch (e) { return {before: before, error: String(e && e.message || e)}; }
  const after = read();
  after.count = p.get_column('count') == null ? null : Array.from(p.get_column('count'));
  return {before: before, after: after, error: null};
""")


def _f2_page(node_session, tmp_path, name):
    h = {"name": TINY, "variables": ["y", "x"], "nbins": [2, 1], "range": [[0.0, 12.0], [0.0, 1.0]],
         "quantiles": [0.5], "unbinned_projections": True, "statistics": "dfdraw"}
    F.node_open(node_session, F.write_json(F.from_array(_three_rows(), _tiny_arrays(h)), tmp_path / f"{name}.json"))


@_node()
@pytest.mark.xfail(**STRICT)
def test_f2_a_dfdraw_profile_switched_to_binned_stops_with_a_named_error(node_session, tmp_path):
    """F2 [C2]: a dfdraw profile (mean 5 of the three rows) switched to binned by JavaScript stops with an error that
    names dfdraw and the unbinned projections. Before: mean 0 and a count column shorter than the profile."""
    _f2_page(node_session, tmp_path, "f2_switch")
    r = F.node_eval(node_session, F2_JS, ["dfdraw", True])
    assert r["before"]["mean"] == [5.0], r
    known_defect(r["error"] is None, f"switched to binned, dfdraw gives {r.get('after')} without an error [C2]")
    assert "dfdraw" in r["error"] and "unbinned" in r["error"], r


@_node()
@pytest.mark.parametrize("statistics,switch", [("dfdraw", False), ("classic", True)],
                         ids=["dfdraw left unbinned", "classic switched to binned"])
def test_f2_controls(node_session, tmp_path, statistics, switch):
    """F2 [C2], controls: a dfdraw profile left unbinned computes again (mean 5, count 3); a classic profile switched
    to binned computes, without an error (the error is for dfdraw only)."""
    _f2_page(node_session, tmp_path, f"f2_{statistics}")
    r = F.node_eval(node_session, F2_JS, [statistics, switch])
    assert r["error"] is None, r
    assert r["after"]["entries"] == [3], r
    if statistics == "dfdraw":
        assert r["after"]["mean"] == [5.0] and r["after"]["count"] == [3], r


# ============================================================================== F3 [C3, P5]: a computed variable changes
F3_JS = r"""async ([value]) => {
  const hs = window.__riH.models().filter(m => m.type === 'HistoNdCDS' && m.name === 'hTiny');
  if (hs.length !== 1) throw Error('expected one HistoNdCDS hTiny, found ' + hs.length);
  const ws = window.__riH.models().filter(m => m.type === 'Slider' && m.title === 'scale');
  if (ws.length !== 1) throw Error('expected one Slider titled scale, found ' + ws.length);
  const before = Array.from(hs[0].get_column('bin_count'));
  ws[0].value = value;
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
  return {before: before, after: Array.from(hs[0].get_column('bin_count'))}; }"""


@_node()
@pytest.mark.parametrize("scale,expected", [(0.5, [3, 0]), (1.0, [2, 1])], ids=["scale 0.5", "control: scale 1"])
def test_f3_the_bins_follow_a_computed_variable_when_its_parameter_changes(node_session, tmp_path, scale, expected):
    """F3 [C3, P5]: the histogram's variable is ys = y * scale (Y = 1, 4, 10; fixed range 0 to 12, two bins). With
    scale 1 the bins hold 2 and 1 rows; the slider sets scale 0.5 (ys = 0.5, 2, 5): 3 and 0. The binning (variables,
    number of bins, range) does not change, only the column. Control: the slider set to its own value keeps 2, 1."""
    h = {"name": TINY, "variables": ["ys", "x"], "nbins": [2, 1], "range": [[0.0, 12.0], [0.0, 1.0]]}
    arrays = _tiny_arrays(h, params=[{"name": "scale", "value": 1.0, "range": [0.0, 2.0]}])
    arrays["widgets"].append(["slider", ["scale"]])
    arrays["widgetLayout"] = [[0, 1]]
    arrays["aliases"] = [("ys", "y*scale")]
    F.node_open(node_session, F.write_json(F.from_array(_three_rows(), arrays), tmp_path / "f3.json"))
    r = F.node_eval(node_session, F3_JS, [scale])
    assert r == {"before": [2, 1], "after": expected}, r


# ============================================================================== F4 [C3, P6]: dfdraw given subbin directly
F4_JS = _profile_model_js(r"""
  const [statistics] = arg;
  p.statistics = statistics;
  p.quantile_method = 'subbin';
  p._stale = true;
  return read();
""")


@_node()
@pytest.mark.parametrize("statistics,median", [("dfdraw", 4.0), ("classic", 3.25)],
                         ids=["dfdraw: the exact median", "control: classic, the sub-bin median"])
def test_f4_dfdraw_given_the_subbin_median_by_javascript_uses_the_exact_median(node_session, tmp_path, statistics,
                                                                             median):
    """F4 [C3, P6]: JavaScript sets quantile_method "subbin" on a dfdraw profile (Python refuses it, decision D1): the
    median of 1, 4, 10 is the exact one, 4. Control: the classic profile with "subbin" gives the sub-bin median, 3.25,
    so the test sees the difference."""
    _f2_page(node_session, tmp_path, f"f4_{statistics}")
    r = F.node_eval(node_session, F4_JS, [statistics])
    assert r["entries"] == [3] and r["quantile_0"] == [median], r
