"""PHASE_5_3 stage 2, step 2: the cases of the review of the facet grid (change report v0.2).

In plain words. The review of step 2 (GPT42.RI's consolidated summary of three reviewers, and Claude21.RI's own
review, 2026-12-07) found wrong numbers, wrong labels, missing checks and avoidable work in the grid. The Architect
decided on 2026-12-07 what to correct. Each test below is one case; the review's names are in brackets.

- C1  The mean of an unweighted dfdraw series is sum v / n, as dfdraw and numpy. The running mean of part 8 lost
      digits when large values cancel (1e12, 1e12, -1e12, 1, -1e12: 0.20004 instead of 0.2). The reviewers' overflow
      cases ([1e308, -1e308]) cannot reach a page: every row lies inside the Y axis's finite range.
- C2  The headings and the legend name the bins the browser uses: a range with two equal ends is [v - 0.5, v + 0.5]
      there, as in numpy; a range too narrow for distinct edges is its middle +- 0.5. The labels have the digits that
      tell the edges apart.
- C3  The numbers of bins: positive whole numbers, and the limit of 10^6 dense bins over every number a control can
      reach (a slider's range included).
- C4  The parameter of the curves (the profile's weights) cannot also be their show/hide control.
- C5  A grid needs both facet_by and group_by; a scatter grid draws markers, one shape per curve (proposal section
      4.4); any other option of the entry, and any other drawing type, is refused by name.
- G1  One selection change reaches each line's table once (it reached it 16 times, 32 with curves: every narrowing
      level heard its table twice); a view whose column filter is switched off still hears its table.
- G2  The two show/hide controls together, and their starting values.

The tests of C1 to C5 and G1 failed before the correction with one named reason (strict expected failure,
KnownDefect; the tests commit, part 9); the correction (part 10) removes the markers. The G2 tests and the positive
controls pass on both.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import (CURVE_SET_JS, GROUP_SET_JS, ROWS, ROWS_SMALL, STRICT, UNIT, _check_visibility,
                                              _lines, _native, _node, _probes, _read_projection, _set_range, _table,
                                              known_defect)
from .test_headless_facet_grid_native_profile_review import TINY, _profile, _tiny_arrays

G = F.GRIDS["16x5"]
CURVES = ["cSide0", "cSide1"]
CURVE_LINES = {(r, c, k, v) for r in range(4) for c in range(4) for k in range(5) for v in range(2)}


def _refused(err, *words):
    return err is not None and err[0] == "ValueError" and all(w in err[1] for w in words)


# ============================================================================== C1: the unweighted mean
C1_CASES = {
    "large values that cancel": ([1e12, 1e12, -1e12, 1.0, -1e12], None, [-2e12, 2e12]),
    "ordinary": ([1.0, 4.0, 10.0], None, [0.0, 12.0]),
    "a 0/1 selection": ([1.0, 4.0, 10.0], [1.0, 0.0, 1.0], [0.0, 12.0]),
}


def _exact_mean(y, w):
    rows = [Fraction(v) for v, s in zip(y, w or [1.0] * len(y)) if s != 0]
    return float(sum(rows) / len(rows))


@_node()
@pytest.mark.parametrize("case", [pytest.param("large values that cancel", marks=pytest.mark.xfail(**STRICT)),
                                  "ordinary", "a 0/1 selection"])
def test_c1_the_unweighted_mean_is_the_sum_over_n(node_session, tmp_path, case):
    """C1: one cell (Y in one bin of the given range, X in one bin); the mean of the series against the exact mean
    (fractions): 0.2 for the cancelling values (the running mean gave 0.200042724609375); 5 for 1, 4, 10; 5.5 for the
    0/1 selection 1, 0, 1 (an unweighted series of weights 0 and 1). Compared within the scientific tolerance."""
    y, w, y_range = C1_CASES[case]
    df = pd.DataFrame({"y": np.asarray(y, np.float64), "x": 0.5, "cut": 0.5})
    h = {"name": TINY, "variables": ["y", "x"], "nbins": [1, 1], "range": [y_range, [0.0, 1.0]], "quantiles": [0.5],
         "unbinned_projections": True, "statistics": "dfdraw"}
    if w is not None:
        df["w01"] = np.asarray(w, np.float64)
        h["weights"] = "w01"
        h["series_kind"] = {"w01": "unweighted"}
    F.node_open(node_session, F.write_json(F.from_array(df, _tiny_arrays(h)), tmp_path / "c1.json"))
    got = _profile(node_session, ["mean", "count"])
    expected = _exact_mean(y, w)
    assert got["count"].tolist() == [float(len([s for s in (w or [1] * len(y)) if s != 0]))], got
    known_defect(abs(got["mean"][0] - expected) > 1e-9 * abs(expected),
                 f"{case}: the mean is {got['mean'][0]!r}, not {expected!r} (the running mean) [C1]")
    F.assert_close(got["mean"], [expected], f"C1 {case}")


# ============================================================================== C2: the labels of the bins
def _texts(obj, kind):
    """The headings (column headings are the titles of the top row's figures, row headings are Divs) or the legend
    labels of the page."""
    from bokeh.models import Div, Legend, Plot
    if kind == "headings":
        return [d.text for d in obj.pAll.select({"type": Div})] + \
            [p.title.text for p in obj.pAll.select({"type": Plot}) if p.title is not None]
    items = [i for lg in obj.pAll.select({"type": Legend}) if lg.visible for i in lg.items]   # the grid's one legend
    return [i.label.get("value") if isinstance(i.label, dict) else getattr(i.label, "value", i.label) for i in items]


def _c2_grid(facet_range, group_range, facet_bins=2, group_bins=5):
    return {"facets": [("fHadronicRate", facet_bins, facet_range)], "groups": [("mdEdxExp", group_bins, group_range)]}


C2_CASES = {
    "two equal ends": (_c2_grid([5, 5], [70, 70]), ["[4.5, 5)", "[5, 5.5]"],
                       ["[69.5, 69.7)", "[69.7, 69.9)", "[69.9, 70.1)", "[70.1, 70.3)", "[70.3, 70.5]"]),
    "edges that differ in the seventh digit": (_c2_grid([1000000, 1000001], [40, 100], facet_bins=4),
                                               ["[1000000, 1000000.25)", "[1000000.25, 1000000.5)",
                                                "[1000000.5, 1000000.75)", "[1000000.75, 1000001]"],
                                               ["[40, 52)", "[52, 64)", "[64, 76)", "[76, 88)", "[88, 100]"]),
    "too narrow for distinct edges": (_c2_grid([3.0, 3.0 + 4e-16], [40, 100]), ["[2.5, 3)", "[3, 3.5]"], None),
}


@UNIT
@pytest.mark.xfail(**STRICT)
@pytest.mark.parametrize("case", list(C2_CASES))
def test_c2_the_headings_and_the_legend_name_the_bins_the_browser_uses(case):
    """C2: the column headings (the facet variable) and the legend (the groups) of a grid whose ranges the browser
    widens (HistogramBinEdges.ts numpyRange), or whose edges differ only in the seventh significant digit."""
    grid, headings, legend = C2_CASES[case]
    obj = F.from_array(_table(2000), F.native_arrays(grid))
    got_h = [t for t in _texts(obj, "headings") if "fHadronicRate" in t]
    got_l = _texts(obj, "legend")
    wrong = [h for h in headings if not any(f"fHadronicRate {h}" in t for t in got_h)]
    wrong_l = [] if legend is None else [x for x in legend if x not in got_l]
    known_defect(bool(wrong or wrong_l), f"{case}: headings or legend name other bins: {got_h} {got_l} [C2]")
    assert len(got_h) == len(headings), got_h
    if legend is not None:
        assert got_l == legend, got_l


@_node()
def test_c2_the_rows_of_a_widened_range_are_in_the_bins_the_labels_name(node_session, tmp_path):
    """C2: the page built with the ranges [5, 5] (facet) and [70, 70] (groups) has exactly the bins of the oracle
    built with [4.5, 5.5] and [69.5, 70.5], the bins its headings and legend name (entries exact, statistics within
    the scientific tolerance). This held before the correction too: the labels were wrong, not the bins."""
    df = _table(ROWS)
    grid = _c2_grid([5, 5], [70, 70])
    widened = _c2_grid([4.5, 5.5], [69.5, 70.5])
    F.node_open(node_session, _native(tmp_path, df, grid))
    got = _read_projection(node_session, grid)
    ref = F.dfdraw_profile(df, widened)
    assert np.nansum(ref["entries"]) > 20, "the fixture has too few rows in the widened bins"
    np.testing.assert_array_equal(got["entries"], np.asarray(ref["entries"], float), err_msg="C2 entries")
    F.assert_close(got["mean"], ref["mean"], "C2 mean")


@UNIT
@pytest.mark.xfail(**STRICT)
def test_c2_a_reversed_range_is_refused_by_name():
    """C2: a facet range whose ends are reversed is refused by name (the browser refuses it too, when drawing)."""
    err = F.build_error(_table(2000), F.native_arrays(_c2_grid([10, 5], [40, 100])))
    known_defect(not _refused(err, "fHadronicRate", "finite and ordered"), f"not refused by name: {err} [C2]")
    assert _refused(err, "fHadronicRate", "finite and ordered"), err


# ============================================================================== C3: the numbers of bins
def _with_facet_bins(n):
    arrays = F.native_arrays(G)
    arrays["histograms"][0]["nbins"][2] = n
    return arrays


def _with_x_parameter(param, widget="select"):
    arrays = F.native_arrays(G, x_bins_parameter=True)
    p = [q for q in arrays["parameters"] if q["name"] == "nbinsX"][0]
    p.clear()
    p.update({"name": "nbinsX", **param})
    arrays["widgets"] = [w for w in arrays["widgets"] if w[1] != ["nbinsX"]] + [[widget, ["nbinsX"], {"name": "nbinsX"}]]
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    return arrays


C3_REFUSED = {
    "no bins on a facet axis": (lambda: _with_facet_bins(0), ("fHadronicRate", "positive whole number")),
    "2.5 bins on a facet axis": (lambda: _with_facet_bins(2.5), ("fHadronicRate", "positive whole number")),
    "-3 bins on a facet axis": (lambda: _with_facet_bins(-3), ("fHadronicRate", "positive whole number")),
    "a slider of X bins that reaches beyond 10^6 dense bins": (
        lambda: _with_x_parameter({"value": 10, "range": [10, 2000]}, "slider"), ("dense bins",)),
    "a number of X bins without options or range": (
        lambda: _with_x_parameter({"value": 10}, "spinner"), ("nbinsX", "neither options nor a range")),
}
C3_BUILDS = {
    "positive control: a slider of X bins under the limit": lambda: _with_x_parameter({"value": 10, "range": [5, 20]},
                                                                                       "slider"),
    "positive control: a choice of X bins": lambda: _with_x_parameter({"value": 10, "options": [5, 10, 20]}),
}


@UNIT
@pytest.mark.xfail(**STRICT)
@pytest.mark.parametrize("case", list(C3_REFUSED))
def test_c3_a_wrong_number_of_bins_is_refused_by_name(case):
    """C3: 0, 2.5 and -3 bins on a facet axis; a slider of X bins whose range reaches 2000 (6400 dense bins at its
    starting value, 1,280,000 at its end); a live number of X bins with neither options nor a range."""
    make, words = C3_REFUSED[case]
    err = F.build_error(_table(2000), make())
    known_defect(not _refused(err, *words), f"{case}: not refused by name: {err} [C3]")
    assert _refused(err, *words), err


@UNIT
@pytest.mark.parametrize("case", list(C3_BUILDS))
def test_c3_positive_controls_build(case):
    assert F.build_error(_table(2000), C3_BUILDS[case]()) is None


# ============================================================================== C4: one parameter, two roles
@UNIT
@pytest.mark.xfail(**STRICT)
def test_c4_the_curves_parameter_cannot_be_their_show_control():
    """C4: curve_shown names "curves", the profile's own list of curves (its weights): hiding a curve would remove it
    from the computation. Refused by name. (The pages with separate parameters build: W7, N12.)"""
    arrays = F.native_arrays(G, curves=CURVES)
    arrays["figures"][0][2]["curve_shown"] = "curves"
    err = F.build_error(_table(2000), arrays)
    known_defect(not _refused(err, "curve_shown", "curves"), f"accepted: {err} [C4]")
    assert _refused(err, "curve_shown", "curves"), err


# ============================================================================== C5: what a grid entry may say
def _c5(change):
    """The 16 x 5 page with one change: no facet_by (the histogram without its two facet axes), no group_by (without
    its group axis), or other options of the entry."""
    arrays = F.native_arrays(G)
    entry, h = arrays["figures"][0][2], arrays["histograms"][0]
    keep = None
    if change == "no facet_by":
        keep = [0, 1, 4]
        entry.pop("facet_by")
    elif change == "no group_by":
        keep = [0, 1, 2, 3]
        entry.pop("group_by")
        entry.pop("group_shown")
    else:
        entry.update(change)
    if keep is not None:
        for k in ("variables", "nbins", "range"):
            h[k] = [h[k][j] for j in keep]
    return arrays


C5_REFUSED = {
    "no facet_by": ("no facet_by", ("facet_by", "missing")),
    "no group_by": ("no group_by", ("group_by", "missing")),
    "a heat map": ({"visualization_type": "heatmap"}, ("visualization_type", "heatmap")),
    "a transform of Y": ({"y_transform": "y*2"}, ("y_transform",)),
    "error bars": ({"errY": "sem"}, ("errY",)),
}


@UNIT
@pytest.mark.xfail(**STRICT)
@pytest.mark.parametrize("case", list(C5_REFUSED))
def test_c5_what_the_grid_does_not_draw_is_refused_by_name(case):
    """C5: a grid needs facet_by and group_by (a group-only entry failed with an IndexError; a facet-only one drew
    one group); another drawing type, a transform and error bars were silently ignored."""
    change, words = C5_REFUSED[case]
    err = F.build_error(_table(2000), _c5(change))
    known_defect(not _refused(err, *words), f"{case}: not refused by name: {err} [C5]")
    assert _refused(err, *words), err


MARKERS_JS = r"""([name]) => {
  const out = {};
  for (const m of window.__riH.models()) {
    if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(name + '[')) continue;
    const g = m.glyph, s = m.data_source;
    if (s.update && s._needs_update) s.update();
    const col = spec => spec.field != null ? Array.from(s.get_column(spec.field) || []) : null;
    out[m.name.slice(name.length + 1).replace(']', '')] = {glyph: g.type, x: col(g.x), y: col(g.y),
      marker: g.marker && g.marker.value != null ? g.marker.value : null,
      color: g.fill_color && g.fill_color.value != null ? g.fill_color.value : null, visible: m.visible};
  }
  return window.__riH.encode(out); }"""


@_node()
@pytest.mark.xfail(**STRICT)
def test_c5_a_scatter_grid_draws_one_marker_shape_per_curve(node_session, tmp_path):
    """C5 (proposal section 4.4): the scatter grid with two curves has the 160 named renderers, each a Scatter glyph
    of its group's colour and its curve's marker (circle, square), drawing the same points as the line grid."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _native(tmp_path, df, G, name="lines", curves=CURVES))
    lines = _lines(node_session)
    F.node_open(node_session, _native(tmp_path, df, G, name="scatter", curves=CURVES,
                                      extra={"visualization_type": "scatter"}))
    got = F.node_eval(node_session, MARKERS_JS, [F.ENTRY])
    glyphs = {v["glyph"] for v in got.values()}
    known_defect(glyphs == {"Line"}, f"the scatter grid draws {sorted(glyphs)} [C5]")
    keys = {tuple(int(x) for x in k.replace(":", ",").split(",")) for k in got}
    assert keys == CURVE_LINES, sorted(keys ^ CURVE_LINES)[:6]
    for key, v in got.items():
        r, c, k, cv = (int(x) for x in key.replace(":", ",").split(","))
        assert (v["glyph"], v["marker"], v["color"]) == ("Scatter", ["circle", "square"][cv], F.CATEGORY10[k]), (key, v)
        np.testing.assert_array_equal(F.decode_numbers(v["x"]), lines[(r, c, k, cv)]["x"], err_msg=f"x of {key}")
        np.testing.assert_array_equal(F.decode_numbers(v["y"]), lines[(r, c, k, cv)]["y"], err_msg=f"y of {key}")


# ============================================================================== G1: one event per line
EVENTS_JS = r"""([name]) => { window.__events = {};
  for (const m of window.__riH.models()) {
    if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(name + '[')) continue;
    const key = m.name;
    window.__events[key] = 0;
    m.data_source.change.connect(() => { window.__events[key]++; });
  }
  return Object.keys(window.__events).length; }"""
EVENTS_READ_JS = r"""() => { const v = Object.values(window.__events);
  return [v.length, Math.min(...v), Math.max(...v)]; }"""


@_node()
@pytest.mark.xfail(**STRICT)
@pytest.mark.parametrize("curves,n", [(None, 80), (CURVES, 160)], ids=["no curves", "two curves"])
def test_g1_one_selection_change_reaches_each_line_once(node_session, tmp_path, curves, n):
    """G1: after the page is drawn, one change of the selection (fCutVar 0.2 to 0.7) reaches the table of each of the
    80 (160) lines exactly once (it reached it 16, with curves 32 times: 2^depth)."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _native(tmp_path, df, G, curves=curves))
    F.node_eval(node_session, F.LINES_JS, [F.ENTRY])
    assert F.node_eval(node_session, EVENTS_JS, [F.ENTRY]) == n
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    count, low, high = F.node_eval(node_session, EVENTS_READ_JS)
    known_defect(high > 1, f"one selection change reaches each line {low:g} to {high:g} times [G1]")
    assert (count, low, high) == (n, 1, 1), (count, low, high)


SWITCH_OFF_JS = r"""([name]) => {
  const ms = window.__riH.models().filter(m => m.type === 'GlyphRenderer' && m.name === name);
  if (ms.length !== 1) throw Error('expected one renderer ' + name + ', found ' + ms.length);
  const view = ms[0].data_source;
  if (view.type !== 'DownsamplerCDS' || !view.filter || view.filter.type !== 'ColumnFilter') throw Error('not a view');
  view.filter.active = false;
  window.__off = 0;
  view.change.connect(() => { window.__off++; });
  return view.source.name; }"""
OFF_READ_JS = r"""([name]) => {
  const view = window.__riH.models().filter(m => m.type === 'GlyphRenderer' && m.name === name)[0].data_source;
  const parent = view.source;
  if (view.update && view._needs_update) view.update();
  if (parent.update && parent._needs_update) parent.update();
  return [window.__off, view.get_length(), parent.get_length()]; }"""


@_node()
def test_g1_a_view_whose_column_filter_is_off_still_hears_its_table(node_session, tmp_path):
    """G1, control: the view of one line (curve 0 of group 0 in the first cell) gets its column filter switched off
    (active = false; an inactive filter passes no change on). One selection change still reaches that view, so that
    it reads its table again. (What an inactive column filter then keeps is not checked here: it keeps its last
    rows, an older behaviour of ColumnFilter, outside this correction.)"""
    F.node_open(node_session, _native(tmp_path, _table(ROWS_SMALL), G, curves=CURVES))
    name = f"{F.ENTRY}[0,0]:0:0"
    F.node_eval(node_session, F.LINES_JS, [F.ENTRY])
    F.node_eval(node_session, SWITCH_OFF_JS, [name])
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    events, n_view, n_parent = F.node_eval(node_session, OFF_READ_JS, [name])
    assert events >= 1, "the view whose filter is off did not hear the selection change"
    assert n_view > 0 and n_parent > 0, (n_view, n_parent)


# ============================================================================== G2: the two controls together
@_node()
def test_g2_the_two_controls_together(node_session, tmp_path):
    """G2: groups ["0"], then curves ["cSide1"]: only group 0's curve 1 is shown (a control that forgot the other's
    state would show curve 1 of all groups); then groups all again: curve 1 of every group; then curves both: all."""
    F.node_open(node_session, _native(tmp_path, _table(ROWS_SMALL), G, curves=CURVES))
    _check_visibility(_lines(node_session), CURVE_LINES, lambda key: True)
    steps = [(GROUP_SET_JS, ["0"], lambda key: key[2] == 0),
             (CURVE_SET_JS, ["cSide1"], lambda key: key[2] == 0 and key[3] == 1),
             (GROUP_SET_JS, ["0", "1", "2", "3", "4"], lambda key: key[3] == 1),
             (CURVE_SET_JS, ["cSide0", "cSide1"], lambda key: True)]
    for js, value, shown in steps:
        F.node_eval(node_session, js, [value])
        _check_visibility(_lines(node_session), CURVE_LINES, shown)


@_node()
def test_g2_the_controls_starting_values(node_session, tmp_path):
    """G2: the page starts with groups [0, 2] and curves ["cSide0"]: exactly those four (group, curve) pairs in every
    cell are shown at load; then curves both: groups 0 and 2 with both curves."""
    arrays = F.native_arrays(G, curves=CURVES)
    for p in arrays["parameters"]:
        if p["name"] == "groupsShown":
            p["value"] = [0, 2]
        if p["name"] == "curvesShown":
            p["value"] = ["cSide0"]
    path = F.write_json(F.from_array(_table(ROWS_SMALL), arrays), tmp_path / "g2.json")
    F.node_open(node_session, path)
    _check_visibility(_lines(node_session), CURVE_LINES, lambda key: key[2] in (0, 2) and key[3] == 0)
    F.node_eval(node_session, CURVE_SET_JS, [["cSide0", "cSide1"]])
    _check_visibility(_lines(node_session), CURVE_LINES, lambda key: key[2] in (0, 2))
