"""PHASE_5_6 group B v0.2: the tests of the corrections that all three reviewers of group B agree on.

In plain words.
- Group B taught RootInteractive's native facet and group grid (one figure entry with facet_by and group_by, drawn
  from one shared N-dimensional histogram) to draw a profile as dfdraw does: markers joined by lines, error bars, a
  minimum number of rows per point, colours and markers by group rank.
- Three reviewers (Claude3.RI, Claude20.RI, GPT44.RI) found six things to correct; Claude3.RI's review summary of
  2026-12-24 lists them, and the Architect decided on a revision v0.2 with only the corrections all agree on (D1), and
  on both colour rules for more than 10 groups as options (D2). The tests, by the summary's numbering:
  - c1 (3.1): the entry's own filter and min_entries are joined by a logical "and"; a filter that gives a number
    (e.g. "count") lost every bin with an even number, because the bitwise "&" made 2 & true = 0;
  - c2 (3.2): the error bars count for the cell's automatic Y range, so a long bar is not cut off at the edge: an
    invisible segment between the bar's two ends, on the same rows, shown and hidden with its group;
  - c3 (3.3): a bin with one row has no spread, so no error bar is drawn there, as in dfdraw (it drew a bar of length
    zero, which reads as "error 0");
  - c4 (3.4): the marker size follows its slider (the grid read the slider's value once, when the page was built);
  - c5 (3.5): a palette written in the style is used as it is ("tab10" with 12 groups gave the 20 colours of tab20);
  - c6 (D2): the colours of more than 10 groups are a style option, colors.many_groups: "tab20" (the 20 colours from
    11 groups on) or "repeat" (the 10 colours repeat, as before group B); left out, the grids with the new drawing take
    "tab20" and the older line and marker grids "repeat";
  - c7 (3.6): wrong or unused options are refused by name, never with Python's own error or silently;
  - c8 to c10 (summary, section 5): tests of code that is right but that no test checked: the minimum counts rows, not
    weights, and keeps the entry's own filter; a group hidden at load hides its markers and error bars; both caps have
    the group's colour.
- Before the code of v0.2, each test of c1 to c7 fails with KnownDefect, raised only when the page shows the exact
  wrong state of group B (strict expected failures); c8 to c10 pass before and after.
- Every number is compared with the independent numpy oracle of the grid tests (dfdraw's statistics written again).
Author: Claude10.RI, 2026-12-24. c8 is adapted from Claude3.RI's demonstrator Demo5 of the review of group B.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import ROWS_SMALL, _table, _native
from .test_headless_facet_grid_native_drawing import (CATEGORY10, GRID, SLIDER_JS, KnownDefect, _arrays, _check,
                                                      _drawn, _expected, _key, _models, _node, _python)
from .engine.runner import SETTLE_ROUNDS

# the tests that fail with KnownDefect before the code of v0.2 (strict expected failures); the code commit empties it
KNOWN_WRONG = {
    "test_c1_a_numeric_filter_and_min_entries_keep_every_bin": "3.1, the bitwise & of the two conditions",
    "test_c2_error_bars_count_for_the_y_range": "3.2, no glyph holds the ends of the error bars",
    "test_c2_the_reach_draws_the_ends_of_the_error_bars": "3.2, no glyph holds the ends of the error bars",
    "test_c3_a_bin_with_one_row_has_no_error_bar": "3.3, a bar of length zero for one row",
    "test_c4_the_marker_size_follows_its_slider": "3.4, the size read once",
    "test_c5_a_palette_given_in_the_style_is_used_as_it_is": "3.5, tab10 given became tab20",
    "test_c6_colours_of_many_groups_are_an_option": "D2, no option colors.many_groups",
    "test_c6_older_grids_keep_their_colours_by_default": "D2, older grids took tab20",
    "test_c7_wrong_or_unused_options_are_refused_by_name": "3.6, accepted or Python's own error",
}


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET CORRECTED (PHASE_5_6 group B v0.2): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _page(tmp_path, df, extra, name="v02", params=(), widgets=()):
    """The native page with dfdraw's drawing (markers joined by lines, Y the mean), as JSON for Node."""
    arrays = _arrays(extra=extra)
    arrays["parameters"].extend(params)
    arrays["widgets"].extend(widgets)
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    return F.write_json(F.from_array(df, arrays), tmp_path / f"{name}.json")


TWELVE = {"facets": [("fHadronicRate", 2, [0, 50])], "groups": [("mdEdxExp", 12, [40, 100])]}


def _colours(extra, grid=TWELVE):
    """The colours of the 12 groups of the first cell, built in Python."""
    models = _models(_table(ROWS_SMALL), F.native_arrays(grid, y_stat="mean", extra=extra))
    return [models[f"{F.ENTRY}[0,0]:{k}"].glyph.line_color for k in range(F.n_groups(grid))]


def _tab(name, n):
    from bokeh.palettes import all_palettes
    colours = list(all_palettes[name][10 if name == "Category10" else 20])
    return [colours[k % len(colours)] for k in range(n)]


# ========================================================================= c1: the filter and the minimum
@_node()
@_known
@pytest.mark.parametrize("own_filter", ["count", "count * 0.5"])
def test_c1_a_numeric_filter_and_min_entries_keep_every_bin(node_session, tmp_path, own_filter):
    """3.1: with min_entries 1, a filter that gives a number keeps every bin with rows: the same points, markers and
    error bars as the oracle with a minimum of 1 row (a number other than 0 counts as true, as the filter alone)."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _page(tmp_path, df, {"filter": own_filter, "min_entries": 1, "error": "sem"}))
    drawn = _drawn(node_session)
    expected = _expected(df, GRID, min_entries=1, error="sem")
    # the exact wrong state: the bitwise & keeps only the bins whose filter value, cut to a whole number, is odd
    count = {key: np.asarray(v[1], float) for key, v in F.oracle_lines(F.dfdraw_profile(df, GRID), GRID,
                                                                       stat="count", min_entries=1).items()}
    value = {key: (c if own_filter == "count" else c * 0.5) for key, c in count.items()}
    bitwise = all(np.array_equal(np.asarray(drawn[_key(*key)]["x"], float),
                                 expected[key][0][(np.trunc(value[key]).astype(np.int64) & 1) == 1])
                  for key in expected)
    if bitwise and any(len(expected[key][0]) != len(drawn[_key(*key)]["x"]) for key in expected):
        raise KnownDefect(f"filter {own_filter!r} and min_entries joined by a bitwise &: the bins with an even value "
                          f"are lost")
    _check(drawn, expected, f"filter {own_filter!r} with min_entries 1")


# ========================================================================= c2: the error bars in the Y range
@_python
@_known
@pytest.mark.parametrize("error", ["sem", "std"])
def test_c2_error_bars_count_for_the_y_range(error):
    """3.2: Bokeh's automatic range (DataRange1d) counts glyphs, not annotations (the Whisker of the error bars). Each
    group's error bars have an invisible segment between the same two ends, on the same rows, shown and hidden with
    the group; the cells keep their automatic Y range, which then holds every bar."""
    from bokeh.models import DataRange1d, Segment
    models = _models(_table(ROWS_SMALL), _arrays(extra={"error": error}))
    bars = {n: m for n, m in models.items() if n.endswith("/errors")}
    reach = {n: m for n, m in models.items() if n.endswith("/reach")}
    if not reach:
        raise KnownDefect("no glyph holds the ends of the error bars: Bokeh's Y range counts the points only")
    assert len(bars) == F.n_cells(GRID) * F.n_groups(GRID) and set(reach) == {n[:-7] + "/reach" for n in bars}
    for n, bar in bars.items():
        seg = reach[n[:-7] + "/reach"]
        assert isinstance(seg.glyph, Segment) and seg.data_source is bar.source, n
        assert (seg.glyph.x0, seg.glyph.x1) == (bar.base, bar.base), n
        assert (seg.glyph.y0, seg.glyph.y1) == (bar.lower, bar.upper), n
        assert seg.glyph.line_alpha == 0 and seg.visible == bar.visible and seg.tags[0]["group"] == bar.tags[0]["group"]
    cells = [n for n in models if re.fullmatch(re.escape(F.ENTRY) + r"\[\d+,\d+\]", n)]
    assert len(cells) == F.n_cells(GRID), cells
    for n in cells:
        assert isinstance(models[n].y_range, DataRange1d), n


REACH_JS = r"""([name]) => {
  const out = {};
  for (const m of window.__riH.models()) {
    if (m.type !== 'GlyphRenderer' || !m.name || !m.name.startsWith(name + '[') || !m.name.endsWith('/reach')) continue;
    const g = m.glyph, s = m.data_source;
    if (s.update && s._needs_update) s.update();
    const col = spec => Array.from(s.get_column(spec.field) || []);
    out[m.name.slice(name.length + 1).replace(']', '')] = {x: col(g.x0), lower: col(g.y0), upper: col(g.y1),
                                                          visible: m.visible};
  }
  return window.__riH.encode(out); }"""


@_node()
@_known
def test_c2_the_reach_draws_the_ends_of_the_error_bars(node_session, tmp_path):
    """3.2 in Node: each invisible segment reads exactly the points and the two ends of its group's error bars."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _page(tmp_path, df, {"error": "std"}))
    raw = F.node_eval(node_session, REACH_JS, [F.ENTRY])
    if not raw:
        raise KnownDefect("no glyph holds the ends of the error bars")
    for (r, c, k), (x, y, lo, up) in _expected(df, GRID, error="std").items():
        got = raw[_key(r, c, k, "reach")]
        F.assert_close(F.decode_numbers(got["x"]), x, f"{(r, c, k)} x", rtol=1e-12)
        F.assert_close(F.decode_numbers(got["lower"]), lo, f"{(r, c, k)} lower end")
        F.assert_close(F.decode_numbers(got["upper"]), up, f"{(r, c, k)} upper end")


# ========================================================================= c3: one row, no error bar
@_node()
@_known
@pytest.mark.parametrize("error", ["sem", "std"])
def test_c3_a_bin_with_one_row_has_no_error_bar(node_session, tmp_path, error):
    """3.3: 500 rows leave 42 bins with one row. There the point is drawn without an error bar, as dfdraw draws it;
    every other bar is the oracle's."""
    df = _table(500)
    F.node_open(node_session, _page(tmp_path, df, {"min_entries": 1, "error": error}))
    drawn = _drawn(node_session)
    expected = _expected(df, GRID, min_entries=1, error=error)
    one = {key: np.asarray(c, float) == 1 for key, (_, c) in F.oracle_lines(F.dfdraw_profile(df, GRID), GRID,
                                                                            stat="count", min_entries=1).items()}
    assert sum(int(v.sum()) for v in one.values()) == 42
    zero = all(np.array_equal(np.asarray(drawn[_key(*key, "errors")]["lower"], float)[one[key]],
                              np.asarray(drawn[_key(*key, "errors")]["upper"], float)[one[key]]) for key in expected)
    if zero and not any(np.isnan(np.asarray(drawn[_key(*key, "errors")]["upper"], float)[one[key]]).any()
                        for key in expected):
        raise KnownDefect("the 42 bins with one row are drawn with an error bar of length zero")
    _check(drawn, expected, f"one-row bins, {error}")


# ========================================================================= c4: the marker size by a slider
SIZES_JS = r"""([name]) => {
  const out = [];
  for (const m of window.__riH.models())
    if (m.type === 'GlyphRenderer' && m.name && m.name.startsWith(name + '[') && m.name.endsWith('/markers'))
      out.push(m.glyph.size && m.glyph.size.value != null ? m.glyph.size.value : m.glyph.size);
  return [...new Set(out)]; }"""


@_node()
@_known
def test_c4_the_marker_size_follows_its_slider(node_session, tmp_path):
    """3.4: size names the parameter markerSize of a slider: moving it from 6 to 15 px changes every marker of the
    grid, as it does in an ordinary figure."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _page(tmp_path, df, {"size": "markerSize"},
                                    params=[{"name": "markerSize", "value": 6, "range": [0, 30]}],
                                    widgets=[["slider", ["markerSize"], {"name": "markerSize"}]]))
    assert F.node_eval(node_session, SIZES_JS, [F.ENTRY]) == [6]
    r = F.node_eval(node_session, SLIDER_JS, ["markerSize", 15, SETTLE_ROUNDS])
    assert r.get("settled"), r
    sizes = F.node_eval(node_session, SIZES_JS, [F.ENTRY])
    if sizes == [6]:
        raise KnownDefect("the markers keep the size of the page's start (6 px) when the slider moves to 15")
    assert sizes == [15], sizes


# ========================================================================= c5, c6: colours of more than 10 groups
@_python
@_known
def test_c5_a_palette_given_in_the_style_is_used_as_it_is():
    """3.5: colors.palette "tab10" written in the entry's style, 12 groups: tab10's 10 colours, repeated."""
    got = _colours({"visualization_type": "scatter+line", "style": {"colors.palette": "tab10"}})
    if got == _tab("Category20", 12):
        raise KnownDefect("tab10 written in the style became tab20")
    assert got == _tab("Category10", 12)


@_python
@_known
@pytest.mark.parametrize("vtype", ["line", "scatter", "scatter+line"])
@pytest.mark.parametrize("many", ["tab20", "repeat"])
def test_c6_colours_of_many_groups_are_an_option(vtype, many):
    """D2: colors.many_groups chooses, for any grid: "tab20", the 20 colours from 11 groups on; "repeat", tab10's 10
    colours repeated."""
    df = _table(ROWS_SMALL)
    arrays = F.native_arrays(TWELVE, y_stat="mean", extra={"visualization_type": vtype,
                                                           "style": {"colors.many_groups": many}})
    err = F.build_error(df, arrays)
    if err is not None and "unknown keys ['colors.many_groups']" in err[1]:
        raise KnownDefect("no option colors.many_groups")
    got = _colours({"visualization_type": vtype, "style": {"colors.many_groups": many}})
    assert got == _tab("Category20" if many == "tab20" else "Category10", 12)


@_python
@_known
@pytest.mark.parametrize("vtype", [None, "line", "scatter"])
def test_c6_older_grids_keep_their_colours_by_default(vtype):
    """D2, left out: the older line and marker grids keep tab10's colours repeated beyond 10 groups (old pages
    unchanged, AD7); the grids with the new drawing take tab20 (test b7)."""
    got = _colours({} if vtype is None else {"visualization_type": vtype})
    if got == _tab("Category20", 12):
        raise KnownDefect("an older grid with 12 groups took tab20")
    assert got == _tab("Category10", 12)


# ========================================================================= c7: refused by name
MARKERS5 = ["o", "s", "^", "D", "v"]
REFUSED = {
    # case: (extra options, parameters, words of the refusal, the wrong state of group B: None = accepted, or the
    # exception's type)
    "group_markers with scatter": ({"visualization_type": "scatter", "group_markers": MARKERS5}, [],
                                   "used only with visualization_type 'scatter+line'", None),
    "group_markers with line": ({"visualization_type": "line", "group_markers": MARKERS5}, [],
                                "used only with visualization_type 'scatter+line'", None),
    "markers.cycle empty": ({"style": {"markers.cycle": []}}, [], "markers.cycle must be a non-empty list",
                            "ZeroDivisionError"),
    "markers.cycle a text": ({"style": {"markers.cycle": "os"}}, [], "markers.cycle must be a non-empty list", None),
    "a list as a marker": ({"group_markers": [[]] * 5}, [], "marker []", "TypeError"),
    "min_entries slider below 0": ({"min_entries": "minN"}, [{"name": "minN", "value": 0, "range": [-3, 3]}],
                                   "min_entries 'minN' must be a whole number", None),
    "min_entries slider to a fraction": ({"min_entries": "minN"}, [{"name": "minN", "value": 1, "range": [0, 7.5]}],
                                         "min_entries 'minN' must be a whole number", None),
    "a style key the grid does not use": ({"style": {"legend.fontsize": 12}}, [],
                                          "the style key(s) ['legend.fontsize'] are not used", None),
    "a limit not used yet": ({"style": {"grid.max_cells": 50}}, [], "the style key(s) ['grid.max_cells'] are not used",
                             None),
    "line width of a plain line grid": ({"visualization_type": "line", "style": {"lines.linewidth": 3}}, [],
                                        "the style key(s) ['lines.linewidth'] are not used", None),
    "cap size without error bars": ({"style": {"profile.capsize": 5}}, [],
                                    "the style key(s) ['profile.capsize'] are not used", None),
    "colors.many_groups unknown value": ({"style": {"colors.many_groups": "tab30"}}, [],
                                         "colors.many_groups 'tab30'", "unknown keys ['colors.many_groups']"),
    "colors.many_groups with a given palette": ({"style": {"colors.many_groups": "tab20", "colors.palette": "tab10"}},
                                                [], "colors.many_groups applies to the default palette only",
                                                "unknown keys ['colors.many_groups']"),
}


@_python
@_known
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_c7_wrong_or_unused_options_are_refused_by_name(case):
    """3.6: each wrong or unused option is refused with a ValueError that names it, before the page is written."""
    extra, params, words, wrong = REFUSED[case]
    options = {"visualization_type": "scatter+line"}
    options.update(extra)
    arrays = F.native_arrays(GRID, y_stat="mean", extra=options)
    arrays["parameters"].extend(params)
    df = _table(ROWS_SMALL)
    err = F.build_error(df, arrays)
    if wrong is None and err is None:
        raise KnownDefect(f"{case}: accepted")
    if wrong is not None and err is not None and (err[0] == wrong or wrong in err[1]):
        raise KnownDefect(f"{case}: {err[0]} {err[1][:80]}")
    assert err is not None and err[0] == "ValueError" and words in err[1], (case, err)


# ========================================================================= c8 to c10: right, now tested
CURVES = ["cW", "cSide1", "cWNegSome", "cWNotFinite"]


@_node()
@pytest.mark.parametrize("error", ["sem", "std"])
def test_c8_the_minimum_counts_rows_not_weights(node_session, tmp_path, error):
    """Summary 5: with weighted, unweighted and signed curves, min_entries counts the rows of a bin (dfdraw's rule),
    never the sum of the weights: every line, marker set and error bar is the oracle's (Claude3.RI's Demo5)."""
    df = _table(ROWS_SMALL)
    refs = {c: F.dfdraw_profile(df, GRID, weights=F.curve_weights(df, c), kind=F.CURVES[c]["kind"]) for c in CURVES}
    m = int(np.median(np.asarray(next(iter(refs.values()))["count"])))
    F.node_open(node_session, _native(tmp_path, df, GRID, y_stat="mean", curves=CURVES,
                                      extra={"visualization_type": "scatter+line", "error": error, "min_entries": m}))
    got = _drawn(node_session)
    means, errs = (F.curve_lines(refs, GRID, s, m) for s in ("mean", error))
    for key, (x, y) in means.items():
        e = errs[key][1]
        name = f"{key[0]},{key[1]}:{key[2]}:{key[3]}"
        F.assert_close(got[name]["x"], x, name, rtol=1e-12)
        F.assert_close(got[name + "/markers"]["y"], y, name)
        F.assert_close(got[name + "/errors"]["lower"], y - e, name)
        F.assert_close(got[name + "/errors"]["upper"], y + e, name)


@_node()
def test_c8_the_minimum_keeps_the_entrys_own_filter(node_session, tmp_path):
    """Summary 5: min_entries together with the entry's own filter on X: both hold, point by point (Demo5)."""
    df = _table(ROWS_SMALL)
    m = int(np.median(np.asarray(F.dfdraw_profile(df, GRID)["count"])))
    lo, hi = F.X_AXIS[2]
    cut = lo + 0.4 * (hi - lo)
    own = f"(bin_center_1 >= {cut}) | (bin_center_1 < {lo + 0.1 * (hi - lo)})"
    F.node_open(node_session, _page(tmp_path, df, {"filter": own, "min_entries": m, "error": "sem"}))
    expected = {}
    for key, (x, y, a, b) in _expected(df, GRID, min_entries=m, error="sem").items():
        keep = (x >= cut) | (x < lo + 0.1 * (hi - lo))
        expected[key] = (x[keep], y[keep], a[keep], b[keep])
    assert any(len(v[0]) < len(w[0]) for v, w in zip(expected.values(),
                                                     _expected(df, GRID, min_entries=m, error="sem").values()))
    _check(_drawn(node_session), expected, "own filter on X with min_entries")


@_python
def test_c9_a_group_hidden_at_load_hides_its_markers_and_error_bars():
    """Summary 5: the page opens with group 1 hidden (group_shown): its line, markers, error bars (and their reach)
    are hidden in every cell; the other groups are shown."""
    arrays = _arrays(extra={"error": "sem"})
    for p in arrays["parameters"]:
        if p["name"] == "groupsShown":
            p["value"] = [0, 2, 3, 4]
    from bokeh.models import GlyphRenderer, Whisker
    models = _models(_table(ROWS_SMALL), arrays)
    parts = [n for n, m in models.items() if n.startswith(F.ENTRY + "[") and isinstance(m, (GlyphRenderer, Whisker))]
    assert len(parts) >= 3 * F.n_cells(GRID) * F.n_groups(GRID)
    for n in parts:
        group = int(n.split(":")[1].split("/")[0])
        assert models[n].visible == (group != 1), n


@_python
def test_c10_both_caps_have_the_groups_colour():
    """Summary 5: the lower and the upper cap of every error bar have the group's colour (Category10 by rank) and the
    bar's width."""
    models = _models(_table(ROWS_SMALL), _arrays(extra={"error": "std"}))
    for k in range(F.n_groups(GRID)):
        bar = models[f"{F.ENTRY}[0,1]:{k}/errors"]
        assert bar.line_color == bar.lower_head.line_color == bar.upper_head.line_color == CATEGORY10[k], k
        assert bar.lower_head.line_width == bar.upper_head.line_width == bar.line_width, k
