"""PHASE_5_6 group C, second part: the structure of the native facet and group grid, by dfdraw's common rule.

In plain words.
- The native grid is one figure entry with facet_by and group_by, drawn from one shared N-dimensional histogram. dfdraw's
  common rule for titles, legends and facets (specification v0.8, approved by the Architect on 2026-12-24, section 3b)
  says how a grid is built. These tests check that the native grid follows it, with dfdraw's parameter names:
  - s1: only facet_by (one curve per cell, no legend), or only group_by (one cell); every point, marker and error bar
    is the oracle's;
  - s2: ncols wraps the cells of one facet variable into rows, filled row by row; each cell has its own heading; the
    cells keep their names and their points;
  - s3: sharex and sharey (also share_x, share_y) give common ranges to all cells (True), to a row, to a column, or to
    none (False); the numbers of an axis are left out only where a neighbour with the same range shows them; the lowest
    cell of each column has X numbers, also when the last row is not complete;
  - s4: the same for a facet grid written by hand or by the compiler with commonX or commonY False: each cell has its
    own numbers (the compiler's request PH3-7; it repaired the page itself until now);
  - s5: xlabel and ylabel, one for the whole grid (shared_xlabel, shared_ylabel True), one text, or one per cell;
  - s6: facet_label_format writes the numbers of the headings;
  - s7: Chromium: all plots have the same size, inner rows and columns keep no empty band for numbers they do not show;
  - s8: a cell that a cut empties stays in its place and says "(no data)"; the text goes when points come back;
  - s9: wrong or contradicting options are refused by name.
- An entry without any of these options is built exactly as before (the tests of PHASE_5_3 and of group B).
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect, raised only for the exact state before.
Author: Claude10.RI, 2026-12-24.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import facet_grid_one_side as ONE_SIDE
from .test_headless_facet_grid_native import ROWS_SMALL, _table
from .test_headless_facet_grid_native_drawing import (CATEGORY10, GRID, KnownDefect, _arrays, _check, _drawn, _expected,
                                                      _models, _node, _python)
from .engine.runner import SETTLE_ROUNDS

LAYOUT = pytest.mark.feature("DISPLAY.nd_grid_layout")
# the tests that fail with KnownDefect before the code (strict expected failures); the code commit empties it
KNOWN_WRONG = {
    "test_s1_only_facets_or_only_groups_draw_the_oracle": "refused",
    "test_s1_colours_legend_and_headings_of_only_facets_or_only_groups": "refused",
    "test_s2_ncols_wraps_the_cells_into_rows": "no option ncols",
    "test_s2_the_wrapped_cells_draw_the_same_points": "no option ncols",
    "test_s3_common_ranges_and_the_numbers_on_the_axes": "no options sharex, sharey",
    "test_s3_the_lowest_cell_of_each_column_has_numbers": "no option ncols",
    "test_s4_cells_without_a_common_range_show_their_numbers": "inner numbers hidden always",
    "test_s5_axis_labels_for_the_grid_or_for_each_cell": "no option xlabel",
    "test_s6_the_numbers_of_the_headings_have_a_format": "no option facet_label_format",
    "test_s7_all_plots_have_the_same_size_without_empty_bands": "no option ncols",
    "test_s8_an_emptied_cell_says_no_data": "no text",
    "test_s9_equal_values_in_two_places_are_accepted": "the options do not exist",
    "test_s9_wrong_options_are_refused_by_name": "the options do not exist",
}


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET BUILT (PHASE_5_6 group C): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _before(err):
    """The exact refusals of the state before group C."""
    if err is not None and err[0] == "ValueError" and ("the grid does not use the option(s)" in err[1]
                                                       or re.search(r"(facet_by|group_by) is missing;", err[1])):
        raise KnownDefect(f"not built yet (PHASE_5_6 group C): {err[1][:120]}")


def _build(extra=None, grid=GRID, df=None, **kw):
    """The models by name of a native page; the refusals of the state before group C raise KnownDefect."""
    arrays = _arrays(grid, extra=extra, **kw)
    df = _table(ROWS_SMALL) if df is None else df
    err = F.build_error(df, arrays)
    _before(err)
    assert err is None, err
    return _models(df, arrays)


def _native(tmp_path, extra=None, grid=GRID, df=None, **kw):
    arrays = _arrays(grid, extra=extra, **kw)
    df = _table(ROWS_SMALL) if df is None else df
    _before(F.build_error(df, arrays))
    return F.write_json(F.from_array(df, arrays), tmp_path / "layout.json")


def _cells(models):
    return {n: m for n, m in models.items() if re.fullmatch(re.escape(F.ENTRY) + r"\[\d+,\d+\]", n)}


def _places(models):
    """{cell name: (row, column)} counted from the first cell, from the grid's children."""
    from bokeh.models import Plot
    at = {c[0].name: (c[1], c[2]) for c in models[F.ENTRY].children
          if isinstance(c[0], Plot) and c[0].name != "facet_grid_legend"}
    r0, c0 = min(r for r, _ in at.values()), min(c for _, c in at.values())
    return {n: (r - r0, c - c0) for n, (r, c) in at.items()}


def _shows_numbers(axis):
    """Whether an axis writes its numbers: neither a font of size 0 nor a formatter that writes nothing."""
    code = getattr(axis.formatter, "code", None)
    return axis.major_label_text_font_size != "0px" and code != "return ''"


def _texts(models):
    from bokeh.models import Div
    return [c[0].text for c in models[F.ENTRY].children if isinstance(c[0], Div)]


# ========================================================================= s1: only facets, only groups
ONLY = ["4 facets only", "4x3 facets only", "5 groups only"]


@_node()
@LAYOUT
@_known
@pytest.mark.parametrize("which", ONLY)
def test_s1_only_facets_or_only_groups_draw_the_oracle(node_session, tmp_path, which):
    """Without group_by each cell has one curve of all its rows; without facet_by there is one cell. Every line, marker
    set and error bar is the oracle's."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _native(tmp_path, {"error": "sem", "min_entries": 3}, ONE_SIDE.GRIDS[which], df,
                                      group_control=False))
    _check(_drawn(node_session), _expected(df, ONE_SIDE.GRIDS[which], min_entries=3, error="sem"), which)


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("which", ONLY)
def test_s1_colours_legend_and_headings_of_only_facets_or_only_groups(which):
    """Only facets: the first colour in every cell and no legend. Only groups: the groups' colours, one legend with one
    entry per group, and no heading."""
    grid = ONE_SIDE.GRIDS[which]
    models = _build(grid=grid, group_control=False)
    cells = _cells(models)
    assert len(cells) == F.n_cells(grid)
    texts = models.get(f"{F.ENTRY}/description")             # title, selection and legend by dfdraw's rule
    if grid["groups"]:
        assert [models[f"{F.ENTRY}[0,0]:{k}"].glyph.line_color for k in range(5)] == CATEGORY10[:5]
        assert [len(g["entries"]) for g in texts.legends] == [5]
        assert [f.title.text.strip() for f in cells.values()] == [""]
    else:
        assert texts is None and "facet_grid_legend" not in models, "a legend with one entry says nothing"
        assert {models[f"{n}:0"].glyph.line_color for n in cells} == {CATEGORY10[0]}
        assert any("fHadronicRate" in t for t in [f.title.text for f in cells.values()] + _texts(models))


# ========================================================================= s2: wrapped into rows
@_python
@LAYOUT
@_known
@pytest.mark.parametrize("ncols", [1, 4, 5, 12, 20])
def test_s2_ncols_wraps_the_cells_into_rows(ncols):
    """12 facet bins, row by row from left to right; every cell keeps its name (its bin) and has its own heading; more
    columns than cells are the number of cells."""
    models = _build({"ncols": ncols}, F.GRIDS["12cells"])
    n = min(ncols, 12)
    assert _places(models) == {f"{F.ENTRY}[0,{c}]": (c // n, c % n) for c in range(12)}
    titles = [models[f"{F.ENTRY}[0,{c}]"].title.text for c in range(12)]
    assert len(set(titles)) == 12 and all(t.startswith("f12 [") for t in titles), titles


@_node()
@LAYOUT
@_known
def test_s2_the_wrapped_cells_draw_the_same_points(node_session, tmp_path):
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _native(tmp_path, {"ncols": 3, "error": "std"}, df=df))
    _check(_drawn(node_session), _expected(df, GRID, error="std"), "ncols 3")


# ========================================================================= s3, s4: common ranges, numbers
def _share_key(share, r, c):
    """dfdraw's rule: which cells have one range."""
    return {True: 0, "all": 0, "row": ("r", r), "col": ("c", c), False: (r, c), "none": (r, c)}[share]


def _expected_numbers(share, axis, places):
    """Numbers stand at a cell unless the neighbour that shows them has the same range: Y at the first cell of a row
    when the row has one Y range; X at the lowest cell of a column when the column has one X range."""
    out = {}
    for name, (r, c) in places.items():
        if axis == "y":
            out[name] = c == 0 or share not in (True, "all", "row")
        else:
            lowest = max(rr for rr, cc in places.values() if cc == c)
            out[name] = r == lowest or share not in (True, "all", "col")
    return out


def _check_sharing(models, sharex, sharey):
    places, cells = _places(models), _cells(models)
    for axis, share in (("x", sharex), ("y", sharey)):
        ranges = {n: id(getattr(f, f"{axis}_range")) for n, f in cells.items()}
        for a in cells:
            for b in cells:
                same = _share_key(share, *places[a]) == _share_key(share, *places[b])
                assert (ranges[a] == ranges[b]) == same, (axis, share, a, b)
        numbers = {n: _shows_numbers(getattr(f, f"{axis}axis")[0]) for n, f in cells.items()}
        assert numbers == _expected_numbers(share, axis, places), (axis, share)


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("names", [("sharex", "sharey"), ("share_x", "share_y")])
@pytest.mark.parametrize("sharex,sharey", [(True, True), ("col", "row"), ("row", "col"), (False, False), (True, "row"),
                                           ("none", "all")])
def test_s3_common_ranges_and_the_numbers_on_the_axes(names, sharex, sharey):
    models = _build({names[0]: sharex, names[1]: sharey}, F.GRIDS["4x3x5"])
    assert len(_cells(models)) == 12
    _check_sharing(models, sharex, sharey)


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("sharex,sharey", [(True, True), ("col", "row"), (False, True)])
def test_s3_the_lowest_cell_of_each_column_has_numbers(sharex, sharey):
    """12 cells in rows of 5: the last row has 2 cells, so the cells above its gap have X numbers too."""
    models = _build({"ncols": 5, "sharex": sharex, "sharey": sharey}, F.GRIDS["12cells"])
    _check_sharing(models, sharex, sharey)
    assert _shows_numbers(models[f"{F.ENTRY}[0,7]"].xaxis[0])          # row 1, column 2: nothing below


@_python
@LAYOUT
def test_s3_left_out_the_grid_shares_its_ranges_as_before():
    _check_sharing(_build(grid=F.GRIDS["4x3x5"]), True, True)


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("common", ["commonX", "commonY"])
def test_s4_cells_without_a_common_range_show_their_numbers(common):
    """commonX or commonY False in the older description of a facet grid: a cell with its own range shows its numbers."""
    models = _build({"facetGrid": {common: False}}, F.GRIDS["4x3x5"])
    axis = "xaxis" if common == "commonX" else "yaxis"
    numbers = [_shows_numbers(getattr(f, axis)[0]) for f in _cells(models).values()]
    if sum(numbers) == (3 if axis == "xaxis" else 4):
        raise KnownDefect("only the outer cells show numbers, although every cell has its own range")
    assert all(numbers)
    _check_sharing(models, common != "commonX", common != "commonY")


# ========================================================================= s5, s6: labels, headings
@_python
@LAYOUT
@_known
def test_s5_axis_labels_for_the_grid_or_for_each_cell():
    """One X label under the grid and one Y label beside it; False: a label in each cell; a text is that text."""
    base = {"facetGrid": {}, "xlabel": "occupancy", "ylabel": "ratio"}
    models = _build(base)
    assert _texts(models)[-1] == "occupancy" and "ratio" in _texts(models)
    assert {f.xaxis[0].axis_label for f in _cells(models).values()} == {None}
    models = _build({**base, "shared_xlabel": False})
    assert "occupancy" not in _texts(models) and "ratio" in _texts(models)
    assert {f.xaxis[0].axis_label for f in _cells(models).values()} == {"occupancy"}
    assert {f.yaxis[0].axis_label for f in _cells(models).values()} == {None}
    models = _build({**base, "shared_ylabel": "one label"})
    assert "one label" in _texts(models) and "ratio" not in _texts(models)
    models = _build({"facetGrid": {}, "shared_xlabel": True})
    assert _texts(models)[-1] == F.X_AXIS[0], "without xlabel the variable's name"


@_python
@LAYOUT
@_known
def test_s6_the_numbers_of_the_headings_have_a_format():
    models = _build({"facet_label_format": ".1f"})
    assert [models[f"{F.ENTRY}[0,{c}]"].title.text for c in range(4)] == \
        ["fHadronicRate [0.0, 12.5)", "fHadronicRate [12.5, 25.0)", "fHadronicRate [25.0, 37.5)",
         "fHadronicRate [37.5, 50.0]"]


# ========================================================================= s7: the geometry in the browser
FRAMES_JS = """([name]) => { const out = {}; for (const m of Bokeh.documents[0]._all_models.values()) {
  if (m.type !== 'Figure' || !(m.name ?? '').startsWith(name + '[')) continue;
  const v = Bokeh.index.find_one(m), e = v.el.getBoundingClientRect(), f = v.frame.bbox;
  out[m.name] = {x: e.x + f.x, y: e.y + f.y, w: f.width, h: f.height, right: e.right, bottom: e.bottom} } return out }"""


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("extra", [{"ncols": 5}, {"ncols": 5, "sharex": False, "sharey": False},
                                   {"ncols": 5, "sharex": "col", "sharey": "row"}])
def test_s7_all_plots_have_the_same_size_without_empty_bands(headless_session, tmp_path, extra):
    """12 cells in rows of 5: all plot areas have the same width and height, in straight rows and columns. Between two
    rows that show no X numbers, and between two columns without Y numbers, the gap is small."""
    from bokeh.io import save
    from bokeh.resources import INLINE
    from .test_headless_display import _open_browser_page
    arrays = _arrays(F.GRIDS["12cells"], extra=extra)
    df = _table(ROWS_SMALL)
    _before(F.build_error(df, arrays))
    p = tmp_path / "grid.html"
    save(F.from_array(df, arrays).pAll, filename=str(p), resources=INLINE, title="grid")
    ctx, page, errors = _open_browser_page(headless_session, p)
    try:
        page.wait_for_timeout(500)
        frames = page.evaluate(FRAMES_JS, [F.ENTRY])
        assert not errors and len(frames) == 12, errors
        at = {(c // 5, c % 5): frames[f"{F.ENTRY}[0,{c}]"] for c in range(12)}
        for key in ("w", "h"):
            sizes = [f[key] for f in at.values()]
            assert max(sizes) - min(sizes) <= 1.5, (key, sizes)
        for (r, c), f in at.items():
            assert abs(f["x"] - at[(0, c)]["x"]) <= 1.5 and abs(f["y"] - at[(r, 0)]["y"]) <= 1.5, (r, c)
        x_gap = at[(0, 2)]["x"] - at[(0, 1)]["x"] - at[(0, 1)]["w"]
        y_gap = at[(1, 0)]["y"] - at[(0, 0)]["y"] - at[(0, 0)]["h"]
        own_y, own_x = extra.get("sharey") is False, extra.get("sharex") is False
        assert (40 < x_gap < 80) if own_y else (x_gap < 30), x_gap
        assert (40 < y_gap < 80) if own_x else (y_gap < 45), y_gap          # the next row's heading is in the gap
    finally:
        ctx.close()


# ========================================================================= s8: an emptied cell
CUT_JS = r"""async ([title, value, rounds]) => {
  const s = window.__riH.models().filter(m => /RangeSlider$/.test(m.type) && m.title === title);
  if (s.length !== 1) return {error: title + ' found ' + s.length + ' times'};
  s[0].value = value;
  for (let i = 0; i < rounds; i++) await new Promise(r => setTimeout(r, 0));
  return {settled: true}; }"""
NO_DATA_JS = r"""([name]) => { const out = {}; for (const m of window.__riH.models())
  if (m.type === 'Figure' && (m.name ?? '').startsWith(name + '['))
    out[m.name] = [...m.center, ...m.renderers].filter(a => a.type === 'Label' && a.visible).map(a => a.text);
  return out; }"""


@_node()
@LAYOUT
@_known
def test_s8_an_emptied_cell_says_no_data(node_session, tmp_path):
    """A range control on the facet variable: cutting to the first two bins empties the other two cells. They stay and
    say "(no data)"; the others do not; opening the control again removes the text."""
    df = _table(ROWS_SMALL)
    arrays = _arrays(extra={"ncols": 2}, widgets=("fHadronicRate",))
    _before(F.build_error(df, arrays))
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "empty.json"))
    lo, hi = float(df["fHadronicRate"].min()), float(df["fHadronicRate"].max())
    none = {f"{F.ENTRY}[0,{c}]": [] for c in range(4)}
    for value, want in (([lo, 24.0], {**none, f"{F.ENTRY}[0,2]": ["(no data)"], f"{F.ENTRY}[0,3]": ["(no data)"]}),
                        ([lo, hi], none)):
        r = F.node_eval(node_session, CUT_JS, ["fHadronicRate", value, SETTLE_ROUNDS])
        assert r.get("settled"), r
        assert F.node_eval(node_session, NO_DATA_JS, [F.ENTRY]) == want, value


# ========================================================================= s9: refused by name
TWO = F.GRIDS["4x3x5"]
REFUSED = {
    "neither facets nor groups": ({"facet_by": None, "group_by": None}, GRID, "needs facet_by or group_by"),
    "ncols 0": ({"ncols": 0}, GRID, "ncols must be a whole number >= 1"),
    "ncols a fraction": ({"ncols": 2.5}, GRID, "ncols must be a whole number >= 1"),
    "ncols true": ({"ncols": True}, GRID, "ncols must be a whole number >= 1"),
    "ncols with two facet variables": ({"ncols": 3}, TWO, "ncols is used with one facet variable"),
    "ncols without facets": ({"ncols": 3}, ONE_SIDE.GRIDS["5 groups only"], "ncols is used with one facet variable"),
    "sharex unknown": ({"sharex": "both"}, GRID, "sharex 'both'"),
    "two spellings disagree": ({"sharex": True, "share_x": "row"}, GRID, "sharex and share_x"),
    "against the older key": ({"sharey": False, "facetGrid": {"commonY": True}}, GRID, "sharey and facetGrid commonY"),
    "label twice": ({"xlabel": "a", "facetGrid": {"xTitle": "b"}}, GRID, "xlabel and facetGrid xTitle"),
    "a wrong label": ({"shared_xlabel": 3}, GRID, "shared_xlabel must be True, False or a text"),
    "a wrong format": ({"facet_label_format": ".1q"}, GRID, "facet_label_format '.1q'"),
    "a format without facets": ({"facet_label_format": ".1f"}, ONE_SIDE.GRIDS["5 groups only"],
                                "facet_label_format is used with facet_by"),
    "headings and a format": ({"facet_label_format": ".1f", "facetGrid": {"columnHeadings": list("abcd")}}, GRID,
                              "facet_label_format and facetGrid columnHeadings"),
    "group options without groups": ({"group_labels": ["a"]}, ONE_SIDE.GRIDS["4 facets only"],
                                     "['group_labels'] are used only with group_by"),
}


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_s9_wrong_options_are_refused_by_name(case):
    extra, grid, words = REFUSED[case]
    err = F.build_error(_table(ROWS_SMALL), _arrays(grid, extra=extra, group_control=False))
    _before(err)
    if case == "neither facets nor groups" and err is not None and "is missing" in err[1]:
        raise KnownDefect(err[1])
    assert err is not None and err[0] == "ValueError" and words in err[1], (case, err)


@_python
@LAYOUT
@_known
def test_s9_equal_values_in_two_places_are_accepted():
    """The same value under two names is no contradiction."""
    err = F.build_error(_table(ROWS_SMALL), _arrays(extra={"sharex": True, "share_x": "all",
                                                           "facetGrid": {"commonX": True}}))
    _before(err)
    assert err is None, err
