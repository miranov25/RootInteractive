"""PHASE_5_6 group C, first part: the small corrections of the review of group B v0.2.

In plain words.
- Group B (v0.2) draws a profile in RootInteractive's native facet and group grid as dfdraw does. Its review summary of
  2026-12-24 (PHASE_5_6_GroupB_v0_2_Corrections_Review_Summary_v0_1_Claude10_RI_20261224.md, section 4) approves it
  and lists seven small points and four missing tests. The Architect decided to correct them first in group C (the
  layout around the cells). The tests, by the numbers of that section:
  - k1: the range or options of the parameter behind min_entries may be a list, a tuple or a numpy array;
  - k2: its start value may be a whole number written as 3.0; a fraction stays refused;
  - k3: colors.many_groups None, the default of the style table, is the same as leaving it out;
  - k4: min_entries may be controlled by a menu (a parameter with a list of values);
  - k5: a logarithmic axis asked for in the entry or in the page's options is drawn; the page is not blank when the
    axis covers several powers of ten;
  - k6: a style, or group_markers, given once for all figures of a page serves the grids that use it; only what is
    written in the entry itself is refused when the grid does not use it;
  - k7: the invisible segment that holds the error bars' ends stays invisible after a selection in the cell;
  - k8: the older marker grid's size slider; the colours of a line grid with error bars; the values of a menu.
- Before the code, each test marked in KNOWN_WRONG fails with KnownDefect, raised only for the exact wrong state.
Author: Claude10.RI, 2026-12-24. k6, k7 and k8 follow findings of Claude3.RI; k1, k4 and k5 of Claude20.RI.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import ROWS_SMALL, _table
from .test_headless_facet_grid_native_drawing import (GRID, SLIDER_JS, KnownDefect, _arrays, _check, _drawn, _expected,
                                                      _models, _node, _python)
from .test_headless_facet_grid_native_drawing_v0_2 import TWELVE, _page, _tab
from .engine.runner import SETTLE_ROUNDS

# the tests that fail with KnownDefect before the code (strict expected failures); the code commit empties it
KNOWN_WRONG = {
    "test_k1_the_range_of_the_minimum_may_be_an_array": "a numpy array is refused with an unclear error",
    "test_k1_an_array_with_a_wrong_end_is_refused_by_name": "a numpy array is refused with an unclear error",
    "test_k2_a_whole_number_may_be_written_as_a_float": "3.0 is refused",
    "test_k3_many_groups_none_is_the_default": "None is refused",
    "test_k4_the_minimum_follows_a_menu": "KeyError 'cdsFull'",
    "test_k4_two_grids_share_one_menu": "KeyError 'cdsFull'",
    "test_k5_a_logarithmic_axis_is_drawn_where_it_is_asked_for": "ignored",
    "test_k5_a_logarithmic_page_is_not_blank": "inner tick labels of font size 0",
    "test_k6_a_style_for_the_whole_page_serves_the_grids_that_use_it": "refused",
    "test_k6_the_entrys_style_goes_before_the_pages_key_by_key": "the page's style is lost as a whole",
    "test_k7_the_reach_stays_invisible_after_a_selection": "10 % opacity",
}


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET CORRECTED (PHASE_5_6 group C): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _built(extra, params=(), page_options=(), grid=GRID, kwargs=None, df=None):
    """(error or None, models by name) of a native page built in Python; page_options: option dictionaries given once
    for all figures of the page."""
    arrays = _arrays(grid, extra=extra)
    arrays["parameters"].extend(params)
    arrays["figures"].extend(page_options)
    df = _table(ROWS_SMALL) if df is None else df
    err = F.build_error(df, arrays)
    return err, None if err else _models(df, arrays)


# ========================================================================= k1, k2: the parameter of the minimum
@_python
@_known
@pytest.mark.parametrize("given", [np.array([0, 50]), np.array([0.0, 50.0])], ids=["whole", "float"])
def test_k1_the_range_of_the_minimum_may_be_an_array(given):
    err, _ = _built({"min_entries": "minN"}, [{"name": "minN", "value": 0, "range": given}])
    if err is not None and "ambiguous" in err[1]:
        raise KnownDefect(f"{err}")
    assert err is None, err


@_python
@pytest.mark.parametrize("given", [[0, 50], (0, 50), [0.0, 50.0]])
def test_k1_lists_and_tuples_are_accepted_as_before(given):
    err, _ = _built({"min_entries": "minN"}, [{"name": "minN", "value": 0, "range": given}])
    assert err is None, err


@_python
@_known
@pytest.mark.parametrize("given", [np.array([0, 7.5]), np.array([-1, 7])])
def test_k1_an_array_with_a_wrong_end_is_refused_by_name(given):
    err, _ = _built({"min_entries": "minN"}, [{"name": "minN", "value": 0, "range": given}])
    if err is not None and "ambiguous" in err[1]:
        raise KnownDefect(f"{err}")
    assert err is not None and err[0] == "ValueError" and "min_entries 'minN' must be a whole number" in err[1], err


@_python
@_known
@pytest.mark.parametrize("value", [3.0, np.float64(3)])
def test_k2_a_whole_number_may_be_written_as_a_float(value):
    err, _ = _built({"min_entries": value})
    if err is not None and "must be a whole number" in err[1]:
        raise KnownDefect(f"{value!r} refused")
    assert err is None, err


@_python
@pytest.mark.parametrize("value", [2.5, -1, True, float("nan"), "3"])
def test_k2_other_values_stay_refused(value):
    err, _ = _built({"min_entries": value})
    assert err is not None and err[0] == "ValueError" and "must be a whole number" in err[1], err


# ========================================================================= k3: colours of many groups
@_python
@_known
@pytest.mark.parametrize("vtype", ["line", "scatter+line"])
@pytest.mark.parametrize("palette", [None, "tab10"])
def test_k3_many_groups_none_is_the_default(vtype, palette):
    """None written in the style draws the same colours as leaving it out, also beside a written palette."""
    style = {"colors.many_groups": None, **({"colors.palette": palette} if palette else {})}
    err, models = _built({"visualization_type": vtype, "style": style}, grid=TWELVE)
    if err is not None and "colors.many_groups None" in err[1]:
        raise KnownDefect(err[1])
    assert err is None, err
    want = "Category20" if vtype == "scatter+line" and palette is None else "Category10"
    assert [models[f"{F.ENTRY}[0,0]:{k}"].glyph.line_color for k in range(12)] == _tab(want, 12)


# ========================================================================= k4: the minimum by a menu
SELECT_JS = r"""async ([title, value, rounds]) => {
  const s = window.__riH.models().filter(m => m.type === 'Select' && m.title === title);
  if (s.length !== 1) return {error: 'menu titled ' + title + ' found ' + s.length + ' times'};
  if (!s[0].options.map(o => Array.isArray(o) ? o[0] : o).includes(value)) return {error: 'no entry ' + value};
  s[0].value = value;
  for (let i = 0; i < rounds; i++) await new Promise(r => setTimeout(r, 0));
  return {settled: true}; }"""


@_node()
@_known
def test_k4_the_minimum_follows_a_menu(node_session, tmp_path):
    """min_entries names a parameter with a list of values, shown as a menu: at each entry the lines, markers and
    error bars are the oracle's, also back at the first entry."""
    df = _table(ROWS_SMALL)
    m = int(np.median(np.asarray(F.dfdraw_profile(df, GRID)["count"])))
    values = [0, m, 2 * m]
    params = [{"name": "minN", "value": 0, "options": values}]
    err, _ = _built({"min_entries": "minN"}, params)
    if err is not None and (err[0], err[1]) == ("KeyError", "'cdsFull'"):
        raise KnownDefect("the page with a menu for the minimum is not built")
    F.node_open(node_session, _page(tmp_path, df, {"min_entries": "minN", "error": "sem"}, params=params,
                                    widgets=[["select", ["minN"], {"name": "minN"}]]))
    _check(_drawn(node_session), _expected(df, GRID, error="sem"), "menu at load")
    assert any(len(a[0]) != len(b[0]) for a, b in zip(_expected(df, GRID).values(),
                                                      _expected(df, GRID, min_entries=2 * m).values()))
    for v in (m, 2 * m, 0):
        r = F.node_eval(node_session, SELECT_JS, ["minN", str(v), SETTLE_ROUNDS])
        assert r.get("settled"), r
        _check(_drawn(node_session), _expected(df, GRID, min_entries=v, error="sem"), f"menu at {v}")


def _two_grids(key, given):
    """The error of a page with two grids whose minimum is the same parameter; None when it is built."""
    arrays = _arrays(extra={"min_entries": "minN"})
    other = [list(arrays["figures"][0][0]), list(arrays["figures"][0][1]), {**arrays["figures"][0][2], "name": "grid2"}]
    arrays["figures"].append(other)
    arrays["layout"] = [[F.ENTRY], ["grid2"]]
    arrays["parameters"].append({"name": "minN", "value": 0, key: given})
    return F.build_error(_table(ROWS_SMALL), arrays)


@_python
def test_k4_two_grids_share_one_slider():
    assert _two_grids("range", [0, 9]) is None


@_python
@_known
def test_k4_two_grids_share_one_menu():
    err = _two_grids("options", [0, 3, 9])
    if err is not None and err[0] == "KeyError" and "cdsFull" in err[1]:
        raise KnownDefect("a menu for min_entries is not possible: KeyError 'cdsFull'")
    assert err is None, err


# ========================================================================= k5: logarithmic axes
def _scales(models):
    from bokeh.models import LogScale
    cells = [m for n, m in models.items() if re.fullmatch(re.escape(F.ENTRY) + r"\[\d+,\d+\]", n)]
    assert len(cells) == F.n_cells(GRID)
    return {(isinstance(c.x_scale, LogScale), isinstance(c.y_scale, LogScale)) for c in cells}


@_python
@_known
@pytest.mark.parametrize("where", ["entry", "page"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_k5_a_logarithmic_axis_is_drawn_where_it_is_asked_for(axis, where):
    """x_axis_type or y_axis_type "log" in the entry, or in options given once for the page: every cell has it."""
    option = {f"{axis}_axis_type": "log"}
    err, models = _built(option if where == "entry" else {}, page_options=[option] if where == "page" else ())
    assert err is None, err
    scales = _scales(models)
    if scales == {(False, False)}:
        raise KnownDefect(f"{axis}_axis_type 'log' given in the {where}: linear axes")
    assert scales == {(axis == "x", axis == "y")}, scales


def _wide_table():
    """Y from 0.1 to 1000: an axis over several powers of ten, whose labels Bokeh writes with exponents."""
    df = _table(ROWS_SMALL).copy()
    rng = np.random.default_rng(5)
    df["qMaxExpR0"] = 10 ** (-1 + 4 * np.clip(df[F.X_AXIS[0]].to_numpy(float) / F.X_AXIS[2][1], 0, 1)
                             + rng.normal(0, 0.05, len(df)))
    return df


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.nd_grid_layout")
@_known
def test_k5_a_logarithmic_page_is_not_blank(headless_session, tmp_path):
    """Chromium: a grid with a logarithmic Y axis over four powers of ten. Every cell is drawn, no page error. Hiding
    the inner tick labels with a font size of 0 made Bokeh 3.3 fail on labels with exponents: a blank page."""
    from bokeh.io import save
    from bokeh.resources import INLINE
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from .test_headless_display import _open_browser_page
    arrays = _arrays()
    arrays["histograms"][0]["range"][0] = [0.01, 1e5]
    before, given = sa.show, sa.bokehDrawSA.fromArray
    sa.show = lambda *a, **k: None
    try:                            # the axis type as an argument of the page: the only way that worked before
        sa.bokehDrawSA.fromArray = staticmethod(lambda *a, **k: given(*a, **{**k, "y_axis_type": "log"}))
        page_model = F.from_array(_wide_table(), arrays)
    finally:
        sa.show, sa.bokehDrawSA.fromArray = before, given
    p = tmp_path / "log.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="log")
    ctx, page, errors = _open_browser_page(headless_session, p, ready="window.Bokeh && Bokeh.documents.length > 0")
    drawn = """([name]) => Array.from(Bokeh.documents[0]._all_models.values()).filter(m => m.type === 'Figure' &&
        (m.name ?? '').startsWith(name + '[') && Bokeh.index.find_one(m)).length"""
    try:
        for _ in range(100):                # until the cells are drawn, or the page has failed; at most 20 s
            page.wait_for_timeout(200)
            n = page.evaluate(drawn, [F.ENTRY])
            if n or errors:
                break
        if n == 0 and any("invalid bbox" in str(e) for e in errors):
            raise KnownDefect(f"blank page: {str(errors[0])[:80]}")
        assert n == F.n_cells(GRID) and not errors, (n, errors)
    finally:
        ctx.close()


# ========================================================================= k6: options given once for the page
@_python
@_known
@pytest.mark.parametrize("option", ["style", "group_markers"])
def test_k6_a_style_for_the_whole_page_serves_the_grids_that_use_it(option):
    """The page gives a marker size (or the groups' markers) once. The grid with markers uses it; the grid of plain
    lines, which has no markers, is drawn as without it."""
    given = {"style": {"profile.markersize": 9}} if option == "style" else {"group_markers": ["s", "o", "^", "D", "v"]}
    err, models = _built({}, page_options=[given])
    assert err is None, err
    marks = models[f"{F.ENTRY}[0,0]:0/markers"].glyph
    assert (marks.size == 12 if option == "style" else marks.marker == "square"), marks
    err, models = _built({"visualization_type": "line"}, page_options=[given])
    if err is not None and ("are not used by this grid" in err[1] or "are used only with" in err[1]):
        raise KnownDefect(err[1][:120])
    assert err is None and f"{F.ENTRY}[0,0]:0/markers" not in models, err


@_python
@_known
def test_k6_the_entrys_style_goes_before_the_pages_key_by_key():
    """The entry's own style changes only the keys it gives; the others come from the page's style. A key the page
    writes wrongly is refused by name in every grid."""
    err, models = _built({"error": "sem", "style": {"profile.capsize": 6}},
                         page_options=[{"style": {"profile.capsize": 1, "profile.markersize": 9}}])
    assert err is None, err
    bars = models[f"{F.ENTRY}[0,0]:0/errors"]
    if models[f"{F.ENTRY}[0,0]:0/markers"].glyph.size == 8:
        raise KnownDefect("the entry's style replaced the page's as a whole")
    assert models[f"{F.ENTRY}[0,0]:0/markers"].glyph.size == 12 and bars.upper_head.size == 16
    err, _ = _built({"visualization_type": "line"}, page_options=[{"style": {"profile.markersice": 9}}])
    assert err is not None and "unknown keys ['profile.markersice']" in err[1], err


# ========================================================================= k7: the invisible segment
@_python
@_known
def test_k7_the_reach_stays_invisible_after_a_selection():
    """Bokeh draws the points outside a selection with 10 % opacity unless told otherwise. The segment that only holds
    the ends of the error bars for the Y range must stay invisible in every state."""
    err, models = _built({"error": "std"})
    assert err is None, err
    reach = [m for n, m in models.items() if n.endswith("/reach")]
    assert len(reach) == F.n_cells(GRID) * F.n_groups(GRID)
    if all(m.nonselection_glyph == "auto" or m.nonselection_glyph.line_alpha == 0.1 for m in reach):
        raise KnownDefect("not selected: 10 % opacity")
    for m in reach:
        for state in (m.glyph, m.selection_glyph, m.nonselection_glyph, m.muted_glyph, m.hover_glyph):
            if state is not m.nonselection_glyph and state in (None, "auto"):     # drawn as the glyph itself
                continue
            assert state.line_alpha == 0, (m.name, state)


# ========================================================================= k8: right, now tested
MARKER_SIZES_JS = r"""([name]) => {
  const out = new Set();
  for (const m of window.__riH.models())
    if (m.type === 'GlyphRenderer' && m.name && m.name.startsWith(name + '[') && m.glyph.size)
      out.add(m.glyph.size.value != null ? m.glyph.size.value : m.glyph.size);
  return [...out]; }"""


@_node()
def test_k8_the_older_marker_grid_follows_the_size_slider(node_session, tmp_path):
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _page(tmp_path, df, {"visualization_type": "scatter", "size": "markerSize"},
                                    params=[{"name": "markerSize", "value": 6, "range": [0, 30]}],
                                    widgets=[["slider", ["markerSize"], {"name": "markerSize"}]]))
    assert F.node_eval(node_session, MARKER_SIZES_JS, [F.ENTRY]) == [6]
    assert F.node_eval(node_session, SLIDER_JS, ["markerSize", 15, SETTLE_ROUNDS]).get("settled")
    assert F.node_eval(node_session, MARKER_SIZES_JS, [F.ENTRY]) == [15]


@_python
def test_k8_a_line_grid_with_error_bars_takes_twenty_colours():
    """More than 10 groups, colors.many_groups left out: error bars belong to the new drawing, so 20 colours."""
    err, models = _built({"visualization_type": "line", "error": "sem"}, grid=TWELVE)
    assert err is None, err
    assert [models[f"{F.ENTRY}[0,0]:{k}"].glyph.line_color for k in range(12)] == _tab("Category20", 12)


@_python
@pytest.mark.parametrize("options", [[0, 1.5], [0, -1], [0, True]])
def test_k8_the_values_of_a_menu_are_checked(options):
    err, _ = _built({"min_entries": "minN"}, [{"name": "minN", "value": 0, "options": options}])
    assert err is not None and err[0] == "ValueError" and "min_entries 'minN' must be a whole number" in err[1], err
