"""PHASE_5_6 group B: the tests of how the native facet and group grid draws, as dfdraw draws a profile.

In plain words.
- The native grid (PHASE_5_3: one figure entry with facet_by and group_by, drawn from one shared N-dimensional
  histogram) learns dfdraw's profile drawing (requirements R9, R10, R13 of PHASE_5_6):
  - visualization_type "scatter+line": in each cell, per group a marker joined by a line, both drawing the same points;
  - error "sem" or "std": an error bar of y -/+ that column at each point, with caps; "none", the default, draws none;
  - min_entries: a point of a bin with fewer rows is not drawn, a fixed number or a slider;
  - colours and markers by group rank from the style table (dfdraw's tab10 and markers.cycle); with more than 10
    groups tab10 becomes tab20 (the Architect's decision of 2026-12-23); group_colors and group_markers override;
  - the entry's own style (dfdraw's key names) before the defaults; a size given in the entry is in pixels;
  - showing or hiding a group shows or hides its line, markers and error bars together;
  - the old types "line" and "scatter" draw exactly as before; a wrong option is refused by name.
- Every number is compared with an independent oracle: dfdraw's statistics written again in numpy
  (facet_grid_native.dfdraw_profile), read in Node from what each line, marker set and error bar draws.
Author: Claude10.RI, 2026-12-23.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import facet_grid_one_side as ONE_SIDE
from .test_headless_facet_grid_native import GROUP_SET_JS, ROWS_SMALL, _table, _native
from .engine.runner import SETTLE_ROUNDS

GRID = F.GRIDS["4x5"]                    # 4 cells, 5 groups
CATEGORY10 = list(F.CATEGORY10)
DFDRAW_MARKERS = [("circle", 0.0), ("square", 0.0), ("triangle", 0.0), ("square", math.pi / 4),
                  ("plus", 0.0), ("plus", math.pi / 4), ("inverted_triangle", 0.0), ("triangle", math.pi / 2),
                  ("triangle", -math.pi / 2), ("hex", math.pi / 6)]       # markers.cycle o s ^ D P X v < > h


class KnownDefect(AssertionError):
    """Raised only when the page shows the exact refusal of the state before PHASE_5_6 group B."""


def _known_missing(df, arrays):
    """Before group B the grid refuses the new drawing by name: the type scatter+line, or the new options."""
    err = F.build_error(df, arrays)
    if err is not None and err[0] == "ValueError" and ("visualization_type 'scatter+line';" in err[1]
                                                       or "the grid does not use the option(s)" in err[1]):
        raise KnownDefect(f"not drawn yet (PHASE_5_6 group B): {err[1][:120]}")


def _node(*marks):
    def wrap(f):
        for m in reversed([pytest.mark.node_histograms, pytest.mark.backend("node"), pytest.mark.layer("integration"),
                           pytest.mark.feature("DISPLAY.nd_grid_drawing")] + list(marks)):
            f = m(f)
        return f
    return wrap


def _python(f):
    for m in reversed([pytest.mark.headless_unit, pytest.mark.backend("python"), pytest.mark.layer("unit"),
                       pytest.mark.feature("DISPLAY.nd_grid_drawing")]):
        f = m(f)
    return f


def _arrays(grid=GRID, extra=None, **kw):
    """The native page's arrays with dfdraw's drawing: markers joined by lines, Y the mean."""
    options = {"visualization_type": "scatter+line"}
    options.update(extra or {})
    return ONE_SIDE.native_arrays(grid, y_stat="mean", extra=options, **kw)


def _models(df, arrays):
    """The page built in Python: every model of the grid by name."""
    page = F.from_array(df, arrays)
    return {m.name: m for m in page.pAll.references() if getattr(m, "name", None)}


DRAWN_JS = r"""([name]) => {
  const out = {};
  for (const m of window.__riH.models()) {
    if (!m.name || !m.name.startsWith(name + '[')) continue;
    const key = m.name.slice(name.length + 1).replace(']', '');
    if (m.type === 'GlyphRenderer') {
      const g = m.glyph, s = m.data_source;
      if (s.update && s._needs_update) s.update();
      const col = spec => spec != null && spec.field != null ? Array.from(s.get_column(spec.field) || []) : null;
      out[key] = {kind: g.type, x: col(g.x), y: col(g.y), visible: m.visible,
        color: g.line_color && g.line_color.value != null ? g.line_color.value : null};
    } else if (m.type === 'Whisker') {
      const s = m.source;
      if (s.update && s._needs_update) s.update();
      const col = spec => Array.from(s.get_column(spec.field) || []);
      out[key] = {kind: 'Whisker', x: col(m.base), lower: col(m.lower), upper: col(m.upper), visible: m.visible,
        color: m.line_color};
    }
  }
  return window.__riH.encode(out); }"""


def _drawn(session, name=F.ENTRY):
    raw = F.node_eval(session, DRAWN_JS, [name])
    out = {}
    for key, v in raw.items():
        out[key] = {k: (F.decode_numbers(x) if isinstance(x, list) else x) for k, x in v.items()}
    return out


def _key(r, c, k, part=""):
    return f"{r},{c}:{k}" + (f"/{part}" if part else "")


def _expected(df, grid, stat="mean", min_entries=0, error=None, mask=None):
    """{(r, c, k): (x, y, lower, upper)} from the oracle; lower/upper None without error bars."""
    ref = F.dfdraw_profile(df, grid, mask)
    lines = ONE_SIDE.oracle_lines(ref, grid, stat=stat, min_entries=min_entries)
    out = {}
    if error is None:
        return {key: (x, y, None, None) for key, (x, y) in lines.items()}
    err = ONE_SIDE.oracle_lines(ref, grid, stat=error, min_entries=min_entries)
    rows = ONE_SIDE.oracle_lines(ref, grid, stat="count", min_entries=min_entries)
    for key, (x, y) in lines.items():
        # group B v0.2 (summary 3.3): one row has no spread, so dfdraw draws no error bar there
        e = np.where(np.asarray(rows[key][1], float) < 2, np.nan, err[key][1])
        out[key] = (x, y, y - e, y + e)
    return out


def _check(drawn, expected, what, error=True):
    """Each group of each cell: the line and the markers draw the oracle's points; the error bars stand at the same
    X from y - error to y + error; nothing else is drawn (group B v0.2: the invisible segments that hold the ends of
    the error bars for the Y range, "/reach", are checked by their own tests)."""
    drawn = {k: v for k, v in drawn.items() if not k.endswith("/reach")}
    want = set()
    for (r, c, k), (x, y, lo, up) in expected.items():
        for part in ("", "markers") + (("errors",) if error else ()):
            want.add(_key(r, c, k, part))
            got = drawn.get(_key(r, c, k, part))
            assert got is not None, f"{what}: nothing drawn for {_key(r, c, k, part)}"
            F.assert_close(got["x"], x, f"{what} {_key(r, c, k, part)} x", rtol=1e-12)
            if part == "errors":
                F.assert_close(got["lower"], lo, f"{what} {_key(r, c, k, part)} lower end")
                F.assert_close(got["upper"], up, f"{what} {_key(r, c, k, part)} upper end")
            else:
                F.assert_close(got["y"], y, f"{what} {_key(r, c, k, part)} y")
    assert set(drawn) == want, (what, sorted(set(drawn) ^ want)[:6])


# ========================================================================= Node: the numbers drawn
@_node()
@pytest.mark.parametrize("error", ["sem", "std"])
def test_b1_markers_lines_and_error_bars_draw_the_oracle(node_session, tmp_path, error):
    """R9, R10: every line, marker set and error bar of the 4 x 5 grid draws dfdraw's mean and its error, bin by bin."""
    df = _table(ROWS_SMALL)
    _known_missing(df, _arrays(extra={"error": error}))
    F.node_open(node_session, _native(tmp_path, df, GRID, extra={"visualization_type": "scatter+line",
                                                                 "error": error}, y_stat="mean"))
    _check(_drawn(node_session), _expected(df, GRID, error=error), f"error {error}")


@_node()
def test_b2_min_entries_hides_the_same_points_of_lines_markers_and_bars(node_session, tmp_path):
    """R10: min_entries = the median number of rows of a bin: about half of the points of every kind disappear, the
    same ones, by dfdraw's rule on rows (count), AND-ed with the entry's own filter."""
    df = _table(ROWS_SMALL)
    ref = F.dfdraw_profile(df, GRID)
    m = int(np.median(np.asarray(ref["count"])))
    _known_missing(df, _arrays(extra={"error": "sem", "min_entries": m}))
    F.node_open(node_session, _native(tmp_path, df, GRID, y_stat="mean",
                                      extra={"visualization_type": "scatter+line", "error": "sem", "min_entries": m}))
    _check(_drawn(node_session), _expected(df, GRID, min_entries=m, error="sem"), f"min_entries {m}")


SLIDER_JS = r"""async ([title, value, rounds]) => {
  const s = window.__riH.models().filter(m => m.type === 'Slider' && m.title === title);
  if (s.length !== 1) return {error: 'slider titled ' + title + ' found ' + s.length + ' times'};
  s[0].value = value;
  for (let i = 0; i < rounds; i++) await new Promise(r => setTimeout(r, 0));
  return {settled: true}; }"""


@_node()
def test_b3_min_entries_follows_its_slider(node_session, tmp_path):
    """R10 with a parameter: min_entries names the parameter minN of a slider; moving it to the median and back to 0
    changes what is drawn exactly as the oracle says, nothing computed from the slider is left behind."""
    df = _table(ROWS_SMALL)
    ref = F.dfdraw_profile(df, GRID)
    m = int(np.median(np.asarray(ref["count"])))
    arrays = _arrays(extra={"error": "sem", "min_entries": "minN"})
    arrays["parameters"].append({"name": "minN", "value": 0, "range": [0, 10 * m]})
    arrays["widgets"].append(["slider", ["minN"], {"name": "minN"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    _known_missing(df, arrays)
    path = F.write_json(F.from_array(df, arrays), tmp_path / "slider.json")
    F.node_open(node_session, path)
    _check(_drawn(node_session), _expected(df, GRID, error="sem"), "minN 0 at load")
    for value in (m, 0):
        r = F.node_eval(node_session, SLIDER_JS, ["minN", value, SETTLE_ROUNDS])
        assert r.get("settled"), r
        _check(_drawn(node_session), _expected(df, GRID, min_entries=value, error="sem"), f"minN {value}")


@_node()
def test_b4_hiding_a_group_hides_its_line_markers_and_error_bars(node_session, tmp_path):
    """R13: the group control shows and hides the line, the markers and the error bars of a group together; the others
    stay, and every point stays where it was."""
    df = _table(ROWS_SMALL)
    _known_missing(df, _arrays(extra={"error": "sem"}))
    F.node_open(node_session, _native(tmp_path, df, GRID, y_stat="mean",
                                      extra={"visualization_type": "scatter+line", "error": "sem"}))
    before = _drawn(node_session)
    assert all(v["visible"] for v in before.values())
    F.node_eval(node_session, GROUP_SET_JS, [["0", "2", "3", "4"]])
    after = _drawn(node_session)
    assert set(after) == set(before)
    for key, v in after.items():
        group = int(key.split(":")[1].split("/")[0])
        assert bool(v["visible"]) == (group != 1), (key, v["visible"])
        np.testing.assert_array_equal(v["x"], before[key]["x"], err_msg=key)


# ========================================================================= Python: what is drawn, and how
@_python
def test_b5_colours_markers_sizes_and_widths_follow_the_style_table():
    """R13 and the style table: group k has Category10 colour k and dfdraw's marker k (markers.cycle, mapped to
    Bokeh); markers of 6 pt = 8 px, lines and error bars of 1.5 pt = 2 px, caps of 2 x 3 pt = 8 px."""
    df = _table(ROWS_SMALL)
    _known_missing(df, _arrays(extra={"error": "sem"}))
    models = _models(df, _arrays(extra={"error": "sem"}))
    for k in range(F.n_groups(GRID)):
        line, marks, bars = (models[f"{F.ENTRY}[0,1]:{k}" + p] for p in ("", "/markers", "/errors"))
        assert line.glyph.line_color == CATEGORY10[k] == marks.glyph.fill_color == bars.line_color
        assert (marks.glyph.marker, pytest.approx(marks.glyph.angle)) == DFDRAW_MARKERS[k], k
        assert marks.glyph.size == pytest.approx(8.0) and line.glyph.line_width == pytest.approx(2.0)
        assert bars.line_width == pytest.approx(2.0) and bars.upper_head.size == pytest.approx(8.0)
        assert line.data_source is marks.data_source is bars.source, "line, markers and error bars share their rows"


@_python
def test_b6_the_entrys_style_and_given_options_win():
    """The order of priority: a given option (group_colors, group_markers, size in pixels), then the entry's style,
    then the defaults."""
    df = _table(ROWS_SMALL)
    style = {"profile.markersize": 9, "lines.linewidth": 3, "profile.capsize": 6, "markers.cycle": ["D", "X"],
             "colors.palette": ["#000000", "#ff0000"]}
    _known_missing(df, _arrays(extra={"error": "std", "style": style}))
    models = _models(df, _arrays(extra={"error": "std", "style": style}))
    line, marks, bars = (models[f"{F.ENTRY}[0,0]:3" + p] for p in ("", "/markers", "/errors"))
    assert line.glyph.line_color == "#ff0000" and marks.glyph.size == pytest.approx(12.0)
    assert (marks.glyph.marker, pytest.approx(marks.glyph.angle)) == ("plus", math.pi / 4)
    assert line.glyph.line_width == pytest.approx(4.0) and bars.upper_head.size == pytest.approx(16.0)
    given = {"group_colors": ["#111111", "#222222", "#333333", "#444444", "#555555"],
             "group_markers": ["s", "^", "diamond", "o", "v"], "size": 5}
    models = _models(df, _arrays(extra=dict(given, style=style, error="std")))     # v0.2: capsize needs error bars
    for k in range(5):
        line, marks = models[f"{F.ENTRY}[0,0]:{k}"], models[f"{F.ENTRY}[0,0]:{k}/markers"]
        assert line.glyph.line_color == given["group_colors"][k], "group_colors is ignored"
        assert marks.glyph.marker == ["square", "triangle", "diamond", "circle", "inverted_triangle"][k]
        assert marks.glyph.size == 5


@_python
@pytest.mark.parametrize("n_groups", [12, 21])
def test_b7_more_than_ten_groups_take_tab20(n_groups):
    """The Architect's decision (2026-12-23): more than 10 groups switch tab10 to tab20; beyond 20 groups the colours
    repeat. dfdraw today repeats tab10 (a known difference until dfdraw follows)."""
    from bokeh.palettes import all_palettes
    grid = {"facets": [("fHadronicRate", 2, [0, 50])], "groups": [("mdEdxExp", n_groups, [40, 100])]}
    df = _table(ROWS_SMALL)
    _known_missing(df, _arrays(grid))
    models = _models(df, _arrays(grid))
    tab20 = list(all_palettes["Category20"][20])
    got = [models[f"{F.ENTRY}[0,0]:{k}"].glyph.line_color for k in range(n_groups)]
    assert got == [tab20[k % 20] for k in range(n_groups)]


@_python
@pytest.mark.parametrize("vtype", [None, "line", "scatter"])
def test_b8_the_old_types_draw_as_before(vtype):
    """AD7: an entry without the new options draws exactly as before: one renderer per group and cell, no markers on
    the lines, no error bars, Category10, line width 2 or marker size 2."""
    df = _table(ROWS_SMALL)
    extra = {} if vtype is None else {"visualization_type": vtype}
    models = _models(df, F.native_arrays(GRID, extra=extra))
    from bokeh.models import GlyphRenderer, Whisker
    names = [n for n, m in models.items() if n.startswith(F.ENTRY + "[") and isinstance(m, (GlyphRenderer, Whisker))]
    assert len(names) == F.n_cells(GRID) * F.n_groups(GRID) and not any("/" in n for n in names), names[:6]
    for k in range(5):
        g = models[f"{F.ENTRY}[0,0]:{k}"].glyph
        assert g.line_color == CATEGORY10[k]
        if vtype == "scatter":
            assert g.marker == "circle" and g.size == 2
        else:
            assert g.line_width == 2 and g.line_dash == []


REFUSED = {
    "error": ({"error": "variance"}, {}, "error 'variance'"),
    "error sem without dfdraw's statistics": ({"error": "sem"}, {"statistics": "classic"}, "error 'sem' needs"),
    "min_entries below 0": ({"min_entries": -1}, {}, "min_entries -1 must be a whole number"),
    "min_entries not whole": ({"min_entries": 2.5}, {}, "min_entries 2.5 must be a whole number"),
    "min_entries True": ({"min_entries": True}, {}, "min_entries True must be a whole number"),
    "min_entries an unknown parameter": ({"min_entries": "nope"}, {}, "min_entries 'nope' must be a whole number"),
    "group_markers too short": ({"group_markers": ["o", "s"]}, {}, "group_markers has 2 entries; the grid has 5"),
    "group_markers unknown": ({"group_markers": ["o", "s", "Q", "o", "o"]}, {}, "marker 'Q'"),
    "group_markers not a list": ({"group_markers": "o"}, {}, "group_markers must be a list"),
    "style unknown key": ({"style": {"profile.marker_size": 6}}, {}, "unknown keys ['profile.marker_size']"),
    "visualization_type": ({"visualization_type": "scatter+lines"}, {}, "visualization_type 'scatter+lines'"),
}


@_python
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_b9_wrong_options_are_refused_by_name(case):
    extra, kw, words = REFUSED[case]
    df = _table(ROWS_SMALL)
    options = {"visualization_type": "scatter+line"}
    options.update(extra)
    arrays = F.native_arrays(GRID, y_stat="mean", extra=options, **kw)
    if case != "visualization_type":
        _known_missing(df, arrays)
    err = F.build_error(df, arrays)
    assert err is not None and err[0] == "ValueError" and words in err[1], (case, err)
