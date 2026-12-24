"""PHASE_5_6 group C, third part: title, selection and legend of the native grid, by dfdraw's common rule.

In plain words.
- dfdraw's common rule (specification v0.8, approved by the Architect on 2026-12-24, sections 2 to 4) says how the texts
  above a plot are written: title, selection, legend, then the plot. Each text starts with its normal font and takes as
  many rows as it needs, up to its largest number of rows; if that is not enough the font gets smaller, 1 pt at a time,
  down to the smallest font; if it still does not fit it stays complete, with a warning. The plots must keep at least
  55 % of the height; else all texts become smaller together, by one factor. The page calculates this in the browser,
  because the width of the window is known only there (the model GridDescription).
- The tests:
  - t1: the calculation equals an independent copy of the rule in Python, for many widths, texts and numbers of groups;
  - t2: the legend has the groups' labels, colours, line and marker (with its direction), and dfdraw's heading;
  - t3: a value in the call goes before the entry's style, then the page's style, then dfdraw's default;
  - t4: dfdraw's shortcuts ("shared", "above", "none", ...) equal their dictionaries;
  - t5: legends inside the cells ("all", "first", "inside"), their place, font and rows;
  - t6: wrong or contradicting options are refused by name; more cells than grid.max_cells too;
  - t7: Chromium: order, distances and sizes on the real page; nothing overlaps; the rule is applied again when the
    window changes; the legend's markers follow the size slider.
- An entry without any layout option keeps its title and legend exactly as before.
Author: Claude10.RI, 2026-12-24.
"""
from __future__ import annotations

import math
import re

import pytest

from .dashboards import facet_grid_native as F
from .dashboards import facet_grid_one_side as ONE_SIDE
from .test_headless_facet_grid_native import ROWS_SMALL, _table
from .test_headless_facet_grid_native_drawing import (CATEGORY10, DFDRAW_MARKERS, GRID, KnownDefect, _arrays, _node,
                                                      _python)
from .test_headless_facet_grid_native_layout import LAYOUT, _before, _cells

SINGLE = ONE_SIDE.GRIDS["5 groups only"]
# the tests that fail with KnownDefect before the code (strict expected failures); the code commit empties it
KNOWN_WRONG = {name: "no option title, selection, auto_title or legend" for name in (
    "test_t7_a_legend_inside_a_cell_shows_its_symbols",
    "test_t7_a_legend_inside_the_cells_does_not_change_the_ranges",
    "test_t1_the_page_calculates_dfdraws_rule", "test_t2_the_legend_shows_the_groups_as_they_are_drawn",
    "test_t2_the_heading_of_the_legend", "test_t3_call_before_style_before_default", "test_t3_the_old_name_stays_valid",
    "test_t4_shortcuts_equal_their_dictionaries", "test_t5_legends_inside_the_cells",
    "test_t5_font_and_rows_of_a_legend_inside", "test_t6_wrong_options_are_refused_by_name",
    "test_t6_at_most_max_cells", "test_t7_order_distances_and_sizes_on_the_page",
    "test_t7_the_legends_markers_follow_the_size_slider")}


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET BUILT (PHASE_5_6 group C): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _absent(err):
    _before(err)
    if err is not None and ("style: unknown keys" in err[1] or "are not used by this grid" in err[1]):
        raise KnownDefect(err[1][:120])


def _page(extra, grid=GRID, page_options=(), params=(), widgets=()):
    """The page of a grid entry; without the older facetGrid description, whose legend "top" would contradict a legend
    inside the cells."""
    arrays = _arrays(grid, extra={"facetGrid": {}, **extra}, group_control=False)
    arrays["figures"].extend(page_options)
    arrays["parameters"].extend(params)
    arrays["widgets"].extend(widgets)
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    df = _table(ROWS_SMALL)
    err = F.build_error(df, arrays)
    _absent(err)
    assert err is None, err
    return F.from_array(df, arrays)


def _models(page):
    return {m.name: m for m in page.pAll.references() if getattr(m, "name", None)}


def _description(extra, grid=GRID, **kw):
    """The description model of a page, None when the grid has none."""
    found = [m for m in _page(extra, grid, **kw).pAll.references() if type(m).__name__ == "GridDescription"]
    assert len(found) <= 1
    return found[0] if found else None


# ========================================================================= the rule again, in Python (the oracle)
PT = 4 / 3
LINE = 1.25


def _breaks(text):
    """Where a line may break: after a run of spaces, commas or operators; not inside a number like 1e-5."""
    seps = " ,&|+-*/<>=!"
    out = []
    for i in range(1, len(text)):
        if text[i - 1] in seps and text[i] not in seps:
            if text[i - 1] in "+-" and re.search(r"[0-9.][eE]$", text[:i - 1]):
                continue
            out.append(i)
    return out


def _cut(text, limit):
    if limit is None or len(text) <= limit:
        return text
    ok = [b for b in _breaks(text) if b <= limit - 1]
    return text[:ok[-1] if ok else limit - 1].rstrip() + "…"


def _wrap(text, size, width, char):
    lines, wide = [], False
    for part in text.split("\n"):
        at = [0] + _breaks(part) + [len(part)]
        line = ""
        for a, b in zip(at[:-1], at[1:]):
            token = part[a:b]
            if line and len((line + token).rstrip()) * char * size * PT > width:
                lines.append(line.rstrip())
                line = ""
            line += token
            wide = wide or len(token.rstrip()) * char * size * PT > width
        lines.append(line.rstrip())
    return lines, wide


def _sizes(normal, smallest, factor):
    low = min(normal, smallest)
    s = max(normal * factor, low)
    out = []
    while s > low + 1e-9:
        out.append(s)
        s -= 1
    return out + [low]


def _oracle(texts, legends, width, plot, rest, char, bold, min_plot):
    """dfdraw's rule, sections 2 and 3: the factor, and for each element its font, lines or columns and rows."""
    for step in range(20, 0, -1):
        f = step / 20
        out, warn, height = [], [], 5 * PT
        for i, t in enumerate(texts):
            c = bold if t["role"] == "title" else char
            for s in _sizes(t["fontsize"], t["min_fontsize"], f):
                lines, wide = _wrap(_cut(t["text"], t["max_chars"]), s, width, c)
                fits = not wide and (t["max_rows"] is None or len(lines) <= t["max_rows"])
                if fits:
                    break
            if not fits:
                warn.append(t["role"])
            out.append((t["role"], round(s, 6), lines))
            height += (3 * PT if i else 0) + len(lines) * LINE * s * PT
        if legends:
            for s in _sizes(legends[0]["fontsize"], legends[0]["min_fontsize"], f):
                got, all_fit = [], True
                for g in legends:
                    n, gap = len(g["labels"]), 1.5 * s * PT
                    column = 2.5 * s * PT + max(len(x) for x in g["labels"]) * char * s * PT
                    if g["ncol"] is not None:
                        ncol = min(g["ncol"], n)
                    else:
                        ncol = max(1, min(n, math.floor((width + gap) / (column + gap) + 1e-9)))
                    rows = math.ceil(n / ncol)
                    if g["ncol"] is None:
                        ncol = math.ceil(n / rows)
                    w = ncol * column + (ncol - 1) * gap
                    fit = w <= width + 1e-6 and (g["ncol"] is not None or g["max_rows"] is None or rows <= g["max_rows"])
                    all_fit = all_fit and fit
                    got.append((ncol, rows, w, fit))
                if all_fit:
                    break
            heading = [0 if g["title"] is None else
                       (s if g["title_fontsize"] is None else max(min(g["min_fontsize"], g["title_fontsize"]),
                                                                  g["title_fontsize"] * s / g["fontsize"]))
                       for g in legends]
            tall = [(h + r * s) * LINE * PT for h, (_, r, _, _) in zip(heading, got)]
            beside = len(legends) > 1 and sum(w for _, _, w, _ in got) + 14 * PT * (len(legends) - 1) <= width
            if not all_fit:
                warn.append("legend")
            out += [("legend", round(s, 6), c, r) for c, r, _, _ in got]
            height += (6 * PT if texts else 0) + (max(tall) if beside else sum(tall) + 3 * PT * (len(legends) - 1))
        height += 4 * PT
        share = plot / (plot + rest + height)
        smallest = all(t["fontsize"] * f <= min(t["fontsize"], t["min_fontsize"]) for t in texts + legends)
        if min_plot == 0 or share >= min_plot or smallest:
            break
    if min_plot and share < min_plot:
        warn.append("plot")
    return {"factor": f, "elements": out, "height": height, "share": share, "warnings": sorted(warn)}


# ========================================================================= t1: the calculation
SELECTION = "(ncl > 60) & (abs(tgl) < 0.9) & (chi2 / ncl < 3.5e-1) & (occupancy >= 1e+3), run in [544116, 544121]"
TITLES = {"short": "mean(y) vs x", "two lines": "mean(y) vs x\nall runs",
          "long": "median of the ratio of the measured to the expected dE/dx against the momentum, " * 3,
          "very long": "a + b, " * 120}
RULE_JS = r"""([width, char, bold, plot, rest]) => {
  const m = window.__riH.models().filter(m => m.type === 'GridDescription')[0];
  const r = m.layout_for(width, (text, px, b) => text.length * (b ? bold : char) * px, plot, rest);
  return {factor: r.factor, height: r.height, share: r.share, warnings: [...r.warnings].sort(),
          elements: r.elements.map(e => e.role === 'legend' ? [e.role, e.fontsize, e.ncol, e.rows]
                                                            : [e.role, e.fontsize, e.lines])}; }"""


@_node()
@LAYOUT
@_known
@pytest.mark.parametrize("which", ["facets", "single", "curves", "twelve groups"])
@pytest.mark.parametrize("title", sorted(TITLES))
def test_t1_the_page_calculates_dfdraws_rule(node_session, tmp_path, which, title):
    """For windows of 300 to 1600 px and plots of 100 to 1500 px: factor, fonts, lines, columns, rows, height, share
    of the plot and warnings equal the rule written again in Python."""
    from .test_headless_facet_grid_native_drawing_v0_2 import TWELVE
    grid = {"single": SINGLE, "twelve groups": TWELVE}.get(which, GRID)
    extra = {"title": TITLES[title], "selection": SELECTION}
    arrays = _arrays(grid, extra=extra, group_control=False,
                     **({"curves": ["cSide0", "cSide1"]} if which == "curves" else {}))
    df = _table(ROWS_SMALL)
    _absent(F.build_error(df, arrays))
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "rule.json"))
    fonts = (10, 8, 10) if which == "single" else (14, 14, 9)
    texts = [{"role": r, "text": t, "fontsize": s, "min_fontsize": 6, "max_rows": 2, "max_chars": 300}
             for r, t, s in (("title", TITLES[title], fonts[0]), ("selection", SELECTION, fonts[1]))]
    spec = F.node_eval(node_session, "() => window.__riH.models().filter(m => m.type === 'GridDescription')[0].legends")
    legends = [{"labels": [e["label"] for e in g["entries"]], "fontsize": fonts[2], "min_fontsize": 6, "max_rows": 3,
                "ncol": None, "title": g["title"], "title_fontsize": None} for g in spec]
    assert len(legends) == (2 if which == "curves" else 1) and len(legends[0]["labels"]) == F.n_groups(grid)
    seen = set()
    for width in (300, 420, 640, 900, 1600):
        for plot in (100, 200, 333, 1500):
            got = F.node_eval(node_session, RULE_JS, [width, 0.5, 0.6, plot, 60])
            want = _oracle(texts, legends, width, plot, 60, 0.5, 0.6, 0.55)
            what = (which, title, width, plot)
            assert got["factor"] == pytest.approx(want["factor"]), what
            assert got["warnings"] == want["warnings"], what
            assert got["height"] == pytest.approx(want["height"]) and got["share"] == pytest.approx(want["share"]), what
            for g, w in zip(got["elements"], want["elements"]):
                assert g[0] == w[0] and g[1] == pytest.approx(w[1]) and list(g[2:]) == list(w[2:]), (what, g, w)
            assert len(got["elements"]) == len(want["elements"])
            seen.add((want["factor"], tuple(want["warnings"])))
    assert len(seen) > 2, "the cases do not reach different states of the rule"


# ========================================================================= t2: what the legend shows
@_python
@LAYOUT
@_known
def test_t2_the_legend_shows_the_groups_as_they_are_drawn():
    """One entry per group: its label, colour, and its marker with its direction (Bokeh's own legend does not turn a
    marker, so a diamond looked like a square); without markers only the line."""
    from .test_headless_facet_grid_native_drawing_v0_2 import TWELVE, _tab
    d = _description({"legend": "shared"}, TWELVE)
    entries = d.legends[0]["entries"]
    assert [e["color"] for e in entries] == _tab("Category20", 12)
    assert [(e["marker"], e["angle"]) for e in entries] == \
        [(m, pytest.approx(a)) for m, a in (DFDRAW_MARKERS * 2)[:12]]
    assert entries[0]["label"] == "[40, 45)" and entries[11]["label"] == "[95, 100]"
    d = _description({"legend": "shared", "visualization_type": "line"})
    assert [e["marker"] for e in d.legends[0]["entries"]] == [None] * 5
    assert [e["color"] for e in d.legends[0]["entries"]] == CATEGORY10[:5]
    d = _description({"legend": {"symbol": "line"}})
    assert {e["marker"] for e in d.legends[0]["entries"]} == {None}, "dfdraw's legend of lines only"


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("extra,want", [
    ({}, "Colors: mdEdxExp (5 global bins)"), ({"legend": {"title": "my groups"}}, "my groups"),
    ({"legend": {"title": None}}, None), ({"group_labels": list("abcde")}, "Colors: mdEdxExp")])
def test_t2_the_heading_of_the_legend(extra, want):
    assert _description({"legend": "shared", **extra}).legends[0]["title"] == want


# ========================================================================= t3: the priority of the values
def _values(d):
    out = {t["role"]: (t["fontsize"], t["min_fontsize"], t["max_rows"], t["max_chars"]) for t in d.texts}
    if d.legends:
        g = d.legends[0]
        out["legend"] = (g["fontsize"], g["min_fontsize"], g["max_rows"], g["ncol"], g["title_fontsize"])
    out["plot"] = d.min_plot_fraction
    return out


@_python
@LAYOUT
@_known
def test_t3_call_before_style_before_default():
    texts = {"title": "t", "selection": "s"}
    assert _values(_description(texts)) == {"title": (14, 6, 2, 300), "selection": (14, 6, 2, 300),
                                            "legend": (9, 6, 3, None, None), "plot": 0.55}
    assert _values(_description(texts, SINGLE)) == {"title": (10, 6, 2, 300), "selection": (8, 6, 2, 300),
                                                    "legend": (10, 6, 3, None, None), "plot": 0.55}
    page = [{"style": {"auto_title.facet_fontsize": 12, "auto_title.max_rows": 3, "legend.max_rows": 5,
                       "legend.min_plot_fraction": 0.4, "legend.facet_fontsize": 8}}]
    got = _values(_description({**texts, "style": {"auto_title.max_rows": 4, "legend.title_fontsize": 11}},
                               page_options=page))
    assert got == {"title": (12, 6, 4, 300), "selection": (12, 6, 2, 300), "legend": (8, 6, 5, None, 11), "plot": 0.4}
    got = _values(_description({**texts, "style": {"auto_title.max_rows": 4, "legend.max_rows": 4},
                                "auto_title": {"fontsize": 9, "sel_fontsize": 7, "max_rows": None, "sel_max_chars": 50},
                                "legend": {"max_rows": 1, "ncol": 2, "fontsize": 7, "min_plot_fraction": 0}}))
    assert got == {"title": (9, 6, None, 300), "selection": (7, 6, 2, 50), "legend": (7, 6, 1, 2, None), "plot": 0}


@_python
@LAYOUT
@_known
def test_t3_the_old_name_stays_valid():
    """legend.facet_figure_fontsize is the old name of legend.facet_fontsize; two different values are refused."""
    d = _description({"legend": "shared", "style": {"legend.facet_figure_fontsize": 7}})
    assert d.legends[0]["fontsize"] == 7
    err = F.build_error(_table(ROWS_SMALL), _arrays(extra={"style": {"legend.facet_figure_fontsize": 7,
                                                                     "legend.facet_fontsize": 8}}))
    assert err is not None and "legend.facet_fontsize and its old name" in err[1], err


# ========================================================================= t4, t5: shortcuts, legends inside
def _legends_of(page):
    """(entries of the legend above, {cell: entries of the legend shown inside})."""
    models = _models(page)
    above = [m for m in page.pAll.references() if type(m).__name__ == "GridDescription"]
    inside = {n: [i.label["value"] if isinstance(i.label, dict) else i.label.value for lg in f.legend if lg.visible
                  for i in lg.items] for n, f in _cells(models).items()}
    return (len(above[0].legends[0]["entries"]) if above and above[0].legends else 0,
            {n: len(v) for n, v in inside.items() if v})


ALL = {f"{F.ENTRY}[0,{c}]": 5 for c in range(4)}
FIRST = {f"{F.ENTRY}[0,0]": 5}


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("short,long,want", [
    ("shared", {"mode": "shared"}, (5, {})), ("above", {"position": "above"}, (5, {})),
    ("all", {"mode": "all"}, (0, ALL)), (True, {"mode": "all"}, (0, ALL)), ("inside", {"position": "inside"}, (0, ALL)),
    ("first", {"mode": "first"}, (0, FIRST)), ("none", {"mode": "none"}, (0, {})), (False, {"mode": "none"}, (0, {}))])
def test_t4_shortcuts_equal_their_dictionaries(short, long, want):
    for legend in (short, long):
        assert _legends_of(_page({"legend": legend})) == want, legend


@_python
@LAYOUT
@_known
def test_t5_legends_inside_the_cells():
    """The place of dfdraw's names; "best" has no meaning in Bokeh and is the upper right. With only groups, the style
    legend.position decides."""
    for given, want in ((None, "top_right"), ("best", "top_right"), ("lower left", "bottom_left"),
                        ("center", "center"), ("upper center", "top_center"), ("center right", "center_right")):
        page = _page({"legend": {"mode": "all", **({"loc": given} if given else {})}})
        assert {lg.location for f in _cells(_models(page)).values() for lg in f.legend if lg.visible} == {want}
    one = {f"{F.ENTRY}[0,0]": 5}
    assert _legends_of(_page({"title": "t"}, SINGLE)) == (5, {})
    assert _legends_of(_page({"title": "t", "style": {"legend.position": "inside"}}, SINGLE)) == (0, one)
    assert _legends_of(_page({"legend": {"loc": "lower left"}}, SINGLE)) == (0, one)


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("height,options,font,ncols", [
    (200, {}, 7, 1),                    # half of the plot area 66.5 px; 5 rows: 75 px at 9 pt, 66.7 at 8, 58.3 at 7
    (400, {}, 9, 1), (400, {"max_rows": 2}, 9, 3), (400, {"ncol": 5}, 9, 5),
    (200, {"max_height_fraction": None}, 9, 1), (100, {}, 6, 1)])
def test_t5_font_and_rows_of_a_legend_inside(height, options, font, ncols):
    """One column first, more only when there are more entries than rows; at most half as high as the plot area, else a
    smaller font, down to 6 pt."""
    page = _page({"legend": {"mode": "all", **options}, "facetGrid": {"plot_height": height}})
    for f in _cells(_models(page)).values():
        lg = next(g for g in f.legend if g.visible)
        assert lg.label_text_font_size == f"{round(font * PT, 2):g}px" and lg.ncols == ncols


# ========================================================================= t6: refused by name
REFUSED = {
    "title not a text": ({"title": 3}, GRID, "title must be a text"),
    "legend unknown": ({"legend": "right"}, GRID, "legend 'right'"),
    "legend key unknown": ({"legend": {"rows": 3}}, GRID, "legend: unknown keys ['rows']"),
    "auto_title key unknown": ({"title": "t", "auto_title": {"size": 3}}, GRID, "auto_title: unknown keys ['size']"),
    "auto_title parts": ({"title": "t", "auto_title": {"parts": "expr"}}, GRID, "auto_title: 'parts'"),
    "auto_title not a dictionary": ({"title": "t", "auto_title": True}, GRID, "auto_title must be a dictionary"),
    "auto_title without a text": ({"auto_title": {"fontsize": 8}}, GRID, "auto_title is used with title or selection"),
    "shared inside": ({"legend": {"mode": "shared", "position": "inside"}}, GRID, "mode 'shared' and position 'inside'"),
    "all above": ({"legend": {"mode": "all", "position": "above"}}, GRID, "mode 'all' and position 'above'"),
    "a place of the legend above": ({"legend": {"mode": "shared", "loc": "lower center"}}, GRID, "loc 'lower center'"),
    "loc unknown": ({"legend": {"loc": "top"}}, GRID, "loc 'top'"),
    "font too small": ({"legend": {"fontsize": 0}}, GRID, "legend fontsize must be a number >= 1"),
    "rows zero": ({"legend": {"max_rows": 0}}, GRID, "legend max_rows must be a whole number >= 1 or None"),
    "share too large": ({"legend": {"min_plot_fraction": 0.95}}, GRID, "min_plot_fraction must be a number from 0 to 0.9"),
    "style value wrong": ({"title": "t", "style": {"auto_title.max_chars": 5}}, GRID,
                          "auto_title.max_chars must be a whole number >= 20 or None"),
    "title twice": ({"title": "a", "facetGrid": {"title": "b"}}, GRID, "title and facetGrid title"),
    "legend twice": ({"legend": "shared", "facetGrid": {"legend": "none"}}, GRID, "legend and facetGrid legend"),
    "legend without groups": ({"legend": "shared"}, ONE_SIDE.GRIDS["4 facets only"], "legend is used with group_by"),
    "a font of single plots in facets": ({"title": "t", "style": {"legend.fontsize": 12}}, GRID,
                                         "the style key(s) ['legend.fontsize'] are not used"),
    "the font of facets without facets": ({"title": "t", "style": {"legend.facet_fontsize": 12}}, SINGLE,
                                          "the style key(s) ['legend.facet_fontsize'] are not used"),
}


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_t6_wrong_options_are_refused_by_name(case):
    extra, grid, words = REFUSED[case]
    err = F.build_error(_table(ROWS_SMALL), _arrays(grid, extra=extra, group_control=False))
    if err is None or words not in err[1]:
        _absent(err)
    assert err is not None and err[0] == "ValueError" and words in err[1], (case, err)


@_python
@LAYOUT
@_known
def test_t6_at_most_max_cells():
    """grid.max_cells (the Architect: at most 100 cells in one grid), a style value: 12 cells with a limit of 10."""
    err = F.build_error(_table(ROWS_SMALL), _arrays(F.GRIDS["12cells"], extra={"ncols": 4, "style": {"grid.max_cells": 10}}))
    _absent(err)
    assert err is not None and "12 cells" in err[1] and "grid.max_cells" in err[1] and "10" in err[1], err


# ========================================================================= t7: the page in Chromium
PAGE_JS = r"""([name]) => {
  const ms = Array.from(Bokeh.documents[0]._all_models.values());
  const v = Bokeh.index.find_one(ms.find(m => m.type === 'GridDescription')), root = v.shadow_el;
  const box = e => { const r = e.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom} };
  const pick = c => Array.from(root.querySelectorAll(c)).map(e => ({...box(e), text: e.textContent, font: parseFloat(getComputedStyle(e).fontSize)}));
  const frames = ms.filter(m => m.type === 'Figure' && (m.name ?? '').startsWith(name + '[')).map(m => {
    const f = Bokeh.index.find_one(m), e = f.el.getBoundingClientRect(), b = f.frame.bbox;
    return {top: e.y + b.y, bottom: e.y + b.y + b.height, cell: e.y} });
  const g = Bokeh.index.find_one(ms.find(m => m.name === name)).el.getBoundingClientRect();
  return {block: box(v.el), title: pick('.ri-title .ri-line'), selection: pick('.ri-selection .ri-line'), entries: pick('.ri-entry'),
    rows: {title: pick('.ri-title .ri-row'), selection: pick('.ri-selection .ri-row')},
    heading: pick('.ri-heading'), symbols: Array.from(root.querySelectorAll('.ri-entry svg .ri-marker')).map(e => ({transform: e.getAttribute('transform'), ...box(e)})),
    frames, grid: {top: g.y, bottom: g.bottom}, result: v.last_layout} }"""


@pytest.mark.browser_display
@LAYOUT
@_known
def test_t7_order_distances_and_sizes_on_the_page(headless_session, tmp_path):
    """Title, selection, legend and cells from top to bottom without overlap, dfdraw's distances between them (within
    2 px), no text outside the page. The plots have at least 55 % of the height, or all texts have their smallest font.
    In a narrow window the same rule gives smaller fonts or more rows. The fourth group's square is turned."""
    page_model = _page({"title": TITLES["long"], "selection": SELECTION, "ncols": 2, "xlabel": "x"})
    ctx, page, errors = _open(headless_session, page_model, tmp_path)
    try:
        seen = []
        for width in (1300, 560):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_timeout(700)
            g = page.evaluate(PAGE_JS, [F.ENTRY])
            r = g["result"]
            assert g["title"] and g["selection"] and len(g["entries"]) == 5 and not errors, errors
            for part in ("title", "selection", "entries", "heading"):
                for e in g[part]:
                    assert e["x"] >= -1 and e["right"] <= width + 1, (width, part, e)
            lines = {**g["rows"], "entries": g["entries"], "heading": g["heading"]}          # the whole text lines
            bottom = {p: max(e["bottom"] for e in lines[p]) for p in ("title", "selection", "entries")}
            top = {p: min(e["y"] for e in lines[p]) for p in ("title", "selection", "heading")}
            assert top["selection"] - bottom["title"] == pytest.approx(3 * PT, abs=2)
            assert top["heading"] - bottom["selection"] == pytest.approx(6 * PT, abs=2)
            assert min(f["cell"] for f in g["frames"]) - bottom["entries"] == pytest.approx(4 * PT, abs=2)
            assert g["block"]["h"] == pytest.approx(r["height"], abs=2)
            share = (max(f["bottom"] for f in g["frames"]) - min(f["top"] for f in g["frames"])) \
                / (g["grid"]["bottom"] - g["grid"]["top"])
            assert share == pytest.approx(r["share"], abs=0.02)
            assert share >= 0.54 or "plot" in r["warnings"], share
            fonts = {e["role"]: e["fontsize"] for e in r["elements"]}
            assert g["title"][0]["font"] == pytest.approx(fonts["title"] * PT, abs=0.1)
            assert g["entries"][0]["font"] == pytest.approx(fonts["legend"] * PT, abs=0.1)
            seen.append((fonts["title"], len(g["title"]), len({round(e["y"]) for e in g["entries"]})))
        assert seen[0] != seen[1], "the rule was not applied again in the narrow window"
        turned = [s["transform"] for s in g["symbols"]]
        assert "rotate(-45" in turned[3] and all("rotate(0" in t for t in turned[:3]), turned
    finally:
        ctx.close()


def _open(headless_session, page_model, tmp_path):
    from bokeh.io import save
    from bokeh.resources import INLINE
    from .test_headless_display import _open_browser_page
    p = tmp_path / "description.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="description")
    return _open_browser_page(headless_session, p)


@pytest.mark.browser_display
@LAYOUT
@_known
def test_t7_the_legends_markers_follow_the_size_slider(headless_session, tmp_path):
    """The size slider changes the markers of the legend as those of the cells, up to the height of a legend row."""
    page_model = _page({"legend": "shared", "size": "ms", "facetGrid": {"plot_height": 400}}, params=[{"name": "ms", "value": 6, "range": [2, 40]}],
                       widgets=[["slider", ["ms"], {"name": "ms"}]])
    ctx, page, errors = _open(headless_session, page_model, tmp_path)
    try:
        got = []
        for size in (6, 10, 40):
            page.evaluate("""v => { const s = Array.from(Bokeh.documents[0]._all_models.values()).find(m =>
                m.type === 'Slider' && m.title === 'ms'); s.value = v }""", size)
            page.wait_for_timeout(500)
            got.append(page.evaluate(PAGE_JS, [F.ENTRY])["symbols"][1]["w"])      # the square of the second group
        row = 9 * PT * LINE
        assert got[0] == pytest.approx(6, abs=1.6) and got[1] == pytest.approx(10, abs=1.6), got
        assert 10 < got[2] <= row + 2 and not errors, (got, errors)
    finally:
        ctx.close()


@pytest.mark.browser_display
@LAYOUT
@_known
def test_t7_a_legend_inside_a_cell_shows_its_symbols(headless_session, tmp_path):
    """The pixels of the legend in each cell hold the colour of every group (with a source without rows Bokeh wrote the
    texts and left the symbols out)."""
    import io
    image = pytest.importorskip("PIL.Image")
    import numpy as np
    page_model = _page({"legend": "all", "facetGrid": {"plot_height": 300}, "filter": "count < 0"})     # no point drawn
    ctx, page, errors = _open(headless_session, page_model, tmp_path)
    try:
        page.wait_for_timeout(500)
        boxes = page.evaluate("""([name]) => Array.from(Bokeh.documents[0]._all_models.values()).filter(m =>
            m.type === 'Figure' && (m.name ?? '').startsWith(name + '[')).map(m => { const v = Bokeh.index.find_one(m),
            e = v.el.getBoundingClientRect(), b = v.frame.bbox; return [e.x + b.x, e.y + b.y, b.width, b.height] })""",
                              [F.ENTRY])
        shot = np.asarray(image.open(io.BytesIO(page.screenshot(full_page=True))).convert("RGB")).astype(int)
        assert len(boxes) == 4 and not errors, errors
        for x, y, w, h in boxes:
            part = shot[int(y):int(y + h), int(x):int(x + w)]
            for colour in CATEGORY10[:5]:
                rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
                n = int((np.abs(part - rgb).max(axis=2) < 12).sum())
                assert n > 20, (colour, n)
    finally:
        ctx.close()


@pytest.mark.browser_display
@LAYOUT
@_known
def test_t7_a_legend_inside_the_cells_does_not_change_the_ranges(headless_session, tmp_path):
    """The rows behind the legend's symbols have no position: the automatic ranges are those of a grid without legend."""
    ranges = []
    for legend in ("none", "all"):
        page_model = _page({"legend": legend, "error": "std", "sharex": False, "sharey": False, "facetGrid": {}})
        ctx, page, errors = _open(headless_session, page_model, tmp_path)
        try:
            page.wait_for_timeout(500)
            ranges.append(page.evaluate("""([name]) => Array.from(Bokeh.documents[0]._all_models.values()).filter(m =>
                m.type === 'Figure' && (m.name ?? '').startsWith(name + '[')).map(m =>
                [m.x_range.start, m.x_range.end, m.y_range.start, m.y_range.end])""", [F.ENTRY]))
            assert not errors, errors
        finally:
            ctx.close()
    assert len(ranges[0]) == 4 and ranges[0] == ranges[1], ranges
