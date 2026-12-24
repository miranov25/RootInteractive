"""PHASE_5_6 group C, fourth part: the figures and the controls of a page on one screen.

In plain words.
- Until now a page was as high as its figures: with many rows of cells the controls stood far below the window. A page
  that asks for it with page_layout="window" is fitted to the window (the design: "Figures and controls on one screen",
  v0.3, approved on 2026-12-24; the Architect's decisions of the same day):
  - the space is optimised first: about 4 px between plots with common axes, one toolbar for the grid, row headings
    beside the plots, and the plots become lower, down to 40 px (a style value);
  - only as a last resort a tab of figures scrolls, each tab for itself; the controls never scroll.
- The tests:
  - u1: the options, their order (tab, page, style, default) and the refusal of wrong ones by name;
  - u2: a page without page_layout is built as before;
  - u3: the rule for the numbers of an axis, against a copy of it in Python;
  - u4: the height of a grid, against a calculation in Python, with subplot_spacing and figure_margins;
  - u5: Chromium, 6 x 4 and 10 x 4 cells, two windows: equal plots, the small gap, the first and the last control
    visible, scrolling only where the plots would be lower than 40 px; a change of the window changes neither the
    points nor the selection, and no statistics are computed again;
  - u6: Chromium, several tabs: equal height, so the controls do not move; one tab scrolls and the others do not; a long
    text scrolls in its own tab; "never"; a tab of controls never scrolls;
  - u7: Chromium: controls that need more than half of the window make the page longer, with a message;
  - u8: Chromium: subplot_spacing and figure_margins give dfdraw's distances;
  - u9: Chromium: the numbers that are really drawn do not touch each other and are not cut off (own ranges,
    logarithmic axes, long numbers, an incomplete last row);
  - u10: Chromium: legends inside low plots become smaller, and one legend above the cells replaces them where they do
    not fit;
  - u11: a list control is as high as its entries, at most 12 lines.
Author: Claude10.RI, 2026-12-24.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import _table
from .test_headless_facet_grid_native_drawing import GRID, KnownDefect, _arrays, _node, _python

LAYOUT = pytest.mark.feature("DISPLAY.page_layout")
# the tests that fail with KnownDefect before the code (strict expected failures); the code commit empties it
KNOWN_WRONG = {
    "test_u1_tab_before_page_before_style_before_default": "a page fitted to the window",
    "test_u1_wrong_options_are_refused_by_name": "a page fitted to the window",
    "test_u2_a_page_that_does_not_ask_is_built_as_before": "a page fitted to the window",
    "test_u11_a_list_is_as_high_as_its_entries_at_most_12_lines": "a page fitted to the window",
    "test_u3_the_numbers_that_are_written": "a page fitted to the window",
    "test_u4_the_height_of_a_grid": "a page fitted to the window",
    "test_u5_plots_and_controls_on_one_screen": "a page fitted to the window",
    "test_u6_each_tab_scrolls_for_itself_and_the_controls_stay": "a page fitted to the window",
    "test_u7_high_controls_make_the_page_longer_and_do_not_scroll": "a page fitted to the window",
    "test_u8_dfdraws_distances_and_margins": "a page fitted to the window",
    "test_u9_the_drawn_numbers_do_not_touch": "a page fitted to the window",
    "test_u10_legends_inside_low_plots": "a page fitted to the window",
}
KEYS = ("scroll", "min_plot_height", "max_plot_height")


def _known(f):
    """The strict expected failure of a test of KNOWN_WRONG: it may fail only with KnownDefect."""
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"NOT YET BUILT (PHASE_5_6 group C): {KNOWN_WRONG[f.__name__]}")(f)
    return f


def _built_in():
    """The page layout exists; before the code commit every test that needs it stops here."""
    from RootInteractive.InteractiveDrawing.bokeh import bokehTools
    if not hasattr(bokehTools, "pageFit"):
        raise KnownDefect("bokehTools has no pageFit: the page layout is not built yet")
    return bokehTools


# ========================================================================= the pages
def _wide(n=30000):
    """A table for grids of any size: x, y, three codes, and columns for controls."""
    r = np.random.default_rng(5)
    d = pd.DataFrame({"x": r.uniform(0, 150000, n), "u": 10 ** r.uniform(0, 4, n), "a": r.uniform(0, 1, n)})
    for name in ("f", "c", "g"):
        d[name] = r.integers(0, {"f": 12, "c": 10, "g": 4}[name], n).astype(np.int32)
    for k in range(8):
        d[f"k{k}"] = r.uniform(0, 1, n)
    d["y"] = 100 + 5 * d.g + r.normal(0, 3, n)
    d["w"] = 10 ** (d.g / 2 + r.normal(0, .1, n))
    d["many"] = r.integers(0, 20, n).astype(np.int32)
    d["few"] = r.integers(0, 3, n).astype(np.int32)
    return d


def _page(rows=6, cols=4, entry=None, page_layout="window", tab=None, tabs=None, figures=(), widgets=None,
          widgetLayout=None, one_facet=False, x="x", y="y", **page):
    """A page with one native grid of rows x cols cells (one_facet: `rows` cells of one variable), by fromArray."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    df = _wide()
    df = df[(df.f < rows) & (df.c < cols)]
    names = [y, x, "f"] + ([] if one_facet else ["c"]) + ["g"]
    ends = {"f": rows, "c": cols, "g": 4}
    h = {"name": "h", "variables": names, "nbins": [8, 6] + [ends[v] for v in names[2:]], "unbinned_projections": True,
         "statistics": "dfdraw", "range": [[float(df[v].min()), float(df[v].max()) * 1.001] for v in (y, x)]
         + [[-.5, ends[v] - .5] for v in names[2:]]}
    e = {"source": "h_0", "name": "P", "facet_by": "f" if one_facet else ["f", "c"], "group_by": "g",
         "visualization_type": "scatter+line", "error": "sem", "title": "a title", **(entry or {})}
    widgets = widgets if widgets is not None else [["range", [f"k{k}"]] for k in range(6)]
    if page_layout is not None:
        page["page_layout"] = page_layout
    before, sa.show = sa.show, lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(
            df, None, [[["bin_center_1"], ["mean"], e], *figures], widgets,
            layout={"Grid": [["P"]] + ([tab] if tab else []), **(tabs or {})},
            widgetLayout=widgetLayout or {"First": [[0, 1, 2], [3, 4]], "Second": [[5]]}, histogramArray=[h],
            parameterArray=[], **page)
    finally:
        sa.show = before


def _of(page, kind):
    return [m for m in page.pAll.references() if type(m).__name__ == kind]


DIV = ["div", {"text": "<br>".join(f"line {i}" for i in range(150)), "name": "text"}]


# ========================================================================= u1, u2, u11: options
@_python
@LAYOUT
@_known
def test_u1_tab_before_page_before_style_before_default():
    B = _built_in()
    from RootInteractive.InteractiveDrawing.bokeh.styleTable import STYLE_DEFAULTS
    default = {k: STYLE_DEFAULTS[f"page.{k}"] for k in KEYS}
    assert default == {"scroll": "auto", "min_plot_height": 40, "max_plot_height": 333}
    layout = {"One": [[0], {"min_plot_height": 70, "plot_height": 100}], "Two": [[1]], "Three": {"facetGrid": {}, "scroll": "never"}}
    page = {"layout": layout, "page_layout": {"max_plot_height": 200, "scroll": "auto"}, "style": {"page.min_plot_height": 50}}
    assert B.pageFit(page) == [{"scroll": "auto", "min_plot_height": 70, "max_plot_height": 200},
                               {"scroll": "auto", "min_plot_height": 50, "max_plot_height": 200},
                               {"scroll": "never", "min_plot_height": 50, "max_plot_height": 200}]
    assert B.pageFit({"layout": [[0], [1]], "page_layout": "window"}) == [default]
    assert B.pageFit({"layout": layout["Two"]}) is None
    assert _of(_page(tab={"scroll": "never"}), "PageFit")[0].tabs == [{**default, "scroll": "never"}]


WRONG = {
    "name": ({"page_layout": "screen"}, "page_layout must be 'window'"),
    "key": ({"page_layout": {"scrolling": True}}, "page_layout must be 'window'"),
    "scroll": ({"page_layout": {"scroll": True}}, "page_layout scroll must be 'auto'"),
    "low": ({"page_layout": {"min_plot_height": 3}}, "page_layout min_plot_height must be a number >= 10"),
    "order": ({"page_layout": {"min_plot_height": 400}}, "min_plot_height 400 is larger than max_plot_height 333"),
    "tab": ({"tab": {"scroll": "yes"}}, "layout, tab 'Grid' scroll must be 'auto'"),
    "not asked": ({"page_layout": None, "tab": {"scroll": "never"}}, r"layout: \['scroll'\] are used only with"),
    "spacing": ({"entry": {"subplot_spacing": 0.1}}, "subplot_spacing must be None or"),
    "negative": ({"entry": {"subplot_spacing": [0.1, -0.1]}}, "subplot_spacing must be None or"),
    "margins": ({"entry": {"figure_margins": [0.9, 0.1, 0.9, 0.1]}}, "figure_margins must be None or"),
    "two values": ({"entry": {"subplot_spacing": [0, 0], "facetGrid": {"subplot_spacing": [0.1, 0.1]}}}, "are two values"),
    "style": ({"entry": {"style": {"page.scroll": "auto"}}}, r"the style key\(s\) \['page.scroll'\] are not used"),
}


@_python
@LAYOUT
@_known
@pytest.mark.parametrize("case", list(WRONG))
def test_u1_wrong_options_are_refused_by_name(case):
    _built_in()
    given, message = WRONG[case]
    with pytest.raises(ValueError, match=message):
        _page(**given)


@_python
@LAYOUT
@_known
def test_u2_a_page_that_does_not_ask_is_built_as_before():
    """No model of the page layout, the older root, the older height of a list; and a page that asks has them."""
    _built_in()
    kw = {"widgets": [["multiSelect", ["many"]], ["multiSelect", ["few"]]], "widgetLayout": [[0, 1]], "entry": {"title": None}}
    old, new = _page(page_layout=None, **kw), _page(**kw)
    assert type(old.pAll).__name__ == "GridPlot" and type(new.pAll).__name__ == "PageFit"
    for kind in ("PageFit", "FitGrid", "GridLabels"):
        assert not _of(old, kind) and _of(new, kind), kind
    assert [m.size for m in _of(old, "MultiSelect")] == [4, 4]
    cells = [f for f in _of(old, "figure") if (f.name or "").startswith("P[")]
    assert len(cells) == 24 and all(f.min_border_left == 60 and f.min_border_bottom == 40 for f in cells)


@_python
@LAYOUT
@_known
def test_u11_a_list_is_as_high_as_its_entries_at_most_12_lines():
    _built_in()
    lists = [["multiSelect", ["many"]], ["multiSelect", ["few"]], ["multiSelect", ["g"], {"size": 7}]]
    page = _page(widgets=lists, widgetLayout=[[0, 1, 2]])
    assert {m.title: m.size for m in _of(page, "MultiSelect")} == {"many": 12, "few": 3, "g": 7}


# ========================================================================= u3, u4: the two calculations
def _oracle_numbers(boxes, size, distance):
    """Which numbers are written: of those completely inside the cell, every k-th with the smallest k for which two
    neighbours are at least `distance` apart; else the first."""
    inside = [i for i, (lo, hi) in enumerate(boxes) if lo >= 0 and hi <= size]
    for k in range(1, len(inside)):
        kept = inside[::k]
        if all(max(boxes[a][0], boxes[b][0]) - min(boxes[a][1], boxes[b][1]) >= distance for a, b in zip(kept, kept[1:])):
            return kept
    return inside[:1]


NUMBERS_JS = r"""async (cases) => { const C = window.Bokeh.Models.get ? window.Bokeh.Models.get('GridLabels') : window.Bokeh.Models('GridLabels');
  return cases.map(([boxes, size, vertical, distance]) => {
    const plot = {properties: {outer_height: {is_unset: false, get_value: () => size}, outer_width: {is_unset: false, get_value: () => size}}};
    const all = new Set(boxes.map((_, i) => i)); all.unset = i => all.delete(i);
    const filter = C.prototype.filter;
    const b = boxes.map(([lo, hi]) => vertical ? {top: lo, bottom: hi, left: 0, right: 9} : {left: lo, right: hi, top: 0, bottom: 9});
    return [...filter.call({plot, vertical, min_distance: distance}, all, b, null)].sort((x, y) => x - y) }) }"""


@_node()
@LAYOUT
@_known
def test_u3_the_numbers_that_are_written(node_session, tmp_path):
    """Random numbers on X and Y axes (a Y axis is counted from the bottom, so its boxes come from the bottom up)."""
    _built_in()
    rnd = random.Random(3)
    cases = []
    for n in range(300):
        size, count, vertical = rnd.randint(20, 400), rnd.randint(1, 12), n % 2 == 1
        text = rnd.uniform(8, 70)
        at = sorted((rnd.uniform(-10, size + 10) for _ in range(count)), reverse=vertical)
        if n % 3:                                                                          # evenly spaced, as ticks are
            step = (size + 20) / count
            at = [-5 + i * step for i in range(count)][::-1 if vertical else 1]
        cases.append([[[a - text / 2, a + text / 2] for a in at], size, vertical, 3])
    page = F.write_json(_page(2, 2), tmp_path / "page.json")
    F.node_open(node_session, page)
    got = F.node_eval(node_session, NUMBERS_JS, cases)
    want = [_oracle_numbers([tuple(b) for b in c[0]], c[1], c[3]) for c in cases]
    assert [list(g) for g in got] == want
    assert len({len(w) for w in want}) > 4, "the cases are all alike"


def _oracle_heights(borders, texts, space, top, bottom, plot):
    """The height of a grid without a description, and the empty room above and below, by solving
    H = max(top border, (1 - top) H) + block + max(bottom border and texts, bottom H) with repeated insertion."""
    block = len(borders) * plot
    for (_, b), (t, _) in zip(borders, borders[1:]):
        block += max(b + t, space * plot)
    first, last = borders[0][0], borders[-1][1] + texts
    a, b = 1 - (1 if top is None else top), bottom or 0
    height = 0.0
    for _ in range(2000):
        height = max(first, a * height) + block + max(last, b * height)
    return height, max(0, a * height - first), max(0, b * height - last)


HEIGHTS_JS = r"""async (cases) => { const C = window.Bokeh.Models.get ? window.Bokeh.Models.get('FitGrid') : window.Bokeh.Models('FitGrid');
  return cases.map(([borders, texts_height, row_space, margin_top, margin_bottom, plot]) => {
    const g = new C({borders, texts_height, row_space, margin_top, margin_bottom}), h = g.heights(plot, 1000);
    return [h.total, h.above, h.below] }) }"""


@_node()
@LAYOUT
@_known
def test_u4_the_height_of_a_grid(node_session, tmp_path):
    _built_in()
    rnd = random.Random(4)
    cases = []
    for n in range(200):
        borders = [[rnd.choice([0, 2, 8, 27]), rnd.choice([0, 2, 28, 51])] for _ in range(rnd.randint(1, 10))]
        margins = [None, None] if n % 2 else [rnd.uniform(.7, 1), rnd.uniform(0, .3)]
        cases.append([borders, rnd.uniform(0, 80), rnd.choice([0, .05, .3]), *margins, rnd.uniform(20, 300)])
    F.node_open(node_session, F.write_json(_page(2, 2), tmp_path / "page.json"))
    for case, got in zip(cases, F.node_eval(node_session, HEIGHTS_JS, cases)):
        assert got == pytest.approx(_oracle_heights(*case[:5], case[5]), abs=1e-6), case


# ========================================================================= the page in Chromium
STATE_JS = r"""() => {
  const models = [...Bokeh.documents[0]._all_models.values()], find = m => Bokeh.index.find_one(m);
  const page = models.find(m => m.type === 'PageFit'), view = find(page), [figs, ctls] = view.child_views;
  const rect = v => { const r = v.el.getBoundingClientRect(); return {top: r.top, bottom: r.bottom, left: r.left, right: r.right} };
  const seen = v => v.el.checkVisibility({checkVisibilityCSS: true});
  const cells = {};
  for (const m of models) {
    if (m.type !== 'Figure' || !/\[/.test(m.name ?? '')) continue;
    const v = find(m); if (!v || !seen(v)) continue;
    const e = v.el.getBoundingClientRect(), b = v.frame.bbox;
    cells[m.name] = {x: e.x + b.x, y: e.y + b.y, w: b.width, h: b.height, cell: rect(v)};
  }
  const kinds = /Slider$|Select$|Spinner$/, controls = models.filter(m => kinds.test(m.type)).map(find).filter(v => v && seen(v)).map(rect);
  const scrolling = root => { const out = []; const walk = v => { const s = getComputedStyle(v.el);
    if (/auto|scroll/.test(s.overflowY) && v.el.scrollHeight > v.el.clientHeight + 1) out.push(v.model.type);
    for (const c of v.child_views ?? []) walk(c) }; walk(root); return out };
  const panel = figs.child_views?.[figs.model.active] ?? figs;
  const grid = models.filter(m => m.type === 'FitGrid').map(find).find(v => v && seen(v));
  return {fit: view.last_fit, cells, controls, controls_scroll: scrolling(ctls), figures: rect(figs), area: rect(ctls),
          grid: grid ? rect(grid) : null, panel: {client: panel.el.clientHeight, scroll: panel.el.scrollHeight, top: panel.el.scrollTop},
          panels: (figs.child_views ?? []).map(v => getComputedStyle(v.el).overflowY),
          page: document.documentElement.scrollHeight, window: innerHeight} }"""
POINTS_JS = r"""() => { const out = {}; const ms = [...Bokeh.documents[0]._all_models.values()];
  for (const m of ms) if (m.type === 'GlyphRenderer' && /\/markers$/.test(m.name ?? '')) {
    const s = m.data_source; out[m.name] = [m.glyph.x, m.glyph.y].map(c => [...(s.get_column(c.field) ?? [])]) }
  const main = ms.filter(m => m.type === 'RangeFilter').map(m => m.range);
  return JSON.stringify([out, main]) }"""
COUNT_JS = r"""() => { window.__computed = 0;
  for (const m of Bokeh.documents[0]._all_models.values()) if (m.type === 'HistoNdProfile') {
    const update = m.update.bind(m); m.update = (...a) => { window.__computed++; return update(...a) } } }"""
OPEN_TAB_JS = r"""(title) => { for (const m of Bokeh.documents[0]._all_models.values())
  if (m.type === 'LazyTabs' && m.tabs.some(t => t.title === title)) m.active = m.tabs.findIndex(t => t.title === title) }"""


class _Browser:
    """A page open in Chromium; `state` after its sizes have settled."""

    def __init__(self, session, page, tmp_path, size, script=None):
        from bokeh.io import save
        from bokeh.resources import INLINE
        from .test_headless_display import _open_browser_page
        p = tmp_path / "page.html"
        save(page.pAll, filename=str(p), resources=INLINE, title="page")
        self.ctx, self.page, self.errors = _open_browser_page(session, p)
        self.messages = []
        self.page.on("console", lambda m: self.messages.append(m.text))
        if script:
            self.page.evaluate(script)
        self.state(size)

    def state(self, size=None, tab=None):
        if size is not None:
            self.page.set_viewport_size({"width": size[0], "height": size[1]})
        if tab is not None:
            self.page.evaluate(OPEN_TAB_JS, tab)
        self.page.wait_for_timeout(700)
        assert not self.errors, self.errors
        return self.page.evaluate(STATE_JS)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.ctx.close()


def _gaps(s):
    """(the largest and smallest height, width; the distances between rows and between columns) of the plots of P."""
    c = {tuple(map(int, k[2:-1].split(","))): v for k, v in s["cells"].items() if k.startswith("P[")}
    v = [c[(r + 1, k)]["y"] - c[(r, k)]["y"] - c[(r, k)]["h"] for r, k in c if (r + 1, k) in c]
    h = [c[(r, k + 1)]["x"] - c[(r, k)]["x"] - c[(r, k)]["w"] for r, k in c if (r, k + 1) in c]
    heights, widths = [f["h"] for f in c.values()], [f["w"] for f in c.values()]
    return heights, widths, v, h


def _controls_on_screen(s):
    return s["controls"] and min(c["top"] for c in s["controls"]) >= s["figures"]["bottom"] - 1 \
        and max(c["bottom"] for c in s["controls"]) <= s["window"]


SIZES = [(1440, 900), (1280, 720)]


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("rows", [1, 6, 10])
def test_u5_plots_and_controls_on_one_screen(headless_session, tmp_path, rows):
    _built_in()
    with _Browser(headless_session, _page(rows, 4), tmp_path, SIZES[0], COUNT_JS) as b:
        before, computed, first = b.page.evaluate(POINTS_JS), b.page.evaluate("window.__computed"), None
        for size in SIZES + [(1280, 800)] + SIZES[:1]:                     # the third: only the height changes
            s = b.state(size)
            heights, widths, v, h = _gaps(s)
            assert len(heights) == rows * 4
            assert max(heights) - min(heights) <= 1 and max(widths) - min(widths) <= 1, (heights, widths)
            assert all(3 <= g <= 6 for g in v + h), (v, h)                     # "about 4 px"
            assert 40 <= min(heights) and max(heights) <= 333
            assert _controls_on_screen(s) and s["controls_scroll"] == [] and s["page"] <= size[1]
            fits = s["panel"]["scroll"] <= s["panel"]["client"] + 1
            assert fits != s["fit"]["scrolls"]
            if s["fit"]["scrolls"]:
                assert max(heights) == 40, "scrolling is the last resort"
            elif max(heights) < 333:                                           # the space is used: one row more of px
                assert s["panel"]["client"] - s["panel"]["scroll"] <= 0
                assert s["figures"]["bottom"] - s["grid"]["bottom"] <= rows + 2
                assert size[1] - 12 <= s["area"]["bottom"] <= size[1]          # down to the end of this window
            first = first or s
        assert s["cells"] == first["cells"], "the first size again gives the same page"
        assert b.page.evaluate(POINTS_JS) == before and b.page.evaluate("window.__computed") == computed
        # the two checks are sensitive: a cut changes both
        b.page.evaluate("""() => { const s = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider');
            s.value = [0.2, 0.6] }""")
        b.state()
        assert b.page.evaluate(POINTS_JS) != before and b.page.evaluate("window.__computed") > computed


@pytest.mark.browser_display
@LAYOUT
@_known
def test_u6_each_tab_scrolls_for_itself_and_the_controls_stay(headless_session, tmp_path):
    """Tabs: a grid of 10 rows, ordinary figures, a long text, a second grid with "never". In a low window the first
    tab scrolls, the others do not; all have the same height, so the controls do not move."""
    _built_in()
    figures = [[["x"], ["y"], {"name": "s1"}], [["a"], ["y"], {"name": "s2"}], [["x"], ["a"], {"name": "s3"}], DIV,
               [["bin_center_1"], ["mean"], {"source": "h_0", "name": "Q", "facet_by": ["f", "c"], "group_by": "g",
                                             "visualization_type": "line"}]]
    tabs = {"Figures": [["s1", "s2"], ["s3"]], "Text": [["text"]], "Never": [["Q"], {"scroll": "never"}]}
    with _Browser(headless_session, _page(10, 4, figures=figures, tabs=tabs), tmp_path, (1280, 640)) as b:
        seen = {t: b.state(tab=t) for t in ("Grid", "Figures", "Text", "Never")}
        assert {t: s["fit"]["scrolls"] for t, s in seen.items()} == {"Grid": True, "Figures": False, "Text": True, "Never": False}
        for t, s in seen.items():
            assert s["area"]["top"] == seen["Grid"]["area"]["top"], t
            assert _controls_on_screen(s) and s["controls_scroll"] == [] and s["page"] <= 640, t
            over = s["panel"]["scroll"] - s["panel"]["client"]
            assert (over > 1) == s["fit"]["scrolls"], (t, over)
        assert all(f["h"] == 40 for k, f in seen["Grid"]["cells"].items() if k[0] == "P")
        assert all(f["h"] < 40 for k, f in seen["Never"]["cells"].items() if k[0] == "Q")
        # scrolling the first tab moves nothing else
        b.state(tab="Grid")
        b.page.evaluate("""() => { const p = [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'PageFit');
            Bokeh.index.find_one(p).child_views[0].child_views[0].el.scrollTop = 60 }""")
        s = b.state()
        assert s["panel"]["top"] == 60 and _controls_on_screen(s)
        assert b.state(tab="Text")["panel"]["top"] == 0 and b.state(tab="Grid")["panel"]["top"] == 60
        # another tab of controls: nothing moves
        after = b.state(tab="Second")
        assert after["cells"] == s["cells"] and after["area"]["top"] == s["area"]["top"]
        assert any("so it scrolls" in m for m in b.messages) and any('"scroll": "auto"' in m for m in b.messages)


@pytest.mark.browser_display
@LAYOUT
@_known
def test_u7_high_controls_make_the_page_longer_and_do_not_scroll(headless_session, tmp_path):
    _built_in()
    page = _page(3, 3, widgets=[["range", [f"k{k}"]] for k in range(8)] + [["range", ["a"]]],
                 widgetLayout={"All": [[k] for k in range(9)]})
    with _Browser(headless_session, page, tmp_path, (1280, 700)) as b:
        s = b.state()
        heights, *_ = _gaps(s)
        assert s["controls_scroll"] == [] and len(s["controls"]) == 9 and s["page"] > 700
        assert 349 <= s["figures"]["bottom"] - s["figures"]["top"] <= 351 and min(heights) >= 40
        assert any("several controls in one row" in m for m in b.messages), b.messages


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("page_layout", ["window", None])
def test_u8_dfdraws_distances_and_margins(headless_session, tmp_path, page_layout):
    """subplot_spacing [w, h]: the distance of two plots is w of a plot's width and h of its height. figure_margins: the
    plots stand between these parts of the grid's width (and height, on a fitted page). Too small values leave the
    room that the texts need."""
    _built_in()
    entry = {"subplot_spacing": [0.1, 0.2], "figure_margins": [0.2, 0.85, 0.75, 0.2]}
    from bokeh.io import save
    from bokeh.resources import INLINE
    from .test_headless_display import _open_browser_page
    for given, exact in ((entry, True), ({"subplot_spacing": [0, 0], "sharex": False, "sharey": False}, False)):
        p = tmp_path / "page.html"
        save(_page(3, 4, entry=given, page_layout=page_layout).pAll, filename=str(p), resources=INLINE, title="page")
        ctx, page, errors = _open_browser_page(headless_session, p)
        try:
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(700)
            js = STATE_JS if page_layout else STATE_JS.replace("m.type === 'PageFit'", "m.type === 'GridPlot'").replace(
                "[figs, ctls] = view.child_views", "[figs, ctls] = [view, view]").replace(
                "m.type === 'FitGrid'", "m.type === 'GridBox' && m.name === 'P'")
            s = page.evaluate(js)
            assert not errors, errors
        finally:
            ctx.close()
        heights, widths, v, h = _gaps(s)
        if not exact:
            assert min(v) >= 28 and min(h) >= 60                           # the numbers keep their room
            continue
        assert all(g == pytest.approx(0.1 * widths[0], abs=1.5) for g in h), (h, widths[0])
        assert all(g == pytest.approx(0.2 * heights[0], abs=1.5) for g in v), (v, heights[0])
        g, cells = s["grid"], s["cells"].values()
        width, height = g["right"] - g["left"], g["bottom"] - g["top"]
        assert (min(c["x"] for c in cells) - g["left"]) / width == pytest.approx(0.2, abs=0.003)
        assert (max(c["x"] + c["w"] for c in cells) - g["left"]) / width == pytest.approx(0.85, abs=0.003)
        if page_layout:
            assert 1 - (min(c["y"] for c in cells) - g["top"]) / height == pytest.approx(0.75, abs=0.005)
            assert (g["bottom"] - max(c["y"] + c["h"] for c in cells)) / height == pytest.approx(0.2, abs=0.005)


# every text that a canvas really draws: its box on the page
SPY_JS = r"""() => { window.__texts = []; const draw = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function (text, x, y, ...rest) {
    const m = this.measureText(text), t = this.getTransform(), r = devicePixelRatio || 1;
    const left = x - m.actualBoundingBoxLeft, right = x + m.actualBoundingBoxRight, top = y - m.actualBoundingBoxAscent, bottom = y + m.actualBoundingBoxDescent;
    const p = [[left, top], [right, top], [left, bottom], [right, bottom]].map(([a, b]) => [(t.a * a + t.c * b + t.e) / r, (t.b * a + t.d * b + t.f) / r]);
    window.__texts.push({canvas: this.canvas, text, x0: Math.min(...p.map(q => q[0])), x1: Math.max(...p.map(q => q[0])),
                         y0: Math.min(...p.map(q => q[1])), y1: Math.max(...p.map(q => q[1]))});
    return draw.call(this, text, x, y, ...rest) } }"""
DRAWN_JS = r"""async () => { const out = [];
  for (const m of Bokeh.documents[0]._all_models.values()) {
    if (m.type !== 'Figure' || !/^P\[/.test(m.name ?? '')) continue;
    const v = Bokeh.index.find_one(m), e = v.el.getBoundingClientRect(), f = v.frame.bbox;
    window.__texts = []; v._invalidate_all = true; v.paint()
    for (const t of window.__texts) out.push({cell: m.name, text: t.text, x0: e.x + t.x0, x1: e.x + t.x1, y0: e.y + t.y0, y1: e.y + t.y1,
      side: t.x1 <= f.x + 1 ? 'y' : t.y0 >= f.y + f.height - 1 ? 'x' : 'in', cut: t.x0 < -0.5 || t.y0 < -0.5 || t.x1 > e.width + 0.5 || t.y1 > e.height + 0.5});
  } return out }"""

NUMBERS = {
    "common axes, 10 rows": dict(rows=10, cols=4),
    "long numbers, 10 columns": dict(rows=3, cols=10),
    "own axes": dict(rows=5, cols=4, entry={"sharex": False, "sharey": False}),
    "logarithmic": dict(rows=6, cols=4, x="u", y="w", entry={"x_axis_type": "log", "y_axis_type": "log"}),
    "incomplete last row": dict(rows=11, cols=1, one_facet=True, entry={"ncols": 4}),
    "axis titles in the cells": dict(rows=4, cols=3, entry={"shared_xlabel": False, "shared_ylabel": False, "sharex": "col", "sharey": "row"}),
}


@pytest.mark.browser_display
@LAYOUT
@_known
@pytest.mark.parametrize("case", list(NUMBERS))
def test_u9_the_drawn_numbers_do_not_touch(headless_session, tmp_path, case):
    """The texts are taken from the canvas itself. Every row of cells has at least one Y number and every column one X
    number; no number is cut off by the edge of its cell; no two numbers of the page overlap."""
    _built_in()
    with _Browser(headless_session, _page(**NUMBERS[case]), tmp_path, SIZES[1], SPY_JS) as b:
        s = b.state()
        heights, widths, *_ = _gaps(s)
        assert max(heights) - min(heights) <= 1 and max(widths) - min(widths) <= 1, (heights, widths)
        texts = [t for t in b.page.evaluate(DRAWN_JS) if t["side"] != "in" and t["text"].strip()]
        assert not [t for t in texts if t["cut"]]
        rows, cols = {round(c["y"]) for c in s["cells"].values()}, {round(c["x"]) for c in s["cells"].values()}
        for side, n in (("y", len(rows)), ("x", len(cols))):
            assert len({t["cell"] for t in texts if t["side"] == side}) >= n, (side, n)
        for a, c in itertools.combinations(texts, 2):
            apart = max(a["x0"] - c["x1"], c["x0"] - a["x1"], a["y0"] - c["y1"], c["y0"] - a["y1"])
            exponent = a["cell"] == c["cell"] and apart > -2 and case == "logarithmic"      # 10 and its exponent
            assert apart >= 0 or exponent, (apart, a, c)


@pytest.mark.browser_display
@LAYOUT
@_known
def test_u10_legends_inside_low_plots(headless_session, tmp_path):
    """dfdraw's rule: a legend inside is at most half as high as its plot; its font gets smaller, down to 6 pt; else one
    legend stands above the cells. Back in a high window the legends are inside again."""
    _built_in()
    js = r"""() => { const ms = [...Bokeh.documents[0]._all_models.values()], g = ms.find(m => m.type === 'GridDescription');
      const l = ms.filter(m => m.type === 'Legend' && m.items.length === 4);
      return {inside: l.map(m => [m.visible, parseFloat(m.label_text_font_size), Bokeh.index.find_one(m)?.bbox?.height ?? null]), above: g.legends.length,
              drawn: Bokeh.index.find_one(g).markup_el.querySelectorAll('.ri-entry').length} }"""
    with _Browser(headless_session, _page(4, 3, entry={"legend": "all"}), tmp_path, (1440, 1000)) as b:
        seen = {}
        for name, size in (("high", (1440, 1000)), ("middle", (1440, 760)), ("low", (1440, 560)), ("high again", (1440, 1000))):
            s = b.state(size)
            plot, got = _gaps(s)[0][0], b.page.evaluate(js)
            assert len(got["inside"]) == 12
            font = next((f for f in (9, 8, 7, 6) if 4 * 1.25 * f * 4 / 3 <= plot / 2), None)          # 4 entries, pt
            assert {v for v, *_ in got["inside"]} == {font is not None}, (name, plot)
            assert (got["above"], got["drawn"]) == ((0, 0) if font else (1, 4)), (name, plot)
            if font:
                assert all(f == pytest.approx(font * 4 / 3, abs=.01) for _, f, _ in got["inside"]), (name, plot)
                assert all(h <= plot / 2 + 14 for *_, h in got["inside"]), (got["inside"][0], plot)   # and its margins
            seen[name] = font
        assert seen["high"] == 9 and seen["middle"] in (6, 7, 8) and seen["low"] is None and seen["high again"] == 9, seen
