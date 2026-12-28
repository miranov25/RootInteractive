"""PHASE_5_6 delivery 2: only the plots and histograms of the open tab are calculated, for all kinds of figures.

In plain words.
- The Architect's requirement of 2026-12-28: a page has many tabs with many figures, so nothing may be calculated for a tab that
  is not open: not when the page opens, not when a cut moves, and not for a tab that was open before.
- The page of this test has ordinary figures (points, a 1-d and a 2-d histogram, profiles, an alias, bars) and a facet grid, in
  tabs, and tabs inside a tab. The page counts itself which histogram and profile calculates.
- The tests, by number:
  - c1: Chromium: the page opens: only the open tab is calculated; a cut: only the open tab; a tab opened: only what it shows; a
    tab that was left does not calculate at the next cut;
  - c2: Chromium: the numbers and the axes of a tab do not depend on whether it was open during the cuts;
  - c3: the same for tabs inside a tab.
- Before the code, each test in KNOWN_WRONG fails with KnownDefect: ordinary figures were calculated once when the page opened.
Author: Claude10.RI, 2026-12-28.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import page_memory as P
from .test_headless_facet_grid_native_drawing import KnownDefect

LAZY = pytest.mark.feature("DISPLAY.lazy_tabs")
KNOWN_WRONG = {"test_c1_only_the_open_tab_is_calculated": "ordinary figures in closed tabs are calculated when the page opens",
               "test_c3_tabs_inside_a_tab": "ordinary figures in closed tabs are calculated when the page opens",
               "bars": "the grid does not draw a histogram yet"}


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=KNOWN_WRONG[f.__name__])(f)
    return f


def _rows(n=4000):
    r = np.random.default_rng(12)
    df = pd.DataFrame({"x": r.uniform(0, 10, n), "z": r.uniform(0, 1, n), "f": r.integers(0, 2, n), "g": r.integers(0, 3, n)})
    df["y"] = np.sin(df["x"]) + r.normal(0, .2, n)
    return df


def _hist(name, variables, nbins, ranges, **kw):
    return {"name": name, "variables": variables, "nbins": nbins, "range": ranges, **kw}


# tab: the histograms and profiles that it needs
TABS = {"points": set(), "one": {"h1"}, "two": {"h2"}, "profile": {"hp", "hp_1"}, "grid": {"hg", "hg_0"},
        "bars": {"hn", "hn_counts"}, "more": {"ha", "ha_1"}, "last": {"hb", "hb_1"}}
INNER = ("more", "last")


def _arrays(first="points", nested=False, bars=True):
    """bars False: without the histogram on the grid, which the code before does not draw."""
    histograms = [_hist("h1", ["x"], 20, [0, 10]), _hist("h2", ["x", "y"], [10, 8], [[0, 10], [-2, 2]]),
                  _hist("hp", ["x", "y"], [10, 8], [[0, 10], [-2, 2]], quantiles=[.5], unbinned_projections=True),
                  _hist("hg", ["y", "x", "f", "g"], [8, 10, 2, 3], [[-2, 2], [0, 10], [-.5, 1.5], [-.5, 2.5]],
                        statistics="dfdraw", unbinned_projections=True),
                  _hist("hn", ["y", "f", "g"], [12, 2, 3], [[-2, 2], [-.5, 1.5], [-.5, 2.5]]),
                  _hist("ha", ["x", "twice"], [10, 8], [[0, 10], [-4, 4]]), _hist("hb", ["z", "y"], [5, 8], [[0, 1], [-2, 2]])]
    figures = {"points": [["x"], ["y"], {}], "one": [["bin_center"], ["bin_count"], {"source": "h1"}],
               "two": [[("bin_bottom_0", "bin_top_0")], [("bin_bottom_1", "bin_top_1")], {"colorZvar": "bin_count", "source": "h2"}],
               "profile": [["bin_center_0"], ["mean", "quantile_0"], {"source": "hp_1", "errY": ["std/sqrt(entries)", "std/sqrt(entries)"]}],
               "grid": [["bin_center_1"], ["mean"], {"source": "hg_0", "facet_by": "f", "group_by": "g", "error": "sem",
                                                     "visualization_type": "scatter+line", "name": "grid"}],
               "bars": [["bin_center_0"], ["bin_count"], {"source": "hn", "facet_by": "f", "group_by": "g", "name": "bars"}],
               "more": [["bin_center_0"], ["mean"], {"source": "ha_1"}], "last": [["bin_center_0"], ["mean"], {"source": "hb_1"}]}
    if not bars:
        figures.pop("bars")
        histograms = [h for h in histograms if h["name"] != "hn"]
    order = [first] + [t for t in figures if t != first]
    layout = {t: [[order.index(t)]] for t in order}
    if nested:
        inside = {t: layout.pop(t) for t in INNER}
        layout["inside"] = inside
    return {"figures": [figures[t] for t in order] + [{"nPointRender": 300}], "histograms": histograms, "aliases": [("twice", "2 * y")],
            "widgets": [["range", ["z"]]], "widgetLayout": [[0]], "parameters": [], "layout": layout}


COUNT_JS = """() => { window.__calculated = []
  for (const m of Bokeh.documents[0]._all_models.values()) for (const k of ({HistoNdCDS: ['histogram', 'row_cells'], HistogramCDS: ['histogram', 'update'],
      HistoNdProfile: ['update', 'update_dfdraw']})[m.type] ?? []) {
    if (typeof m[k] !== 'function') continue
    const f = m[k].bind(m); m[k] = (...a) => { window.__calculated.push(m.name); return f(...a) } } }"""
AT_START_JS = """() => [...Bokeh.documents[0]._all_models.values()].filter(m => m.type === 'HistoNdProfile' ? !m._stale :
  m.type === 'HistoNdCDS' ? m._bin_indices != null || (m._row_cells?.size ?? 0) > 0 || m.data.bin_count != null :
  m.type === 'HistogramCDS' ? (m.data.bin_count?.length ?? 0) > 0 : false).map(m => m.name)"""
STATE_JS = """() => { const M = [...Bokeh.documents[0]._all_models.values()], out = {}
  for (const f of M.filter(m => m.type === 'Figure')) for (const r of f.renderers) {
    const s = r.data_source, of = s.type === 'HistogramOutline' ? s.source : s, columns = Object.values(r.glyph.attributes).map(v => v?.field).filter(v => typeof v === 'string')
    if (!of.watched) continue
    out[r.id] = [[f.x_range.start, f.x_range.end, f.y_range.start, f.y_range.end],
      ...columns.map(c => Array.from(s.get_column(c) ?? [], v => typeof v === 'number' && !Number.isFinite(v) ? null : v))] }
  return Object.keys(out).sort((a, b) => Number(a.slice(1)) - Number(b.slice(1))).map(k => out[k]) }"""


class Page:
    def __init__(self, session, tmp_path, name="page", **kw):
        from .test_headless_display import _open_browser_page
        err = F.build_error(_rows(), _arrays(**kw))
        self.bars = err is None
        if err is not None:
            assert "is not a histogram projection" in err[1], err
            if kw.get("first") == "bars":
                raise KnownDefect(err[1])
        path = F.write_html(F.from_array(_rows(), _arrays(**kw, bars=self.bars)), tmp_path / f"{name}.html")
        self.context, self.page, self.errors = _open_browser_page(session, path)
        P.wait(self.page)

    def at_start(self):
        return set(self.page.evaluate(AT_START_JS))

    def count(self):
        self.page.evaluate(COUNT_JS)

    def calculated(self):
        P.wait(self.page)
        return set(self.page.evaluate("() => window.__calculated.splice(0)"))

    def tab(self, title):
        self.page.locator(".bk-tab", has_text=title).last.click()
        P.wait(self.page)

    def cut(self, low, high):
        self.page.evaluate("""v => { [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'RangeSlider').value = v }""", [low, high])
        P.wait(self.page)

    def state(self):
        return self.page.evaluate(STATE_JS)

    def close(self):
        self.context.close()
        assert not self.errors, self.errors


@pytest.mark.browser_display
@LAZY
@_known
def test_c1_only_the_open_tab_is_calculated(headless_session, tmp_path):
    p = Page(headless_session, tmp_path)
    try:
        assert not (p.errors), p.errors
        seen = p.at_start()
        if seen:
            raise KnownDefect(f"calculated when the page opens, in closed tabs: {sorted(seen)}")
        p.count()
        p.cut(.2, .9)
        assert p.calculated() == set()
        opened = ["points"]
        for i, tab in enumerate(["one", "two", "profile", "grid", "bars", "more", "last", "points", "one"]):
            p.tab(tab)
            assert p.calculated() == TABS[tab], (tab, opened)
            opened.append(tab)
            p.cut(.1 + .01 * i, .8)                               # the tabs left before must not calculate
            assert p.calculated() == TABS[tab], (tab, opened)
    finally:
        p.close()


def _equal(a, b, what):
    assert len(a) == len(b) > 0, what
    for i, (x, y) in enumerate(zip(a, b)):
        assert len(x) == len(y), (what, i)
        for u, v in zip(x, y):
            u, v = (np.array([np.nan if t is None else t for t in w], dtype=object if any(isinstance(t, str) for t in w) else float) for w in (u, v))
            assert u.shape == v.shape and (np.allclose(u, v, rtol=1e-12, equal_nan=True) if u.dtype != object else (u == v).all()), (what, i)


@pytest.mark.browser_display
@LAZY
@pytest.mark.parametrize("tab", [pytest.param(t, marks=pytest.mark.xfail(strict=True, raises=KnownDefect, reason=KNOWN_WRONG[t]))
                                 if t in KNOWN_WRONG else t for t in ("one", "two", "profile", "grid", "bars", "more")])
def test_c2_cuts_with_the_tab_closed_or_open(headless_session, tmp_path, tab):
    """Opened after the cuts; opened, left, cut, opened again; open during the cuts: the same numbers and axes."""
    p = Page(headless_session, tmp_path)
    try:
        if tab == "bars" and not p.bars:
            raise KnownDefect("the grid does not draw a histogram yet")
        p.cut(.3, .7)
        p.tab(tab)
        late = p.state()
        p.tab("points")
        p.cut(0, 1)
        p.cut(.45, .5)
        p.cut(.3, .7)
        p.tab(tab)
        again = p.state()
        p.cut(.1, .2)
        other = p.state()
        p.cut(.3, .7)
        during = p.state()
    finally:
        p.close()
    _equal(late, again, "opened again after cuts")
    _equal(late, during, "open during the cuts")
    with pytest.raises(AssertionError):
        _equal(late, other, "another cut")
    fresh = Page(headless_session, tmp_path, "fresh", first=tab)
    try:
        fresh.cut(.3, .7)
        _equal(late, fresh.state(), "a page that opens with this tab")
    finally:
        fresh.close()


@pytest.mark.browser_display
@LAZY
@_known
def test_c3_tabs_inside_a_tab(headless_session, tmp_path):
    p = Page(headless_session, tmp_path, nested=True)
    try:
        if p.at_start():
            raise KnownDefect(f"calculated when the page opens, in closed tabs: {sorted(p.at_start())}")
        p.count()
        p.tab("inside")
        assert p.calculated() == TABS["more"]                     # the first of the inner tabs
        p.tab("last")
        assert p.calculated() == TABS["last"]
        p.cut(.2, .6)
        assert p.calculated() == TABS["last"]
        p.tab("points")
        p.cut(.1, .6)
        assert p.calculated() == set()
        p.tab("inside")
        assert p.calculated() == TABS["last"]
    finally:
        p.close()
