"""PHASE_5_6_1, first step (proposal v0.4, chapter 3): a page that opens in a saved state changes its controls before most tabs are
open, so the result must not depend on which tabs were opened before.

In plain words.
- n1: the number of drawn points (nPointRender) is changed while the figure's tab is closed, never opened before or opened before.
  After the tab is opened the figure shows the new number of points. Today: no point, or the old ones. The same for a figure
  without any selection, up and down again.
- n2: a number of bins below 1, or an empty field. The field does not accept it (its lowest value is 1), and a histogram that gets
  it from a program keeps its bins, without an error.
- n3: a selection that leaves no row, for a figure with a colour scale, in an open and in a closed tab. Today: an error, and the
  listeners after it are not called. After the selection is taken back, the figure is as before.
- Before the code, each test in KNOWN_WRONG fails with KnownDefect.
Found by Claude3.RI and GPT44.RI. Author: Claude10.RI, 2026-12-28.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .test_headless_facet_grid_native_drawing import KnownDefect

FEATURE = pytest.mark.feature("DISPLAY.downsampler")
KNOWN_WRONG = {"test_n1_number_of_points": "the plot is not told", "test_n2_number_of_bins": "0 bins are an error",
               "test_n3_colour_scale_without_rows": "Bokeh's colour scale uses the rows of the last drawing"}
ROWS = 2000


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=KNOWN_WRONG[f.__name__])(f)
    return f


def _page(session, tmp_path, selection=True, colour=False):
    """Two tabs: two histograms with a parameter as number of bins, and a scatter figure with nPointRender as parameter."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.resources import INLINE
    from .test_headless_display import _open_browser_page
    r = np.random.default_rng(1)
    df = pd.DataFrame({c: r.random(ROWS) for c in "xyzc"})
    figures = [[["bin_center"], ["bin_count"], {"source": "h1", "name": "H1"}],
               [["bin_center_0"], ["bin_center_1"], {"source": "h2", "name": "H2", "colorZvar": "bin_count"}],
               [["x"], ["y"], {"name": "S", "visualization_type": "scatter", **({"colorZvar": "varZ"} if colour else {})}]]
    widgets = [["spinner", ["nR"], {"name": "nR"}], ["spinner", ["nB"], {"name": "nB"}], ["spinner", ["shift"], {"name": "shift"}]]
    if selection:
        widgets.append(["range", ["z"], {"name": "z"}])
    parameters = [{"name": "nR", "value": 1000}, {"name": "nB", "value": 10}, {"name": "shift", "value": 0},
                  {"name": "varZ", "value": "c", "options": ["c", "z"]}]
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        page = sa.bokehDrawSA.fromArray(
            df, None, figures, widgets, layout={"histograms": [["H1", "H2"]], "scatter": [["S"]]}, widgetLayout=[list(range(len(widgets)))],
            histogramArray=[{"name": "h1", "variables": ["x"], "nbins": "nB", "range": [0, 1]},
                            {"name": "h2", "variables": ["x", "y"], "nbins": ["nB", 5], "range": [[0, 1], [0, 1]]}],
            parameterArray=parameters, nPointRender="nR").pAll
    finally:
        sa.show = show
    path = tmp_path / "page.html"
    save(page, filename=str(path), resources=INLINE, title="page")
    return df, _open_browser_page(session, path)


MODEL = "const M = [...Bokeh.documents[0]._all_models.values()], field = n => M.find(m => m.type === 'Spinner' && m.title === n);"
DRAWN = """() => { const out = []
  const walk = v => { if (v.model?.type === 'GlyphRenderer' && v.model.glyph.type === 'Scatter' && v.model.glyph.x.field === 'x')
      out.push([Array.from(v.glyph._x ?? []), Array.from(v.glyph._y ?? [])])
    for (const c of [...(v.child_views ?? []), ...(v.renderer_views?.values() ?? [])]) walk(c) }
  for (const k of Object.keys(Bokeh.index)) walk(Bokeh.index[k])
  return out[0] }"""


class _Actions:
    def __init__(self, page):
        self.page = page

    def set(self, name, value):
        self.page.evaluate(f"([n, v]) => {{ {MODEL} field(n).value = v }}", [name, value])
        self.page.wait_for_timeout(400)

    def tab(self, i):
        self.page.locator(".bk-tab").nth(i).click()
        self.page.wait_for_timeout(500)

    def cut(self, low, high):
        self.page.evaluate(f"([a, b]) => {{ {MODEL} const s = M.find(m => m.type === 'RangeSlider'); s.start = Math.min(s.start, a); s.value = [a, b] }}",
                           [low, high])
        self.page.wait_for_timeout(500)

    def points(self):
        """The points in the glyph itself, as they are painted."""
        x, y = self.page.evaluate(DRAWN)
        assert len(x) == len(y)
        return set(zip(x, y))


def _number_of_points(session, tmp_path, before, selection):
    """[(wanted number, drawn points, right number, all of them selected rows)] while nPointRender goes 300, 5000, 300, 20."""
    df, (ctx, page, errors) = _page(session, tmp_path, selection)
    try:
        do = _Actions(page)
        if before != "never opened":
            do.tab(1)
        if before == "opened before":
            do.tab(0)
        if selection:
            do.cut(.2, .9)
        rows = df[(df.z >= .2) & (df.z <= .9)] if selection else df
        rows = set(zip(rows.x, rows.y))
        got = []
        for n in (300, 5000, 300, 20):
            do.set("nR", n)
            if before != "open":
                do.tab(1)
            points = do.points()
            got.append((n, len(points), min(n, len(rows)), points <= rows))
            if before != "open":
                do.tab(0)
        assert not errors, errors
        return got
    finally:
        ctx.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("before,selection", [("never opened", True), ("opened before", True), ("never opened", False),
                                              ("opened before", False), ("open", False)])
def test_n1_number_of_points(headless_session, tmp_path, before, selection):
    got = _number_of_points(headless_session, tmp_path, before, selection)
    if any(a != b for _, a, b, _ in got):
        raise KnownDefect(str(got))
    assert all(inside for *_, inside in got), got


@pytest.mark.browser_display
@FEATURE
def test_n1_number_of_points_in_the_open_tab(headless_session, tmp_path):
    """Right already before: the control case."""
    got = _number_of_points(headless_session, tmp_path, "open", True)
    assert all(a == b and inside for _, a, b, inside in got), got


@pytest.mark.browser_display
@FEATURE
@_known
def test_n2_number_of_bins(headless_session, tmp_path):
    df, (ctx, page, errors) = _page(headless_session, tmp_path)
    try:
        do = _Actions(page)

        def bins():
            return page.evaluate(f"() => {{ {MODEL} return ['h1', 'h2'].map(n => Array.from(M.find(m => m.name === n && "
                                 "m.type.startsWith('Histo')).get_column('bin_count'))) }")

        def right(n):
            one, two = bins()
            want = np.histogram(df.x, bins=n, range=(0, 1))[0], np.histogram2d(df.x, df.y, bins=[n, 5], range=[[0, 1], [0, 1]])[0]
            return np.array_equal(one, want[0]) and np.array_equal(two, want[1].ravel(order="F"))
        assert right(10)
        lowest = page.evaluate(f"() => {{ {MODEL} return ['nB', 'nR', 'shift'].map(n => field(n).low) }}")
        for value in (-3, 0, None):                                # from a program: the bins stay, and no error
            do.set("nB", value)
            if errors:
                raise KnownDefect(f"{value} bins: {errors[0][:90]}")
            assert right(10), value
        do.set("nB", 20)
        assert right(20)
        entry = page.locator(".bk-input-group").filter(has=page.get_by_text("nB", exact=True)).locator("input")
        entry.fill("-3")                                                                           # typed: the last number comes back
        entry.press("Enter")
        page.wait_for_timeout(500)
        assert page.evaluate(f"() => {{ {MODEL} return field('nB').value }}") == 20 and right(20) and not errors, errors
        assert lowest == [1, None, None], lowest                   # only the number of bins has a limit
    finally:
        ctx.close()


@pytest.mark.browser_display
@FEATURE
@_known
@pytest.mark.parametrize("where", ["open", "closed"])
def test_n3_colour_scale_without_rows(headless_session, tmp_path, where):
    df, (ctx, page, errors) = _page(headless_session, tmp_path, colour=True)
    try:
        do = _Actions(page)
        do.tab(1)
        first = do.points()
        assert len(first) == 1000 and not errors, errors
        if where == "closed":
            do.tab(0)
        do.cut(-9., -8.)
        do.tab(1)
        empty = do.points()
        if errors:
            raise KnownDefect(errors[0][:200])
        assert empty == set()
        do.cut(.2, .9)
        some = do.points()
        rows = df[(df.z >= .2) & (df.z <= .9)]
        assert len(some) == 1000 and some <= set(zip(rows.x, rows.y))
        do.cut(-9., 1.)
        assert do.points() == first and not errors, errors
    finally:
        ctx.close()
