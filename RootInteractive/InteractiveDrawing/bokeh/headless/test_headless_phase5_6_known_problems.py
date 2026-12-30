"""PHASE_5_6, the known problems that must be closed before the merge (registered in the review summaries of 2026-12-25 to 28).

In plain words.
- k1: a box selection with the mouse over the markers of a grid was an error of the page; now the points inside the box are selected,
  and only these (registered as P2).
- k2: a column with the same name as a table or a histogram was taken as the table: the column was not sent and the page stayed empty
  (registered as P9 and P15). The numbers are compared with numpy and pandas.
- k3: the numbers in the headings of the facets are short, as in the present dfdraw (registered as P1).
Author: Claude10.RI, 2026-12-30.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .test_headless_facet_grid_native_drawing import KnownDefect

GRID = pytest.mark.feature("DISPLAY.nd_grid_drawing")
LAYOUT = pytest.mark.feature("DISPLAY.nd_grid_layout")
NAMES = pytest.mark.feature("DISPLAY.nd_grid_drawing")
KNOWN_WRONG = True                        # the code commit changes it to False


def _known(why):
    return pytest.mark.xfail(strict=True, raises=(KnownDefect, AssertionError), reason=why) if KNOWN_WRONG else pytest.mark.p1


# ------------------------------------------------------------------ k1: the box selection

VIEWS = """() => { const find = v => (v.model?.type === 'Figure' ? [v] : (typeof v.model?.active === 'number' ? [v.child_views[v.model.active]] : v.child_views ?? []).filter(x => x).flatMap(find))
    window.F = Object.values(Bokeh.index).flatMap(find) }"""
POINTS = """i => { const v = F[i], b = v.el.getBoundingClientRect(), out = []
    for (const r of v.model.renderers) { if (r.type !== 'GlyphRenderer' || !['Scatter', 'Circle'].includes(r.glyph.type) || !r.visible) continue
      const g = v.renderer_view(r).glyph, s = new Set(r.data_source.selected.indices)
      for (let k = 0; k < g.sx.length; k++) if (Number.isFinite(g.sx[k] + g.sy[k])) out.push([b.left + g.sx[k], b.top + g.sy[k], s.has(k) ? 1 : 0]) }
    return out }"""
# the drawn values of the selected markers of figure i, and those of the selected rows of the whole table
SELECTED = """i => F[i].model.renderers.filter(r => r.type === 'GlyphRenderer' && ['Scatter', 'Circle'].includes(r.glyph.type) && r.visible && r.data_source.type === 'DownsamplerCDS')
    .map(r => { const s = r.data_source, t = s.source, k = ['x', 'y'].map(a => r.glyph[a].field), of = (table, rows) => rows.map(j => k.map(c => Number(table.get_column(c)[j])))
      return {drawn: of(s, s.selected.indices), table: of(t, t.selected.indices), all: s.get_length() === t.get_length()} })"""


@pytest.mark.browser_display
@GRID
@_known("a box selection over markers is an error of the page")
def test_k1_a_box_selects_the_points_inside(headless_session, tmp_path):
    """The grid and the points of the monitor's page: a box with the mouse in one figure, then in another one, then after a cut."""
    from .dashboards import page_monitor
    from .test_headless_snapshots import Page
    page = Page(headless_session, page_monitor.standard_page(tmp_path / "page.html", 6000))
    g = page.page

    def box(i):
        """A box around the middle half of the points of figure i; the points as they are selected then."""
        p = np.array(page.js(POINTS, i))
        x, y = np.quantile(p[:, 0], [.3, .7]), np.quantile(p[:, 1], [.15, .85])
        x, y = np.round(x) + .5, np.round(y) + .5
        g.mouse.move(x[0], y[0]), g.mouse.down(), g.mouse.move(x[1], y[1], steps=4), g.mouse.up()
        g.wait_for_timeout(250)
        p = np.array(page.js(POINTS, i))
        inside = (p[:, 0] > x[0] + 5) & (p[:, 0] < x[1] - 5) & (p[:, 1] > y[0] + 5) & (p[:, 1] < y[1] - 5)
        outside = (p[:, 0] < x[0] - 5) | (p[:, 0] > x[1] + 5) | (p[:, 1] < y[0] - 5) | (p[:, 1] > y[1] + 5)
        assert inside.sum() >= 2 and outside.sum() >= 2, (i, inside.sum(), outside.sum())
        return p[inside, 2], p[outside, 2]
    for tab in (0, 2):
        page.js("i => T.open(i)", tab)
        page.js(VIEWS)
        for tool in g.locator("[title='Box Select']:visible").all():         # each grid has its own tools
            tool.click()
        n = page.js("() => F.length")
        for i in (0, n - 1):
            inside, outside = box(i)
            assert (inside == 1).all() and (outside == 0).all(), (tab, i, inside, outside)
            for t in page.js(SELECTED, i):                                      # the same rows are selected in the whole table
                assert t["table"] and set(map(tuple, t["drawn"])) <= set(map(tuple, t["table"])), (tab, i, t["table"][:3])
    page.js("i => T.open(i)", 0)
    page.js(VIEWS)
    page.set({"rate": {"value": [2, 38], "state": "on"}})
    inside, outside = box(0)
    assert (inside == 1).all() and (outside == 0).all()
    page.close()


# ------------------------------------------------------------------ k2: one name for a column and a table

def _page(out, df, figures, widgets, **more):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.io import save
    from bokeh.resources import INLINE
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, layout=[[0]], widgetLayout=[[0]], arrayCompression=None, **more)
        save(page.pAll, filename=str(out), resources=INLINE, title="names")
    except KeyError as e:
        raise KnownDefect(f"the page cannot be made: KeyError {e}")
    finally:
        sa.show = show


READ = """async ([k, cut]) => { const M = [...Bokeh.documents[0]._all_models.values()]
    if (cut != null) { M.find(m => m.type === 'RangeSlider').value = cut; await new Promise(done => setTimeout(done, 200)) }
    const r = M.find(m => m.type === 'GlyphRenderer'); return Array.from(r.data_source.get_column(k), Number) }"""


def _open(session, path):
    from .test_headless_display import _open_browser_page
    try:
        ctx, page, errors = _open_browser_page(session, path)
    except Exception as e:                    # the page never becomes ready: its data has an error
        raise KnownDefect(f"the page stays empty: {type(e).__name__}")
    page.wait_for_timeout(300)
    if errors:
        ctx.close()
        raise KnownDefect(f"the page has an error: {str(errors[0])[:200]}")
    return ctx, page, errors


@pytest.mark.browser_display
@NAMES
@_known("the column is taken as the histogram")
@pytest.mark.parametrize("what", ["the variable", "the weight", "the cut", "an expression", "names with a dot"])
def test_k2_a_histogram_has_the_name_of_a_column(headless_session, tmp_path, what):
    """The histogram "h" and the column "h": of h, weighted with h, cut with h, of an expression with h, drawn as h.bin_count. Counts as numpy, also after a cut."""
    r = np.random.default_rng(4)
    df = pd.DataFrame({k: r.normal(size=700) for k in ("h", "x")})
    variable, weight = {"the variable": "h", "an expression": "h*2+x", "names with a dot": "h"}.get(what, "x"), "h" if what == "the weight" else None
    histogram = {"name": "h", "variables": [variable], "nbins": 8, "range": [-3, 3], **({"weights": weight} if weight else {})}
    cut = "h" if what == "the cut" else "x"
    figure = [["h.bin_center"], ["h.bin_count"]] if what == "names with a dot" else [["bin_center"], ["bin_count"], {"source": "h"}]
    _page(tmp_path / "page.html", df, [figure], [["range", [cut]]], histogramArray=[histogram])
    ctx, page, errors = _open(headless_session, tmp_path / "page.html")
    for limits in (None, [-.5, 1.25]):
        got = page.evaluate(READ, ["bin_count", limits])
        rows = df if limits is None else df[df[cut].between(*limits)]
        want = np.histogram(rows.eval(variable), 8, (-3, 3), weights=None if weight is None else rows[weight])[0]
        np.testing.assert_allclose(got, want, atol=1e-9)
    assert not errors
    ctx.close()


@pytest.mark.browser_display
@NAMES
@_known("the key column is taken as the joined table")
def test_k2_a_joined_table_has_the_name_of_its_key(headless_session, tmp_path):
    """Tracks joined with the table "ev" by the column "ev": the drawn values of the event are those of pandas.merge."""
    r = np.random.default_rng(5)
    events, tracks = pd.DataFrame({"ev": np.arange(40), "z": r.normal(size=40)}), pd.DataFrame({"ev": r.integers(0, 40, 600), "pt": r.uniform(0, 5, 600)})
    _page(tmp_path / "page.html", tracks, [[["pt"], ["z"], {"source": "j", "visualization_type": "scatter"}]], [["range", ["pt"]]], nPointRender=-1,
          sourceArray=[{"name": "ev", "data": events}, {"name": "j", "left": None, "right": "ev", "left_on": ["ev"], "right_on": ["ev"], "how": "inner"}])
    ctx, page, errors = _open(headless_session, tmp_path / "page.html")
    pt, z = (np.array(page.evaluate(READ, [k, None])) for k in ("pt", "z"))
    both = tracks.merge(events, on="ev").sort_values("pt")
    order = np.argsort(pt)
    np.testing.assert_allclose(pt[order], both["pt"], atol=1e-12)
    np.testing.assert_allclose(z[order], both["z"], atol=1e-12)
    assert not errors
    ctx.close()


# ------------------------------------------------------------------ k3: the numbers of the headings

SHORT = _known("the headings have long numbers, 'auto' is refused")


@pytest.mark.headless_unit
@LAYOUT
@pytest.mark.parametrize("high,bins,given,want", [
    (50, 4, {}, ["0, 12.5)", "12.5, 25)", "25, 37.5)", "37.5, 50]"]), pytest.param(50, 6, {}, ["0, 8.33)", "8.33, 16.7)", "16.7, 25)", "25, 33.3)", "33.3, 41.7)", "41.7, 50]"], marks=SHORT),
    pytest.param(50, 3, {"facet_label_format": "auto"}, ["0, 16.7)", "16.7, 33.3)", "33.3, 50]"], marks=SHORT), (50, 3, {"style": {"facet.label_format": None}}, ["0, 16.6667)", "16.6667, 33.3333)", "33.3333, 50]"]),
    (50, 3, {"facet_label_format": None}, ["0, 16.6667)", "16.6667, 33.3333)", "33.3333, 50]"]), (50, 3, {"facet_label_format": ".1f"}, ["0.0, 16.7)", "16.7, 33.3)", "33.3, 50.0]"]),
    pytest.param(.001, 3, {}, ["0, 0.000333)", "0.000333, 0.000667)", "0.000667, 0.001]"], marks=SHORT)])
def test_k3_the_headings_have_short_numbers(high, bins, given, want):
    """As few digits as tell the edges apart, at least 3; None gives long numbers; a format is used as it is."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    r = np.random.default_rng(6)
    df = pd.DataFrame({"x": r.uniform(0, 1, 300), "y": r.normal(size=300), "f": r.uniform(0, high, 300)})
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        page = sa.bokehDrawSA.fromArray(df, None, [[["bin_center_1"], ["mean"], {"source": "h_0", "facet_by": "f", "visualization_type": "scatter", **given}]], [["range", ["x"]]],
                                        layout=[[0]], widgetLayout=[[0]], histogramArray=[{"name": "h", "variables": ["y", "x", "f"], "nbins": [10, 5, bins], "range": [[-4, 4], [0, 1], [0, high]],
                                                                                          "axis": [0], "unbinned_projections": True}])
    except ValueError as e:
        raise KnownDefect(str(e))
    finally:
        sa.show = show
    from bokeh.plotting import figure
    headings = [f.title.text for f in page.pAll.select({"type": figure}) if f.title.text]
    assert sorted(headings) == sorted(f"f [{w}" for w in want)


@pytest.mark.headless_unit
@LAYOUT
def test_k3_the_same_rule_as_dfdraw():
    """Random edges, also negative and very close ones: the same texts as dfdraw's own function."""
    theirs = pytest.importorskip("dfextensions.dfdraw.plots._facet_label_format", reason="dfdraw is not installed here")
    from RootInteractive.InteractiveDrawing.bokeh import bokehTools
    if not hasattr(bokehTools, "_shortEdgeTexts"):
        pytest.xfail("the headings have long numbers")
    r = np.random.default_rng(8)
    for _ in range(300):
        low, width = r.normal() * 10. ** r.integers(-3, 7), 10. ** r.uniform(-4, 4)
        edges = [float(e) for e in np.linspace(low, low + width, r.integers(2, 12))]
        assert bokehTools._shortEdgeTexts(edges) == list(theirs._endpoint_map_auto(edges).values()), edges
