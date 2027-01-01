"""PHASE_5_7: the look of a grid is that of dfdraw (the Architect's decision of 2026-12-30: headings as in dfdraw, smaller in small plots).

In plain words.
- l1: the values: fonts, frame, grid lines, title, legend, as measured in dfdraw's figures; against dfdraw itself, where it is installed;
- l2: small plots: all texts become smaller with the plots, by one rule in Python and on the page, and none is covered or cut;
- l3: a grid without the page layout, as older pages draw it, is unchanged.
Author: Claude10.RI, 2026-12-30.
"""
from __future__ import annotations

import numpy as np
import pytest

from .test_headless_display import template_page_file  # noqa: F401  (a fixture)
from .test_headless_style_tab import GRIDS, Page, StylePage, _figure, _histogram, _write, HISTOGRAMS

pytestmark = [pytest.mark.browser_display, pytest.mark.feature("DISPLAY.nd_grid_style")]
PT = 4 / 3

LOOK = r"""() => { const f = Y.tab.figures[0], g = f.grid, c = g.look.cells[0][0], q = x => Math.round(parseFloat(x) * 75) / 100
  const axis = a => [q(a.major_label_text_font_size), a.major_label_text_color, a.axis_line_color], root = Bokeh.index.find_one(f.description).shadow_el
  const css = s => { const e = root.querySelector(s); if (e == null) return null; const t = getComputedStyle(e); return [q(t.fontSize), t.fontWeight, t.fontStyle, t.color] }
  return {x: axis(c.below[0]), y: axis(c.left[0]), heading: [q(c.title.text_font_size.value ?? c.title.text_font_size), c.title.text_font_style],
          frame: [c.outline_line_color, c.outline_line_width], grid: c.center.filter(m => m.type === "Grid").map(m => [m.grid_line_color, m.grid_line_alpha, m.grid_line_width]),
          title: css(".ri-title"), selection: css(".ri-selection"), entry: css(".ri-entry"), legend_heading: css(".ri-heading")} }"""


@pytest.fixture(scope="module")
def look(headless_session, tmp_path_factory):
    path = tmp_path_factory.mktemp("look") / "look.html"
    _write(path, {"0": [_figure("profile", "a", selection="y > 0")]})
    p = StylePage(headless_session, path)
    yield p.js(LOOK), p
    p.ctx.close()


def test_l1_the_values_are_dfdraws(look):
    got = look[0]
    assert got["x"] == got["y"] == [10, "black", "black"] and got["heading"] == [14, "normal"]
    assert got["frame"] == ["black", pytest.approx(.8 * PT, abs=.01)] and got["grid"] == [["#b0b0b0", .3, pytest.approx(.8 * PT, abs=.01)]] * 2
    assert got["title"] == [14, "400", "normal", "rgb(0, 0, 0)"] and got["selection"][1:] == ["400", "italic", "rgb(89, 89, 89)"]
    assert got["entry"][0] == 9 and look[1].errors == []


def test_l1_against_dfdraw_itself(look):
    dfdraw = pytest.importorskip("dfextensions.dfdraw", reason="dfdraw is not installed here")
    from dfextensions.dfdraw import style as dfdraw_style
    if "colors.shades" not in dfdraw_style.DEFAULT_STYLE:
        pytest.skip("this dfdraw is older than 2026-12-28; its headings are smaller")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .test_headless_style_tab import _table
    plt.close("all")
    dfdraw_style.set_style(None)         # until it is called once, dfdraw draws with matplotlib's own sizes (headings 12, names 12)
    next(c for c in vars(dfdraw).values() if isinstance(c, type) and hasattr(c, "profile"))(_table()).draw(
        "y:tgl", type="profile", bins=10, group_by="q", group_by_bins=3, facet_by="side", legend="shared", auto_title=True, selection="y > 0", figsize=(11, 7))
    figure = plt.gcf()
    ax, got = figure.axes[0], look[0]
    print("DFDRAW_LOOK_COMPARED", dfdraw.__file__)
    assert [ax.get_xticklabels()[0].get_fontsize(), ax.get_yticklabels()[0].get_fontsize(), ax.title.get_fontsize()] == [
        got["x"][0], got["y"][0], got["heading"][0]]
    assert ax.title.get_fontweight() in ("normal", 400) and ax.spines["top"].get_visible() and ax.spines["top"].get_linewidth() * PT == pytest.approx(
        got["frame"][1], abs=.01)
    line = ax.xaxis.get_gridlines()[0]
    assert (matplotlib.colors.to_hex(line.get_color()), line.get_alpha()) == tuple(got["grid"][0][:2])
    plt.close("all")


# ------------------------------------------------------------------ l2: small plots

# every heading and number that is drawn, and whether it is cut off or covers another one of its plot
SMALL = r"""() => { const f = Y.tab.figures[0], out = {fonts: null, wide: [], plot: null, headings: []}
  const g = f.grid, v = Bokeh.index.find_one(g), q = x => parseFloat(x.value ?? x) * .75, cells = g.look.cells
  const c = cells[cells.length - 1][0]
  out.fonts = [q(cells[0][0].title.text_font_size), q(c.below[0].major_label_text_font_size), q(c.left[0].major_label_text_font_size)]
  const x = document.createElement("canvas").getContext("2d")
  for (const cell of cells.flat()) { const w = Bokeh.index.find_one(cell); if (w == null) continue
    const b = w.frame.bbox; out.plot = [b.width, b.height]; x.font = `${parseFloat(cell.title.text_font_size.value ?? cell.title.text_font_size)}px Helvetica, Arial, sans-serif`
    if (cell.title.text.trim() != "" && x.measureText(cell.title.text).width > w.el.offsetWidth + 1) out.wide.push([cell.title.text, w.el.offsetWidth]) }
  return out }"""


def test_l2_the_texts_become_smaller_with_the_plots(headless_session, tmp_path):
    """2 to 100 plots on one page of 1300 x 900 px."""
    from RootInteractive.InteractiveDrawing.bokeh.styleTable import textSize
    tabs, plots = {}, (2, 30, 100)
    for n, columns in zip(plots, (2, 6, 10)):
        f = _figure("100 plots", f"f{n}")
        f[2].update(source=f"m{n}_0", ncols=columns)
        tabs[str(n)] = [f]
    try:
        HISTOGRAMS.extend(_histogram(f"m{n}", ("y", 6, [0, 3]), ("tgl", 5, [-1, 1]), ("many", n, [-.5, 99.5]), ("q", 3, [-3, 3])) for n in plots)
        _write(tmp_path / "small.html", tabs)
    finally:
        del HISTOGRAMS[-len(plots):]
    p = StylePage(headless_session, tmp_path / "small.html")
    try:
        seen = []
        for i, n in enumerate(plots):
            p.open(i)
            s = p.js(SMALL.replace("figures[0]", f"figures[{i}]"))
            seen.append(s["fonts"])
            assert s["wide"] == [], (n, s)
            for size, got in zip((10, 10), s["fonts"][1:]):
                assert got == pytest.approx(textSize(size, 8, s["plot"][1]), abs=.06), (n, s)
            assert 7 - .01 <= s["fonts"][0] <= textSize(14, 8, s["plot"][1]) + .06, (n, s)        # smaller where it would be wider than its plot
        assert seen[0] == pytest.approx([14, 10, 10], abs=.05) and seen[2][1:] == pytest.approx([8, 8], abs=.05), seen
        p.open(0)
        for height, numbers, heading in ((250, 10, 14), (170, 8.5, 11.9), (110, 8, 8)):              # between the three pages
            p.choose("page.max_plot_height", height)
            got = p.js(SMALL)["fonts"]
            assert got[1:] == pytest.approx([numbers, numbers], abs=.05), height
            # dfdraw's rule makes title, legend and headings smaller, too, where they would take too much of the page; not below 8 pt
            assert 8 - .01 <= got[0] <= heading + .05 and (height != 250 or got[0] > 8), (height, got)
        assert p.errors == []
    finally:
        p.ctx.close()


def test_l2_the_rule():
    from RootInteractive.InteractiveDrawing.bokeh.styleTable import textSize
    assert [textSize(14, 8, h) for h in (400, 200, 150, 100, 50)] == [14, 14, 10.5, 8, 8]
    assert [textSize(5, 8, h) for h in (400, 50)] == [5, 5], "a size given below the smallest one stays"


# ------------------------------------------------------------------ l3: older pages

def test_l3_a_grid_without_the_page_layout_keeps_its_fonts():
    """facet_by and group_by without any option of the layout: the fonts of before PHASE_5_7 in every plot."""
    from bokeh.plotting import figure
    from .dashboards import facet_grid_native as F
    page = F.from_array(F.table(2000), F.native_arrays(F.GRIDS["4x5"]))
    cells = [m for m in page.pAll.references() if isinstance(m, figure) and (m.name or "").startswith(f"{F.ENTRY}[")]
    assert len(cells) == 4 and {str(c.outline_line_color) for c in cells} == {"#e5e5e5"}
