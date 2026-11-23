"""PHASE_5_2 stage 8: the grid legend keeps entries of a different look apart (review finding LG-A).

In plain words.
- A facet grid (stage 5) shows one legend for all its cells: an entry of the cells is listed once when its label and
  its look are the same in every cell. The look of a glyph coloured by a column is its colour map: the factors, the
  palette, the colour of an unknown factor.
- The consolidated review of 2026-11-23 (GPT33.RI, LG-A, found by four reviewers) showed that the grid legend compared
  only the name of a colour column, not its colour map: two cells with the same label and the same colour column but
  different palettes became one entry, drawn in the first cell's colours.
- Now the colour map is compared by its content: different palettes give two entries, each in its own colours; two
  colour maps made separately with the same factors and palette are the same look and give one entry.
- Before the fix (commit 1 of stage 8, the tests only) the two cells of different palettes gave one entry. Strict
  expected failures (KnownDefect); since the fix, regressions that name it.
Author: Claude10.RI, 2026-11-23.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest


class KnownDefect(AssertionError):
    """Raised only when production shows the exact signature of a registered defect or missing feature."""


def known_defect(condition: bool, message: str) -> None:
    if condition:
        raise KnownDefect(message)


def regression(condition: bool, message: str) -> None:
    """After the fix, the exact signature of a fixed defect is a regression: an ordinary failure that names it."""
    if condition:
        raise AssertionError("REGRESSION, a fixed defect is back: " + message)


STRICT = dict(strict=True, raises=KnownDefect)
STAGE_8_TODAY = pytest.mark.xfail(**STRICT, reason="LG-A: cells of different colour maps share one grid legend entry")
UNIT = pytest.mark.headless_unit
P1 = ["#d62728", "#1f77b4"]                  # cell 1: a red, b blue
P2 = ["#2ca02c", "#ff7f0e"]                  # cell 2: a green, b orange
FACTORS = ["a", "b"]


def _table(n=2000) -> pd.DataFrame:
    """A uniform in [0, 1), cat a group a/b (the first row is a), B = 2 A + noise."""
    from RootInteractive.Tools.pandaTools import initMetadata
    rng = np.random.default_rng(8)
    d = pd.DataFrame({"A": rng.random(n), "cat": np.array(FACTORS)[rng.integers(0, 2, n)]})
    d.loc[0, "cat"] = "a"
    d["B"] = 2 * d.A + rng.normal(0, 0.1, n)
    initMetadata(d)
    return d


def _page(palettes, legend_field=None):
    """Two scatter cells of B vs A in a facet grid, each coloured by cat with its own colour map (made separately for
    each cell). Without legend_field, each cell's legend entry is the text "B vs A"; with it, one entry per value."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.transform import factor_cmap
    extra = {"legend_field": legend_field} if legend_field else {}
    figures = [[["A"], ["B"], {"color": factor_cmap("cat", palette=list(p), factors=list(FACTORS)), **extra}]
               for p in palettes]
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(_table(), None, figures, [["range", ["A"]]], widgetLayout=[[0]],
                                        layout={"facetGrid": {"cells": [[0, 1]], "xTitle": "A", "yTitle": "B"}})
    finally:
        sa.show = before


def _grid_items(page):
    from bokeh.models import Legend
    legends = [m for m in page.pAll.references() if isinstance(m, Legend) and m.name == "facet_grid_legend"]
    assert len(legends) == 1, legends
    return legends[0].items


# ------------------------------------------------------------------ Python: how many entries
@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@STAGE_8_TODAY
def test_the_same_label_with_different_palettes_gives_two_entries():
    """The label "B vs A" in both cells, coloured by cat with red/blue in one and green/orange in the other: two
    entries, each drawn by a stand-in of its own cell's glyph."""
    items = _grid_items(_page([P1, P2]))
    known_defect(len(items) == 1, "LG-A: one grid legend entry for two cells of different palettes")
    assert len(items) == 2, items
    palettes = sorted(list(it.renderers[0].glyph.fill_color["transform"].palette) for it in items)
    assert palettes == sorted([P1, P2]), palettes


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("palettes,entries", [
    pytest.param([P1, P1], 1, id="same_palette_separate_maps"),
    pytest.param([P1, ["#d62728", "#2ca02c"]], 2, id="one_colour_differs", marks=STAGE_8_TODAY)])
def test_colour_maps_are_compared_by_content(palettes, entries):
    """Two colour maps made separately with the same factors and palette are one look: one entry. One different
    colour is enough for two entries."""
    items = _grid_items(_page(palettes))
    if entries == 2:
        known_defect(len(items) == 1, "LG-A: one grid legend entry for two cells of different palettes")
    assert len(items) == entries, items


# ------------------------------------------------------------------ Chromium: the colours drawn
ROWS = r"""() => {
  // each row the grid legend draws: its label and the colour its swatch is filled with
  const all = window.__riH.models();
  const legend = all.find(m => m.type === 'Legend' && m.name === 'facet_grid_legend' && m.visible);
  const resolve = (glyph, prop, source, i) => {
    const spec = glyph[prop];
    if (spec == null) return null;
    if ('value' in spec) return spec.value;
    let v = Array.from(source.get_column(spec.field) ?? [])[i];
    if (spec.transform != null) v = spec.transform.v_compute([v])[0];
    return v;
  };
  const out = [];
  for (const item of legend.items) {
    if (!item.visible) continue;
    for (const r of item.renderers) {
      const source = r.data_source;
      const field = item.label.field;
      if (field != null) {
        const column = Array.from(source.get_column(field) ?? []).map(String);
        const seen = new Set();
        column.forEach((label, i) => { if (!seen.has(label)) { seen.add(label); out.push([label, resolve(r.glyph, 'fill_color', source, i)]); } });
      } else {
        out.push([String(item.label.value), resolve(r.glyph, 'fill_color', source, item.index ?? 0)]);
      }
    }
  }
  return out;
}"""

STRIP = r"""() => {
  const views = []; const walk = v => { views.push(v); for (const c of (v.child_views ?? [])) walk(c); };
  for (const v of Object.values(Bokeh.index)) walk(v);
  const strip = views.find(v => v.model.name === 'facet_grid_legend' && v.model.type === 'Figure');
  const r = strip.el.getBoundingClientRect();
  return {x: r.x, y: r.y, width: r.width, height: r.height};
}"""


def _colours_drawn(page, box, colours):
    """How many pixels of the legend strip have each colour (within 3 per channel): a swatch is drawn in it."""
    from PIL import Image
    image = Image.open(io.BytesIO(page.screenshot(clip=box))).convert("RGB")
    pixels = np.asarray(image).reshape(-1, 3).astype(int)
    counts = {}
    for c in colours:
        rgb = np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)])
        counts[c] = int((np.abs(pixels - rgb).max(axis=1) <= 3).sum())
    return counts


def _open(headless_session, tmp_path, page_model, tag):
    from bokeh.io import save
    from bokeh.resources import INLINE
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_display import _open_browser_page
    p = tmp_path / f"legend_looks_{tag}.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="legend looks")
    return _open_browser_page(headless_session, p)


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
@STAGE_8_TODAY
def test_browser_each_cells_colours_are_in_the_grid_legend(headless_session, tmp_path):
    """Chromium, two cells of different palettes, the legend on the column cat: a red, b blue, a green, b orange.
    Each colour is drawn in the legend strip (at least 20 pixels of it); no console error.
    The text label ("B vs A") is checked in Python only: a page coloured by a column it uses nowhere else, not even as
    its legend column, does not draw in RootInteractive ("Column not defined", found here; older than PHASE_5_2)."""
    legend_field = "cat"
    ctx, page, errors = _open(headless_session, tmp_path, _page([P1, P2], legend_field), legend_field)
    try:
        page.wait_for_timeout(300)
        rows = sorted(tuple(r) for r in page.evaluate(ROWS))
        want = sorted([("a", P1[0]), ("b", P1[1]), ("a", P2[0]), ("b", P2[1])])
        known_defect(set(c for _, c in rows) <= set(P1), "LG-A: the grid legend draws only the first cell's colours")
        assert rows == want, rows
        drawn = _colours_drawn(page, page.evaluate(STRIP), sorted({c for _, c in want}))
        assert all(n >= 20 for n in drawn.values()), drawn
        (tmp_path / "legend_looks.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()
