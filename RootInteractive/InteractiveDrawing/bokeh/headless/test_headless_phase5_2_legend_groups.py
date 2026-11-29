"""PHASE_5_2 stage 9: one grid legend entry per group when each facet cell has its own weight columns (review LG-B).

In plain words.
- The compiler (PHASE_3, adfri_compiler.py lines 1205-1268) draws a profile grouped by G (high, low) and faceted by H
  (inner, outer) with 0/1 weight columns, one per group and cell: __adfri_q0_f0_g0 (cell 0, high), __adfri_q0_f0_g1
  (cell 0, low), __adfri_q0_f1_g0, __adfri_q0_f1_g1. Each cell has its own weight parameter (__adfri_q0_f{cell}_weights)
  and its own colour map on "weights" over its own columns, in the same group colours.
- RootInteractive already shows a weight column under a display name: its metadata <column>.AxisTitle (the profile's
  weights_labels; the legend is then on the column "weights_label"). The compiler gives each weight column its group
  name there.
- The consolidated review of 2026-11-23 (GPT33.RI, finding LG-B, from Claude20.RI's compiler page) asks for one "high"
  and one "low" entry in the grid legend, in the right colours in every cell, also for a group missing in the first cell.
- Two causes, both fixed here:
  - each cell's markers were taken from the page's "weights" parameter, which lists the columns of all cells, so the
    second cell drew the same groups with other markers (the third and fourth marker);
  - the grid legend (since stage 8) keeps cells with different colour maps apart, and the cells' maps differ in their
    factors (each cell's own columns). Now an entry on a column is identified by what each label is drawn as (label ->
    colour, label -> marker), computed from the cell's maps and display names: cells drawing "high" and "low" alike are
    one entry; the grid's stand-in is drawn by the label itself, so the rows of every cell get their colour.
- Tested together with stage 8: cells drawing a group in different colours stay apart.
- The compiler cannot run in RootInteractive's tests (it needs the ADF and dfdraw); the page here is built as the
  compiler builds it. Before the fix (commit 1 of stage 9, the tests only): each group listed twice in the grid legend,
  and the second cell's markers taken from all four columns: strict expected failures (KnownDefect). Since the fix
  (commit 2), the same signature is a regression that names it.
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
UNIT = pytest.mark.headless_unit
GROUPS = ["high", "low"]
COLOURS = ["#1f77b4", "#aec7e8"]             # Category20's first two, as the compiler's group colours
GREY = "gray"                                # what a colour map gives a factor it does not know (its nan_color)


def _table(n=4000, absent_first=False, labels=True, names=GROUPS) -> pd.DataFrame:
    """A uniform in [0, 1); H the facet (inner, outer); G the group (high, low); B = 1 + 2 A (+ 0.5 for high) + noise.
    The compiler's weight columns; with labels, each one's display name (AxisTitle) is its group. absent_first: no
    "low" row in the cell inner."""
    from RootInteractive.Tools.pandaTools import initMetadata
    rng = np.random.default_rng(9)
    d = pd.DataFrame({"A": rng.random(n), "H": np.where(rng.random(n) < 0.5, "inner", "outer"),
                      "G": np.where(rng.random(n) < 0.5, "high", "low")})
    d["B"] = 1 + 2 * d.A + np.where(d.G == "high", 0.5, 0) + rng.normal(0, 0.2, n)
    if absent_first:
        d = d[~((d.H == "inner") & (d.G == "low"))].reset_index(drop=True)
    for fi, h in enumerate(["inner", "outer"]):
        for gi, g in enumerate(GROUPS):
            d[f"__adfri_q0_f{fi}_g{gi}"] = ((d.H == h) & (d.G == g)).astype(float)
    initMetadata(d)
    if labels:
        for fi in range(2):
            for gi, g in enumerate(names):
                d.meta.metaData[f"__adfri_q0_f{fi}_g{gi}.AxisTitle"] = g
    return d


def _page(absent_first=False, labels=True, colours=(COLOURS, COLOURS), names=GROUPS):
    """The compiler's arrays for one grouped, faceted profile (adfri_compiler.py 1205-1268), in a facet grid."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.transform import factor_cmap
    params, histograms, figures, everything = [], [], [], []
    for fi in range(2):
        factors = [f"__adfri_q0_f{fi}_g{gi}" for gi in range(2)]
        everything += factors
        params.append({"name": f"__adfri_q0_f{fi}_weights", "value": list(factors), "options": list(factors)})
        histograms.append({"name": f"adfri_profile_0_{fi}", "variables": ["B", "A"], "nbins": [8, 10],
                           "range": [[0, 5], [0, 1]], "axis": [0], "unbinned_projections": True,
                           "weights": f"__adfri_q0_f{fi}_weights"})
        figures.append([["bin_center_1"], ["mean"], {
            "source": f"adfri_profile_0_{fi}_0", "filter": "entries >= 2", "errY": "std/sqrt(entries - 1)",
            "color": factor_cmap("weights", palette=list(colours[fi]), factors=list(factors))}])
    params.append({"name": "weights", "value": list(everything), "options": list(everything)})   # the compiler's
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return sa.bokehDrawSA.fromArray(_table(absent_first=absent_first, labels=labels, names=names), None, figures,
                                        [["range", ["A"]]], parameterArray=params, histogramArray=histograms,
                                        widgetLayout=[[0]],
                                        layout={"facetGrid": {"cells": [[0, 1]], "columnHeadings": ["H=inner", "H=outer"],
                                                              "xTitle": "A", "yTitle": "mean(B)"}})
    finally:
        sa.show = before


def _cell_scatters(page):
    from bokeh.models import GlyphRenderer
    found = [m for m in page.pAll.references() if isinstance(m, GlyphRenderer) and type(m.glyph).__name__ == "Scatter"
             and type(m.data_source).__name__ != "LegendRows"]
    return sorted(found, key=lambda r: list(r.glyph.fill_color["transform"].factors))


# ------------------------------------------------------------------ Python: the cells' markers, the grid's entries
@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_each_cells_markers_follow_its_own_weight_columns():
    """The marker map of each cell lists that cell's own weight columns (its weight parameter), so the k-th group is
    drawn with the k-th marker in every cell; the colour maps are the compiler's."""
    cells = _cell_scatters(_page())
    assert len(cells) == 2, cells
    for fi, r in enumerate(cells):
        own = [f"__adfri_q0_f{fi}_g{gi}" for gi in range(2)]
        factors = [str(f) for f in r.glyph.marker["transform"].factors]
        regression(len(factors) == 4, "LG-B: a cell's markers are mapped over the weight columns of all cells")
        assert factors == own, (fi, factors)
    assert [list(r.glyph.marker["transform"].markers) for r in cells][0] == \
        [list(r.glyph.marker["transform"].markers) for r in cells][1]


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_the_grid_legend_has_one_entry_for_the_groups_of_both_cells():
    """One grid legend entry, on the column weights_label, whose rows come from both cells; each cell's own (hidden)
    legend is on weights_label too (the display names)."""
    from bokeh.models import Legend
    page = _page()
    legends = [m for m in page.pAll.references() if isinstance(m, Legend)]
    grid = [lg for lg in legends if lg.name == "facet_grid_legend"][0]
    cells = [lg for lg in legends if lg.name != "facet_grid_legend"]
    assert all(it.label["field"] == "weights_label" for lg in cells for it in lg.items), cells
    regression(len(grid.items) == 2, "LG-B: the grid legend has one entry per cell for the same groups")
    assert len(grid.items) == 1 and grid.items[0].label["field"] == "weights_label", grid.items
    assert len(grid.items[0].renderers[0].data_source.sources) == 2


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_one_display_name_in_two_colours_keeps_the_cells_apart():
    """A control (added with the fix: a take-back check showed this rule untested). Both weight columns of each cell
    have the display name "same" but two colours: what "same" is drawn as cannot be told, so the cells are compared by
    their colour maps (stage 8) and stay two entries."""
    from bokeh.models import Legend
    page = _page(names=["same", "same"])
    grid = [m for m in page.pAll.references() if isinstance(m, Legend) and m.name == "facet_grid_legend"][0]
    assert len(grid.items) == 2, grid.items


# ------------------------------------------------------------------ Chromium: what the strip draws
ROWS = r"""() => {
  // each row the grid legend draws: its label, its swatch's fill colour and marker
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
      const column = Array.from(source.get_column(field) ?? []).map(String);
      const seen = new Set();
      column.forEach((label, i) => { if (!seen.has(label)) { seen.add(label);
        out.push([label, resolve(r.glyph, 'fill_color', source, i), resolve(r.glyph, 'marker', source, i)]); } });
    }
  }
  return out;
}"""

CELL_MARKERS = r"""() => {
  // the markers the cells draw their groups with: the cells' marker maps applied to their own weight columns
  const all = window.__riH.models();
  const out = {};
  for (const r of all.filter(m => m.type === 'GlyphRenderer' && m.glyph.type === 'Scatter' && m.data_source.type !== 'LegendRows')) {
    const spec = r.glyph.marker, cmap = r.glyph.fill_color.transform;
    for (const f of cmap.factors) out[f] = spec.transform.v_compute([f])[0];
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

SET = r"""async (a) => {
  const w = window.__riH.models().filter(m => 'value' in m && m.js_property_callbacks && (m.name === a.name || (m.name == null && m.title === a.name)));
  if (w.length !== 1) throw Error('widget identity: ' + a.name + ': ' + w.length);
  w[0].value = a.value;
  await new Promise(resolve => setTimeout(resolve, 0));
  return true;
}"""


def _pixels(page, colours):
    """How many pixels of the legend strip have each colour (within 3 per channel)."""
    from PIL import Image
    image = Image.open(io.BytesIO(page.screenshot(clip=page.evaluate(STRIP)))).convert("RGB")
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
    p = tmp_path / f"legend_groups_{tag}.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="legend groups")
    return _open_browser_page(headless_session, p)


def _twice(rows) -> bool:
    labels = [r[0] for r in rows]
    return len(labels) != len(set(labels))


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("absent_first", [False, True], ids=["both_groups_everywhere", "low_missing_in_first_cell"])
def test_browser_one_high_and_one_low_in_their_colours_and_markers(headless_session, tmp_path, absent_first):
    """Chromium, the compiler's page: the grid legend draws exactly "high" and "low", in the group colours and in the
    markers the cells draw them with, also when the first cell has no "low" row (so no swatch is the grey of an
    unknown factor); both colours are drawn in the strip (at least 20 pixels each); after the slider on A moves, the same two entries; no console error."""
    ctx, page, errors = _open(headless_session, tmp_path, _page(absent_first=absent_first), str(absent_first))
    try:
        page.wait_for_timeout(300)
        rows = page.evaluate(ROWS)
        regression(_twice(rows), "LG-B: a group of the compiler's facet cells is listed once per cell")
        markers = page.evaluate(CELL_MARKERS)
        want = [["high", COLOURS[0], markers["__adfri_q0_f1_g0"]], ["low", COLOURS[1], markers["__adfri_q0_f1_g1"]]]
        assert sorted(rows) == sorted(want), (rows, markers)
        assert markers["__adfri_q0_f0_g0"] == markers["__adfri_q0_f1_g0"], markers
        drawn = _pixels(page, COLOURS)
        assert drawn[COLOURS[0]] >= 20 and drawn[COLOURS[1]] >= 20, drawn
        page.evaluate(SET, {"name": "A", "value": [0.5, 1.0]})
        page.wait_for_function("() => Bokeh.documents[0].is_idle")
        page.wait_for_timeout(300)
        assert sorted(page.evaluate(ROWS)) == sorted(want)
        (tmp_path / f"legend_groups_{absent_first}.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("case", ["other_colours_in_second_cell", "no_display_names"])
def test_browser_cells_drawn_differently_stay_apart(headless_session, tmp_path, case):
    """Chromium, controls (they pass before and after the fix):
    - the second cell draws high and low in swapped colours: four rows, high and low in each cell's colours (stage 8's
      rule, tested together with this stage);
    - without display names: the four weight columns, each in its group colour, none grey.
    (Grey is checked on the rows' colours, not on pixels: the legend's anti-aliased text has grey pixels.)"""
    if case == "other_colours_in_second_cell":
        model = _page(colours=(COLOURS, COLOURS[::-1]))
        want = sorted([("high", COLOURS[0]), ("low", COLOURS[1]), ("high", COLOURS[1]), ("low", COLOURS[0])])
    else:
        model = _page(labels=False)
        want = sorted([(f"__adfri_q0_f{fi}_g{gi}", COLOURS[gi]) for fi in range(2) for gi in range(2)])
    ctx, page, errors = _open(headless_session, tmp_path, model, case)
    try:
        page.wait_for_timeout(300)
        rows = page.evaluate(ROWS)
        assert sorted((r[0], r[1]) for r in rows) == want and GREY not in [r[1] for r in rows], rows
        assert not errors, errors
    finally:
        ctx.close()
