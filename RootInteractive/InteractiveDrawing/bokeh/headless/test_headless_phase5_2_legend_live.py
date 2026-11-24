"""PHASE_5_2 stage 10: the grid legend draws what the cells draw, also after the weights selection changes (review
G7-R1-P1); equal colour maps listed in another order are one entry; a weighted profile's default colours come from
its own weight parameter (review G7-R1-P2); a group is drawn alike in every cell (PHASE_3 request PH3-2).

In plain words.
- A weighted profile draws one series per weight column. Until now its default colour and marker maps listed the
  weights in the order they were selected, and were rebuilt on every selection change: removing w0 turned w1 from the
  second colour into the first. The grid legend (stages 5, 8 and 9) builds its swatches once, when the page is built,
  so after a selection change it showed w1 and w2 in other colours and markers than the cells, w2 in grey
  (consolidated review of revision 1, GPT33.RI, finding G7-R1-P1, reproduced by Claude21.RI in Chromium).
- The default colour map was built over the page's parameter "weights", not over the figure's own weight parameter:
  a page whose profiles each have their own weight parameter, and no "weights", could not be built (KeyError), and on
  the compiler's pages the colours depended on the weight columns of all cells (finding G7-R1-P2).
- Two colour maps that give each value the same colour, but list the values in another order, gave two grid legend
  entries instead of one (finding G7-R1-P2).
- A group listed in another order in two cells got another marker in each (Claude20.RI, PHASE_3 request PH3-2).
- Now (the Architect's choice, 2026-11-24) a weight series keeps its colour and marker whatever is selected: each
  weight column gets the look of its display name (<column>.AxisTitle), from one list for the whole page, or without a
  display name the look of its position in its figure's list of weight columns. The maps are built once, over all
  the weight columns a figure can show, so the grid legend's swatches stay right. The grid legend compares colour
  maps by what they give each value, in any order.
- Before the fix (commit 1 of stage 10, the tests only): strict expected failures (KnownDefect) with the exact
  signature of each finding. Since the fix (commit 2), the same signature is a regression that names it.
Author: Claude10.RI, 2026-11-24.
"""
from __future__ import annotations

import io
import traceback
from pathlib import Path

import numpy as np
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
RED, BLUE = "#d62728", "#1f77b4"


# ------------------------------------------------------------------ pages
def _quiet(build):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return build(sa.bokehDrawSA.fromArray)
    finally:
        sa.show = before


def _build_error(make):
    """(exception type, message, file:function of the last frame), or None when the page is built."""
    try:
        make()
        return None
    except Exception as exc:                                    # noqa: BLE001 - the signature names the exception
        last = traceback.extract_tb(exc.__traceback__)[-1]
        return type(exc).__name__, str(exc), f"{Path(last.filename).name}:{last.name}"


def _cat_page(maps, legend_field=None):
    """Stage 8's page (two scatter cells of B vs A coloured by cat), each cell with its own colour map given as
    (factors, palette)."""
    from bokeh.transform import factor_cmap
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_phase5_2_legend_looks import _table
    extra = {"legend_field": legend_field} if legend_field else {}
    figures = [[["A"], ["B"], {"color": factor_cmap("cat", palette=list(p), factors=list(f)), **extra}]
               for f, p in maps]
    return _quiet(lambda fromArray: fromArray(_table(), None, figures, [["range", ["A"]]], widgetLayout=[[0]],
                                              layout={"facetGrid": {"cells": [[0, 1]], "xTitle": "A", "yTitle": "B"}}))


def _compiler_page(global_weights=True, reversed_second=False, labels=True):
    """The compiler's grouped, faceted profile (adfri_compiler.py, the weighted profile), as stage 9 builds it, but
    with RootInteractive's default colours and markers (no colour given): weight columns __adfri_q0_f{cell}_g{group}
    with the display names high and low, one weight parameter per cell. global_weights: the page also has the
    compiler's parameter "weights" listing the columns of all cells. reversed_second: the second cell lists its
    columns in the other order (low, high). labels: the display names are given."""
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_phase5_2_legend_groups import _table
    params, histograms, figures, everything = [], [], [], []
    for fi in range(2):
        factors = [f"__adfri_q0_f{fi}_g{gi}" for gi in range(2)]
        if reversed_second and fi == 1:
            factors = factors[::-1]
        everything += factors
        params.append({"name": f"__adfri_q0_f{fi}_weights", "value": list(factors), "options": list(factors)})
        histograms.append({"name": f"adfri_profile_0_{fi}", "variables": ["B", "A"], "nbins": [8, 10],
                           "range": [[0, 5], [0, 1]], "axis": [0], "unbinned_projections": True,
                           "weights": f"__adfri_q0_f{fi}_weights"})
        figures.append([["bin_center_1"], ["mean"], {"source": f"adfri_profile_0_{fi}_0", "filter": "entries >= 2",
                                                     "errY": "std/sqrt(entries - 1)"}])
    if global_weights:
        params.append({"name": "weights", "value": list(everything), "options": list(everything)})
    return _quiet(lambda fromArray: fromArray(
        _table(labels=labels), None, figures, [["range", ["A"]]], parameterArray=params, histogramArray=histograms,
        widgetLayout=[[0]], layout={"facetGrid": {"cells": [[0, 1]], "columnHeadings": ["H=inner", "H=outer"],
                                                  "xTitle": "A", "yTitle": "mean(B)"}}))


def _weighted_page():
    """Stage 5's weighted page: profiles with markers and lines ("scatter+line") of w0, w1, w2 (the parameter
    "weights", w0 and w1 selected, a multiSelect), the mean and the std in two cells of a facet grid."""
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_phase5_2_facet_grid import _weighted_page
    return _weighted_page("scatter+line")


def _grid_items(page):
    from bokeh.models import Legend
    legends = [m for m in page.pAll.references() if isinstance(m, Legend) and m.name == "facet_grid_legend"]
    assert len(legends) == 1, legends
    return legends[0].items


def _cell_scatters(page):
    from bokeh.models import GlyphRenderer
    found = [m for m in page.pAll.references() if isinstance(m, GlyphRenderer) and type(m.glyph).__name__ == "Scatter"
             and type(m.data_source).__name__ != "LegendRows"]
    return sorted(found, key=lambda r: r.data_source.name)


def _looks(renderer, columns):
    """What the cell draws each of its weight columns with: {column: (colour, marker)}, from its colour and marker
    maps, as Bokeh applies them (a column a map does not list gets the map's colour or marker of an unknown value)."""
    def apply(spec, values, column):
        t = spec["transform"]
        v, factors = list(getattr(t, values)), [str(f) for f in t.factors]
        j = factors.index(column) if column in factors else -1
        return v[j] if 0 <= j < len(v) else getattr(t, "nan_color", getattr(t, "default_value", None))
    return {c: (apply(renderer.glyph.fill_color, "palette", c), apply(renderer.glyph.marker, "markers", c))
            for c in columns}


def _by_group(page):
    """{group: set of (colour, marker) it is drawn with in the cells}."""
    out = {}
    for fi, r in enumerate(_cell_scatters(page)):
        for column, look in _looks(r, [f"__adfri_q0_f{fi}_g{gi}" for gi in range(2)]).items():
            out.setdefault(GROUPS[int(column[-1])], set()).add(look)
    return out


# ------------------------------------------------------------------ Python
@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("legend_field", [None, "cat"], ids=["text_label", "label_on_the_mapped_column"])
def test_equal_colour_maps_listed_in_another_order_are_one_entry(legend_field):
    """Cell 1 maps a -> red, b -> blue with the factors (a, b); cell 2 gives the same colours with the factors (b, a)
    and the palette reversed: one look, one grid legend entry; with a text label (compared by the colour map, stage 8)
    and with the legend on the mapped column (compared label by label, stage 9)."""
    items = _grid_items(_cat_page([(["a", "b"], [RED, BLUE]), (["b", "a"], [BLUE, RED])], legend_field))
    regression(len(items) == 2, "G7-R1-P2: equal colour maps listed in another order give two grid legend entries")
    assert len(items) == 1, items


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("legend_field", [None, "cat"], ids=["text_label", "label_on_the_mapped_column"])
def test_reversed_factors_with_the_same_palette_stay_two_entries(legend_field):
    """A control, before and after the fix: the factors (b, a) with the palette (red, blue) give a -> blue, b -> red,
    another look than cell 1's: two entries."""
    items = _grid_items(_cat_page([(["a", "b"], [RED, BLUE]), (["b", "a"], [RED, BLUE])], legend_field))
    assert len(items) == 2, items


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_a_weighted_profile_takes_its_default_colours_from_its_own_weight_parameter():
    """The compiler's page without the page parameter "weights" and without a colour given: the page is built, and
    each cell's colour map lists the cell's own weight columns."""
    error = _build_error(lambda: _compiler_page(global_weights=False))
    regression(error is not None and error[0] == "KeyError" and error[1] == "'weights'"
                 and error[2].startswith("bokehTools.py:"),
                 f"G7-R1-P2: the default colours of a weighted profile need the page parameter 'weights' ({error})")
    assert error is None, error
    cells = _cell_scatters(_compiler_page(global_weights=False))
    assert [sorted(str(f) for f in r.glyph.fill_color["transform"].factors) for r in cells] == \
        [[f"__adfri_q0_f{fi}_g{gi}" for gi in range(2)] for fi in range(2)], cells


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("reversed_second", [False, True], ids=["same_order", "other_order_in_second_cell"])
def test_a_group_is_drawn_alike_in_every_cell(reversed_second):
    """The compiler's page with RootInteractive's default colours and markers: each group (display name) has one
    colour and one marker in both cells, also when the second cell lists its columns in the other order; high and low
    look different; one grid legend entry."""
    page = _compiler_page(reversed_second=reversed_second)
    looks = _by_group(page)
    regression(any(len(v) > 1 for v in looks.values()),
                 f"G7-R1-P2 / PH3-2: a group has another colour or marker in each cell: {looks}")
    assert all(len(v) == 1 for v in looks.values()) and looks["high"] != looks["low"], looks
    assert len(_grid_items(page)) == 1


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_without_display_names_the_kth_weight_of_each_cell_looks_alike():
    """A control (added with the fix: a take-back check showed this rule untested). The compiler's page without
    display names, without a page parameter "weights" and without a colour given: the k-th weight column of each cell
    has one colour and one marker in both cells (its position in the cell, as since stage 9 for the markers); the
    first and the second look different."""
    looks = _by_group(_compiler_page(global_weights=False, labels=False))
    assert all(len(v) == 1 for v in looks.values()) and looks["high"] != looks["low"], looks


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_a_weights_look_does_not_depend_on_the_selection():
    """Stage 5's weighted page (w0, w1 selected of w0, w1, w2): the colour and marker maps of the cells list all three
    weights, and no callback of the weight parameter sets their factors when the selection changes."""
    page = _weighted_page()
    cells = _cell_scatters(page)
    factors = [[str(f) for f in r.glyph.fill_color["transform"].factors] for r in cells]
    regression(factors == [["w0", "w1"]] * 2,
                 "G7-R1-P1: a weighted profile's colour map lists the selected weights only, in the order selected")
    assert factors == [["w0", "w1", "w2"]] * 2, factors
    assert [[str(f) for f in r.glyph.marker["transform"].factors] for r in cells] == [["w0", "w1", "w2"]] * 2
    transforms = {id(r.glyph.fill_color["transform"]) for r in cells} | {id(r.glyph.marker["transform"]) for r in cells}
    rebuilt = [cb.code for m in page.pAll.references() if hasattr(m, "js_property_callbacks")
               for cbs in m.js_property_callbacks.values() for cb in cbs
               if any(id(v) in transforms for v in getattr(cb, "args", {}).values()) and ".factors" in cb.code]
    assert not rebuilt, rebuilt


# ------------------------------------------------------------------ Chromium
LOOKS = r"""() => {
  // what the cells draw each label with, what the grid legend's rows draw, and the lines' colours
  const all = window.__riH.models();
  const resolve = (glyph, prop, source, i) => {
    const spec = glyph[prop];
    if (spec == null) return null;
    if ('value' in spec) return spec.value;
    let v = Array.from(source.get_column(spec.field) ?? [])[i];
    if (spec.transform != null) v = spec.transform.v_compute([v])[0];
    return v;
  };
  const legends = all.filter(m => m.type === 'Legend');
  const grid = legends.find(m => m.name === 'facet_grid_legend' && m.visible);
  const cells = {};
  for (const r of all.filter(m => m.type === 'GlyphRenderer' && m.glyph.type === 'Scatter' && m.data_source.type !== 'LegendRows')) {
    const item = legends.flatMap(lg => lg.items).find(it => it.renderers.includes(r));
    const field = item.label.field;
    const column = Array.from(r.data_source.get_column(field) ?? []).map(String);
    column.forEach((label, i) => {
      const look = JSON.stringify([resolve(r.glyph, 'fill_color', r.data_source, i), resolve(r.glyph, 'marker', r.data_source, i)]);
      (cells[label] = cells[label] ?? []).includes(look) || cells[label].push(look);
    });
  }
  const legend = [];
  for (const item of grid.items) {
    if (!item.visible) continue;
    for (const r of item.renderers) {
      const column = Array.from(r.data_source.get_column(item.label.field) ?? []).map(String);
      const seen = new Set();
      column.forEach((label, i) => { if (!seen.has(label)) { seen.add(label);
        legend.push([label, resolve(r.glyph, 'fill_color', r.data_source, i), resolve(r.glyph, 'marker', r.data_source, i)]); } });
    }
  }
  const lines = [];
  // the line of each weight series draws from a source named "<rows>#line <weight>" (addSeriesGlyphs)
  for (const r of all.filter(m => m.type === 'GlyphRenderer' && m.glyph.type === 'Line' && m.visible && (m.data_source.name ?? '').includes('#line '))) {
    lines.push([r.data_source.name.split('#line ')[1], r.glyph.line_color.value]);
  }
  return {cells, legend, lines};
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


def _open(headless_session, tmp_path, page_model, tag):
    from bokeh.io import save
    from bokeh.resources import INLINE
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_display import _open_browser_page
    p = tmp_path / f"legend_live_{tag}.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="legend live")
    return _open_browser_page(headless_session, p)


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


def _differences(state):
    """The grid legend rows that do not draw what the cells draw for their label."""
    import json
    cells = state["cells"]
    return [(row, cells.get(row[0])) for row in state["legend"]
            if cells.get(row[0]) != [json.dumps(row[1:], separators=(",", ":"))]]


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
def test_browser_the_grid_legend_draws_the_cells_looks_after_the_weights_selection_changes(headless_session, tmp_path):
    """Chromium, stage 5's weighted page with markers and lines. For the selections (w0, w1), (w1, w2), (w2) and back
    to (w0, w1): the grid legend lists exactly the selected weights, each row in the colour and marker the cells draw
    that weight with, one look per weight in both cells; each line has its markers' colour; the colours of the legend
    rows are drawn in the strip (at least 10 pixels each: the third marker, a triangle, has the smallest swatch); a
    weight keeps its colour and marker in every selection; no console error."""
    import json
    ctx, page, errors = _open(headless_session, tmp_path, _weighted_page(), "weights")
    try:
        page.wait_for_timeout(300)
        seen = {}
        for selection in (["w0", "w1"], ["w1", "w2"], ["w2"], ["w0", "w1"]):
            if selection != ["w0", "w1"] or seen:
                page.evaluate(SET, {"name": "weights", "value": selection})
                page.wait_for_function("() => Bokeh.documents[0].is_idle")
                page.wait_for_timeout(300)
            state = page.evaluate(LOOKS)
            wrong = _differences(state)
            regression(bool(wrong) and selection != ["w0", "w1"],
                         f"G7-R1-P1: after the weights selection changes to {selection}, the grid legend draws "
                         f"other looks than the cells: {wrong}")
            assert not wrong, (selection, wrong)
            assert sorted(r[0] for r in state["legend"]) == selection, (selection, state["legend"])
            assert all(len(v) == 1 for v in state["cells"].values()), state["cells"]
            cells = {k: json.loads(v[0]) for k, v in state["cells"].items()}
            assert sorted(w for w, _ in state["lines"]) == sorted(selection * 2), state["lines"]
            assert all(colour == cells[w][0] for w, colour in state["lines"]), (state["lines"], cells)
            drawn = _pixels(page, sorted({c for c, _ in cells.values()}))
            assert all(n >= 10 for n in drawn.values()), (selection, drawn)
            for w, look in cells.items():
                regression(seen.setdefault(w, look) != look,
                             f"G7-R1-P1: the weight {w} changes its look with the selection: {seen[w]} -> {look}")
        assert len({tuple(v) for v in seen.values()}) == 3, seen
        (tmp_path / "legend_live_weights.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
def test_browser_the_compilers_page_without_a_page_weights_parameter(headless_session, tmp_path):
    """Chromium, the compiler's page with one weight parameter per cell, no page parameter "weights", RootInteractive's
    default colours and markers, and the second cell listing its columns in the other order: the grid legend draws
    exactly high and low, each in the one look the cells draw it with; no console error."""
    error = _build_error(lambda: _compiler_page(global_weights=False, reversed_second=True))
    regression(error is not None and error[0] == "KeyError" and error[1] == "'weights'",
                 f"G7-R1-P2: the default colours of a weighted profile need the page parameter 'weights' ({error})")
    ctx, page, errors = _open(headless_session, tmp_path, _compiler_page(global_weights=False, reversed_second=True),
                              "compiler")
    try:
        page.wait_for_timeout(300)
        state = page.evaluate(LOOKS)
        assert not _differences(state), _differences(state)
        assert sorted(r[0] for r in state["legend"]) == GROUPS, state["legend"]
        assert sorted(state["cells"]) == GROUPS and all(len(v) == 1 for v in state["cells"].values()), state["cells"]
        assert state["cells"]["high"] != state["cells"]["low"], state["cells"]
        assert not errors, errors
    finally:
        ctx.close()
