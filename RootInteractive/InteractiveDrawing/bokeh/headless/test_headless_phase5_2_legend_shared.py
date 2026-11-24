"""PHASE_5_2 stage 11: cells that share some of their groups get one grid legend entry (PHASE_3 request PH3-1); a
colour, marker or pattern map that lists a value twice is compared as Bokeh draws it (review S10-F1, decision D1 b); a
text inside a facet cell (PH3-5); and the two tests the review of stage 10 asked for (S10-F2).

In plain words.
- A facet grid shows one legend for all its cells (stage 5). Since stage 9, a cell's entry on a column is identified by
  what each label is drawn as (its mapping, e.g. high -> blue, low -> orange), and two cells with equal mappings are
  one entry. Cells with the groups {high, low} and {high, low, mid}, in the same colours, were two entries: high and
  low were listed twice (Claude20.RI, request PH3-1).
- Now (proposal v0.1 of stage 11, approved 2026-11-24): an entry joins the first earlier entry whose labels it draws
  the same way where both have them; the labels only one has are added (in the order first seen). A cell that draws a
  shared label differently stays apart (stage 8's protection, finding LG-A). Cells taken row by row.
- Bokeh colours a value listed twice in a categorical map by its first listing. The grid legend compared the sorted
  (value, look) pairs (stage 10), so two maps that Bokeh draws differently could be one entry, and two it draws alike
  two (review of stage 10, finding S10-F1). Now only the first listing of each value counts, for colour, marker and
  pattern maps (decision D1 b, the reviewers' recommendation and the coder's).
- "cellTexts" in facetGrid, rows of texts in the shape of "cells", puts a text such as "(no data)" in the middle of a
  cell's plot area, in screen units: it stays in the middle on a log axis, after a zoom or pan, and after the page is
  resized (finding S11-F1 of the proposal's review: the middle of the data range is 116 pixels off on a log axis).
- The two stage 10 tests (finding S10-F2): the colour of bands after a weights selection change, and weights with and
  without display names on one page.
- Before the fix (commit 1 of stage 11, the tests only): strict expected failures (KnownDefect) with the exact
  signature of each finding. Since the fix (commit 2), the same signature is a regression that names it.
Author: Claude10.RI, 2026-11-24.
"""
from __future__ import annotations

import io
import json
import traceback
from pathlib import Path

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
BLUE, ORANGE, GREEN, RED, PURPLE = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"
TEXT_GREY = (128, 128, 128)


# ------------------------------------------------------------------ the grid legend of plain Bokeh figures
def _figure(maps, legend_field="cat", values=None):
    """A Bokeh figure with one scatter of the column cat (its values: the factors of the first map, or values), each
    visual property in maps given as (kind, factors, values): kind "colour", "marker" or "pattern"."""
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure
    from bokeh.transform import factor_cmap, factor_hatch, factor_mark
    first = next(iter(maps.values()))
    cats = list(dict.fromkeys(values or first[0]))
    source = ColumnDataSource({"x": list(range(len(cats))), "y": list(range(len(cats))), "cat": cats})
    kw = {}
    for kind, (factors, looks) in maps.items():
        if kind == "colour":
            kw["fill_color"] = factor_cmap("cat", palette=list(looks), factors=list(factors))
        elif kind == "marker":
            kw["marker"] = factor_mark("cat", markers=list(looks), factors=list(factors))
        else:
            kw["hatch_pattern"] = factor_hatch("cat", patterns=list(looks), factors=list(factors))
    kw["legend_field" if legend_field else "legend_label"] = legend_field or "B vs A"
    f = figure(width=200, height=200)
    f.scatter("x", "y", source=source, size=10, **kw)
    return f


def _entries(figures):
    """The grid legend's entries: for each, {property: {label: look}} of its stand-in's categorical maps (the
    first listing of a value) and the number of cells whose rows it lists."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import _gridLegend
    strip, n = _gridLegend(figures, "fixed")
    items = strip.legend[0].items
    assert len(items) == n
    out = []
    for item in items:
        r = item.renderers[0]
        maps = {}
        for name in ("fill_color", "marker", "hatch_pattern"):
            spec = getattr(r.glyph, name)
            try:
                t = spec["transform"]
            except (TypeError, KeyError, IndexError):
                continue
            values = list(getattr(t, {"fill_color": "palette", "marker": "markers", "hatch_pattern": "patterns"}[name]))
            first = {}
            for j, f in enumerate(t.factors):
                first.setdefault(str(f), values[j] if j < len(values) else None)
            maps[name] = first
        out.append((maps, len(r.data_source.sources)))
    return out


KIND_VALUES = {"colour": ([RED, BLUE, GREEN, PURPLE], "fill_color"),
               "marker": (["circle", "square", "triangle", "diamond"], "marker"),
               "pattern": (["/", "\\", "x", "+"], "hatch_pattern")}


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("kind", ["colour", "marker", "pattern"])
@pytest.mark.parametrize("legend_field", [None, "cat"], ids=["text_label", "label_on_the_mapped_column"])
@pytest.mark.xfail(**STRICT)
def test_a_value_listed_twice_draws_as_its_first_listing(kind, legend_field):
    """Cell 1 lists (a, b, a) with the looks (v0, v1, v2), cell 2 the same values with (v2, v1, v0): Bokeh draws a as
    v0 in cell 1 and as v2 in cell 2, so the grid legend has two entries."""
    v = KIND_VALUES[kind][0]
    f1 = _figure({kind: (["a", "b", "a"], [v[0], v[1], v[2]])}, legend_field, ["a", "b"])
    f2 = _figure({kind: (["a", "b", "a"], [v[2], v[1], v[0]])}, legend_field, ["a", "b"])
    entries = _entries([f1, f2])
    known_defect(len(entries) == 1, f"S10-F1: two {kind} maps that Bokeh draws differently (a listed twice) are one "
                                    "grid legend entry")
    assert len(entries) == 2, entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("kind", ["colour", "marker", "pattern"])
@pytest.mark.parametrize("legend_field", [None, "cat"], ids=["text_label", "label_on_the_mapped_column"])
@pytest.mark.xfail(**STRICT)
def test_maps_that_differ_only_after_the_first_listing_are_one_entry(kind, legend_field):
    """Cell 1 lists (a, b, a) with (v0, v1, v2), cell 2 with (v0, v1, v3): Bokeh draws a as v0 and b as v1 in both,
    so the grid legend has one entry."""
    v = KIND_VALUES[kind][0]
    f1 = _figure({kind: (["a", "b", "a"], [v[0], v[1], v[2]])}, legend_field, ["a", "b"])
    f2 = _figure({kind: (["a", "b", "a"], [v[0], v[1], v[3]])}, legend_field, ["a", "b"])
    entries = _entries([f1, f2])
    known_defect(len(entries) == 2, f"S10-F1: two {kind} maps that Bokeh draws alike (a listed twice) are two grid "
                                    "legend entries")
    assert len(entries) == 1, entries


def _groups(colours):
    """A cell's colour map on the column cat: {label: colour}."""
    return {"colour": (list(colours), list(colours.values()))}


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_cells_that_share_some_groups_are_one_entry():
    """Cells {high, low} and {high, low, mid} in the same colours: one entry listing high, low, mid (in the order
    first seen), with the rows of both cells."""
    entries = _entries([_figure(_groups({"high": BLUE, "low": ORANGE})),
                        _figure(_groups({"high": BLUE, "low": ORANGE, "mid": GREEN}))])
    known_defect(len(entries) == 2, "PH3-1: cells that share some of their groups give an entry each")
    assert len(entries) == 1, entries
    maps, sources = entries[0]
    assert list(maps["fill_color"].items()) == [("high", BLUE), ("low", ORANGE), ("mid", GREEN)] and sources == 2, entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_cells_with_no_group_in_common_are_one_entry():
    """Decision D2 a: cells {high} and {low}, drawn alike otherwise: one entry listing high and low."""
    entries = _entries([_figure(_groups({"high": BLUE})), _figure(_groups({"low": ORANGE}))])
    known_defect(len(entries) == 2, "PH3-1: cells with no group in common give an entry each")
    assert len(entries) == 1 and list(entries[0][0]["fill_color"].items()) == [("high", BLUE), ("low", ORANGE)], entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_an_entry_joins_the_first_earlier_entry_it_agrees_with():
    """Cells A {high: blue}, B {low: orange}, C {high: blue, low: red}, D {low: red, mid: green}, in that order. A and
    B are one entry; C draws low in red, so it is a second one; D agrees with the second, not with the first: it joins
    the second. Two entries: (high blue, low orange) from A, B and (high blue, low red, mid green) from C, D."""
    entries = _entries([_figure(_groups({"high": BLUE})), _figure(_groups({"low": ORANGE})),
                        _figure(_groups({"high": BLUE, "low": RED})), _figure(_groups({"low": RED, "mid": GREEN}))])
    known_defect(len(entries) == 4, "PH3-1: each cell's mapping gives an entry of its own")
    assert [(list(m["fill_color"].items()), n) for m, n in entries] == [
        ([("high", BLUE), ("low", ORANGE)], 2), ([("high", BLUE), ("low", RED), ("mid", GREEN)], 2)], entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_a_cell_whose_map_lists_a_group_twice_joins_by_its_first_listing():
    """Cell 1 lists (high, low, high) with (blue, orange, red): Bokeh draws high blue. Cell 2 draws high blue, low
    orange, mid green: one entry listing high, low, mid, high in blue (the first listing; decision D1 b)."""
    entries = _entries([_figure({"colour": (["high", "low", "high"], [BLUE, ORANGE, RED])}, values=["high", "low"]),
                        _figure(_groups({"high": BLUE, "low": ORANGE, "mid": GREEN}))])
    known_defect(len(entries) == 2, "PH3-1 / S10-F1: a map listing a group twice keeps its cell out of the shared entry")
    assert len(entries) == 1 and list(entries[0][0]["fill_color"].items()) == [
        ("high", BLUE), ("low", ORANGE), ("mid", GREEN)], entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_a_shared_group_drawn_differently_keeps_the_cells_apart():
    """A control, before and after: cells {high: blue, low: orange} and {high: red, low: orange, mid: green} draw high
    differently: two entries (stage 8's protection, finding LG-A)."""
    entries = _entries([_figure(_groups({"high": BLUE, "low": ORANGE})),
                        _figure(_groups({"high": RED, "low": ORANGE, "mid": GREEN}))])
    assert len(entries) == 2, entries


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_cells_that_share_groups_but_differ_in_another_look_stay_apart():
    """A control, before and after: the same colour mapping, but the second cell maps the markers too: two entries."""
    entries = _entries([_figure(_groups({"high": BLUE, "low": ORANGE})),
                        _figure({"colour": (["high", "low", "mid"], [BLUE, ORANGE, GREEN]),
                                 "marker": (["high", "low", "mid"], ["circle", "square", "triangle"])})])
    assert len(entries) == 2, entries


# ------------------------------------------------------------------ the compiler's weighted cells
def _wtable(n=4000, groups=("high", "low", "mid"), cell_groups=((0, 1), (0, 1, 2)), labelled=(True, True)):
    """A uniform in [0, 1); H the facet (inner, outer); G the group; B = 1 + 2 A + group offset + noise. The compiler's
    weight columns __adfri_q0_f{cell}_g{group} for the groups of each cell; display names (AxisTitle) where labelled."""
    from RootInteractive.Tools.pandaTools import initMetadata
    rng = np.random.default_rng(11)
    d = pd.DataFrame({"A": rng.random(n), "H": np.where(rng.random(n) < 0.5, "inner", "outer"),
                      "G": np.array(groups)[rng.integers(0, len(groups), n)]})
    d["B"] = 1 + 2 * d.A + d.G.map({g: 0.5 * k for k, g in enumerate(groups)}) + rng.normal(0, 0.2, n)
    for fi, h in enumerate(["inner", "outer"]):
        for gi in cell_groups[fi]:
            d[f"__adfri_q0_f{fi}_g{gi}"] = ((d.H == h) & (d.G == groups[gi])).astype(float)
    initMetadata(d)
    for fi in range(2):
        if labelled[fi]:
            for gi in cell_groups[fi]:
                d.meta.metaData[f"__adfri_q0_f{fi}_g{gi}.AxisTitle"] = groups[gi]
    return d


def _quiet(build):
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    before = sa.show
    sa.show = lambda *a, **k: None
    try:
        return build(sa.bokehDrawSA.fromArray)
    finally:
        sa.show = before


def _compiler_page(cell_groups=((0, 1), (0, 1, 2)), labelled=(True, True), extra_layout=None, y_axis_type=None):
    """The compiler's grouped, faceted profile (adfri_compiler.py, the weighted profile, as in stages 9 and 10), with
    RootInteractive's default colours and markers: one weight parameter per cell over its own groups."""
    params, histograms, figures = [], [], []
    for fi in range(2):
        factors = [f"__adfri_q0_f{fi}_g{gi}" for gi in cell_groups[fi]]
        params.append({"name": f"__adfri_q0_f{fi}_weights", "value": list(factors), "options": list(factors)})
        histograms.append({"name": f"adfri_profile_0_{fi}", "variables": ["B", "A"], "nbins": [8, 10],
                           "range": [[0, 5], [0, 1]], "axis": [0], "unbinned_projections": True,
                           "weights": f"__adfri_q0_f{fi}_weights"})
        options = {"source": f"adfri_profile_0_{fi}_0", "filter": "entries >= 2", "errY": "std/sqrt(entries - 1)"}
        if y_axis_type:
            options["y_axis_type"] = y_axis_type
        figures.append([["bin_center_1"], ["mean"], options])
    layout = {"cells": [[0, 1]], "columnHeadings": ["H=inner", "H=outer"], "xTitle": "A", "yTitle": "mean(B)"}
    layout.update(extra_layout or {})
    return _quiet(lambda fromArray: fromArray(
        _wtable(cell_groups=cell_groups, labelled=labelled), None, figures, [["range", ["A"]]], parameterArray=params,
        histogramArray=histograms, widgetLayout=[[0]], layout={"facetGrid": layout}))


def _cell_looks(page):
    """{column: (colour, marker)} the cells draw each of their weight columns with (their maps, first listing)."""
    from bokeh.models import GlyphRenderer
    out = {}
    for r in page.pAll.references():
        if not (isinstance(r, GlyphRenderer) and type(r.glyph).__name__ == "Scatter"
                and type(r.data_source).__name__ != "LegendRows"):
            continue
        c, m = r.glyph.fill_color["transform"], r.glyph.marker["transform"]
        for j, f in enumerate(c.factors):
            mk = list(m.factors).index(f)
            out.setdefault(str(f), (c.palette[j], m.markers[mk]))
    return out


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
def test_named_and_unnamed_weights_on_one_page_never_share_a_look():
    """Review of stage 10, finding S10-F2 (a take-back check that failed no test): the first cell's weights have display
    names (high, low), the second cell's none. Each of the four weight columns has its own colour and marker: the
    display names and the positions are numbered in one list for the page."""
    looks = _cell_looks(_compiler_page(cell_groups=((0, 1), (0, 1)), labelled=(True, False)))
    assert sorted(looks) == sorted(f"__adfri_q0_f{fi}_g{gi}" for fi in range(2) for gi in range(2)), looks
    assert len(set(looks.values())) == 4, looks


# ------------------------------------------------------------------ cellTexts in Python
def _build_error(make):
    try:
        make()
        return None
    except Exception as exc:                                    # noqa: BLE001 - the signature names the exception
        last = traceback.extract_tb(exc.__traceback__)[-1]
        return type(exc).__name__, str(exc), f"{Path(last.filename).name}:{last.name}"


UNKNOWN_KEY = "facetGrid: unknown key 'cellTexts'"


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("texts,named", [
    pytest.param([["", "(no data)", "x"]], ["cellTexts", "shape of cells"], id="too_many_in_a_row"),
    pytest.param([[""], [""]], ["cellTexts", "shape of cells"], id="too_many_rows"),
    pytest.param("(no data)", ["cellTexts", "shape of cells"], id="not_a_list"),
    pytest.param([["", 3]], ["cellTexts", "text", "3"], id="not_a_text")])
@pytest.mark.xfail(**STRICT)
def test_a_wrong_cell_text_is_refused_by_name(texts, named):
    error = _build_error(lambda: _compiler_page(cell_groups=((0, 1), (0, 1)), extra_layout={"cellTexts": texts}))
    known_defect(error is not None and error[1].startswith(UNKNOWN_KEY), "PH3-5: facetGrid has no key cellTexts")
    assert error is not None and error[0] == "ValueError" and all(n in error[1] for n in named), error


@UNIT
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_a_cell_text_is_in_the_cell_asked_for_only():
    """cellTexts [["", "(no data)"]]: one text, "(no data)", in the second cell; None and "" give none."""
    from bokeh.models import Label, Plot
    error = _build_error(lambda: _compiler_page(cell_groups=((0, 1), (0, 1)),
                                                extra_layout={"cellTexts": [[None, "(no data)"]]}))
    known_defect(error is not None and error[1].startswith(UNKNOWN_KEY), "PH3-5: facetGrid has no key cellTexts")
    page = _compiler_page(cell_groups=((0, 1), (0, 1)), extra_layout={"cellTexts": [["", "(no data)"]]})
    plots = [m for m in page.pAll.references() if isinstance(m, Plot) and m.name != "facet_grid_legend"]
    texts = {p.title.text: [a.text for a in p.center if isinstance(a, Label) and a.name == "facet_cell_text"]
             for p in plots}
    assert texts == {"H=inner": [], "H=outer": ["(no data)"]}, texts


# ------------------------------------------------------------------ Chromium
LOOKS = r"""() => {
  // what the cells draw each label with, and what the grid legend's rows draw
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
    const column = Array.from(r.data_source.get_column(item.label.field) ?? []).map(String);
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
  return {cells, legend};
}"""

STRIP = r"""() => {
  const views = []; const walk = v => { views.push(v); for (const c of (v.child_views ?? [])) walk(c); };
  for (const v of Object.values(Bokeh.index)) walk(v);
  const strip = views.find(v => v.model.name === 'facet_grid_legend' && v.model.type === 'Figure');
  const r = strip.el.getBoundingClientRect();
  return {x: r.x, y: r.y, width: r.width, height: r.height};
}"""

FRAMES = r"""() => {
  // the plot area (frame) of each cell on the page, by its title
  const views = []; const walk = v => { views.push(v); for (const c of (v.child_views ?? [])) walk(c); };
  for (const v of Object.values(Bokeh.index)) walk(v);
  const out = {};
  for (const v of views.filter(v => v.model.type === 'Figure' && v.model.name !== 'facet_grid_legend' && v.frame)) {
    const r = v.el.getBoundingClientRect(), b = v.frame.bbox;
    out[v.model.title.text] = {x: r.x + b.x0, y: r.y + b.y0, width: b.width, height: b.height};
  }
  return out;
}"""

BANDS = r"""() => {
  // per weight: the colour its markers are drawn with, and the fill colour of its visible band
  const all = window.__riH.models();
  const out = {markers: {}, bands: {}};
  for (const r of all.filter(m => m.type === 'GlyphRenderer' && m.visible)) {
    const name = r.data_source.name ?? '';
    // a band of weight w draws from a source named "<rows>#patches w#band" (addBands, addSeriesGlyphs)
    if (r.glyph.type === 'Patches' && name.includes('#patches ')) out.bands[name.split('#patches ')[1].replace('#band', '')] = r.glyph.fill_color.value;
    if (r.glyph.type === 'Scatter' && r.data_source.type !== 'LegendRows') {
      const spec = r.glyph.fill_color;
      for (const w of Array.from(r.data_source.get_column('weights') ?? []).map(String))
        out.markers[w] = spec.transform ? spec.transform.v_compute([w])[0] : spec.value;
    }
  }
  return out;
}"""

SET = r"""async (a) => {
  const w = window.__riH.models().filter(m => 'value' in m && m.js_property_callbacks && (m.name === a.name || (m.name == null && m.title === a.name)));
  if (w.length !== 1) throw Error('widget identity: ' + a.name + ': ' + w.length);
  w[0].value = a.value;
  await new Promise(resolve => setTimeout(resolve, 0));
  return true;
}"""

ZOOM = r"""(a) => {
  // zoom or pan: set the shared Y range of the cells (all cells share it, stage 7)
  const all = window.__riH.models();
  const fig = all.find(m => m.type === 'Figure' && m.title && m.title.text === a.title);
  fig.y_range.start = a.start; fig.y_range.end = a.end;
  return [fig.y_range.start, fig.y_range.end];
}"""


def _open(headless_session, tmp_path, page_model, tag):
    from bokeh.io import save
    from bokeh.resources import INLINE
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_display import _open_browser_page
    p = tmp_path / f"legend_shared_{tag}.html"
    save(page_model.pAll, filename=str(p), resources=INLINE, title="legend shared")
    return _open_browser_page(headless_session, p)


def _strip_pixels(page, colours):
    from PIL import Image
    image = Image.open(io.BytesIO(page.screenshot(clip=page.evaluate(STRIP)))).convert("RGB")
    pixels = np.asarray(image).reshape(-1, 3).astype(int)
    return {c: int((np.abs(pixels - np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)])).max(axis=1) <= 3).sum())
            for c in colours}


def _text_box(page, frame):
    """The box of the grey text's pixels in a cell's plot area, relative to its centre: (dx, dy, number of pixels)."""
    from PIL import Image
    image = Image.open(io.BytesIO(page.screenshot(clip=frame))).convert("RGB")
    px = np.asarray(image).astype(int)
    grey = (np.abs(px - np.array(TEXT_GREY)).max(axis=2) <= 30) & (np.ptp(px, axis=2) <= 6)
    edge = max(1, int(round(4 * image.width / frame["width"])))   # the frame's edges (axis lines) are not the text
    grey[:edge, :] = grey[-edge:, :] = False
    grey[:, :edge] = grey[:, -edge:] = False
    ys, xs = np.nonzero(grey)
    if len(xs) < 20:
        return None, None, int(len(xs))
    scale = image.width / frame["width"]
    return ((xs.min() + xs.max()) / 2 / scale - frame["width"] / 2,
            (ys.min() + ys.max()) / 2 / scale - frame["height"] / 2, int(len(xs)))


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.xfail(**STRICT)
def test_browser_cells_that_share_some_groups_list_each_group_once(headless_session, tmp_path):
    """Chromium, the compiler's page with the groups {high, low} in one cell and {high, low, mid} in the other (a group
    missing in a cell, as dfdraw's grids are): the grid legend lists high, low and mid once each, each row drawn as the
    cells draw that group; each colour is drawn in the strip; no console error."""
    ctx, page, errors = _open(headless_session, tmp_path, _compiler_page(), "subset")
    try:
        page.wait_for_timeout(300)
        state = page.evaluate(LOOKS)
        labels = [r[0] for r in state["legend"]]
        known_defect(sorted(labels) == ["high", "high", "low", "low", "mid"],
                     f"PH3-1: the groups both cells have are listed twice in the grid legend: {labels}")
        assert labels == ["high", "low", "mid"], labels
        assert all(len(v) == 1 for v in state["cells"].values()), state["cells"]
        assert all(state["cells"][r[0]] == [json.dumps(r[1:], separators=(",", ":"))] for r in state["legend"]), state
        drawn = _strip_pixels(page, sorted({r[1] for r in state["legend"]}))
        assert all(n >= 10 for n in drawn.values()), drawn
        (tmp_path / "legend_shared_subset.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.facet_grid")
@pytest.mark.parametrize("y_axis_type", ["linear", "log"])
@pytest.mark.xfail(**STRICT)
def test_browser_a_cell_text_stays_in_the_middle_of_its_cell(headless_session, tmp_path, y_axis_type):
    """Chromium: "(no data)" in the second cell only. Its pixels are centred in the cell's plot area (within 4 pixels)
    when the page opens, after a zoom and after a pan of the shared Y range, and after the page is made wider; the
    first cell has no such text; no console error. On a log axis, the middle of the data range is far from the middle
    of the plot area (the proposal's review, finding S11-F1)."""
    error = _build_error(lambda: _compiler_page(cell_groups=((0, 1), (0, 1)),
                                                extra_layout={"cellTexts": [["", "(no data)"]]}, y_axis_type=y_axis_type))
    known_defect(error is not None and error[1].startswith(UNKNOWN_KEY), "PH3-5: facetGrid has no key cellTexts")
    page_model = _compiler_page(cell_groups=((0, 1), (0, 1)), extra_layout={"cellTexts": [["", "(no data)"]]},
                                y_axis_type=y_axis_type)
    ctx, page, errors = _open(headless_session, tmp_path, page_model, f"text_{y_axis_type}")
    try:
        page.set_viewport_size({"width": 900, "height": 700})
        page.wait_for_timeout(500)
        steps = [("open", None), ("zoom", (1.5, 4.0)), ("pan", (2.5, 5.0)), ("wider", None)]
        for step, rng in steps:
            if rng is not None:
                page.evaluate(ZOOM, {"title": "H=outer", "start": rng[0], "end": rng[1]})
            if step == "wider":
                page.set_viewport_size({"width": 1300, "height": 700})
            page.wait_for_timeout(500)
            frames = page.evaluate(FRAMES)
            dx, dy, n = _text_box(page, frames["H=outer"])
            assert dx is not None and abs(dx) <= 4 and abs(dy) <= 4, (step, dx, dy, n, frames["H=outer"])
            assert _text_box(page, frames["H=inner"])[0] is None, (step, "a text in the first cell")
        (tmp_path / f"legend_shared_text_{y_axis_type}.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@pytest.mark.feature("DISPLAY.band")
def test_browser_bands_keep_their_markers_colour_when_the_selection_changes(headless_session, tmp_path):
    """Review of stage 10, finding S10-F2 (a take-back check that failed no test). Chromium, a weighted profile with
    a band (quantile 0 to quantile 4) and markers (the mean) per weight: for the selections (w0, w1), (w1, w2) and back,
    each weight's band has its markers' colour, and keeps it in every selection; no console error."""
    from RootInteractive.InteractiveDrawing.bokeh.headless.test_headless_phase5_2_band import _from_array, _hist, _table
    figure = [["bin_center_0"], ["quantile_0", "mean"],
              {"source": "hp_1", "upper": ["quantile_4"], "visualization_type": ["band", "scatter"]}]
    page_model = _from_array(_table(), [figure], histograms=[_hist(weights="weights")], weighted=True)
    ctx, page, errors = _open(headless_session, tmp_path, page_model, "bands")
    try:
        page.wait_for_timeout(300)
        seen = {}
        for selection in (["w0", "w1"], ["w1", "w2"], ["w0", "w1"]):
            if seen:
                page.evaluate(SET, {"name": "weights", "value": selection})
                page.wait_for_function("() => Bokeh.documents[0].is_idle")
                page.wait_for_timeout(300)
            state = page.evaluate(BANDS)
            assert sorted(state["bands"]) == selection and sorted(state["markers"]) == selection, (selection, state)
            assert all(state["bands"][w] == state["markers"][w] for w in selection), (selection, state)
            for w in selection:
                assert seen.setdefault(w, state["bands"][w]) == state["bands"][w], (w, seen[w], state["bands"][w])
        assert len(set(seen.values())) == 3, seen
        assert not errors, errors
    finally:
        ctx.close()
