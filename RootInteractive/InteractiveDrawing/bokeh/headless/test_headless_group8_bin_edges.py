"""PHASE_5 group 8: H-BE2, a histogram range a few float steps wide, in Node, for both histogram models (Claude10.RI,
2026-11-25).

In plain words: a range so narrow that its bins' edges are not strictly increasing in binary64 (the live log-ratio of
A+A against A, whose values differ only in the last float steps) was refused by the page (RangeError) and its plots
were not drawn (H-BE2, found in Chromium by the D1 test T04). The Architect decided (AD-G7-2) to treat it like two
equal ends, NumPy's rule of L-46 extended: the range [m - 0.5, m + 0.5] around its middle m = lo + (hi - lo) / 2.

The tests build a page of RootInteractive's own models in Node: a table whose column holds five values one float step
apart around 1, and four values spread over [0, 8] (the control), a 1D histogram (HistogramCDS) and an N-D one
(HistoNdCDS), each with its automatic range and with the same narrow range given explicitly. The edges and the counts
are compared with numpy (dashboards/invariance_oracle.py with the same rule, and numpy.linspace's edges).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.dashboards import invariance_oracle as O
from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import histograms as H

H_BE2 = ("H-BE2 (Group 7, fixed in group 8): a histogram range a few float steps wide is refused (RangeError: its bin "
         "edges are not strictly increasing in binary64) and the histogram is not drawn")
NBINS = 120
NARROW = np.array([np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), np.nextafter(np.nextafter(1.0, 2.0), 2.0),
                   1.0])
WIDE = np.array([0.0, 2.5, 8.0, 3.0, 1.0])


def regression(condition: bool, message: str) -> None:
    """After the fix, the exact signature of a fixed defect is a regression: an ordinary failure that names it."""
    if condition:
        raise AssertionError("REGRESSION, a fixed defect is back: " + message)


def _node(test):
    return pytest.mark.node_histograms(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


def _document(tmp_path: Path, values: np.ndarray, explicit) -> Path:
    from bokeh.document import Document
    from bokeh.models import ColumnDataSource
    from RootInteractive.InteractiveDrawing.bokeh.HistogramCDS import HistogramCDS
    from RootInteractive.InteractiveDrawing.bokeh.HistoNdCDS import HistoNdCDS
    cds = ColumnDataSource(data={"x": values}, name="g8_table")
    doc = Document()
    doc.add_root(HistogramCDS(source=cds, sample="x", nbins=NBINS, name="g8_h1",
                              range=None if explicit is None else list(explicit)))
    doc.add_root(HistoNdCDS(source=cds, sample_variables=["x"], nbins=[NBINS], name="g8_hn",
                            range=None if explicit is None else [list(explicit)]))
    out = tmp_path / f"group8_h_be2_{'auto' if explicit is None else 'explicit'}_{values.size}_{float(values[2])!r}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    return out


READ_JS = """() => {
  const one = name => window.__riH.models().filter(m => m.name === name)[0];
  const out = {};
  for (const [name, bottom, top] of [['g8_h1', 'bin_bottom', 'bin_top'], ['g8_hn', 'bin_bottom_0', 'bin_top_0']]) {
    try {
      const h = one(name), b = Array.from(h.get_column(bottom)), t = Array.from(h.get_column(top));
      out[name] = {edges: b.concat([t[t.length - 1]]), count: Array.from(h.get_column('bin_count'))};
    } catch (e) { out[name] = {error: String(e)} } }
  return out }"""


def _read(node_session, tmp_path, values, explicit):
    report = ScenarioResult(id=f"group8/h_be2 [node]", outdir=str(tmp_path))
    page = node_session.new_page(report)
    page.goto(_document(tmp_path, values, explicit))
    page.wait_for_function(page.load_condition)
    return page.evaluate(READ_JS)


@_node
@pytest.mark.feature("HIST.histogram_1d")
@pytest.mark.feature("HIST.histogram_nd")
@pytest.mark.parametrize("values", [NARROW, WIDE], ids=["five_values_one_float_step_apart", "control_values_over_0_8"])
@pytest.mark.parametrize("explicit", [None, "the_values_range"], ids=["automatic_range", "explicit_range"])
def test_h_be2_a_range_a_few_float_steps_wide_is_drawn_around_its_middle(node_session, tmp_path, values, explicit):
    """Both histogram models, with the automatic range and with the values' range given explicitly: the edges equal
    numpy.linspace over the range the rule gives (for the narrow values [m - 0.5, m + 0.5]; for the control the
    values' range itself), and every count equals numpy's."""
    lo, hi = float(values.min()), float(values.max())
    if values is NARROW:
        with pytest.raises(ValueError):                    # precondition: numpy's edges are not strictly increasing
            H.canonical_edges(NBINS, lo, hi)
    rng = O.axis_range(values, np.ones(values.size, bool), NBINS)
    want_edges = H.canonical_edges(NBINS, *rng)
    want_count = H.counts([values], [NBINS], [rng], mask=np.ones(values.size, bool))
    got = _read(node_session, tmp_path, values, None if explicit is None else (lo, hi))
    for name, g in got.items():
        regression("error" in g and "not strictly increasing" in g["error"], H_BE2 + f"; here {name}: {g.get('error')}")
        assert "error" not in g, (name, g)
        np.testing.assert_array_equal(np.asarray(g["edges"], float), want_edges, err_msg=f"{name}: the edges")
        np.testing.assert_array_equal(np.asarray(g["count"], float), want_count, err_msg=f"{name}: the counts")
    if values is NARROW:
        middle = lo + (hi - lo) / 2
        assert rng == (middle - 0.5, middle + 0.5) and want_count.sum() == values.size, (rng, want_count.sum())


def _one_step_apart(around: float) -> np.ndarray:
    a = float(around)
    return np.array([a, np.nextafter(a, np.inf), np.nextafter(np.nextafter(a, np.inf), np.inf)])


@_node
@pytest.mark.feature("HIST.histogram_1d")
@pytest.mark.feature("HIST.histogram_nd")
@pytest.mark.parametrize("around", [1e15, 1e16, 1e18], ids=["1e15", "1e16", "1e18_timestamps_in_ns"])
def test_h_be2_the_limit_a_range_too_narrow_even_around_its_middle_is_refused_by_name(node_session, tmp_path, around):
    """The stated limit of the narrow-range rule (group 8 revision 1, review finding G8-F3 of GPT33.RI; the Architect's
    choice: state the limit). Where a float step is as large as the widening (values near 1e15 and above, with 120
    bins), [m - 0.5, m + 0.5] has no strictly increasing edges either, or rounds to one value. Both histogram models
    then refuse the range by name (a RangeError naming the histogram), as they did before group 8; numpy's own rule
    for two equal ends fails the same way there. A value range so narrow at such magnitudes is not supported."""
    values = _one_step_apart(around)
    lo, hi = float(values.min()), float(values.max())
    m = lo + (hi - lo) / 2
    with pytest.raises(ValueError):                    # precondition: no strictly increasing edges, even around m
        H.canonical_edges(NBINS, m - 0.5, m + 0.5)
    got = _read(node_session, tmp_path, values, None)
    for name, g in got.items():
        assert "error" in g and "RangeError" in g["error"] and name in g["error"], (name, g)
