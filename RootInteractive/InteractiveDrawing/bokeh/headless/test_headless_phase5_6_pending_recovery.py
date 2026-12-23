"""PHASE_5_6 group B: a figure that stayed empty after a pending filter recovered (the PHASE_5_4 follow-up N1).

In plain words.
- A filter is "pending" while its pass does not cover the table (PHASE_5_4 iteration 4: the table then gives no rows,
  so the figures are empty, and the statistics say the table is not available).
- When the filter is countable again, its own change must bring the figures back to the recovered selection.
- The defect: if something reads the selection after the filter became countable and before the filter announced its
  change (as the statistics refresh does), the intersection had already counted it, saw nothing pending, and did not
  pass the change on: the histogram of the page stayed empty (0, 0, 0, 0, 0 instead of 2, 0, 1, 0, 0).
- Found and shown by Claude3.RI in the closure review of PHASE_5_4 (test_PHASE_5_4_Iteration4_adversarial_probe,
  probes P1 and P2, 2026-12-22), with a draft fix; the Architect decided to fix it inside PHASE_5_6.
- The test: a page with two range controls a and b and a histogram of x. b is made pending, a moves, b recovers; with
  no read in between, with a read of the selection vector, and with a read of the selected rows. The histogram must
  show the recovered selection, compared with the rows counted directly.
Adapted from Claude3.RI's probe by Claude10.RI, 2026-12-23.
"""
import pytest

from .test_headless_phase5_4_controls import _eval, _node_page, _raw_build
from .test_headless_phase5_4_statistics import _wrap, mixed_table, mixed_widgets
from .test_headless_phase5_4_final import PUBLISHED


class KnownDefect(AssertionError):
    """Raised only when the page shows the exact signature of the registered defect."""


NOT_YET = pytest.mark.xfail(strict=True, raises=KnownDefect, reason="the N1 fix comes with PHASE_5_6 group B")
ARG = {"controls": [], "tables": []}
HIST = [{"name": "hx", "variables": ["x"], "nbins": 5, "range": [0, 1]}]
RECOVERY = _wrap(PUBLISHED + r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = 'basic';
  const x = models.find(m => m.id === st.intersections[0]);
  const A = models.find(m => m.type === 'RangeSlider' && m.name === 'a'), B = models.find(m => m.type === 'RangeSlider' && m.name === 'b');
  const h = models.find(m => m.type === 'HistogramCDS' || m.type === 'HistoNdCDS');
  const bins = () => Array.from(h.get_column('bin_count')).map(Number);
  let emitted = 0; x.change.connect(() => { emitted++ });
  const xs = Array.from(columnOf('x').data.x);
  const refbins = rows => { const o = [0,0,0,0,0]; for (const i of rows) o[Math.min(4, Math.floor(xs[i] * 5))]++; return o };
  await type(B, [0.2, 0.7]);
  const f = ctrl('b'), own = f.as_bits.bind(f);
  f.as_bits = () => new Int32Array(0);                 // b's pass covers no row: b is pending
  await settle([], () => f.change.emit());
  await type(A, [0.3, 0.9]);
  const pending = {bins: bins(), rows: x.get_indices().length, pending: x.pending_filters};
  f.as_bits = own;                                     // b is countable again
  if (arg.read) { x.v_compute(); if (arg.read === 'rows') x.get_indices() }
  emitted = 0;
  await settle([], () => f.change.emit());
  const rows = Array.from(x.get_indices());
  const out = {pending, emitted, after: {bins: bins(), ref: refbins(rows), n: rows.length, pending: x.pending_filters}};
  // the statistics said "incomplete" while b was pending, as they must; acknowledged by its exact words
  await settle([], () => st.schedule());
  out.ack = acknowledge(['^incomplete: table main: ']);
  return out""")


def _page():
    return _raw_build(mixed_table(33), mixed_widgets(), histograms=HIST,
                      figures=[[["x"], ["v"]], [["bin_center"], ["bin_count"], {"source": "hx"}],
                               ["selectionTable", {"name": "seltab"}]])


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.intersection")
@pytest.mark.parametrize("read", [
    None,                                        # no read in between: this path works already (a control)
    pytest.param("vector", marks=NOT_YET),
    pytest.param("rows", marks=NOT_YET)])
def test_n1_a_figure_shows_the_selection_after_a_pending_filter_recovers(node_session, tmp_path, read):
    p, r = _node_page(node_session, tmp_path, f"p56_n1_{read}", _page())
    got = _eval(p, r, RECOVERY, {**ARG, "read": read})
    assert "error" not in got, got
    assert got["ack"]["unexpected"] == [] and got["ack"]["acknowledged"], got["ack"]
    assert got["pending"]["rows"] == 0 and sum(got["pending"]["bins"]) == 0 and got["pending"]["pending"] == 1, got
    after = got["after"]
    assert after["pending"] == 0 and after["n"] > 0, got
    if read is not None and sum(after["bins"]) == 0 and got["emitted"] == 0:
        raise KnownDefect(f"the figure stays empty after the pending filter recovered (read {read}): bins "
                          f"{after['bins']}, the recovered rows give {after['ref']}")
    assert after["bins"] == after["ref"], f"the figure does not show the recovered selection: {got}"
