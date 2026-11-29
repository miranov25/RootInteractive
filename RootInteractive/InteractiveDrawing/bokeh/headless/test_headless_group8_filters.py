"""PHASE_5 group 8: WG-D3 at the level of the selection itself, in Node (Claude10.RI, 2026-11-25).

In plain words: the selection of a page is the intersection of its filters (LazyIntersectionFilter.ts). It counts,
per row, how many filters exclude the row, in words of 32 rows. A range filter gives ceil(n/32) words; a filter whose
rows come as true/false values (a text query, a column of booleans: ColumnFilter) was packed into n/32 + 1 words, one
more when n is a multiple of 32. When such a filter was switched on after a range, the counts grew by one word and
were replaced by new, empty ones: the range was dropped, and switching the range off later lost rows (WG-D3, found in
Chromium by the D1 test T09). Group 8 fixes both halves: the counts keep what they hold when they grow, and the
true/false values are packed into ceil(n/32) words.

The tests build a page of RootInteractive's own models (a table of n rows, a range filter and a column filter, their
intersection) and switch the filters on and off in Node; each state is compared with numpy, row by row. n = 64 (a
multiple of 32, where WG-D3 appeared) and n = 65 (the control). A third test calls the growing of the counts directly,
so each half of the fix has a test that fails when it is taken back.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult

WG_D3 = ("WG-D3 (Group 7, fixed in group 8): a filter of true/false values switched on after a range drops the range "
         "(the counts are replaced by empty ones when they grow), and switching the range off then loses rows")
RANGE = (10.0, 40.0)                                         # the range filter on a = 0, 1, ..., n - 1


def regression(condition: bool, message: str) -> None:
    """After the fix, the exact signature of a fixed defect is a regression: an ordinary failure that names it."""
    if condition:
        raise AssertionError("REGRESSION, a fixed defect is back: " + message)


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


def _document(tmp_path: Path, n: int) -> Path:
    """A table of n rows: a = 0 .. n-1, q = (a is even); a range filter on a, a column filter on q (off at load), and
    their intersection."""
    from bokeh.document import Document
    from bokeh.models import ColumnDataSource
    from RootInteractive.InteractiveDrawing.bokeh.ColumnFilter import ColumnFilter
    from RootInteractive.InteractiveDrawing.bokeh.LazyIntersectionFilter import LazyIntersectionFilter
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    a = np.arange(n, dtype=float)
    cds = ColumnDataSource(data={"a": a, "q": (a % 2 == 0)}, name="g8_table")
    doc = Document()
    doc.add_root(LazyIntersectionFilter(filters=[RangeFilter(source=cds, field="a", range=list(RANGE)),
                                                 ColumnFilter(source=cds, field="q", active=False)],
                                        name="g8_intersection"))
    out = tmp_path / f"group8_wg_d3_{n}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    return out


STATES_JS = """() => {
  const f = window.__riH.models().filter(x => x.type === 'LazyIntersectionFilter' && x.name === 'g8_intersection')[0];
  const [range, column] = f.filters;
  const idx = () => Array.from(f.get_indices());
  const set = (filter, on) => { filter.active = on; if (filter.mark_dirty_source) filter.mark_dirty_source(); filter.change.emit() };
  const out = {};
  out['range'] = idx();
  set(column, true);  out['range and column'] = idx();
  out.words = f.old_values.map(v => v == null ? null : v.length);   // the words of 32 rows each filter gave
  set(range, false);  out['column'] = idx();
  set(range, true);   out['range and column again'] = idx();
  set(column, false); out['range again'] = idx();
  return out }"""

GROW_JS = """() => {
  const f = window.__riH.models().filter(x => x.type === 'LazyIntersectionFilter' && x.name === 'g8_intersection')[0];
  f.get_indices();                                       // the counts of the range filter (column off)
  const before = Array.from(f.counts);
  const grown = Array.from(f.resize_counts(f.counts.length / (f._vectorize ? 8 : 32) + 1));
  return {before, grown, vectorize: Boolean(f._vectorize)} }"""


def _open(node_session, tmp_path, n: int, js: str):
    report = ScenarioResult(id=f"group8/wg_d3/{n} [node]", outdir=str(tmp_path))
    page = node_session.new_page(report)
    page.goto(_document(tmp_path, n))
    page.wait_for_function(page.load_condition)
    got = page.evaluate(js)
    assert not report.page_errors and not report.console_errors, (report.page_errors, report.console_errors)
    return got


def _expected(n: int) -> dict:
    a = np.arange(n, dtype=float)
    r, q = (a >= RANGE[0]) & (a <= RANGE[1]), a % 2 == 0
    rows = lambda m: np.flatnonzero(m).tolist()
    return {"range": rows(r), "range and column": rows(r & q), "column": rows(q), "range and column again": rows(r & q),
            "range again": rows(r)}


@_node
@pytest.mark.feature("FILTER.intersection")
@pytest.mark.parametrize("n", [64, 65], ids=["64_rows_a_multiple_of_32", "65_rows_control"])
def test_wg_d3_a_filter_of_true_false_values_switched_on_after_a_range_keeps_the_range(node_session, tmp_path, n):
    """The range on, then the column filter on, the range off, the range on again, the column off: each state selects
    exactly numpy's rows; and both filters give the same number of words of 32 rows, ceil(n/32)."""
    got, want = _open(node_session, tmp_path, n, STATES_JS), _expected(n)
    words = got.pop("words")
    regression(n % 32 == 0 and words == [n // 32, n // 32 + 1],
               WG_D3 + f"; here the column filter packed into {words[1]} words, the range into {words[0]}")
    assert words == [-(-n // 32)] * 2, f"{n} rows: the filters gave {words} words of 32 rows, {-(-n // 32)} expected"
    if got == want:
        return
    regression(got["range and column"] == want["column"] and got["column"] != want["column"],
               WG_D3 + f"; here {n} rows: the range dropped, then rows lost")
    raise AssertionError(f"{n} rows: the states differ from numpy: "
                         + "; ".join(f"{k}: page {got[k][:12]}, numpy {want[k][:12]}" for k in want if got[k] != want[k]))


@_node
@pytest.mark.feature("FILTER.intersection")
def test_wg_d3_the_counts_keep_what_they_hold_when_they_grow(node_session, tmp_path):
    """The other half of the fix: the counts of the selection grown by one word keep their values (the new word is
    empty). Before, they were replaced by new, empty ones."""
    got = _open(node_session, tmp_path, 64, GROW_JS)
    k = len(got["before"])
    assert any(got["before"]), "precondition: the range filter counted some rows"
    regression(len(got["grown"]) > k and not any(got["grown"]), WG_D3 + "; here the grown counts are all empty")
    assert got["grown"][:k] == got["before"] and not any(got["grown"][k:]) and len(got["grown"]) > k, got
