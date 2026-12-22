"""PHASE_5_4 stage 2a, part 3: the intersection of a table's filters with filters inverted from code, and a table
whose length changes while every control is off, in Node (Claude10.RI, 2026-12-17).

In plain words: every table has one intersection of its filters (LazyIntersectionFilter). It keeps, per row, the
number of filters that reject the row, and selects the rows no filter rejects. Two defects are known (proposal v0.4,
7.4):
- B1: a filter with `invert` set from code (no control sets it; code can) gives wrong rows and wrong counts. One
  inverted filter with raw rows [1, 0, 0] gives [1, 0, 0] instead of [0, 1, 1]; with 256 filters the counts go
  negative; switching `invert` off again leaves wrong counts behind.
- W1: with every control off, a table that grows from 3 to 40 rows keeps the selection of 3 rows.

These tests are written before the fix (part a of stage 2). Each builds a table, a set of range filters with known
raw rows, and the intersection, then runs a sequence of changes: `invert` on and off, a filter switched off while
inverted, `invert` changed while the filter is off, a nested intersection, a table that grows or shrinks. After every
change it reads the intersection in three ways and compares each with numpy:
- the rows (v_compute, one true/false per row; the room after the last row must be false);
- the indices (get_indices);
- the counts (one per row: how many filters reject it), decoded from the intersection's own counter, in both of its
  counting forms (one byte per row below 256 filters, one 32-bit number per row from 256). A count is never negative
  and never spills into the next row's byte.
It also checks that no filter's own bits were changed by the intersection.

The filter's effective pass (proposal 7.4): off: every row passes, whatever `invert` says; on: the filter's own rows,
complemented once when `invert` is set.

    test (proposal 14)  what                                                         at the start commit
    ------------------  -----------------------------------------------------------  ---------------------------
    T35                 B1: one inverted filter; 255, 256 and 257 filters each        fails: wrong rows and counts
                        rejecting every row; invert on/off/on; off while inverted;
                        invert changed while off; a nested intersection
    T35 (control)       the same sequences without any `invert`                       passes (must stay so)
    T36                 W1: every control off, the table grows or shrinks             fails where the length grows
                        (3 -> 4, 3 -> 40 -> 3, 0, 1, 31, 32, 33 rows); one control
                        on while the table changes
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult


def _node():
    """The target, backend and layer marks of a Node test (the feature mark is written out on each test)."""
    def mark(test):
        return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))
    return mark


# ============================================================================================== the page
def _document(tmp_path: Path, tag: str, values, filters: list, inner: list | None = None) -> Path:
    """One table 't' (column v), the range filters `filters` [(name, (lo, hi))], and the intersection 'inter' over
    them. With `inner` (names of some of the filters): those go into an intersection 'inner', which is itself a
    filter of 'inter' (a nested intersection, as a table with a selection table has)."""
    from bokeh.document import Document
    from bokeh.models import ColumnDataSource
    from RootInteractive.InteractiveDrawing.bokeh.LazyIntersectionFilter import LazyIntersectionFilter
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    cds = ColumnDataSource(data={"v": np.asarray(values, dtype=np.float64)}, name="t")
    doc = Document()
    made = {name: RangeFilter(source=cds, field="v", range=[float(lo), float(hi)], name=name) for name, (lo, hi) in filters}
    if inner:
        nested = LazyIntersectionFilter(filters=[made[n] for n in inner], name="inner")
        outer = [nested] + [f for n, f in made.items() if n not in inner]
    else:
        outer = list(made.values())
    doc.add_root(LazyIntersectionFilter(filters=outer, name="inter"))
    out = tmp_path / f"p54_intersection_{tag}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    return out


SEQUENCE_JS = r"""async (arg) => {
  const models = window.__riH.models();
  const byName = n => { const s = models.filter(m => m.name === n); if (s.length !== 1) throw Error(s.length + ' x ' + n); return s[0] };
  const inter = byName('inter'), table = byName('t');
  const children = models.filter(m => m.type === 'RangeFilter');
  const snapshot = () => children.map(f => { const b = f.as_bits(null); return b == null ? null : Array.from(b) });
  const read = () => {
    const n = table.get_length();
    const vec = inter.v_compute();
    const rows = [], extra = [];
    for (let i = 0; i < vec.length; i++) { if (vec[i]) { if (i < n) rows.push(i); else extra.push(i) } }
    const indices = Array.from(inter.get_indices());
    // the counts, one per row, in the intersection's own form: below 256 filters one byte per row, four rows per
    // 32-bit number (row r: byte r % 4 of number floor(r / 4)); from 256 filters one 32-bit number per row
    const c = inter.counts, k = inter.filters.length, counts = [];
    if (c != null) for (let i = 0; i < n; i++) {
      if (k < 256) { const w = Math.floor(i / 4); counts.push(w < c.length ? (c[w] >>> (8 * (i % 4))) & 0xff : null) }
      else counts.push(i < c.length ? c[i] : null);
    }
    // a negative count: in the 32-bit form a negative number; in the byte form it shows as a wrong byte (a count is
    // compared with numpy's), since a top byte of 255 is a valid count of 255
    const negative = (c == null || k < 256) ? 0 : Array.from(c).filter(x => x < 0).length;
    return {n, rows, extra, vector_length: vec.length, indices, counts, negative};
  };
  const out = [];
  try {
    for (const step of arg.steps) {
      if (step.data) {
        table.data = {v: step.data.map(x => x === 'nan' ? NaN : x)};
      } else {
        const targets = step.all ? children : [byName(step.target)];
        for (const f of targets) f.setv(step.props);
      }
      const before = snapshot();
      const got = read();
      got.child_bits_changed = JSON.stringify(before) !== JSON.stringify(snapshot());
      out.push(got);
    }
  } catch (e) { return {error: String(e && e.message || e), done: out} }
  return {steps: out};
}"""


def _run(node_session, tmp_path, tag, values, filters, steps, inner=None) -> dict:
    report = ScenarioResult(id=f"phase5_4/intersection/{tag} [node]", outdir=str(tmp_path))
    page = node_session.new_page(report)
    page.goto(_document(tmp_path, tag, values, filters, inner))
    page.wait_for_function(page.load_condition)
    got = page.evaluate(SEQUENCE_JS, {"steps": steps})
    assert not report.page_errors, report.page_errors
    return got


# ============================================================================================== the numpy model
class Model:
    """The filters as numpy sees them: each filter's raw rows (inside its range, finite values), `active`, `invert`;
    the effective pass of 7.4; the count of rejecting filters per row; the rows the intersection keeps."""

    def __init__(self, values, filters, inner=None):
        self.values = np.asarray(values, dtype=np.float64)
        self.f = {name: {"range": (float(lo), float(hi)), "active": True, "invert": False} for name, (lo, hi) in filters}
        self.inner = list(inner or [])

    def apply(self, step: dict) -> None:
        if "data" in step:
            self.values = np.asarray([np.nan if x == "nan" else x for x in step["data"]], dtype=np.float64)
            return
        for name in (self.f if step.get("all") else [step["target"]]):
            for k, v in step["props"].items():
                self.f[name][k] = v

    def _raw(self, name) -> np.ndarray:
        lo, hi = self.f[name]["range"]
        v = self.values
        with np.errstate(invalid="ignore"):
            return np.isfinite(v) & (v >= lo) & (v <= hi) if lo <= hi else np.zeros(len(v), bool)

    def passes(self, name) -> np.ndarray:
        s = self.f[name]
        if not s["active"]:
            return np.ones(len(self.values), bool)
        raw = self._raw(name)
        return ~raw if s["invert"] else raw

    def outer_children(self) -> list:
        return (["inner"] if self.inner else []) + [n for n in self.f if n not in self.inner]

    def pass_of(self, child) -> np.ndarray:
        if child == "inner":
            return np.logical_and.reduce([self.passes(n) for n in self.inner])
        return self.passes(child)

    def expected(self) -> dict:
        n = len(self.values)
        ps = [self.pass_of(c) for c in self.outer_children()]
        counts = np.sum([~p for p in ps], axis=0).astype(int) if ps else np.zeros(n, int)
        rows = np.flatnonzero(counts == 0).tolist()
        return {"n": n, "rows": rows, "counts": counts.tolist()}


def _problems(got: dict, want: dict, label: str, counted: bool) -> list:
    bad = []
    if got["n"] != want["n"]:
        bad.append(f"{label}: the table has {got['n']} rows, numpy {want['n']}")
    if got["rows"] != want["rows"]:
        bad.append(f"{label}: rows {got['rows'][:12]}{'...' if len(got['rows']) > 12 else ''} ({len(got['rows'])}), "
                   f"numpy {want['rows'][:12]}{'...' if len(want['rows']) > 12 else ''} ({len(want['rows'])})")
    if got["extra"]:
        bad.append(f"{label}: {len(got['extra'])} positions after the last row are selected")
    if got["vector_length"] < want["n"]:
        bad.append(f"{label}: the vector has {got['vector_length']} entries for {want['n']} rows")
    if got["indices"] != want["rows"]:
        bad.append(f"{label}: indices {got['indices'][:12]} ({len(got['indices'])}), numpy {want['rows'][:12]} "
                   f"({len(want['rows'])})")
    if got["negative"]:
        bad.append(f"{label}: {got['negative']} negative numbers in the counter")
    # iteration 2c (2C-07, stage 2 item 7): the counts are required, one per row, also for a table of 0 rows (before, an
    # empty or short list was accepted)
    if counted and len(got["counts"]) != want["n"]:
        bad.append(f"{label}: {len(got['counts'])} row counts for {want['n']} rows")
    elif counted and got["counts"] != want["counts"]:
        diff = [i for i, (a, b) in enumerate(zip(got["counts"], want["counts"])) if a != b]
        bad.append(f"{label}: counts differ at {len(diff)} rows, e.g. row {diff[0] if diff else '?'}: "
                   f"{got['counts'][diff[0]] if diff else '?'} rejecting filters, numpy "
                   f"{want['counts'][diff[0]] if diff else '?'}")
    if got.get("child_bits_changed"):
        bad.append(f"{label}: reading the intersection changed a filter's own bits")
    return bad


def _check(got: dict, model: Model, steps: list, counted: bool = True) -> list:
    if "error" in got:
        return [f"the page failed after {len(got.get('done', []))} steps: {got['error']}"]
    bad = []
    # iteration 2c (2C-07, stage 2 item 7): one record per step (before, zip() stopped at the shorter list)
    if len(got["steps"]) != len(steps):
        bad.append(f"{len(got['steps'])} records for {len(steps)} steps")
    for k, (step, g) in enumerate(zip(steps, got["steps"])):
        model.apply(step)
        bad += _problems(g, model.expected(), f"step {k} {_say(step)}", counted)
    return bad


def _say(step: dict) -> str:
    if "data" in step:
        return f"(table of {len(step['data'])} rows)"
    return f"({'every filter' if step.get('all') else step['target']}: {step['props']})"


# ============================================================================================== T35: B1
OPEN = (-1e300, 1e300)       # keeps every finite row (the JSON of a document has no infinity)
EMPTY = (2.0, 1.0)           # crossed ends: keeps no row


@pytest.mark.feature("FILTER.intersection")
@_node()
@pytest.mark.parametrize("invert", [True, False], ids=["inverted", "control_not_inverted"])
def test_t35_one_filter_inverted_from_code(node_session, tmp_path, invert):
    """T35, B1 (proposal 7.4): one filter on [0.5, 2, 3] cut to [0, 1] has raw rows [0]; inverted from code it keeps
    rows [1, 2]. Then `invert` off, on again; the filter off while inverted, on again; `invert` changed while the
    filter is off. The control runs the same sequence with `invert` always false (passes today)."""
    values = [0.5, 2.0, 3.0]
    filters = [("f0", (0.0, 1.0))]
    flip = (lambda v: {"invert": v}) if invert else (lambda v: {"invert": False})
    steps = [{"target": "f0", "props": flip(True)}, {"target": "f0", "props": flip(False)},
             {"target": "f0", "props": flip(True)}, {"target": "f0", "props": {"active": False}},
             {"target": "f0", "props": flip(False)}, {"target": "f0", "props": flip(True)},
             {"target": "f0", "props": {"active": True}}]
    got = _run(node_session, tmp_path, f"one_{invert}", values, filters, steps)
    bad = _check(got, Model(values, filters), steps)
    assert not bad, "\n".join(bad)


@pytest.mark.feature("FILTER.intersection")
@_node()
@pytest.mark.parametrize("k", [255, 256, 257])
@pytest.mark.parametrize("invert", [True, False], ids=["inverted", "control_not_inverted"])
def test_t35_every_filter_rejects_every_row(node_session, tmp_path, k, invert):
    """T35, B1: k filters (255: one byte per row; 256 and 257: one number per row), each rejecting every one of 33
    rows: open ranges inverted from code (the control: empty ranges, not inverted). The count of every row is k,
    never negative, never spilling into the next row; then one filter off (k - 1), `invert` off on all (inverted case:
    every row kept), on again (k), and the first filter on again."""
    values = [0.03 * i for i in range(33)]
    rng = OPEN if invert else EMPTY
    filters = [(f"f{i:03d}", rng) for i in range(k)]
    if invert:
        steps = [{"all": True, "props": {"invert": True}}, {"target": "f000", "props": {"active": False}},
                 {"all": True, "props": {"invert": False}}, {"all": True, "props": {"invert": True}},
                 {"target": "f000", "props": {"active": True}}]
    else:
        steps = [{"all": True, "props": {"active": True}}, {"target": "f000", "props": {"active": False}},
                 {"target": "f000", "props": {"active": True}}]
    got = _run(node_session, tmp_path, f"k{k}_{invert}", values, filters, steps)
    bad = _check(got, Model(values, filters), steps)
    assert not bad, "\n".join(bad[:8])


@pytest.mark.feature("FILTER.intersection")
@_node()
@pytest.mark.parametrize("invert", [True, False], ids=["inverted", "control_not_inverted"])
def test_t35_a_nested_intersection_follows_the_same_rule(node_session, tmp_path, invert):
    """T35, B1: an intersection 'inner' of two filters is itself a filter of the table's intersection, beside a third
    filter (a table with a selection table, proposal 7.4). One filter of 'inner' is inverted from code, off, on; the
    outer rows follow numpy. The counts of the outer intersection count 'inner' as one filter. Control: no invert."""
    values = [0.05, 0.15, 0.35, 0.55, 0.75, 0.95, 0.99]
    filters = [("a", (0.0, 0.6)), ("b", (0.1, 1.0)), ("c", (0.0, 0.9))]
    flip = (lambda v: {"invert": v}) if invert else (lambda v: {"invert": False})
    steps = [{"target": "a", "props": flip(True)}, {"target": "a", "props": {"active": False}},
             {"target": "a", "props": {"active": True}}, {"target": "a", "props": flip(False)},
             {"target": "c", "props": flip(True)}]
    got = _run(node_session, tmp_path, f"nested_{invert}", values, filters, steps, inner=["a", "b"])
    bad = _check(got, Model(values, filters, inner=["a", "b"]), steps)
    assert not bad, "\n".join(bad)


# ============================================================================================== T36: W1
def _series(n: int) -> list:
    return [round(0.031 * i % 1.0, 6) for i in range(n)]


LENGTHS = [(3, [4]), (3, [40, 3]), (3, [0, 1]), (31, [32, 33]), (33, [32, 31]), (1, [0, 33])]


@pytest.mark.feature("FILTER.intersection")
@_node()
@pytest.mark.parametrize("start,then", LENGTHS, ids=[f"{a}_to_{'_'.join(map(str, b))}" for a, b in LENGTHS])
def test_t36_every_control_off_and_the_table_changes_length(node_session, tmp_path, start, then):
    """T36, W1 (proposal 7.4): two filters, both off (every row selected); the table is replaced by one of another
    length (the lengths 0, 1, 31, 32, 33 cross the 32-row words). After each replacement the intersection selects
    every row of the new table: rows, indices, vector, counts. Today the selection keeps the old length."""
    filters = [("f0", (0.2, 0.6)), ("f1", (0.0, 0.5))]
    steps = [{"all": True, "props": {"active": False}}] + [{"data": _series(n)} for n in then]
    got = _run(node_session, tmp_path, f"off_{start}_{'_'.join(map(str, then))}", _series(start), filters, steps)
    bad = _check(got, Model(_series(start), filters), steps)
    assert not bad, "\n".join(bad)


@pytest.mark.feature("FILTER.intersection")
@_node()
@pytest.mark.parametrize("start,then", LENGTHS, ids=[f"{a}_to_{'_'.join(map(str, b))}" for a, b in LENGTHS])
def test_t36_one_control_on_while_the_table_changes_length(node_session, tmp_path, start, then):
    """T36: the same replacements with one filter on (cut [0.2, 0.6]) and one off: the rows are the cut's rows of the
    new table, also after the second filter is switched on."""
    filters = [("f0", (0.2, 0.6)), ("f1", (0.0, 0.5))]
    steps = ([{"target": "f1", "props": {"active": False}}] + [{"data": _series(n)} for n in then]
             + [{"target": "f1", "props": {"active": True}}])
    got = _run(node_session, tmp_path, f"on_{start}_{'_'.join(map(str, then))}", _series(start), filters, steps)
    bad = _check(got, Model(_series(start), filters), steps)
    assert not bad, "\n".join(bad)


# ============================================================================================== the checks themselves
@pytest.mark.headless_unit
@pytest.mark.feature("FILTER.intersection")
def test_t35_the_check_catches_wrong_rows_negative_counts_and_a_changed_child():
    """Negative controls of the check: a page result with the B1 rows, a negative count, a spilled count, a selected
    position after the last row, or a filter's bits changed by the intersection is refused. Passes today."""
    model = Model([0.5, 2.0, 3.0], [("f0", (0.0, 1.0))])
    step = {"target": "f0", "props": {"invert": True}}
    good = {"n": 3, "rows": [1, 2], "extra": [], "vector_length": 32, "indices": [1, 2], "counts": [1, 0, 0],
            "negative": 0, "child_bits_changed": False}
    assert _check({"steps": [good]}, Model([0.5, 2.0, 3.0], [("f0", (0.0, 1.0))]), [step]) == []
    for change in ({"rows": [0], "indices": [0], "counts": [0, 1, 1]}, {"negative": 1}, {"counts": [1, 256, 0]},
                   {"extra": [3]}, {"child_bits_changed": True}, {"vector_length": 2}):
        bad = dict(good, **change)
        assert _check({"steps": [bad]}, Model([0.5, 2.0, 3.0], [("f0", (0.0, 1.0))]), [step]), change
    assert model.expected()["rows"] == [0]
