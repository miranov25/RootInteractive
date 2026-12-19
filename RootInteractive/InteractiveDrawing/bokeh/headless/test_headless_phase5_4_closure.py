"""PHASE_5_4 iteration 2c-a (Claude10.RI, 2026-12-19): the failing witnesses of the iteration 2 consolidated review
(GPT42.RI, 2026-12-19, "CHANGES NEEDED", closing items 2C-01 to 2C-13), written before the fixes of iteration 2c-b.

In plain words. The review found places where the page can show a wrong selection or wrong numbers as if they were
right, and places where our own test tools would accept such a wrong result. Each test here builds the smallest case
the review describes and compares the page (or the test tool) with the answer worked out independently:
- **Product code** (the page): an unfinished filter shown as a valid selection (2C-01), a filter that keeps reading its
  old table after its table is exchanged (2C-01), damaged row counts or row lists not found by the checks (2C-02),
  missing values of a mixed list (2C-09), a query editor that shows another query than the one applied (2C-10), old
  numbers left in the selection table when a table cannot be counted, and counts taken from the wrong table (2C-11),
  table lines in only one of several tabs, a table without a figure, a control on a joined view (2C-12).
- **Test tools** (the comparisons of the invariance tests): a raw selection made of 0.5 instead of true (2C-03), a
  fractional number of bins and a repeated cell of an N-dimensional histogram with other edges (2C-05), a wrong
  "all controls" row of the selection table (2C-06), a required check marked "not applicable" without permission, a
  reference without a histogram, a profile or a control left changed after a sweep (2C-07), a deliberate fault
  acknowledged together with an unrelated problem (2C-08). The browser witnesses of 2C-03, 2C-04, 2C-05, 2C-13 and
  the extra replacement steps of 2C-01 are in test_headless_invariance_missing.py (page D4).

Until the fix, each witness is a strict expected failure that fails only with the exact wrong result named in its
message (driver KnownDefect); any other failure, or the problem already gone, fails the test as usual. Iteration 2c-b
removes the marks; the signature then becomes a regression check. The positive cases (what already works and must
keep working: the sparse signed whitelist, the literal text "<NA>", a query given once, linked tables) are ordinary
tests.

Words used: a **pass** is the set of rows one control keeps, packed 32 rows per word; **pending** a filter the table's
intersection has not counted yet; the **aggregate row** the "all controls" row of the selection table.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from .dashboards import invariance_compare as C
from .dashboards import invariance_driver as drv
from .dashboards import invariance_sweep as SW
from .engine.node_session import InvariantViolated
from .oracles import statistics as ST
from .test_headless_phase5_4_controls import _eval, _node_page, _raw_build
from .test_headless_phase5_4_list_rule import _build, _frame
from .test_headless_phase5_4_list_rule import _run as _list_run
from .test_headless_phase5_4_statistics import _page as _stats_page
from .test_headless_phase5_4_statistics import _wrap
from .test_headless_phase5_4_statistics import mixed_table, mixed_widgets

UNIT = pytest.mark.headless_unit
KD = pytest.mark.xfail(strict=True, raises=drv.KnownDefect,
                       reason="iteration 2 review closing item: a strict expected failure until iteration 2c-b")


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


ARG = {"controls": [], "tables": []}


# ============================================================================================== 2C-01
W01_PENDING = ("2C-01 (P0): an active filter whose pass never covers the table stays pending for good, and the table's "
               "selection is shown as valid without it (its last complete pass, or none after a change of length): "
               "no problem is named and the table line is not marked")
PENDING_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = 'basic';
  const x = models.find(m => m.id === st.intersections[0]);
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'b'), [0.2, 0.7]);
  const f = ctrl('b'), own = f.as_bits.bind(f), src = columnOf('b'), data0 = src.data;
  const look = () => ({pending: x.pending_filters, rows: selected(), n: x.row_count(),
                       line: named('ri_table_line:main').text, problems: st.ri_problems.slice()});
  const before = look();
  // never covers the table: settled, unfinished
  f.as_bits = () => new Int32Array(Math.max(0, Math.ceil(x.row_count() / 32) - 1));
  if (arg.variant === 'length') {                 // the table grows to 40 rows (its first 7 rows again)
    const grown = {};
    for (const [k, v] of Object.entries(data0)) grown[k] = Array.from(v).concat(Array.from(v).slice(0, 7));
    await settle([], () => { src.data = grown });
  }
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  const during = look();
  f.as_bits = own;
  if (arg.variant === 'length') await settle([], () => { src.data = data0 });
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  const after = look();
  const ack = acknowledge(['^incomplete: table main: ']);
  return {before, during, after, ack}""")


@_node
@KD
@pytest.mark.parametrize("variant", ["same table", "length"])
def test_2c01_an_unfinished_filter_is_never_shown_as_a_valid_selection(node_session, tmp_path, variant):
    """2C-01 (GPT43, GPT46, GPT48): 33 rows; control b cuts to [0.2, 0.7]; then its pass is made one word too short for
    good (an unfinished revision that settles), on the same table or after the table grew to 40 rows. The page must
    not show a selection without b's current pass as valid: the table line is marked (⚠) and a problem names the
    incomplete table (also in the basic mode of a user's page). Repaired, the selection, the line and the problems are
    as before."""
    p, report = _node_page(node_session, tmp_path, f"c01_pending_{variant[0]}", _stats_page(mixed_table(33), mixed_widgets()))
    got = _eval(p, report, PENDING_JS, {**ARG, "variant": variant})
    assert "error" not in got, got
    d, b = got["during"], got["before"]
    assert d["pending"] > 0, f"the short pass was counted (not pending): {d}"
    drv.known_defect(not d["problems"] and not d["line"].startswith("⚠"),
                     W01_PENDING + f"; here ({variant}) {len(d['rows'])} of {d['n']} rows shown as valid "
                                   f"(before: {len(b['rows'])} of {b['n']}), line {d['line']!r}")
    assert d["line"].startswith("⚠") and any(q.startswith("incomplete: table main") for q in d["problems"]), d
    a = got["after"]
    assert a["pending"] == 0 and a["rows"] == b["rows"] and a["line"] == b["line"] and a["problems"] == [], a
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


W01_REBIND = ("2C-01 (P0): a text query's filter given another table of the same length keeps the rows of its old "
              "table (its cached pass is not dropped and it does not follow the new table)")
REBIND_JS = _wrap(r"""
  for (const c of ['a', 'b', 'ms', 'bits']) await choose(popup(c), 'off');
  const f = models.find(m => m.type === 'ColumnFilter' && m.name === 'q');
  const n = f.source.get_length();
  const own = () => { const v = f.v_compute(), o = []; for (let i = 0; i < n; i++) if (v[i]) o.push(i); return o };
  const before = {own: own(), rows: selected()};
  const CDS = models.find(m => m.type === 'ColumnDataSource').constructor;
  const s2 = new CDS({data: {[f.field]: arg.first}});
  await settle([], () => { f.source = s2 });
  const rebound = {own: own(), rows: selected()};
  await settle([], () => { s2.data = {[f.field]: arg.second} });
  const revised = {own: own(), rows: selected()};
  return {n, before, rebound, revised}""")


@_node
@KD
def test_2c01_a_filter_given_another_table_follows_it(node_session, tmp_path):
    """2C-01 (GPT48's compiled ColumnFilter, GPT44): the text query's filter (every other control off) gets another
    table of the same length (33 rows, the query column true on rows 0, 3, 6, ...): its own rows and the table's rows
    follow it; then the new table's data change (true on rows 1, 6, 11, ...): they follow again."""
    n = 33
    first, second = [i % 3 == 0 for i in range(n)], [i % 5 == 1 for i in range(n)]
    p, report = _node_page(node_session, tmp_path, "c01_rebind", _stats_page(mixed_table(n), mixed_widgets()))
    got = _eval(p, report, REBIND_JS, {**ARG, "first": first, "second": second})
    assert "error" not in got, got
    want1 = [i for i, v in enumerate(first) if v]
    want2 = [i for i, v in enumerate(second) if v]
    drv.known_defect(got["rebound"]["own"] == got["before"]["own"] != want1,
                     W01_REBIND + f"; here it keeps {got['rebound']['own'][:6]}, the new table {want1[:6]}")
    assert got["rebound"] == {"own": want1, "rows": want1}, got["rebound"]
    assert got["revised"] == {"own": want2, "rows": want2}, got["revised"]


# ============================================================================================== 2C-02
W02_ALLOFF = ("2C-02 (P0): with every control off, a rejection buffer shorter than the table and a wrong entry of the "
              "selection vector (or a repeated row in the cached row list) are not found by the checks: the line says "
              "all rows are selected, no problem")
ALLOFF_JS = _wrap(r"""
  for (const c of ['a', 'b', 'ms', 'bits', 'q']) await choose(popup(c), 'off');
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = arg.mode;
  const x = models.find(m => m.id === st.intersections[0]), n = x.row_count();
  x.v_compute(); x.get_indices();
  const kc = x.counts, kv = x.cached_vector.slice(), ki = x.cached_indices.slice();
  if (arg.fault === 'short') {                 // the counts cover one word (32 rows) of 33; the vector drops row 32
    x.counts = kc.slice(0, x._vectorize ? 8 : 32); x.cached_vector[32] = false; x.changed_booleans = false;
  } else {                                     // the cached row list repeats row 0
    x.cached_indices = [0, 0]; x.changed_indices = false;
  }
  await settle([], () => st.schedule());
  const during = {problems: st.ri_problems.slice(), line: named('ri_table_line:main').text};
  x.counts = kc; x.cached_vector = kv; x.cached_indices = ki; x.changed_booleans = true; x.changed_indices = true;
  await settle([], () => st.schedule());
  const ack = acknowledge(['^shape: table main: ', '^\\[2\\] selection: table main: ', '^indices: table main: ']);
  return {n, during, after: st.ri_problems.slice(), rows: selected().length, ack}""")


@_node
@KD
@pytest.mark.parametrize("fault,mode", [("short", "basic"), ("short", "full"), ("repeated", "full")])
def test_2c02_damaged_counts_or_rows_with_every_control_off_are_found(node_session, tmp_path, fault, mode):
    """2C-02 (GPT44, GPT42, GPT46): 33 rows, every control off. (short) the rejection counts cut to 32 rows and row
    32 of the selection vector set to false: the basic and the full checks name a problem; (repeated) the cached row
    list [0, 0]: the full checks name it. Undone, no problem is left and all 33 rows are selected."""
    p, report = _node_page(node_session, tmp_path, f"c02_{fault}_{mode}", _stats_page(mixed_table(33), mixed_widgets()))
    got = _eval(p, report, ALLOFF_JS, {**ARG, "fault": fault, "mode": mode})
    assert "error" not in got, got
    d = got["during"]
    drv.known_defect(d["problems"] == [] and d["line"] == "main: 33 / 33 selected",
                     W02_ALLOFF + f"; here ({fault}, {mode}) the line {d['line']!r}, no problem")
    assert d["problems"] and d["line"].startswith("⚠"), d
    assert got["after"] == [] and got["rows"] == 33, got
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


W02_WORDS = ("2C-02 (P1): the intersection and the statistics checks admit different packed lengths: a pass of "
             "floor(n/32) + 1 words is counted by the intersection but named a shape problem by the checks (n = 32), "
             "and a pass of ceil(n/32) + 1 words (n = 33), which no producer makes, is counted as valid")
EXTRA_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = 'basic';
  const x = models.find(m => m.id === st.intersections[0]), n = x.row_count();
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'b'), [0.2, 0.7]);
  const f = ctrl('b'), own = f.as_bits.bind(f);
  const before = selected();
  f.as_bits = () => { const b = own(null), o = new Int32Array(b.length + 1); o.set(b); return o };   // a zero word more
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  const during = {pending: x.pending_filters, rows: selected(), problems: st.ri_problems.slice(),
                  line: named('ri_table_line:main').text};
  f.as_bits = own;
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  const ack = acknowledge(arg.ack);
  return {n, before, during, after: st.ri_problems.slice(), ack}""")


@_node
@KD
@pytest.mark.parametrize("n", [32, 33])
def test_2c02_the_intersection_and_the_checks_admit_the_same_packed_lengths(node_session, tmp_path, n):
    """2C-02 (GPT43, GPT48): control b's pass given one zero word more. n = 32: two words is floor(32/32) + 1, the
    length a text query's pass had before PHASE_5 WG-D3: counted, the same rows, and no problem. n = 33: three words
    is more than any admitted length: not counted as valid (pending, the table marked as incomplete, 2C-01)."""
    p, report = _node_page(node_session, tmp_path, f"c02_words_{n}", _stats_page(mixed_table(n), mixed_widgets()))
    ack = [] if n == 32 else ['^incomplete: table main: ']
    got = _eval(p, report, EXTRA_JS, {**ARG, "ack": ack})
    assert "error" not in got, got
    d = got["during"]
    if n == 32:
        drv.known_defect(any(q.startswith("shape: ") for q in d["problems"]),
                         W02_WORDS + f"; here n = 32: {d['problems'][:1]}")
        assert d["pending"] == 0 and d["rows"] == got["before"] and d["problems"] == [], d
    else:
        drv.known_defect(d["pending"] == 0, W02_WORDS + f"; here n = 33: counted, {len(d['rows'])} rows, {d['problems'][:1]}")
        assert d["line"].startswith("⚠") and any(q.startswith("incomplete: table main") for q in d["problems"]), d
    assert got["after"] == [], got["after"]
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


# ============================================================================================== 2C-08 (Node)
W08_SCOPE = ("2C-08 (P1): a deliberate fault's acknowledgement removes every problem seen during the step, so an "
             "unrelated problem seen at the same time is lost and the evaluation passes")
SCOPE_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = 'full';
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const x = models.find(m => m.id === st.intersections[0]);
  const v = x.cached_vector, kept = v;
  x.cached_vector = v.slice(0, Math.floor(v.length / 2));      // the deliberate fault (S4-02)
  const r = x._vectorize ? new Uint8Array(x.counts.buffer, x.counts.byteOffset, x.counts.length * 4) : x.counts;
  let i = 0; while (r[i] !== 1) i++;
  r[i] += 1;                                                    // an unrelated problem at the same time, not expected
  await settle([], () => st.schedule());
  const seen = st.ri_problems.slice();
  x.cached_vector = kept; r[i] -= 1;
  await settle([], () => st.schedule());
  const ack = acknowledge(['^shape: table main: the selection vector has \\d+ values for \\d+ rows$',
                           '^\\[2\\] selection: table main: ']);
  return {seen, ack}""")


@_node
@KD
def test_2c08_an_unrelated_problem_is_not_lost_with_an_acknowledged_fault(node_session, tmp_path):
    """2C-08 (all five reviewers): the short selection vector of S4-02 is put in on purpose and acknowledged by its
    exact messages; at the same time one row's count is changed (an unrelated problem). Both are undone before the
    evaluation ends. The unrelated problem must still fail the evaluation (the harness keeps it)."""
    p, report = _node_page(node_session, tmp_path, "c08_scope", _stats_page(mixed_table(150), mixed_widgets()))
    try:
        got = _eval(p, report, SCOPE_JS, {**ARG, "tables": ["main"]})
    except InvariantViolated as exc:
        assert re.search(r"\[1\]|\[4\]", str(exc)), f"the evaluation failed, but not for the unrelated problem: {exc}"
        return
    assert "error" not in got, got
    assert any(q.startswith("[1]") or q.startswith("[4]") for q in got["seen"]), f"the unrelated fault was not seen: {got}"
    drv.known_defect(True, W08_SCOPE + f"; here the evaluation passed, acknowledged {got['ack']['acknowledged'][:3]}")


# ============================================================================================== 2C-09
W09_MIXED = ("2C-09 (P0): a list on mixed values [1.0, inf, -inf, 'a', None] takes the numbers inf and -inf for "
             "ordinary choices: 'only missing' keeps the None rows only")
MIXED = np.array([1.0, np.inf, -np.inf, "a", None] * 4, dtype=object)


@pytest.mark.feature("FILTER.multiSelect")
@_node
@KD
def test_2c09_numeric_infinities_in_a_mixed_list_are_missing(node_session, tmp_path):
    """2C-09 (GPT42): a multiSelect on [1.0, inf, -inf, 'a', None] x 4: inf and -inf are missing values like None (not
    choices); "only missing" keeps their 12 rows. A named refusal of the mixed column (naming it) is accepted too."""
    try:
        page = _raw_build(_frame(c=MIXED), [["multiSelect", ["c"], {"name": "c"}]])
    except ValueError as exc:
        assert "'c'" in str(exc) or '"c"' in str(exc), f"a refusal that does not name the column: {exc}"
        return
    got = _list_run(node_session, tmp_path, "c09_mixed", page,
                    {"name": "c", "widget": "MultiSelect", "title": "c", "states": ["∅"]})
    only = [int(i) for i in got["steps"][0]["rows"]]
    want = [i for i, v in enumerate(MIXED.tolist()) if v is None or (isinstance(v, float) and not np.isfinite(v))]
    drv.known_defect(any(o in ("inf", "-inf") for o in got["options"]),
                     W09_MIXED + f"; here the choices {got['options']}, only missing keeps {only[:6]}")
    assert only == want and sorted(got["options"]) == ["1.0", "a"], (got["options"], only, want)


W09_NA = ("2C-09 (P1): pandas' missing marker pd.NA in the author's list becomes a choice '<NA>' (its rows are the "
          "missing rows, code -1)")
NA = np.array(["x", "y", pd.NA, "x"] * 5, dtype=object)


@pytest.mark.feature("FILTER.multiSelect")
@_node
@KD
def test_2c09_pd_na_in_the_authors_list_is_no_choice(node_session, tmp_path):
    """2C-09 (GPT46): the author's list ['x', pd.NA] on ['x', 'y', pd.NA, 'x'] x 5: the choices are ['x'] only; the
    pd.NA rows are the missing rows (only missing keeps rows 2, 6, ...)."""
    page = _build(_frame(c=NA), [["multiSelect", ["c", "x", pd.NA], {"name": "c"}]])
    got = _list_run(node_session, tmp_path, "c09_na", page, {"name": "c", "widget": "MultiSelect", "title": "c",
                                                             "states": ["∅"]})
    drv.known_defect("<NA>" in got["options"], W09_NA + f"; here the choices {got['options']}")
    assert got["options"] == ["x"] and [int(i) for i in got["steps"][0]["rows"]] == list(range(2, 20, 4)), got


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_2c09_the_text_na_is_an_ordinary_value(node_session, tmp_path):
    """2C-09: the literal text '<NA>' is a value like any other: with the author's list ['<NA>'], −∅ keeps exactly
    the '<NA>' rows, and None stays missing."""
    v = np.array(["<NA>", "x", None, "<NA>"] * 4, dtype=object)
    page = _build(_frame(c=v), [["multiSelect", ["c", "<NA>"], {"name": "c"}]])
    got = _list_run(node_session, tmp_path, "c09_text_na", page,
                    {"name": "c", "widget": "MultiSelect", "title": "c", "value": ["<NA>"], "states": ["−∅", "∅"]})
    keep, only = ([int(i) for i in s["rows"]] for s in got["steps"])
    assert got["options"] == ["<NA>"], got["options"]
    assert keep == [i for i, x in enumerate(v.tolist()) if x == "<NA>"] and only == list(range(2, 16, 4)), (keep, only)


@pytest.mark.feature("FILTER.multiSelectBitmask")
@_node
def test_2c09_a_sparse_signed_whitelist_keeps_its_exact_rows(node_session, tmp_path):
    """2C-09 (GPT43's sparse case, kept as a permanent regression): raw values [-1, 0, 2**30, 5, 2**30, -2**30] with the
    entries big = 2**30 and neg = -2**30 in whitelist mode: big keeps rows 2 and 4, ¬ rows 0, 1, 3, 5; neg keeps row 5."""
    v = np.array([-1, 0, 2 ** 30, 5, 2 ** 30, -(2 ** 30)], dtype=np.int64)
    spec = [["multiSelectBitmask", ["flags"], {"mapping": {"big": 2 ** 30, "neg": -(2 ** 30)}, "how": "whitelist",
                                               "title": "flags", "name": "flags"}]]
    got = _list_run(node_session, tmp_path, "c09_sparse", _build(_frame(flags=v), spec),
                    {"name": "flags", "widget": "MultiSelect", "title": "flags", "value": ["big"], "states": ["on", "¬"]})
    assert [[int(i) for i in s["rows"]] for s in got["steps"]] == [[2, 4], [0, 1, 3, 5]], got["steps"]
    got = _list_run(node_session, tmp_path, "c09_sparse_neg", _build(_frame(flags=v), spec),
                    {"name": "flags", "widget": "MultiSelect", "title": "flags", "value": ["neg"], "states": ["on"]})
    assert [int(i) for i in got["steps"][0]["rows"]] == [5], got["steps"]


# ============================================================================================== 2C-10
W10_QUERY = ("2C-10 (P0): the query editor shows another query than the one applied: the page shows the text of "
             "options.value and applies value (or `return true` when only options.value is given)")
QUERY_JS = _wrap(r"""
  const t = models.filter(m => m.type === 'TextAreaInput');
  return {values: t.map(m => m.value), rows: selected()}""")
QUERY_SPECS = {"conflicting": {"value": "return v > 0.5", "options": {"value": "return v < 0.5"}},
               "options only": {"options": {"value": "return v < 0.5"}},
               "value only": {"value": "return v > 0.5"},
               "both equal": {"value": "return v > 0.5", "options": {"value": "return v > 0.5"}}}


@pytest.mark.feature("FILTER.text_query")
@_node
@pytest.mark.parametrize("spec", [pytest.param("conflicting", marks=KD), pytest.param("options only", marks=KD),
                                  "value only", "both equal"])
def test_2c10_the_query_shown_is_the_query_applied(node_session, tmp_path, spec):
    """2C-10 (GPT44, public builder): v = [0.1, 0.9] x 8. Whatever the author gives (value, options.value, both equal,
    both different), the editor shows exactly the query that selects the rows; two different queries are refused by
    name (the control q) instead of showing one and applying the other."""
    v = np.array([0.1, 0.9] * 8)
    try:
        page = _raw_build(_frame(v=v), [["textQuery", {"name": "q", **QUERY_SPECS[spec]}]], figures=[[["x"], ["v"]]])
    except ValueError as exc:
        assert spec == "conflicting" and "'q'" in str(exc), f"{spec}: refused: {exc}"
        return
    p, report = _node_page(node_session, tmp_path, "c10_" + spec.replace(" ", "_"), page)
    got = _eval(p, report, QUERY_JS, ARG)
    assert "error" not in got and len(got["values"]) == 1, got
    shown = got["values"][0]
    rows = [int(i) for i in got["rows"]]
    applies = {"return v > 0.5": [i for i, x in enumerate(v) if x > 0.5],
               "return v < 0.5": [i for i, x in enumerate(v) if x < 0.5]}
    drv.known_defect(shown in applies and rows != applies[shown],
                     W10_QUERY + f"; here ({spec}) the editor shows {shown!r} and the page keeps {len(rows)} rows")
    assert shown in applies and rows == applies[shown], (shown, rows)


# ============================================================================================== 2C-11
W11_STALE = ("2C-11 (P1): when a table cannot be counted (its intersection is not in the page), its line says "
             "'not available' but the selection table keeps the old 'all controls' numbers and the old control rows, "
             "and the controls' titles keep their old numbers")
LOST_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const look = () => ({table: tableData(), texts: ['a', 'b', 'ms'].map(c => named('ri_stats:' + c).text),
                       line: named('ri_table_line:main').text});
  const before = look(), ids = st.intersections.slice();
  st._ri_m = null; st.intersections = ['no-such-model'];
  await settle([], () => st.schedule());
  const during = look();
  st._ri_m = null; st.intersections = ids;
  await settle([], () => st.schedule());
  const after = look();
  const ack = acknowledge(['^ids: table main: its intersection \\(model no-such-model\\) is not in the page$']);
  return {before, during, after, ack}""")


@pytest.mark.feature("FILTER.statistics")
@_node
@KD
def test_2c11_numbers_of_a_table_that_cannot_be_counted_are_not_left_standing(node_session, tmp_path):
    """2C-11 (GPT43 on an actual page; GPT46, GPT48): 150 rows, a cut on a; then the table's intersection is not in the
    page. Its line says it is not available; its "all controls" row and its controls' rows of the selection table show
    n/a (not the old numbers); its controls' titles are marked (⚠). Restored, every number is back."""
    p, report = _node_page(node_session, tmp_path, "c11_lost", _stats_page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, LOST_JS, {**ARG, "tables": ["main"]})
    assert "error" not in got, got
    b, d = got["before"], got["during"]
    agg = b["table"]["type"].index("all controls")
    drv.known_defect(d["table"]["selected"][agg] == b["table"]["selected"][agg] != "n/a",
                     W11_STALE + f"; here 'all controls' still shows {d['table']['selected'][agg]} with the line "
                                 f"{d['line']!r}")
    assert d["line"].startswith("⚠"), d["line"]
    for k, kind in enumerate(d["table"]["type"]):
        for field in ("selected", "rejected"):
            assert d["table"][field][k] == "n/a", f"row {k} ({kind}) {field}: {d['table'][field][k]!r}"
    assert all(t.startswith("⚠") for t in d["texts"]), d["texts"]
    assert got["after"] == b, (got["after"], b)
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


W11_ASSOC = ("2C-11 (P0 when wrong): the statistics model's intersections of two tables of the same length "
             "exchanged: each table's line shows the other table's count, and the controls' counts are taken as all "
             "rows (their filters are not in the intersection read), without any problem")
SWAP_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  const look = () => ({lines: st.table_names.map(t => named('ri_table_line:' + t).text), problems: st.ri_problems.slice(),
                       texts: st.control_names.map(c => named('ri_stats:' + c).text)});
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const before = look(), ids = st.intersections.slice();
  st._ri_m = null; st.intersections = ids.slice().reverse();
  await settle([], () => st.schedule());
  const during = look();
  st._ri_m = null; st.intersections = ids;
  await settle([], () => st.schedule());
  const after = look();
  const ack = acknowledge(['^association: table main: ', '^association: table tr: ']);
  return {before, during, after, ack}""")


def _two_tables(n: int = 40):
    i = np.arange(n)
    df = pd.DataFrame({"x": i / n, "a": (i * 0.37) % 1.0})
    tr = pd.DataFrame({"x": i / n, "a": (i * 0.71) % 1.0})
    return _raw_build(df, [["range", ["a"]], ["range", ["tr.a"]]],
                      figures=[[["x"], ["a"]], [["x"], ["a"], {"source": "tr"}]], sourceArray=[{"name": "tr", "data": tr}])


@pytest.mark.feature("FILTER.statistics_checks")
@_node
@KD
def test_2c11_counts_are_never_taken_from_another_table_of_the_same_length(node_session, tmp_path):
    """2C-11 (GPT48, GPT46): two tables of 40 rows each with its own range control; a cut on a (20 of 40). The
    statistics model's two intersections exchanged: the association of every control with its table's intersection
    is checked, a problem is named for each table, and the lines are marked. Restored, the numbers are back."""
    p, report = _node_page(node_session, tmp_path, "c11_swap", _two_tables())
    got = _eval(p, report, SWAP_JS, ARG)
    assert "error" not in got, got
    d = got["during"]
    drv.known_defect(d["problems"] == [], W11_ASSOC + f"; here the lines {d['lines']}, the titles {d['texts']}")
    assert {q.split(":")[0] + ":" + q.split(":")[1] for q in d["problems"]} >= {"association: table main",
                                                                                 "association: table tr"}, d
    assert all(line.startswith("⚠") for line in d["lines"]), d["lines"]
    assert got["after"] == got["before"], got
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


# ============================================================================================== 2C-12
W12_TABS = ("2C-12 (P1): the controls of one table in two tabs: its table line is shown in one tab only")
TABS_JS = _wrap(r"""
  const kids = m => { const out = []; for (const k of ['child', 'children', 'tabs']) { const v = m[k]; if (v == null) continue;
    if (Array.isArray(v)) { for (const x of v) { if (Array.isArray(x)) { for (const y of x) if (y && y.id) out.push(y) } else if (x && x.id) out.push(x) } }
    else if (v.id) out.push(v) } return out };
  const inside = (m, target, seen = new Set()) => m === target || (!seen.has(m.id) && (seen.add(m.id), kids(m).some(k => inside(k, target, seen))));
  const st = models.find(m => m.type === 'RIStatistics');
  const lineViews = t => models.filter(m => m.name === 'ri_table_line:' + t || (m.name || '').startsWith('ri_table_line:' + t + '#'));
  const out = {tables: st.table_names, primary: {}, panels: []};
  for (const t of st.table_names) out.primary[t] = named('ri_table_line:' + t) ? named('ri_table_line:' + t).text : null;
  for (const p of models.filter(m => m.type === 'TabPanel')) {
    const popups = models.filter(m => (m.name || '').startsWith('popup:') && inside(p, m));
    const tables = [...new Set(popups.map(pp => { const k = st.popups.indexOf(pp.id); return k < 0 ? null : st.table_names[st.control_tables[k]] }).filter(t => t != null))];
    const lines = {};
    for (const t of st.table_names) lines[t] = lineViews(t).filter(l => inside(p, l)).map(l => l.text);
    out.panels.push({title: p.title, tables, lines});
  }
  return out""")


@pytest.mark.feature("FILTER.statistics")
@_node
@KD
def test_2c12_a_table_line_in_every_tab_of_its_controls(node_session, tmp_path):
    """2C-12 (approved combined proposal 4.6; GPT43/44/46/48): the five controls of the main table laid out in two tabs
    (a, b | ms, bits, q): each tab shows one line of the main table, with the same text; a tab shows no line of a table
    that has no control in it."""
    page = _raw_build(mixed_table(60), mixed_widgets(), figures=[[["x"], ["v"]]], layout={"T1": [[0, 1]], "T2": [[2, 3, 4]]})
    p, report = _node_page(node_session, tmp_path, "c12_tabs", page)
    got = _eval(p, report, TABS_JS, ARG)
    assert "error" not in got and len(got["panels"]) == 2, got
    missing = [p["title"] for p in got["panels"] if "main" in p["tables"] and not p["lines"]["main"]]
    drv.known_defect(bool(missing), W12_TABS + f"; here no line in the tabs {missing}: {got['panels']}")
    for panel in got["panels"]:
        for t, texts in panel["lines"].items():
            want = [got["primary"][t]] if t in panel["tables"] else []
            assert texts == want, f"tab {panel['title']}: lines of {t}: {texts} (expected {want})"


W12_NOFIG = ("2C-12 (P1): a table with its own control but no figure: the page build fails (the control's filter gets "
             "no table: \"source doesn't have a value set\")")


def _linked_tables():
    """A parent table coll (10 collisions, vz with one missing value) and a child table trk (30 tracks, three per
    collision, one without collision), joined by row number: TrkJ (left join: every track with its collision's
    columns)."""
    coll = pd.DataFrame({"coll_vz": np.array([-8., -4., 0., 4., 8., np.nan, -2., 2., 6., -6.]),
                         "coll_x": np.arange(10, dtype=float)})
    k = np.arange(30)
    trk = pd.DataFrame({"trk_pt": ((k * 0.37) % 2.0).round(3), "trk_collIdx": (k * 7) % 10, "x": k.astype(float)})
    trk.loc[5, "trk_collIdx"] = -1
    trk.loc[11, "trk_pt"] = np.nan
    return coll, trk


@pytest.mark.feature("FILTER.statistics")
@_node
@KD
def test_2c12_a_table_with_controls_and_no_figure_has_its_line(node_session, tmp_path):
    """2C-12 (approved combined proposal 4.6, stage 3 contract): the table coll has a range control on vz but no
    figure; the page builds, and coll gets its statistics line with its exact count after a cut [-5, 5] (5 of 10:
    -4, 0, 4, -2, 2; +∅ keeps the missing vz too: 6)."""
    coll, trk = _linked_tables()
    try:
        page = _raw_build(trk, [["range", ["coll.coll_vz"]], ["range", ["trk.trk_pt"]]],
                          figures=[[["x"], ["trk_pt"], {"source": "trk"}]],
                          sourceArray=[{"name": "coll", "data": coll}, {"name": "trk", "data": trk}])
    except Exception as exc:                                    # noqa: BLE001 - the kind of failure is the finding
        drv.known_defect("doesn't have a value set" in str(exc), W12_NOFIG + f"; here {type(exc).__name__}: {exc}")
        raise
    p, report = _node_page(node_session, tmp_path, "c12_nofig", page)
    got = _eval(p, report, LINKED_JS, {**ARG, "steps": [{"slider": "coll.coll_vz", "value": [-5, 5]}]})
    assert "error" not in got, got
    assert got["steps"][-1]["lines"].get("coll") == "coll: 6 / 10 selected", got["steps"][-1]


W12_JOINCTL = ("2C-12 (P1): a control on a joined view (TrkJ.coll_vz) makes the page build fail with KeyError('data') "
               "instead of a named refusal")


@pytest.mark.feature("FILTER.range")
@_node
@KD
def test_2c12_a_control_on_a_joined_view_is_refused_by_name(node_session, tmp_path):
    """2C-12: a joined view has no table of its own to filter (its rows are those of its child table); a range
    control on it is refused at build with a message naming the join TrkJ, not a KeyError."""
    coll, trk = _linked_tables()
    src = [{"name": "coll", "data": coll}, {"name": "trk", "data": trk},
           {"name": "TrkJ", "left": "trk", "right": "coll", "left_on": ["trk_collIdx"], "right_on": [], "how": "left"}]
    try:
        _raw_build(trk, [["range", ["TrkJ.coll_vz"], {"name": "j_vz"}]],
                   figures=[[["x"], ["coll_vz"], {"source": "TrkJ"}]], sourceArray=src)
    except ValueError as exc:
        assert "TrkJ" in str(exc), f"a refusal that does not name the join: {exc}"
        return
    except KeyError as exc:
        drv.known_defect(True, W12_JOINCTL + f"; here KeyError {exc}")
    raise AssertionError("the control on the joined view was accepted: test its rows instead")


LINKED_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  const byId = id => models.find(m => m.id === id);
  const look = () => {
    const o = {rows: {}, lines: {}, labels: {}, join: null, problems: st.ri_problems.slice(),
               linemodels: models.filter(m => (m.name || '').startsWith('ri_table_line:')).map(m => m.name)};
    st.table_names.forEach((t, k) => { o.rows[t] = Array.from(byId(st.intersections[k]).get_indices());
                                       o.lines[t] = named('ri_table_line:' + t) ? named('ri_table_line:' + t).text : null });
    const j = models.find(m => m.type === 'CDSJoin' && m.name === 'TrkJ');
    if (j) o.join = {n: j.get_length(), vz: Array.from(j.get_column('coll_vz')).map(v => v == null || v !== v ? 'nan' : v),
                     pt: Array.from(j.get_column('trk_pt')).map(v => v == null || v !== v ? 'nan' : v)};
    return o };
  const out = {steps: [look()]};
  for (const s of arg.steps) {
    if (s.popup) await choose(popup(s.popup), s.value);
    else await type(models.find(m => m.type === 'RangeSlider' && m.name === s.slider), s.value);
    out.steps.push({...look(), step: s});
  }
  return out""")

LINKED_STATES = ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]


def _rule(values: np.ndarray, lo: float, hi: float, state: str) -> np.ndarray:
    """A range control's rows in a popup state (proposal v0.4, 6.4), from the original values."""
    v = np.asarray(values, np.float64)
    miss = ~np.isfinite(v)
    inside = ~miss & (v >= lo) & (v <= hi)
    outside = ~miss & ~inside
    return {"off": np.ones(v.size, bool), "+∅": inside | miss, "−∅": inside, "¬+∅": outside | miss,
            "¬−∅": outside, "∅": miss}[state]


@pytest.mark.feature("FILTER.statistics")
@_node
def test_2c12_linked_tables_each_keep_their_own_rows_and_the_join_follows_its_relation(node_session, tmp_path):
    """2C-12 (approved combined proposal 4.6, the D3 extension on native linked tables): coll (10 collisions) and trk
    (30 tracks, three per collision, one without collision) each with a range control; the join TrkJ (every track with
    its collision, left join) is drawn but has no control. Each control is swept through its six popup states with a
    cut: each table's rows and line equal numpy on its own values only (a cut on coll does not change trk, nor the
    reverse: the page declares no relation between their selections); the join keeps all 30 tracks with their
    collision's vz (NaN for the track without collision); no line is invented for the join."""
    coll, trk = _linked_tables()
    src = [{"name": "coll", "data": coll}, {"name": "trk", "data": trk},
           {"name": "TrkJ", "left": "trk", "right": "coll", "left_on": ["trk_collIdx"], "right_on": [], "how": "left"}]
    figs = [[["coll_x"], ["coll_vz"], {"source": "coll"}], [["x"], ["trk_pt"], {"source": "trk"}],
            [["x"], ["coll_vz"], {"source": "TrkJ"}]]
    page = _raw_build(trk, [["range", ["coll.coll_vz"]], ["range", ["trk.trk_pt"]]], figures=figs, sourceArray=src)
    steps = [{"slider": "coll.coll_vz", "value": [-5, 5]}, {"slider": "trk.trk_pt", "value": [0.5, 1.5]}]
    steps += [{"popup": "coll.coll_vz", "value": s} for s in LINKED_STATES[1:]] + [{"popup": "coll.coll_vz", "value": "off"}]
    steps += [{"popup": "trk.trk_pt", "value": s} for s in LINKED_STATES[1:]]
    p, report = _node_page(node_session, tmp_path, "c12_linked", page)
    got = _eval(p, report, LINKED_JS, {**ARG, "steps": steps})
    assert "error" not in got, got
    vz, pt = coll["coll_vz"].to_numpy(), trk["trk_pt"].to_numpy()
    join_vz = np.where(trk["trk_collIdx"].to_numpy() >= 0, vz[np.clip(trk["trk_collIdx"].to_numpy(), 0, 9)], np.nan)
    state = {"coll": ("+∅", (-np.inf, np.inf)), "trk": ("+∅", (-np.inf, np.inf))}
    bad = []
    for snap in got["steps"]:
        s = snap.get("step")
        if s is not None:
            t = "coll" if (s.get("slider") or s.get("popup")).startswith("coll") else "trk"
            if s.get("slider"):
                state[t] = (state[t][0], tuple(s["value"]))
            else:
                state[t] = (s["value"], state[t][1])
        for t, values in (("coll", vz), ("trk", pt)):
            st_, (lo, hi) = state[t]
            want = np.flatnonzero(_rule(values, lo, hi, st_)).tolist()
            got_rows = [int(i) for i in snap["rows"][t]]
            if got_rows != want:
                bad.append(f"after {s}: rows of {t} {got_rows[:8]}, numpy {want[:8]}")
            if snap["lines"][t] != f"{t}: {len(want)} / {len(values)} selected":
                bad.append(f"after {s}: line of {t} {snap['lines'][t]!r}, numpy {len(want)} / {len(values)}")
        j = snap["join"]
        got_vz = None if j is None else np.array([np.nan if x == "nan" else x for x in j["vz"]], np.float64)
        if j is None or j["n"] != 30 or not np.array_equal(got_vz, join_vz, equal_nan=True):
            bad.append(f"after {s}: the join {None if j is None else (j['n'], j['vz'][:6])}, numpy {join_vz[:6]}")
        if sorted(snap["linemodels"]) != ["ri_table_line:coll", "ri_table_line:trk"]:
            bad.append(f"after {s}: line models {snap['linemodels']} (none for the join)")
        if snap["problems"]:
            bad.append(f"after {s}: problems {snap['problems'][:2]}")
    assert not bad, "; ".join(bad[:6])


# ============================================================================================== 2C-03, 05, 06, 07, 08 (test tools)
W03_RAW = ("2C-03 (P0): the comparison accepts a raw selection that is not 0/1 (0.5 read as 0) or row ids that "
           "repeat, before any check of the original values")


@UNIT
@KD
def test_2c03_a_raw_selection_is_checked_before_any_conversion():
    """2C-03 (all five reviewers): selected_ids refuses a mask value 0.5 (not 0 or 1, whatever it would become as an
    integer), True/False given as another type than 0/1 or bool, and row ids that repeat."""
    accepted = []
    for name, (mask, rid) in {"0.5": ([0.5, 0.0], [10, 11]), "0.5 at the end": ([1, 0.5], [10, 11]),
                              "text": (["1", "0"], [10, 11]), "repeated ids": ([1, 1], [7, 7])}.items():
        try:
            C.selected_ids(np.asarray(mask, dtype=object if name == "text" else None), np.asarray(rid), "x")
            accepted.append(name)
        except (C.ComparisonError, ValueError, TypeError):
            pass
    drv.known_defect(bool(accepted), W03_RAW + f"; here accepted: {accepted}")


W05_BINS = ("2C-05 (P0): the geometry check takes a fractional number of bins as an integer (2.9 as 2) and does not "
            "check the full edge fields of an N-dimensional histogram (a repeated cell with another edge passes)")


@UNIT
@KD
def test_2c05_the_number_of_bins_and_the_full_edge_fields_are_checked():
    """2C-05 (GPT43, GPT44, GPT48): (1) nbins [2.9] with three edges is refused (not taken as 2 bins); (2) a 2x3
    histogram read with its full edge fields (one lower and one upper edge per cell and axis, first axis fastest):
    the second cell row repeats the first row's x edges, except one lower edge moved; it is refused; (3) an interior
    upper edge that does not meet the next lower edge is refused."""
    accepted = []
    good = {"nbins": [2], "edges": [np.array([0.0, 1.0, 2.0])], "count": np.zeros(2)}
    try:
        C.geometry({**good, "nbins": [2.9]}, "x")
        accepted.append("nbins 2.9")
    except C.ComparisonError:
        pass
    ex, ey = np.array([0.0, 1.0, 2.0]), np.array([0.0, 10.0, 20.0, 30.0])
    bottoms = [np.tile(ex[:-1], 3), np.repeat(ey[:-1], 2)]
    tops = [np.tile(ex[1:], 3), np.repeat(ey[1:], 2)]
    nd = {"nbins": [2, 3], "edges": [ex, ey], "count": np.zeros(6), "bottoms": bottoms, "tops": tops}
    C.geometry(nd, "the correct 2x3 histogram")                # must pass
    moved = [b.copy() for b in bottoms]
    moved[0][3] = 0.5                                           # cell (1, 1): x lower edge 0.5 instead of 1.0
    try:
        C.geometry({**nd, "bottoms": moved}, "x")
        accepted.append("a repeated cell with another lower edge")
    except C.ComparisonError:
        pass
    gap = [t.copy() for t in tops]
    gap[0][0] = 0.75                                            # cell (0, 0): x upper edge 0.75, the next lower edge 1.0
    try:
        C.geometry({**nd, "tops": gap}, "x")
        accepted.append("an interior upper edge that does not meet the next lower edge")
    except C.ComparisonError:
        pass
    drv.known_defect(bool(accepted), W05_BINS + f"; here accepted: {accepted}")


W06_TABLE = ("2C-06 (P0): the check of the selection table does not check the 'all controls' row of each table "
             "(9 / 1 instead of 8 / 10 passes, 999999 passes) and collapses two controls of the same name")


def _seltab(exp: dict, states: dict) -> dict:
    """The selection table a correct page shows for the reference `exp` (layout of bokehTools: one row per control,
    then one "all controls" row per table; the main table's name is blank on the page), independently of the page."""
    data = {k: [] for k in ("type", "cdsName", "field", "active", "control", "state", "missing", "selected", "rejected",
                            "only_here")}
    for table, st in exp["stats"].items():
        for name, c in zip(st["names"], st["controls"]):
            for k, v in (("type", "range"), ("cdsName", "" if table == "main" else table), ("field", name), ("active", "true"),
                         ("control", name), ("state", states.get(name, "off")),
                         ("missing", "n/a" if c["missing"] is None else str(c["missing"])),
                         ("selected", str(c["selected"])), ("rejected", str(c["rejected"])),
                         ("only_here", str(c["only_here"]))):
                data[k].append(v)
    for table, st in exp["stats"].items():
        for k, v in (("type", "all controls"), ("cdsName", "" if table == "main" else table), ("field", ""), ("active", ""),
                     ("control", ""), ("state", ""), ("missing", ""), ("selected", str(st["selected"])),
                     ("rejected", str(st["all"] - st["selected"])), ("only_here", "")):
            data[k].append(v)
    return {"titles": list(data), "fields": list(data), "data": data}


@UNIT
@KD
def test_2c06_the_selection_table_rows_are_checked_exactly():
    """2C-06 (GPT43, GPT48): the reference's selection table for a combined state of page D4 passes the check of the D4
    tests (stats_problems); then (1) the main table's "all controls" row set to 9 / 1, (2) both "all controls" rows set
    to 999999, (3) the row of control a renamed to the name of control s (two rows of s): each must be found."""
    from . import test_headless_invariance_missing as D4T
    from .dashboards import invariance_missing as M
    t = M.tables(2003)
    states = {c.name: c.background for c in M.CONTROLS}
    exp = {"stats": {tb: M.statistics(t, states, table=tb) for tb in ("main", "other")}}
    tab = _seltab(exp, states)
    lines = {tb: f"{tb}: {st['selected']} / {st['all']} selected" for tb, st in exp["stats"].items()}
    controls = {}
    for tb, st in exp["stats"].items():
        for name, c in zip(st["names"], st["controls"]):
            controls[name] = {"text": ST.title_text(c["selected"], c["missing"], False)}

    def snap(table):
        return SW.Snap("x", {tb: {"line": lines[tb]} for tb in lines}, controls, {}, {}, [], table)

    assert D4T.stats_problems(snap(tab), exp, states, "correct") == [], "the correct table is refused"
    found = {}
    agg = [k for k, ty in enumerate(tab["data"]["type"]) if ty == "all controls"]
    bad1 = {**tab, "data": {**tab["data"], "selected": list(tab["data"]["selected"]),
                            "rejected": list(tab["data"]["rejected"])}}
    bad1["data"]["selected"][agg[0]], bad1["data"]["rejected"][agg[0]] = "9", "1"
    bad2 = {**tab, "data": {**tab["data"], "selected": list(tab["data"]["selected"])}}
    for k in agg:
        bad2["data"]["selected"][k] = "999999"
    bad3 = {**tab, "data": {**tab["data"], "control": list(tab["data"]["control"])}}
    bad3["data"]["control"][tab["data"]["control"].index("a")] = "s"
    for name, bad in (("aggregate 9 / 1", bad1), ("aggregate 999999", bad2), ("two rows named s", bad3)):
        found[name] = bool(D4T.stats_problems(snap(bad), exp, states, name))
    drv.known_defect(not all(found.values()), W06_TABLE + f"; here found: {found}")


W07_LEDGER = ("2C-07 (P1): the ledger accepts a required check recorded as NOT_APPLICABLE without permission; the "
              "sweep accepts a reference without one of the histograms it reads, and does not check that profiles and "
              "the other controls are back after the sweep")


class FakePage:
    """A page without a browser, for the sweep's own logic (iteration 2c): one table 'main' of 20 rows (value v with
    missing values; row ids 100..119), a control 'a' with six popup states on v in [2, 6], a control 'b' of another
    table 'o' (10 rows) that the sweep of 'a' must leave as it was, a histogram 'h' (4 bins of v over [0, 8]) and a
    profile 'p' of table 'o'. `fault`: 'profile' - the profile of 'o' is left changed by the sweep; 'control' - the
    control b's state is left changed."""

    def __init__(self, fault: str = None):
        self.fault = fault
        self.v = np.array([0, 1, 2, 3, 4, 5, 6, 7, np.nan, 2.5, 6.5, 1.5, np.inf, 4.5, 3.5, 5.5, 7.5, 0.5, -np.inf, 3.0])
        self.rid = np.arange(100, 120)
        self.state = {"a": "+∅", "b": "off"}
        self.swept = False

    def values(self):
        return {("popup", k): v for k, v in self.state.items()}

    def apply(self, label, changes):
        for kind, key, value in changes:
            assert kind == "popup"
            self.state[key] = value
            self.swept = True

    def _keep(self):
        return _rule(self.v, 2.0, 6.0, self.state["a"])

    def read_ri(self):
        keep = self._keep()
        controls = {"a": {"label": self.state["a"], **dict(zip(("active", "missing", "outside"), SW.PROPERTIES[self.state["a"]]))},
                    "b": {"label": self.state["b"], "active": self.state["b"] != "off"}}
        if self.fault == "control" and self.swept and self.state["a"] == "+∅":
            controls["b"] = {"label": "∅", "active": True}
        mask_o = np.ones(10, np.uint8)
        return {"tables": {"main": {"n": 20, "lengths": [20], "mask": keep.astype(np.uint8), "padding": 0, "rid": self.rid,
                                    "line": None},
                           "o": {"n": 10, "lengths": [10], "mask": mask_o, "padding": 0, "rid": np.arange(10), "line": None}},
                "controls": controls, "problems": [], "association": [], "seltab": None}

    def read(self, mask=False, hist1=(), prof=(), **_kw):
        keep = self._keep()
        v = self.v[keep]
        count, edges = np.histogram(v[np.isfinite(v)], bins=4, range=(0, 8))
        out = {}
        for h, _c in hist1:
            out["hist:" + h] = {"nbins": [4], "edges": [edges.astype(float)], "count": count.astype(float)}
        for name, _cols in prof:
            entries = np.array([3.0, 3.0, 4.0])
            if self.fault == "profile" and self.swept:
                entries = entries + 1.0
            out["prof:" + name] = {"entries": entries, "mean": np.zeros(3), "std": np.zeros(3),
                                   "bin_bottom_0": np.array([0.0, 1.0, 2.0]), "bin_top_0": np.array([1.0, 2.0, 3.0])}
        return out


def _fake_reference(page: FakePage, with_hist: bool = True):
    def ref(state):
        keep = _rule(page.v, 2.0, 6.0, state)
        v = page.v[keep]
        count, edges = np.histogram(v[np.isfinite(v)], bins=4, range=(0, 8))
        out = {"ids": page.rid[keep]}
        if with_hist:
            out["hists"] = {"h": {"nbins": [4], "edges": [edges.astype(float)], "count": count.astype(float)}}
        return out
    return ref


@UNIT
def test_2c07_the_fake_page_sweeps_clean():
    """The sweep on the page without a browser (FakePage): every required check passes with the full reference; this
    makes sure that the witnesses below fail only by their own fault."""
    page = FakePage()
    res = SW.sweep(page, "a", "main", SW.SIX, "isolated", hists=["h"], profs=["p"], reference=_fake_reference(page),
                   hist_tables={"h": "main"}, prof_tables={"p": "o"}, back_state="+∅")
    assert res.ledger.problems() == [], res.ledger.problems()[:4]


@UNIT
@KD
def test_2c07_required_checks_and_the_state_after_a_sweep_are_complete():
    """2C-07 (GPT42, GPT43, GPT44, GPT46, GPT48): (1) a required check recorded as NOT_APPLICABLE without being
    declared as allowed fails the ledger; (2) a reference without the histogram h that the sweep reads fails the
    sweep (a missing comparison is a failure); (3) a profile of another table left changed, and (4) another control
    left in another state, after the sweep and its return to the background, fail the sweep."""
    escaped = []
    L = C.Ledger(required=["x"])
    L.add("x", C.NOT_APPLICABLE, "no reason given by the test")
    if not L.problems():
        escaped.append("NOT_APPLICABLE without permission")
    page = FakePage()
    res = SW.sweep(page, "a", "main", SW.SIX, "isolated", hists=["h"], profs=["p"],
                   reference=_fake_reference(page, with_hist=False), hist_tables={"h": "main"}, prof_tables={"p": "o"},
                   back_state="+∅")
    if not res.ledger.problems():
        escaped.append("a reference without histogram h")
    for fault in ("profile", "control"):
        page = FakePage(fault)
        res = SW.sweep(page, "a", "main", SW.SIX, "isolated", hists=["h"], profs=["p"], reference=_fake_reference(page),
                       hist_tables={"h": "main"}, prof_tables={"p": "o"}, back_state="+∅")
        if not res.ledger.problems():
            escaped.append(f"{fault} left changed after the sweep")
    drv.known_defect(bool(escaped), W07_LEDGER + f"; here not found: {escaped}")


W08_REASON = ("2C-08 (P1): the test of the deliberate faults counts any failure as the fault caught, also a page error "
              "or a harness failure that has nothing to do with the fault")


@UNIT
@KD
def test_2c08_a_fault_counts_as_caught_only_for_its_own_reason():
    """2C-08: for each deliberate fault of page D4, a failure message of an unrelated kind (a page error, a page that
    did not settle) is not taken as the fault caught; the message the fault itself produces is (FAULT_REASONS)."""
    from . import test_headless_invariance_missing as D4T
    unrelated = ["2 new page or console errors: ['pageerror: TypeError: x is undefined']",
                 "background combined a: the page did not settle: {'settled': False}"]
    wrongly = [(f, u[:30]) for f in D4T.FAULTS for u in unrelated if D4T._was_caught(f, u)]
    drv.known_defect(bool(wrongly), W08_REASON + f"; here taken as caught: {wrongly[:3]}")
    for f, sample in D4T.FAULT_SAMPLES.items():
        assert D4T._was_caught(f, sample), f"fault {f}: its own message is not recognized: {sample}"


W07_HELPERS = ("2C-07 (P1, stage 2 item 7 and stage 3 item 7): the stage 2 and 3 test helpers accept a truncated record "
               "of steps, empty or short row counts of a nonempty table, other row ids with the right number of rows, "
               "and an action the page ignored (the expected state is taken from the page itself)")


@UNIT
@KD
def test_2c07_the_stage_2_intersection_helper_is_strict():
    """2C-07 (stage 2 item 7): the helper of T35/T36 (_check, _problems) fails (1) a record with fewer snapshots than
    steps, (2) an empty row-count array for a table of 3 rows, (3) a row-count array of 2 values for 3 rows."""
    from .test_headless_phase5_4_intersection import Model, _check, _problems
    values, filters = [0.5, 2.0, 3.0], [("f0", (0.0, 1.0))]
    steps = [{"target": "f0", "props": {"invert": True}}, {"target": "f0", "props": {"invert": False}}]
    m = Model(values, filters)
    m.apply(steps[0])
    w = m.expected()
    good = {"n": 3, "rows": w["rows"], "extra": [], "vector_length": 32, "indices": w["rows"], "negative": 0,
            "counts": w["counts"]}
    escaped = []
    if not _check({"steps": [good]}, Model(values, filters), steps):
        escaped.append("one snapshot for two steps")
    if not _problems({**good, "counts": []}, w, "x", True):
        escaped.append("no counts for 3 rows")
    if not _problems({**good, "counts": w["counts"][:2]}, w, "x", True):
        escaped.append("2 counts for 3 rows")
    drv.known_defect(bool(escaped), W07_HELPERS + f"; here accepted: {escaped}")


@pytest.mark.feature("FILTER.statistics")
@_node
@KD
def test_2c07_the_stage_3_statistics_helper_is_strict(node_session, tmp_path):
    """2C-07 (stage 3 item 7): the helper of T18 - T29 (problems) fails a snapshot whose row ids differ from numpy's
    while their number is right, and a snapshot whose popup still shows the state before an action that asked for
    another (the expected state comes from the actions, not from the page)."""
    from .test_headless_phase5_4_statistics import MIXED, problems
    from .test_headless_phase5_4_statistics import _run as _stats_run
    df = mixed_table(40)
    got = _stats_run(node_session, tmp_path, "c07_helper", _stats_page(df, mixed_widgets()), MIXED, [])
    snap = got["steps"][0]
    assert problems(df, MIXED, snap, "load") == [], "the snapshot at load is refused"
    ids = snap.get("row_ids")
    n = snap["rows"]
    shifted = [(int(i) + 1) % len(df) for i in (ids if ids is not None else range(n))]
    escaped = []
    if not problems(df, MIXED, {**snap, "row_ids": shifted}, "other row ids"):
        escaped.append("other row ids, the same number")
    if not problems(df, MIXED, {**snap, "requested": {"a": "−∅"}}, "an ignored action"):
        escaped.append("an action the page ignored")
    drv.known_defect(bool(escaped), W07_HELPERS + f"; here accepted: {escaped}")
