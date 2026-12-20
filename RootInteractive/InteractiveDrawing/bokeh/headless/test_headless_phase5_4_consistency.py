"""PHASE_5_4 stage 4a (Claude10.RI 2026-12-18): tests of the self-consistency checks of the statistics.

In plain words. Stage 3 shows how many rows each control and each table keeps (RIStatistics). Its review (consolidated
by GPT42.RI, 2026-12-18, section 5; the Architect's decision of the same day) asks for checks that compute the numbers
a second, independent way and compare: cheap checks ("basic") on every page, all checks ("full") as a debug mode on
demand and in every test, nothing with "off". A problem is written to the console, marked "⚠" on the table's line, and
fails the test (the harness's invariant 3). The checks never change a count. This file also holds the test of the
stage 3 review's item 1 (a missing count that stayed old when the code of missing list values changed) and item 6 (a
column scanned once, a table's change forgetting only its own columns).

The identities, numbered as in RIStatistics.ts: [1] the rows' counts add up to the filters' rejections; [2] rows
counted 0 are the selected rows; [3] the "only here" counts add up to the rows one control rejects; [4] the counts
made again row by row from the filters (full); [5] each filter's remembered pass is its current pass (full); [6] the
missing count (rule "missing only" in basic; scanned again without the cache in full).

Each fault below is put into a running page and taken out again in the same evaluation, so that the harness sees a
page without problems when the evaluation returns (else it fails the test: test_c3 shows that it does).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .engine.node_session import InvariantViolated
from .test_headless_phase5_4_controls import _eval, _node_page, _raw_build
from .test_headless_phase5_4_statistics import HELPERS, _page, _wrap, mixed_table, mixed_widgets

pytestmark = pytest.mark.feature("FILTER.statistics_checks")
UNIT = pytest.mark.headless_unit


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))

TOOLS = Path(__file__).resolve().parents[1] / "bokehTools.py"

# the page is put into a state where rows are rejected by one and by two controls; 150 rows: the last word has 22
# unused rows
STATE = [{"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.2, 0.7]},
         {"widget": {"type": "RangeSlider", "name": "b"}, "value": [0.3, 0.6]}]

FAULT_JS = _wrap(r"""
  const stats = models.filter(m => m.type === 'RIStatistics');
  if (stats.length !== 1) return {error: stats.length + ' statistics models'};
  const st = stats[0];
  const refresh = () => settle([], () => st.schedule());
  st.check_mode = arg.mode;
  for (const step of arg.steps) await act(step);
  await refresh();
  const before = st.ri_problems.slice(), runs0 = st.check_runs;
  const x = models.find(m => m.id === st.intersections[0]);
  const n = x.row_count();
  const r = x._vectorize ? new Uint8Array(x.counts.buffer, x.counts.byteOffset, x.counts.length * 4) : x.counts;
  const rowWith = (c, not) => { for (let i = 0; i < n; i++) if (r[i] === c && i !== not) return i; return -1 };
  const ja = x.filters.indexOf(ctrl('a'));
  let undo = () => {}, where = null;
  if (arg.fault === 'drift') {                         // one row counted once too often
    const i = rowWith(1); where = i; r[i] += 1; undo = () => { r[i] -= 1 };
  } else if (arg.fault === 'moved') {                  // one rejection moved to another row: the same totals
    const a = rowWith(2), b = rowWith(1, a); where = [a, b];
    r[a] -= 1; r[b] += 1; undo = () => { r[a] += 1; r[b] -= 1 };
  } else if (arg.fault === 'mask') {                   // the remembered pass of control a changed in one row
    const kept = x.old_values[ja]; const copy = Int32Array.from(kept); copy[0] ^= 1; where = 0;
    x.old_values[ja] = copy; undo = () => { x.old_values[ja] = kept };
  } else if (arg.fault === 'shape') {                  // the remembered pass of control a one word too short
    const kept = x.old_values[ja]; x.old_values[ja] = kept.slice(0, kept.length - 1);
    undo = () => { x.old_values[ja] = kept };
  } else if (arg.fault === 'missing') {                // the cached missing count of control a wrong
    const f = ctrl('a'), col = f.source.get_column(f.field), e = st._ri_missing.get(col);
    const kept = e.counts.get('range'); e.counts.set('range', kept + 1); undo = () => { e.counts.set('range', kept) };
  } else if (arg.fault === 'vector') {                // the table's selection vector wrong in one row
    const v = x.cached_vector; const i = rowWith(0); where = i; v[i] = !v[i]; undo = () => { v[i] = !v[i] };
  } else if (arg.fault === 'offpass') {                // control q is off, yet the intersection remembers a pass for it
    const jq = x.filters.indexOf(ctrl('q')), kept = x.old_values[jq];
    x.old_values[jq] = new Int32Array(Math.ceil(n / 32)); undo = () => { x.old_values[jq] = kept };
  } else if (arg.fault === 'throw') {                  // the refresh itself fails
    const kept = x.row_count; x.row_count = () => { throw Error('row_count broken on purpose') };
    undo = () => { x.row_count = kept };
  } else if (arg.fault !== 'none') {
    return {error: 'unknown fault ' + arg.fault};
  }
  await refresh();
  const during = st.ri_problems.slice(), line = named('ri_table_line:main').text;
  const global_problems = (window.__RI_STATISTICS_PROBLEMS || []).slice();
  undo();
  await refresh();
  // iteration 2b (S4-05): the fault was put in on purpose and found: acknowledged here, so the harness's check of the
  // problems seen during the step judges only what this test did not expect; iteration 2c (2C-08): only the problems
  // of the identities this case expects (arg.ack)
  const ack = acknowledge(arg.ack);
  const acknowledged = ack.acknowledged;
  return {before, during, line, global_problems, where, after: st.ri_problems.slice(), acknowledged, ack,
          line_after: named('ri_table_line:main').text, runs: st.check_runs - runs0, n};""")


def _tags(problems):
    """The identities a list of problems names: "[1]" ... "[6]", "shape", "bounds", "ids", "refresh"."""
    out = set()
    for p in problems:
        m = re.match(r"(\[\d\]|shape|bounds|ids|refresh)", p)
        out.add(m.group(1) if m else "?")
    return out


def _ack_patterns(identities, table: str = "main") -> list:
    """Iteration 2c (2C-08): the regular expressions of the problems a deliberate fault is expected to cause, one per
    identity ("[1]" ... "[6]", "shape", "bounds", "ids", "refresh"): only these are acknowledged. Iteration 3 (2C-08,
    residual F): each names the table the fault was put in ("[1] rejections: table main: ...", "bounds: table main,
    control q: ..."), so the same kind of problem of another table is not acknowledged with it."""
    t = re.escape(table)
    return ["^" + re.escape(i) + r" [^:]*: table " + t + "[:,]" if i.startswith("[") else "^" + i + ": table " + t + "[:,]"
            for i in sorted(identities)]


# (case, mode) -> (fault, steps after STATE, identities that must be found, identities that must not be found)
MISSING_ONLY = [{"popup": "a", "value": "∅"}]
Q_OFF = [{"popup": "q", "value": "off"}]
CASES = {
    ("drift", "off"): ("drift", [], set(), {"[1]", "[4]"}),
    ("drift", "basic"): ("drift", [], {"[1]"}, {"[4]"}),
    ("drift", "full"): ("drift", [], {"[1]", "[4]"}, set()),
    # the same totals ([1] silent); a row counted 2 now counted 1 makes the "only here" sum differ ([3])
    ("moved", "basic"): ("moved", [], {"[3]"}, {"[1]", "[4]"}),
    ("moved", "full"): ("moved", [], {"[3]", "[4]"}, {"[1]"}),
    ("mask", "basic"): ("mask", [], {"[1]"}, {"[5]"}),
    ("mask", "full"): ("mask", [], {"[1]", "[5]"}, set()),
    ("shape", "basic"): ("shape", [], {"shape"}, set()),
    ("vector", "basic"): ("vector", [], {"[2]"}, set()),
    ("missing", "basic"): ("missing", [], set(), {"[6]"}),               # control a is not "missing only": not seen
    ("missing", "full"): ("missing", [], {"[6]"}, set()),
    ("missing_only", "basic"): ("missing", MISSING_ONLY, {"[6]"}, set()),  # "missing only": selected must be missing
    ("offpass", "basic"): ("offpass", Q_OFF, {"bounds"}, set()),
    ("throw", "basic"): ("throw", [], {"refresh"}, set()),
    ("none", "full"): ("none", [], set(), {"[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "shape", "bounds", "ids", "refresh"}),
}


# iteration 2c (2C-08): what else a fault causes, by its nature, besides the identities it must be found by: these are
# acknowledged with it; anything else seen during the step fails the test
ALSO = {("drift", "full"): {"[3]"}, ("offpass", "basic"): {"[1]", "[3]"}, ("shape", "basic"): {"[1]", "[3]"}}


@_node
@pytest.mark.parametrize("case,mode", sorted(CASES))
def test_c1_each_fault_is_found_by_the_checks_it_should_and_cleared_after(node_session, tmp_path, case, mode):
    """C1: each fault is put into a running page (150 rows, five kinds of control, a selection table), the checks run,
    the fault is taken out, the checks run again. The problems found name the expected identities; the table line
    carries "⚠" exactly while there is a problem; everything is clear afterwards; "off" runs no check."""
    fault, steps, must, must_not = CASES[(case, mode)]
    p, report = _node_page(node_session, tmp_path, f"checks_{case}_{mode}", _page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, FAULT_JS, {"mode": mode, "fault": fault, "steps": STATE + steps, "controls": [], "tables": ["main"],
                                      "ack": _ack_patterns(must | ALSO.get((case, mode), set()))})
    assert "error" not in got, got
    assert got["before"] == [], f"problems before the fault: {got['before']}"
    found = _tags(got["during"])
    assert must <= found, f"{case}/{mode}: expected {sorted(must)}, found {got['during']} (fault at {got['where']})"
    assert not (must_not & found), f"{case}/{mode}: must not find {sorted(must_not & found)}: {got['during']}"
    assert got["line"].startswith("⚠") == bool(got["during"]), f"the table line {got['line']!r} with {got['during']}"
    assert got["global_problems"] == got["during"], "the console's __RI_STATISTICS_PROBLEMS differs from the model's"
    assert got["after"] == [] and not got["line_after"].startswith("⚠"), f"not cleared: {got['after']}, {got['line_after']!r}"
    assert (got["runs"] == 0) == (mode == "off"), f"the checks ran {got['runs']} times in mode {mode}"
    # iteration 2c (2C-08): what was seen during the step is exactly what this case expects, nothing else
    assert _tags(got["acknowledged"]) <= must | ALSO.get((case, mode), set()), f"{case}/{mode}: seen during the step, not expected: {got['acknowledged']}"
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


@_node
def test_c2_an_inverted_control_with_unused_bits_is_no_problem(node_session, tmp_path):
    """C2: control a inverted from code on 150 rows (its complemented pass sets the 22 unused rows of the last word):
    the full checks find nothing (the unused rows never count)."""
    p, report = _node_page(node_session, tmp_path, "checks_inverted", _page(mixed_table(150), mixed_widgets()))
    steps = STATE + [{"setv": "a", "props": {"invert": True}}]
    got = _eval(p, report, FAULT_JS, {"mode": "full", "fault": "none", "steps": steps, "controls": [], "tables": ["main"]})
    assert "error" not in got, got
    assert got["before"] == [] and got["during"] == [] and got["after"] == [], got


@_node
def test_c3_a_problem_left_in_the_page_fails_the_test(node_session, tmp_path):
    """C3: the harness is strict: a problem still present when an evaluation returns raises InvariantViolated, naming
    the check; once the fault is taken out the page is accepted again."""
    p, report = _node_page(node_session, tmp_path, "checks_strict", _page(mixed_table(150), mixed_widgets()))
    inject = _wrap(r"""
      const st = models.find(m => m.type === 'RIStatistics');
      for (const step of arg.steps) await act(step);
      const x = models.find(m => m.id === st.intersections[0]);
      const r = x._vectorize ? new Uint8Array(x.counts.buffer, x.counts.byteOffset, x.counts.length * 4) : x.counts;
      let i = 0; while (r[i] !== 1) i++;
      r[i] += 1; window.__ri_c3_row = i;
      await settle([], () => st.schedule());
      return {problems: st.ri_problems.slice()}""")
    with pytest.raises(InvariantViolated, match=r"statistics check: \[1\]"):
        p.evaluate(inject, {"steps": STATE, "controls": [], "tables": ["main"]})
    repair = _wrap(r"""
      const st = models.find(m => m.type === 'RIStatistics');
      const x = models.find(m => m.id === st.intersections[0]);
      const r = x._vectorize ? new Uint8Array(x.counts.buffer, x.counts.byteOffset, x.counts.length * 4) : x.counts;
      r[window.__ri_c3_row] -= 1;
      await settle([], () => st.schedule());
      return {problems: st.ri_problems.slice()}""")
    report.page_errors.clear()
    got = _eval(p, report, repair, {"controls": [], "tables": ["main"]})
    assert got == {"problems": []}, got


@_node
def test_c4_a_model_id_not_in_the_page_is_a_named_problem(node_session, tmp_path):
    """C4 (the stage 3 review, item 4): a control whose filter id names no model of the page is not counted as "all
    rows pass" in silence: the basic check names it, and the harness fails."""
    from RootInteractive.InteractiveDrawing.bokeh.RIStatistics import RIStatistics
    page = _page(mixed_table(60), mixed_widgets(), statisticsCheck="basic")
    st = list(page.pAll.select({"type": RIStatistics}))
    assert len(st) == 1
    st[0].filters = ["no-such-model"] + list(st[0].filters[1:])
    with pytest.raises(InvariantViolated, match=r"ids: table main, control a: its filter \(model no-such-model\)"):
        p, report = _node_page(node_session, tmp_path, "checks_bad_id", page)
        p.evaluate(_wrap("await settle([], () => {}); return {}"), {"controls": [], "tables": []})


MISSING_CODE_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  const f = ctrl('ms'), col = f.source.get_column(f.field);
  const count = code => { let c = 0; for (const v of col) if (v === code) c++; return c };
  const row = tableData().control.indexOf('ms');
  const shown = () => ({table: tableData().missing[row], title: named('ri_stats:ms').text});
  const out = {start: {code: f.missing_code, expected: count(f.missing_code), ...shown()}};
  await settle([], () => f.setv({missing_code: arg.code}));
  out.changed = {code: f.missing_code, expected: count(arg.code), ...shown()};
  await settle([], () => f.setv({missing_code: -1}));
  out.back = {code: f.missing_code, expected: count(-1), ...shown()};
  out.problems = (st.ri_problems || ['no checks in this version']).slice();
  return out""")


@_node
def test_c5_the_missing_count_follows_a_new_code_of_missing_values(node_session, tmp_path):
    """C5 (the stage 3 review, item 1, P0): the list control's code of missing values changed from code (setv), and
    back: the Missing column of the selection table equals the rows of the new code, counted here from the column."""
    p, report = _node_page(node_session, tmp_path, "checks_missing_code", _page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, MISSING_CODE_JS, {"code": 0, "controls": [], "tables": []})
    assert "error" not in got, got
    for when in ("start", "changed", "back"):              # the count first: it is the defect of the review's item 1
        g = got[when]
        assert g["table"] == str(g["expected"]), f"{when}: code {g['code']}: Missing shows {g['table']}, {g['expected']} rows have it"
    assert got["start"]["expected"] != got["changed"]["expected"], "the test needs two codes with different counts"
    assert got["problems"] == [], got["problems"]


SCANS_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  const out = {load: st.missing_scans};
  // a second control on the same column (the builder makes one filter per column, so it is stood in for by an object
  // with the filter's rule, table and column)
  const fa = ctrl('a');
  st.missing_of({properties: fa.properties, source: fa.source, field: fa.field});
  out.shared = st.missing_scans;
  await act({widget: {type: 'RangeSlider', name: 'a'}, value: [0.25, 0.65]});
  out.slider = st.missing_scans;
  const tr = ctrl('tr.pt').source;
  await settle([], () => { tr.data = {...tr.data, pt: Array.from(tr.data.pt, v => v * 0.5)} });
  out.other_table = st.missing_scans;
  const main = ctrl('b').source;
  await settle([], () => { main.data = {...main.data, b: Array.from(main.data.b, v => v)} });
  out.main_table = st.missing_scans;
  out.problems = (st.ri_problems || ['no checks in this version']).slice();
  return out""")


@_node
def test_c6_a_column_is_scanned_once_and_a_table_change_rescans_only_that_table(node_session, tmp_path):
    """C6 (the stage 3 review, item 6): range controls on columns a and b of the main table and on column pt of a
    second table. At load 3 columns are scanned for missing values; a second control reading column a by the same rule
    scans nothing; a slider move scans nothing; a new column of the second table scans only that table (1); a revision
    of the main table scans its 2 columns again (a table's change forgets the columns of that table only)."""
    df = mixed_table(60)
    tr = pd.DataFrame({"pt": ((np.arange(45) * 0.29) % 1.0)})
    widgets = [["range", ["a"]], ["range", ["b"]], ["range", ["tr.pt"]]]
    page = _raw_build(df, widgets, figures=[[["x"], ["v"]], [["pt"], ["pt"], {"source": "tr"}], ["selectionTable", {"name": "seltab"}]],
                      sourceArray=[{"name": "tr", "data": tr}])
    p, report = _node_page(node_session, tmp_path, "checks_scans", page)
    got = _eval(p, report, SCANS_JS, {"controls": [], "tables": []})
    assert "error" not in got, got
    assert got == {"load": 3, "shared": 3, "slider": 3, "other_table": 4, "main_table": 6, "problems": []}, got


@UNIT
def test_c7_the_option_its_values_and_the_defaults():
    """C7: statisticsCheck takes "off", "basic", "full" and refuses anything else, naming the option; the page's model
    carries the mode; the shipped default is "basic" (bokehTools.py) and the tests' default is "full" (conftest)."""
    from RootInteractive.InteractiveDrawing.bokeh import bokehTools
    from RootInteractive.InteractiveDrawing.bokeh.RIStatistics import RIStatistics
    df = mixed_table(40)
    for mode in ("off", "basic", "full"):
        st = list(_page(df, mixed_widgets(), statisticsCheck=mode).pAll.select({"type": RIStatistics}))
        assert [m.check_mode for m in st] == [mode]
    st = list(_page(df, mixed_widgets()).pAll.select({"type": RIStatistics}))
    assert [m.check_mode for m in st] == ["full"], "the tests build every page with the full checks"
    assert bokehTools.STATISTICS_CHECK_DEFAULT == "full"
    assert re.search(r'^STATISTICS_CHECK_DEFAULT = "basic"$', TOOLS.read_text(encoding="utf-8"), re.M), \
        "the shipped default must be basic"
    with pytest.raises(ValueError, match="statisticsCheck='on'"):
        _page(df, mixed_widgets(), statisticsCheck="on")


RUNTIME_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  st.check_mode = 'off';
  const runs0 = st.check_runs;
  await settle([], () => st.schedule());
  const off = st.check_runs - runs0;
  window.RI_STATISTICS_CHECK = 'full';
  await settle([], () => st.schedule());
  const on = st.check_runs - runs0 - off;
  delete window.RI_STATISTICS_CHECK;
  return {off, on, mode: st.mode()}""")


@_node
def test_c8_the_debug_mode_on_demand_from_the_console(node_session, tmp_path):
    """C8: a page with the checks off runs none; RI_STATISTICS_CHECK = "full" set in the console runs them at the next
    refresh, without building the page again; removing it gives the page's own mode back."""
    p, report = _node_page(node_session, tmp_path, "checks_runtime", _page(mixed_table(60), mixed_widgets()))
    got = _eval(p, report, RUNTIME_JS, {"controls": [], "tables": []})
    assert got == {"off": 0, "on": 1, "mode": "off"}, got
