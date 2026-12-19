"""PHASE_5_4 iteration 2a (Claude10.RI, 2026-12-18): one named test for each registered wrong result and contract item
that iteration 2 must fix (stage 1 register A1; stage 2 review items 1-6 and 10; stage 3 review items 2 and 4; stage 4
review items S4-01, S4-02, S4-04, S4-05). Tests only: no production file changes in 2a.

In plain words. Each test builds the smallest page that shows the problem, as the reviews describe it, and compares
the page with the expected rows or numbers computed from the original values (oracles/list_states.py,
oracles/range_states.py). Until the fix, each test is a strict expected failure: it fails only with the exact wrong
result named in its message (driver KnownDefect); any other failure, or a page without the problem, makes the test fail
as usual. With the fix (iteration 2b) the mark is removed and the signature becomes a regression check.

The register crosswalk (which test covers which item, in which iteration) is in
headless/dashboards/README_invariance_catalogue.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .dashboards import invariance_driver as drv
from .engine.node_session import InvariantViolated
from .oracles import list_states as O
from .test_headless_phase5_4_controls import _eval, _node_page, _raw_build
from .test_headless_phase5_4_list_rule import _build, _frame, _run
from .test_headless_phase5_4_list_rule import _wrap as _list_wrap
from .test_headless_phase5_4_statistics import _page as _stats_page
from .test_headless_phase5_4_statistics import _wrap as _stats_wrap
from .test_headless_phase5_4_statistics import mixed_table, mixed_widgets

UNIT = pytest.mark.headless_unit


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


# ============================================================================================== stage 2 item 1
S2_1 = ("stage 2 review item 1 (P0): the empty text \"\" is a real category but a list treats it as no selection; "
        "selecting \"\" with missing values kept returns only the missing rows")
EMPTY = np.array(["", "pi", None, "", "K", None, "pi", ""] * 5, dtype=object)


def _empty_text(node_session, tmp_path, kind):
    page = _build(_frame(c=EMPTY), [[kind, ["c"], {"name": "c"}]])
    value = "" if kind == "select" else [""]
    got = _run(node_session, tmp_path, f"s2_1_{kind}", page,
               {"name": "c", "widget": "Select" if kind == "select" else "MultiSelect", "title": "c", "value": value,
                "states": ["+∅", "−∅"]})
    plus, minus = (s["rows"] for s in got["steps"])
    want_plus, want_minus = O.rows(EMPTY, "+∅", [""]), O.rows(EMPTY, "−∅", [""])
    only_missing = O.rows(EMPTY, "∅", [])
    drv.regression(plus == only_missing and minus == [], S2_1 + f"; here +∅ keeps {plus[:6]}, −∅ keeps {minus[:6]}")
    assert (plus, minus) == (want_plus, want_minus), f"+∅ {plus[:8]} (numpy {want_plus[:8]}), −∅ {minus[:8]} " \
                                                     f"(numpy {want_minus[:8]})"


@pytest.mark.feature("FILTER.select")
@_node
def test_s2_1_the_empty_text_can_be_selected_in_a_select(node_session, tmp_path):
    """Stage 2 item 1: a select on [\"\", pi, None, ...]: choosing \"\" keeps the \"\" rows and, with +∅, the missing
    rows; −∅ only the \"\" rows. Numpy's rows from the original values."""
    _empty_text(node_session, tmp_path, "select")


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_s2_1_the_empty_text_can_be_selected_in_a_multiselect(node_session, tmp_path):
    """Stage 2 item 1, the control case: the multiSelect already keeps the \"\" rows (the defect is the select's)."""
    _empty_text(node_session, tmp_path, "multiSelect")


# ============================================================================================== stage 2 item 2
S2_2 = ("stage 2 review item 2 (P0): a signed raw value in a whitelist bit mask is lost: selecting -1 keeps no row")


@pytest.mark.feature("FILTER.multiSelectBitmask")
@_node
def test_s2_2_a_negative_raw_value_in_a_whitelist_is_kept(node_session, tmp_path):
    """Stage 2 item 2: whitelist mode on raw values -1, 0, 1 with the entries neg=-1, zero=0, one=1: choosing neg keeps
    exactly the rows with -1, ¬ the others. (The sparse 2**30 case, an allocation of about 1 GiB, is measured with the
    fix in 2b: approval 3.3 allows a witness that can only be attributed after its fix.)"""
    v = np.array([-1, 0, 1, -1, 1, 0] * 6, dtype=np.int64)
    mapping = {"neg": -1, "zero": 0, "one": 1}
    page = _build(_frame(flags=v), [["multiSelectBitmask", ["flags"], {"mapping": mapping, "how": "whitelist",
                                                                       "title": "flags", "name": "flags"}]])
    got = _run(node_session, tmp_path, "s2_2", page, {"name": "flags", "widget": "MultiSelect", "title": "flags",
                                                       "value": ["neg"], "states": ["on", "¬"]})
    on, neg = (s["rows"] for s in got["steps"])
    want = np.flatnonzero(v == -1).tolist()
    drv.regression(on == [] and want != [], S2_2 + f"; here on keeps no row, numpy {len(want)} rows")
    assert on == want and neg == np.flatnonzero(v != -1).tolist(), f"on {on[:8]} (numpy {want[:8]}), ¬ {neg[:8]}"


# ============================================================================================== stage 2 item 3
S2_3 = ("stage 2 review item 3 (P0): two lists on one column with the author's lists [1] and ['1'] share one derived "
        "column: the second overwrites the first, so one control keeps the other's rows")
MIXED_TYPES = np.array([1, "1", 2, "2", 1, "1"] * 4, dtype=object)


TYPED_JS = _list_wrap(r"""
  const out = {};
  for (const [name, other] of [['int', 'text'], ['text', 'int']]) {
    await choose(popup(other), 'off');
    await choose(popup(name), 'on');
    out[name] = selected();
    await choose(popup(other), 'on');
  }
  return out""")


def _typed_rows(values, wanted) -> list:
    return [i for i, x in enumerate(values.tolist()) if type(x) is type(wanted) and x == wanted]


@pytest.mark.feature("FILTER.multiSelect")
@_node
@pytest.mark.parametrize("order", ["int_first", "text_first"])
def test_s2_3_lists_of_different_types_on_one_column_keep_their_own_rows(node_session, tmp_path, order):
    """Stage 2 item 3: a column with the integer 1 and the text '1'; one multiSelect with the author's list [1], one
    with ['1'], built in both orders. Each, alone (the other off), keeps the rows of its own typed value; or the page
    refuses the second by name (a named refusal is an accepted fix)."""
    specs = [["multiSelect", ["c", 1], {"name": "int"}], ["multiSelect", ["c", "1"], {"name": "text"}]]
    if order == "text_first":
        specs.reverse()
    try:
        page = _raw_build(_frame(c=MIXED_TYPES), specs)
    except ValueError as exc:                                   # a named refusal: the fix may choose it
        assert "1" in str(exc) and "c" in str(exc), f"a refusal that names neither the column nor the value: {exc}"
        return
    p, report = _node_page(node_session, tmp_path, f"s2_3_{order}", page)
    rows = _eval(p, report, TYPED_JS, {})
    assert "error" not in rows, rows
    want = {"int": _typed_rows(MIXED_TYPES, 1), "text": _typed_rows(MIXED_TYPES, "1")}
    drv.regression(rows["int"] == rows["text"], S2_3 + f"; here both keep {rows['int'][:6]}")
    assert rows == want, f"the page keeps {rows}, numpy {want}"


# ============================================================================================== stage 2 item 4
S2_4 = ("stage 2 review item 4 (P0): a select with the author's choices ['pi', 'K'] and no default, on a column whose "
        "only value is K, starts at 'pi' (absent) and keeps no row, where before stage 2b it started at K")


@pytest.mark.feature("FILTER.select")
@_node
def test_s2_4_a_restricted_select_without_default_starts_at_a_present_value(node_session, tmp_path):
    """Stage 2 item 4 (GPT46's pre/post builder probe): ['K', 'K'] with the author's choices ['pi', 'K'] and no default:
    the select starts at K and keeps rows [0, 1], as before stage 2b."""
    v = np.array(["K", "K"], dtype=object)
    page = _build(_frame(c=v), [["select", ["c", "pi", "K"], {"name": "c"}]])
    got = _run(node_session, tmp_path, "s2_4", page, {"name": "c", "widget": "Select", "title": "c", "states": []})
    drv.regression(got["start"]["value"] == "pi" and got["start"]["rows"] == [],
                     S2_4 + f"; here it starts at {got['start']['value']!r} with rows {got['start']['rows']}")
    assert (got["start"]["value"], got["start"]["rows"]) == ("K", [0, 1]), got["start"]


# ============================================================================================== stage 2 item 5
S2_5 = ("stage 2 review item 5 (P0): the text query keeps the rows of the table's old values after the table's data "
        "is replaced by new values of the same length")
REPLACE_JS = _stats_wrap(r"""
  const out = {before: selected()};
  await act({data: {column: 'v', values: arg.values}});
  out.after = selected();
  return out""")


@pytest.mark.feature("FILTER.text_query")
@_node
def test_s2_5_a_query_follows_a_replaced_column(node_session, tmp_path):
    """Stage 2 item 5, the control case: the query `return v > 0.5` on v = [0.9, 0.1, ...]; the column v replaced by
    [0.1, 0.9, ...] (same length) through the table's data: the query keeps the rows that are now true. This passes
    today; the item's witnesses (a source reference rebound, GPT43; a table emptied and grown again, Claude20) are
    the D4 replacement test (test_headless_invariance_missing.py) and, for the rebinding, a witness taken with the
    fix in 2b."""
    v = np.array([0.9, 0.1] * 8)
    page = _build(_frame(v=v), [["textQuery", {"name": "q", "value": "return v > 0.5"}]], figures=[[["x"], ["v"]]])
    p, report = _node_page(node_session, tmp_path, "s2_5", page)
    new = [0.1, 0.9] * 8
    got = _eval(p, report, REPLACE_JS, {"values": new, "controls": [], "tables": []})
    assert "error" not in got, got
    want = [i for i, x in enumerate(new) if x > 0.5]
    drv.regression(got["after"] == got["before"] and got["before"] != want, S2_5)
    assert got["after"] == want, f"after the replacement the query keeps {got['after'][:8]}, numpy {want[:8]}"


# ============================================================================================== stage 2 item 6
S2_6 = ("stage 2 review item 6 (P1): a list on a numeric column shows 'inf' as a choice, although every row with "
        "infinity is a missing value")


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_s2_6_no_choice_for_a_missing_value(node_session, tmp_path):
    """Stage 2 item 6: a multiSelect on [0.5, 1.0, inf, NaN, -inf, ...] with the author's list [0.5, 1.0, inf]: the
    author's inf is a missing value, not a choice (dropped, or refused by name); 0.5 and 1.0 stay."""
    v = np.array([0.5, 1.0, np.inf, np.nan, -np.inf, 1.0] * 4)
    page = _build(_frame(n=v), [["multiSelect", ["n", 0.5, 1.0, np.inf], {"name": "n"}]])
    got = _run(node_session, tmp_path, "s2_6", page, {"name": "n", "widget": "MultiSelect", "title": "n", "states": []})
    phantom = [o for o in got["options"] if o.lower() in ("inf", "-inf", "nan")]
    drv.regression(bool(phantom), S2_6 + f"; here the choices are {got['options']}")
    assert sorted(got["options"]) == ["0.5", "1.0"], f"the choices are {got['options']}"


# ============================================================================================== stage 2 item 10
S2_10 = "stage 2 review item 10 (P1): the text query's editor is empty although its query is active"
EDITOR_JS = _stats_wrap(r"""
  const t = models.filter(m => m.type === 'TextAreaInput');
  return {values: t.map(m => m.value), rows: selected().length}""")


@pytest.mark.feature("FILTER.text_query")
@_node
def test_s2_10_the_query_editor_shows_the_active_query(node_session, tmp_path):
    """Stage 2 item 10 (T37 page): the query `return v > 0.5` keeps its rows, and its editor shows that query."""
    page = _stats_page(mixed_table(60), mixed_widgets())
    p, report = _node_page(node_session, tmp_path, "s2_10", page)
    got = _eval(p, report, EDITOR_JS, {"controls": [], "tables": []})
    assert "error" not in got, got
    drv.regression(got["values"] == [""], S2_10 + f"; here the editor holds {got['values']}")
    assert got["values"] == ["return v > 0.5"], got


# ============================================================================================== stage 1 register A1
A1 = ("stage 1 register A1 (P0 in its case): explicit limits given as NumPy int8 are subtracted in int8, the difference "
      "overflows, and the control is refused as reversed (or gets a negative step)")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_a1_explicit_int8_limits_do_not_overflow():
    """Register A1: a range control with explicit limits np.int8(-128) and np.int8(127) on an int8 column gets the
    limits -128 .. 127 and a positive step (in Python numbers), without an overflow warning turning it round."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import sliderLimits
    df = pd.DataFrame({"v": np.array([-128, 0, 127], dtype=np.int8)})
    try:
        with np.errstate(over="ignore"):
            start, end, step, flag, _ = sliderLimits(df, ["v", np.int8(-128), np.int8(127)], "range")
    except (ValueError, OverflowError, FloatingPointError) as exc:
        drv.regression(True, A1 + f"; here: {type(exc).__name__}: {exc}")
        raise
    drv.regression(not step > 0, A1 + f"; here step {step!r}")
    assert (float(start), float(end)) == (-128.0, 127.0) and step > 0 and flag == "", (start, end, step, flag)


# ============================================================================================== stage 3 item 2
S3_2 = "stage 3 review item 2 (P1): the selection table still shows the obsolete column \"Is active\" next to State"
COLUMNS_JS = _stats_wrap(r"""
  const t = models.filter(m => m.type === 'DataTable');
  return {titles: t.length ? t[0].columns.map(c => c.title) : null}""")


@pytest.mark.feature("FILTER.statistics")
@_node
def test_s3_2_the_selection_table_has_no_is_active_column(node_session, tmp_path):
    """Stage 3 item 2: the selection table shows State (the popup's live state), not the obsolete "Is active"."""
    p, report = _node_page(node_session, tmp_path, "s3_2", _stats_page(mixed_table(40), mixed_widgets()))
    got = _eval(p, report, COLUMNS_JS, {"controls": [], "tables": []})
    assert "error" not in got and got["titles"], got
    drv.regression("Is active" in got["titles"], S3_2 + f"; here the columns are {got['titles']}")
    assert "State" in got["titles"], got["titles"]


# ============================================================================================== S4-01
S4_01 = ("stage 4 review item S4-01 (P0* for the missing count): two tables read the same column array; it is changed in "
         "place and only the second table is notified; the second table's missing count stays at its old value")
SHARED_JS = _stats_wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  st.check_mode = 'basic';                              // as on a user's page: the full recount would see it
  const main = models.find(m => m.type === 'ColumnDataSource' && m.data && 'a' in m.data && 'x' in m.data);
  const tr = models.find(m => m.type === 'ColumnDataSource' && m.name === 'tr');
  const text = () => named('ri_stats:tr.a') ? named('ri_stats:tr.a').text : null;
  // the second table reads the main table's column array itself (the same object): put into its data in place,
  // because assigning a new data object makes the page copy the arrays (iteration 2b: the 2a version did that, so the
  // array was not shared and the test failed for another reason)
  const shared = main.data.a;
  await settle([], () => { tr.data.a = shared; tr.change.emit() });
  const f = ctrl('tr.a');
  if (f.source.get_column(f.field) !== shared) return {error: 'the second table does not read the shared array'};
  const before = text();
  shared[0] = 2; shared[1] = 1;                         // the array changed in place: no missing value left in it
  await settle([], () => { tr.change.emit() });         // only the second table is notified
  await settle([], () => st.schedule());
  const now = f.source.get_column(f.field);
  return {before, after: text(), missing_now: Array.from(now).filter(x => !Number.isFinite(x)).length}""")


@pytest.mark.feature("FILTER.statistics")
@_node
def test_s4_01_a_shared_column_changed_in_place_is_counted_again(node_session, tmp_path):
    """S4-01 (the four reviewers' helper case, here on a page): main and tr both read [NaN, 1]; the array becomes
    [2, 1] in place and tr is notified: tr's control shows no missing value. Run in the page's ordinary check mode
    ("basic"): the full mode's recount without the cache finds the stale count (identity [6]), a user's page does not."""
    df = pd.DataFrame({"x": [0.0, 1.0], "a": [np.nan, 1.0]})
    tr = pd.DataFrame({"x": [0.0, 1.0], "a": [np.nan, 1.0]})
    page = _raw_build(df, [["range", ["a"]], ["range", ["tr.a"]]],
                      figures=[[["x"], ["a"]], [["x"], ["a"], {"source": "tr"}]],
                      sourceArray=[{"name": "tr", "data": tr}])
    p, report = _node_page(node_session, tmp_path, "s4_01", page)
    got = _eval(p, report, SHARED_JS, {"controls": [], "tables": []})
    assert "error" not in got, got
    drv.regression(got["missing_now"] == 0 and "∅" in (got["after"] or ""),
                     S4_01 + f"; here before {got['before']!r}, after {got['after']!r}")
    assert got["missing_now"] == 0 and "∅" not in (got["after"] or "∅"), got


# ============================================================================================== S4-02
S4_02 = ("stage 4 review item S4-02 (P1): the table's selection vector made shorter than the table is not found by the "
         "full checks; the line keeps its old count")
SHORT_JS = _stats_wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  st.check_mode = 'full';
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const x = models.find(m => m.id === st.intersections[0]);
  const v = x.cached_vector, kept = v;
  x.cached_vector = v.slice(0, Math.floor(v.length / 2));      // the representation no longer covers the table
  await settle([], () => st.schedule());
  const during = st.ri_problems.slice();
  x.cached_vector = kept;
  await settle([], () => st.schedule());
  // the fault was put in on purpose: only the problems it causes are acknowledged (S4-05; iteration 2c, item 2C-08)
  const ack = acknowledge(['^shape: table main: the selection vector has \\d+ values for \\d+ rows$',
                           '^\\[2\\] selection: table main: \\d+ rows differ between the counts and the selection vector']);
  return {during, after: st.ri_problems.slice(), n: x.row_count(), short: Math.floor(v.length / 2), ack}""")


@pytest.mark.feature("FILTER.statistics_checks")
@_node
def test_s4_02_a_short_selection_vector_is_found(node_session, tmp_path):
    """S4-02 (GPT48, GPT49 on the real page): the current selection vector cut to half its length: the full checks
    name a problem (identity [2] or a shape); the fault is undone in the same evaluation."""
    p, report = _node_page(node_session, tmp_path, "s4_02", _stats_page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, SHORT_JS, {"controls": [], "tables": ["main"]})
    assert "error" not in got, got
    drv.regression(got["during"] == [], S4_02 + f"; here a vector of {got['short']} for {got['n']} rows: no problem")
    assert got["during"] and got["after"] == [], got
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


# ============================================================================================== S4-04
S4_04 = ("stage 4 review item S4-04 (P1): when the intersection of a table cannot be found, the table line keeps its "
         "last count, unmarked")
LOST_JS = _stats_wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const line = () => named('ri_table_line:main').text;
  const before = line(), ids = st.intersections.slice();
  st._ri_m = null; st.intersections = ['no-such-model'];
  await settle([], () => st.schedule());
  const during = {line: line(), problems: st.ri_problems.slice()};
  st._ri_m = null; st.intersections = ids;
  await settle([], () => st.schedule());
  // the fault was put in on purpose: only the problem it causes is acknowledged (S4-05; iteration 2c, item 2C-08)
  const ack = acknowledge(['^ids: table main: its intersection \\(model no-such-model\\) is not in the page$']);
  return {before, during, after: line(), problems_after: st.ri_problems.slice(), ack}""")


@pytest.mark.feature("FILTER.statistics_checks")
@_node
def test_s4_04_a_line_without_its_table_is_marked(node_session, tmp_path):
    """S4-04 (several reviewers): the intersection's id no longer names a model: a problem is named and the line is
    marked (⚠ or unavailable), not left with its old count; restored in the same evaluation."""
    p, report = _node_page(node_session, tmp_path, "s4_04", _stats_page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, LOST_JS, {"controls": [], "tables": ["main"]})
    assert "error" not in got, got
    d = got["during"]
    drv.regression(d["line"] == got["before"] and not d["line"].startswith("⚠"),
                     S4_04 + f"; here the line stays {d['line']!r} with problems {d['problems'][:2]}")
    assert d["problems"] and d["line"] != got["before"] and got["problems_after"] == [], got
    assert got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got["ack"]


# ============================================================================================== S4-05
S4_05 = ("stage 4 review item S4-05 (P1): a problem found by the checks and gone again before the evaluation ends is "
         "not reported to the test: the Node harness judges the last state only")
LOST_PROBLEM_JS = _stats_wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics');
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const x = models.find(m => m.id === st.intersections[0]);
  const r = x._vectorize ? new Uint8Array(x.counts.buffer, x.counts.byteOffset, x.counts.length * 4) : x.counts;
  let i = 0; while (r[i] !== 1) i++;
  r[i] += 1;                                             // an unexpected fault, not acknowledged
  await settle([], () => st.schedule());
  const seen = st.ri_problems.slice();
  r[i] -= 1;                                             // repaired before the evaluation ends
  await settle([], () => st.schedule());
  return {seen}""")


@pytest.mark.feature("FILTER.statistics_checks")
@_node
def test_s4_05_a_problem_gone_before_the_end_still_fails_the_test(node_session, tmp_path):
    """S4-05: one evaluation with a fault that the checks see, then repaired: the harness must still fail the
    evaluation (an unacknowledged problem is kept until it is inspected)."""
    p, report = _node_page(node_session, tmp_path, "s4_05", _stats_page(mixed_table(150), mixed_widgets()))
    try:
        got = _eval(p, report, LOST_PROBLEM_JS, {"controls": [], "tables": ["main"]})
    except (InvariantViolated, AssertionError) as exc:
        assert "statistics" in str(exc) or "[1]" in str(exc), f"failed, but not for the problem: {exc}"
        return
    assert "error" not in got and got["seen"], f"the fault was not even seen by the checks: {got}"
    drv.regression(True, S4_05 + f"; here the checks saw {got['seen'][:1]} and the evaluation passed")


@UNIT
@pytest.mark.feature("FILTER.multiSelect")
def test_s2_3_two_values_with_the_same_text_are_refused_by_name():
    """Stage 2 item 3, the other half: a list without an author's list on a column holding the number 1 and the text
    '1' cannot show them apart (an entry is chosen by its text): the page build refuses it, naming both values."""
    from .test_headless_phase5_4_list_rule import _refused
    _refused(lambda: _raw_build(_frame(c=MIXED_TYPES), [["multiSelect", ["c"], {"name": "c"}]]), ["'1'", "1"],
             "a list on the values 1 and '1'")
