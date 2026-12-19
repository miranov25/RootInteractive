"""PHASE_5_4 stage 3a: the statistics of the controls and of each table, on pages built by RootInteractive's own page
builder, in Node (Claude10.RI, 2026-12-18).

In plain words: stage 3 shows how many rows each control and each table keeps (proposal v0.4, section 8):
- one line per table with controls of its own: "main: 789 400 / 1 000 000 selected" (exact);
- on each control's existing title row: "sel 812k ∅3.1k" (rounded; ∅ only when the column has missing values; when
  the control is off, only ∅);
- in the selection table, if the page has one: the columns Missing, Selected, Rejected, Only here (exact), the column
  State (the popup's label), and one row "all controls" per table;
- the page option `controlCounts` (default True) hides the title-row numbers and the table lines; with it False and no
  selection table, nothing is computed at all.
These tests are written before the code (part a of stage 3). They build pages as a user does, act on them as a user
does (popup choices, slider moves, list choices, a revision of the data) and compare every number the page shows with
numpy (oracles/statistics.py), from the rows each control keeps by the rules of stages 1 and 2.

THE CONTRACT these tests fix for stage 3b (for the review of stage 3a):
- the control numbers are the `text` of a model named "ri_stats:" + the control's name (a range control: its column; a
  list control or the text query: its option `name`, else its column);
- each table line is the `text` of a model named "ri_table_line:" + the table's name ("main" for the main table);
- the selection table (a DataTable, here named "seltab") has in its source the columns `control` (the control's
  name; "" in an "all controls" row), `state`, `missing`, `selected`, `rejected`, `only_here` (exact numbers as text,
  or "n/a"), and `type` "all controls" in the table's own row;
- the statistics are computed by one model of type "RIStatistics" with a Boolean property `only_here` (true only when
  a selection table needs "only here") and a static method `format_count(n)` (the rounding of 8.3);
- with controlCounts=False and no selection table, the page has no RIStatistics model.

    test (proposal 14)  what
    ------------------  ------------------------------------------------------------------------------------------------
    T18, T19, T27-T29    a page with range, list, bit-mask and text-query controls and a selection table: after load and
                         after each of ten user actions, every number against numpy; the invariants; the State column;
                         "only here" also by switching each control off in turn
    T28                  the rounding: 999, 1 000, 1 234, 1 235, 999 500, 1 000 000 and others
    T20                  255, 256 and 257 controls (both counting forms of the intersection); tables of 0, 1, 31, 32,
                         33, 255, 256 and 257 rows; all off, all rejecting, overlapping
    T21                  the refresh: the same bits with another missing count; other bits with the same table rows; a
                         revision of the data while the control is off; the first load with every control off. A
                         listener on the intersection's change alone would miss some of them: checked
    T22                  the four configurations of controlCounts and the selection table; the legend line stays
    T24                  a filter inverted from code: its numbers are those of its inverted rows
    T25                  two tables: each table line counts its own table with its own controls only
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import list_states as LS
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as RS
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import statistics as S
from .test_headless_phase5_4_controls import _eval, _models, _node_page, _raw_build
from .test_headless_phase5_4_list_rule import HELPERS as LIST_HELPERS

UNIT = pytest.mark.headless_unit
NOT_YET = "the page shows no statistics yet (stage 3b adds them, proposal 8.3)"


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


# ============================================================================================== the page
MAPPING = {"a": 1, "b": 2, "c": 4}
QUERY = "return v > 0.5"


def mixed_table(n: int = 150) -> pd.DataFrame:
    i = np.arange(n)
    a = ((i * 0.37) % 1.0).astype(np.float64)
    a[i % 7 == 3] = np.nan
    a[i % 11 == 4] = np.inf
    b = ((i * 0.61) % 1.0).astype(np.float64)
    c = np.array(["pi", "K", "p", "e"], dtype=object)[i % 4]
    c[i % 9 == 2] = None
    flags = np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, 8])[i % 10].astype(np.int64)
    v = ((i * 0.53) % 1.0).astype(np.float64)
    v[i % 13 == 6] = np.nan
    return pd.DataFrame({"x": (i % 50) / 50.0, "a": a, "b": b, "c": c, "flags": flags, "v": v})


# control name -> (kind, column)
MIXED = {"a": ("range", "a"), "b": ("range", "b"), "ms": ("multiSelect", "c"), "bits": ("multiSelectBitmask", "flags"),
         "q": ("textQuery", "v")}


def mixed_widgets() -> list:
    return [["range", ["a"]], ["range", ["b"]], ["multiSelect", ["c"], {"name": "ms"}],
            ["multiSelectBitmask", ["flags"], {"mapping": MAPPING, "how": "any", "title": "flags", "name": "bits"}],
            ["textQuery", {"name": "q", "value": QUERY}]]


def _page(df, widgets, *, table=True, **page):
    figures = [[["x"], ["v"]]] + ([["selectionTable", {"name": "seltab"}]] if table else [])
    return _raw_build(df, widgets, figures=figures, **page)


# ============================================================================================== the JavaScript
HELPERS = LIST_HELPERS + r"""
  // the models by name, once (a page of 257 controls is looked at hundreds of times)
  const byName = new Map();
  for (const m of models) if (m.name) { const l = byName.get(m.name) || []; l.push(m); byName.set(m.name, l) }
  const ctrl = name => {
    const fs = (byName.get(name) || []).filter(m => ['RangeFilter', 'MultiSelectFilter', 'ColumnFilter'].includes(m.type));
    if (fs.length !== 1) throw Error(fs.length + ' filters named ' + name);
    return fs[0];
  };
  const named = n => { const s = byName.get(n) || []; return s.length === 1 ? s[0] : null };
  const stateOf = f => ({type: f.type, active: f.active, invert: f.invert,
    missing: 'missing' in f.properties ? f.missing : null, outside: 'outside' in f.properties ? f.outside : null,
    range: f.type === 'RangeFilter' ? Array.from(f.range).map(String) : null,
    selected: f.type === 'MultiSelectFilter' ? Array.from(f.selected) : null,
    how: f.type === 'MultiSelectFilter' ? f.how : null, coded: f.type === 'MultiSelectFilter' ? f.missing_code != null : null});
  const tableData = () => {
    const t = models.filter(m => m.type === 'DataTable' && m.name === 'seltab');
    if (t.length !== 1) return null;
    const d = t[0].source.data, out = {};
    for (const k of Object.keys(d)) out[k] = Array.from(d[k]).map(x => x === null || x === undefined ? null : String(x));
    return out;
  };
  const columnOf = c => { for (const s of models.filter(m => m.type === 'ColumnDataSource' && m.data && c in m.data)) return s; return null };
  const look = () => {
    // iteration 2c (2C-07, stage 3 item 7): the rows themselves, not only their number
    const ids = selected();
    const o = {controls: {}, texts: {}, labels: {}, lines: {}, table: tableData(), rows: ids.length, row_ids: ids,
               stats: models.filter(m => m.type === 'RIStatistics').map(m => ({only_here: m.only_here}))};
    for (const c of arg.controls) {
      o.controls[c] = stateOf(ctrl(c));
      const t = named('ri_stats:' + c); o.texts[c] = t ? t.text : null;
      const pp = named('popup:' + c); o.labels[c] = pp ? pp.label : null;
    }
    for (const t of arg.tables) { const l = named('ri_table_line:' + t); o.lines[t] = l ? l.text : null }
    o.legend = models.filter(m => m.name === 'ri_legend').length;
    return o;
  };
  // PHASE_5_4 iteration 2c (review item 2C-08): a fault put into the page on purpose is acknowledged here, after it was
  // taken out: `patterns` are regular expressions of the problems that fault was expected to cause. Only the problems
  // they match are removed from the harness's list of problems seen during the step (window.__RI_STATISTICS_SEEN,
  // iteration 2b); any other stays there, so the harness fails the evaluation (before 2c-b every problem was removed,
  // an unrelated one with it). Returns {acknowledged, unexpected (left for the harness), unmatched (patterns that
  // matched nothing)}.
  const acknowledge = (patterns) => {
    const res = (patterns || []).map(p => new RegExp(p));
    const seen = (globalThis.__RI_STATISTICS_SEEN || []).slice();
    const acknowledged = seen.filter(q => res.some(r => r.test(q)));
    const unexpected = seen.filter(q => !res.some(r => r.test(q)));
    const unmatched = (patterns || []).filter((p, i) => !seen.some(q => res[i].test(q)));
    globalThis.__RI_STATISTICS_SEEN = unexpected;
    return {acknowledged, unexpected, unmatched};
  };
  const act = async step => {
    if (step.popup) await choose(popup(step.popup), step.value);
    else if (step.widget) {
      const ws = models.filter(m => m.type === step.widget.type && (step.widget.name == null || m.name === step.widget.name)
                                    && (step.widget.title == null || m.title === step.widget.title));
      if (ws.length !== 1) throw Error(ws.length + ' widgets for ' + JSON.stringify(step.widget));
      await type(ws[0], step.value);
    } else if (step.data) {
      const s = columnOf(step.data.column);
      const col = step.data.values.map(x => x === 'nan' ? NaN : x === 'inf' ? Infinity : x);
      await settle([], () => { s.data = {...s.data, [step.data.column]: col} });
    } else if (step.setv) {
      await settle([], () => ctrl(step.setv).setv(step.props));
    }
  };
"""


def _wrap(body: str) -> str:
    return "async (arg) => {" + HELPERS + "\ntry {\n" + body + "\n} catch (e) { return {error: String(e && e.message || e)} }\n}"


SEQUENCE_JS = _wrap(r"""
  const intersections = models.filter(m => m.type === 'LazyIntersectionFilter');
  let emitted = 0;
  for (const x of intersections) x.change.connect(() => { emitted++ });
  // arg.look_at: the steps after which the page is looked at (null: after every step); the others record only the step
  const at = arg.look_at == null ? null : new Set(arg.look_at);
  const out = {steps: [{step: null, ...look(), intersection_changes: 0}]};
  for (let k = 0; k < arg.steps.length; k++) {
    const step = arg.steps[k];
    emitted = 0;
    await act(step);
    out.steps.push(at == null || at.has(k) ? {step, ...look(), intersection_changes: emitted} : {step, skipped: true});
  }
  if (arg.switch_off) {
    // "only here" by the act itself: each control that is on is switched off alone, the table's rows counted, and
    // its state put back
    out.off = {};
    const before = selected().length;
    for (const c of arg.controls) {
      const d = named('popup:' + c), label = d.label;
      if (label === 'off') continue;
      await choose(d, 'off');
      out.off[c] = {came_back: selected().length - before, line: named('ri_table_line:main') ? named('ri_table_line:main').text : null};
      await choose(d, label);
    }
  }
  return out""")


def _run(node_session, tmp_path, tag, page, controls, steps, tables=("main",), switch_off=False, look_at=None):
    p, report = _node_page(node_session, tmp_path, f"stats_{tag}", page)
    got = _eval(p, report, SEQUENCE_JS, {"controls": list(controls), "steps": steps, "tables": list(tables),
                                          "switch_off": switch_off, "look_at": look_at})
    if "error" in got:
        raise AssertionError(got["error"])
    # iteration 2c (2C-07, stage 3 item 7): one record per step, each of its own step, and with the popup states the
    # steps asked for (the expected state comes from the actions, not from the page: an ignored action is found)
    if len(got["steps"]) != len(steps) + 1:
        raise AssertionError(f"{len(got['steps'])} records for {len(steps)} steps and the load")
    requested = {}
    for k, step in enumerate(steps):
        if step.get("popup"):
            requested[step["popup"]] = step["value"]
        rec = got["steps"][k + 1]
        if rec.get("step") != step:
            raise AssertionError(f"record {k + 1} is of the step {rec.get('step')}, not of {step}")
        rec["requested"] = dict(requested)
    return got


# ============================================================================================== numpy
LABEL_OF = {("include", False): "+∅", ("reject", False): "−∅", ("include", True): "¬+∅", ("reject", True): "¬−∅"}


def passes(df: pd.DataFrame, kind: str, column: str, st: dict, query=None) -> np.ndarray:
    """The rows one control keeps by its whole rule, from the original values and the filter's state read from the
    page; a control that is off keeps every row; a filter inverted from code keeps the complement when on."""
    n = len(df)
    if not st["active"]:
        return np.ones(n, dtype=bool)
    if kind == "range":
        lo, hi = (float(x) for x in st["range"])
        code = "0" if st["missing"] == "only" else {("include", False): "+0", ("reject", False): "-0",
                                                     ("include", True): "~+0", ("reject", True): "~-0"}[(st["missing"], bool(st["outside"]))]
        keep = RS.kept(df[column].to_numpy(), lo, hi, code)
    elif kind == "multiSelectBitmask":
        keep = np.zeros(n, dtype=bool)
        keep[LS.bitmask_rows(df[column].to_numpy(), st["how"], MAPPING, st["selected"], "¬" if st["outside"] else "on")] = True
    elif kind == "textQuery":
        with np.errstate(invalid="ignore"):
            truth = query(df) if query else df[column].to_numpy() > 0.5
        keep = ~truth if st["outside"] else truth
    else:
        label = "∅" if st["missing"] == "only" else LABEL_OF[(st["missing"], bool(st["outside"]))]
        keep = np.zeros(n, dtype=bool)
        keep[LS.rows(df[column].to_numpy(), label, st["selected"])] = True
    if st.get("invert"):
        keep = ~keep
    return np.asarray(keep, dtype=bool)


def missing_count(df: pd.DataFrame, kind: str, column: str):
    if kind in ("textQuery", "multiSelectBitmask"):
        return None                                      # "n/a": no missing value in a raw mask or a query
    if kind == "range":
        return int(RS.missing(df[column].to_numpy()).sum())
    return int(LS.missing(df[column].to_numpy()).sum())


def expected(df, spec: dict, snap: dict) -> dict:
    names = list(spec)
    ps = [passes(df, *spec[c], snap["controls"][c]) for c in names]
    ms = [missing_count(df, *spec[c]) for c in names]
    want = S.counts(ps, ms)
    want["by_control"] = dict(zip(names, want["controls"]))
    want["row_ids"] = np.flatnonzero(np.logical_and.reduce(ps)).tolist() if ps else list(range(len(df)))
    return want


def problems(df, spec: dict, snap: dict, where: str, table: bool = True, shown: bool = True) -> list:
    want = expected(df, spec, snap)
    bad = []
    if snap["rows"] != want["selected"]:
        bad.append(f"{where}: the figures receive {snap['rows']} rows, numpy {want['selected']} (a rule of stage 1 or 2)")
    # iteration 2c (2C-07, stage 3 item 7): the rows themselves; the controls the test knows, all of them; the popup
    # states the steps asked for (an action the page ignored would otherwise be judged by the page's own state)
    if snap.get("row_ids") is None:
        bad.append(f"{where}: the record has no row ids")
    elif [int(i) for i in snap["row_ids"]] != want["row_ids"]:
        bad.append(f"{where}: the figures receive the rows {[int(i) for i in snap['row_ids']][:8]}, numpy "
                   f"{want['row_ids'][:8]}")
    if set(snap["controls"]) != set(spec):
        bad.append(f"{where}: the record holds the controls {sorted(snap['controls'])}, the test {sorted(spec)}")
    for c, label in (snap.get("requested") or {}).items():
        if snap["labels"].get(c) != label:
            bad.append(f"{where}: control {c} shows the state {snap['labels'].get(c)!r}, the steps asked for {label!r}")
    if shown:
        line = S.parse_line(snap["lines"].get("main"))
        if line is None:
            bad.append(f"{where}: no table line of the form 'main: <selected> / <all> selected' "
                       f"(found {snap['lines'].get('main')!r})")
        elif line != ("main", want["selected"], want["all"]):
            bad.append(f"{where}: table line {snap['lines']['main']!r}, numpy {want['selected']} / {want['all']}")
        for c, w in want["by_control"].items():
            text = S.title_text(w["selected"], w["missing"], not snap["controls"][c]["active"])
            if snap["texts"].get(c) != text:
                bad.append(f"{where}: control {c} shows {snap['texts'].get(c)!r}, numpy {text!r}")
    if table:
        t = snap["table"]
        if t is None or "control" not in t:
            bad.append(f"{where}: the selection table has no column 'control' (stage 3b adds it)")
            return bad
        rows = {c: k for k, c in enumerate(t["control"]) if c}
        for c, w in want["by_control"].items():
            if c not in rows:
                bad.append(f"{where}: no row of control {c} in the selection table")
                continue
            k = rows[c]
            got = {f: t.get(f, [None] * (k + 1))[k] for f in ("missing", "selected", "rejected", "only_here", "state")}
            exp = {"missing": "n/a" if w["missing"] is None else str(w["missing"]), "selected": str(w["selected"]),
                   "rejected": str(w["rejected"]), "only_here": str(w["only_here"]), "state": snap["labels"][c]}
            if got != exp:
                bad.append(f"{where}: selection table, control {c}: {got}, numpy {exp}")
        alls = [k for k, ty in enumerate(t.get("type", [])) if ty == "all controls"]
        if len(alls) != 1:
            bad.append(f"{where}: {len(alls)} rows 'all controls' in the selection table, one expected")
        else:
            k = alls[0]
            got = (t["selected"][k], t["rejected"][k])
            if got != (str(want["selected"]), str(want["all"] - want["selected"])):
                bad.append(f"{where}: the row 'all controls' says selected, rejected {got}, numpy "
                           f"{want['selected']}, {want['all'] - want['selected']}")
        # T19: the invariants, on the numbers the page shows
        sel_tab = {c: int(t["selected"][rows[c]]) for c in want["by_control"] if c in rows and t["selected"][rows[c]].isdigit()}
        rej_tab = {c: int(t["rejected"][rows[c]]) for c in want["by_control"] if c in rows and t["rejected"][rows[c]].isdigit()}
        for c in sel_tab:
            if c in rej_tab and sel_tab[c] + rej_tab[c] != want["all"]:
                bad.append(f"{where}: control {c}: selected + rejected = {sel_tab[c] + rej_tab[c]}, not all {want['all']}")
        only = [int(t["only_here"][rows[c]]) for c in want["by_control"] if c in rows and t["only_here"][rows[c]].isdigit()]
        if len(only) == len(want["by_control"]) and sum(only) != want["r1"]:
            bad.append(f"{where}: the 'only here' numbers add up to {sum(only)}, not to the {want['r1']} rows one control "
                       f"alone rejects")
    return bad


# ============================================================================================== T18, T19, T23, T27-T29
MIXED_STEPS = [
    {"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.2, 0.7]},
    {"popup": "a", "value": "−∅"},
    {"widget": {"type": "RangeSlider", "name": "b"}, "value": [0.3, 0.6]},
    {"popup": "b", "value": "¬"},
    {"widget": {"type": "MultiSelect", "title": "c"}, "value": ["K", "p"]},
    {"popup": "ms", "value": "¬+∅"},
    {"popup": "bits", "value": "¬"},
    {"popup": "q", "value": "off"},
    {"popup": "a", "value": "∅"},
    {"popup": "ms", "value": "∅"},
]


@pytest.mark.feature("FILTER.statistics")
@_node
def test_t18_t19_t27_t29_every_number_after_every_action(node_session, tmp_path):
    """T18, T19, T23, T27 - T29 (8.1 - 8.3): a page with two range controls, a multiSelect, a bit-mask control, the
    text query and a selection table. At load and after each of ten actions (slider moves, list choices, popup
    choices): the table line, each control's title-row numbers, and every number of the selection table equal numpy;
    State follows the popup; selected + rejected = all; the "only here" numbers add up to the rows one control alone
    rejects."""
    df = mixed_table()
    got = _run(node_session, tmp_path, "mixed", _page(df, mixed_widgets()), MIXED, MIXED_STEPS)
    bad = []
    for k, snap in enumerate(got["steps"]):
        bad += problems(df, MIXED, snap, f"step {k}" + (f" ({snap['step']})" if snap["step"] else " (load)"))
    assert not bad, "\n".join(bad[:12])


@pytest.mark.feature("FILTER.statistics")
@_node
def test_t18_only_here_is_what_comes_back_when_the_control_alone_is_switched_off(node_session, tmp_path):
    """T18 (8.1): after the first six actions, each control that is on is switched off alone: the rows that come back
    are its "only here" number in the selection table and in numpy, and the table line follows."""
    df = mixed_table()
    got = _run(node_session, tmp_path, "only_here", _page(df, mixed_widgets()), MIXED, MIXED_STEPS[:6], switch_off=True)
    last = got["steps"][-1]
    want = expected(df, MIXED, last)
    bad = []
    t = last["table"] or {}
    rows = {c: k for k, c in enumerate(t.get("control", [])) if c}
    for c, back in got["off"].items():
        w = want["by_control"][c]["only_here"]
        if back["came_back"] != w:
            bad.append(f"{c}: switching it off alone brings back {back['came_back']} rows, numpy {w}")
        shown = t.get("only_here", [None] * 99)[rows[c]] if c in rows else None
        if shown != str(w):
            bad.append(f"{c}: the selection table says 'only here' {shown!r}, numpy {w}")
        line = S.parse_line(back["line"])
        if line is None or line[1] != want["selected"] + w:
            bad.append(f"{c} off: the table line says {back['line']!r}, numpy {want['selected'] + w} selected")
    assert got["off"], "no control was on"
    assert not bad, "; ".join(bad)


FORMAT_JS = _wrap(r"""
  const m = models.filter(m => m.type === 'RIStatistics');
  if (m.length !== 1) return {error: 'NOT_YET ' + m.length + ' models RIStatistics'};
  const f = m[0].constructor.format_count;
  if (typeof f !== 'function') return {error: 'RIStatistics has no static method format_count'};
  return {texts: arg.numbers.map(n => f(n))}""")

ROUNDING = [0, 7, 999, 1000, 1001, 1234, 1235, 1999, 3100, 9999, 10049, 99949, 99950, 812400, 999499, 999500,
            1000000, 1234567, 12345678, 999500000]


@pytest.mark.feature("FILTER.statistics")
@_node
def test_t28_the_rounding_of_the_title_row(node_session, tmp_path):
    """T28 (8.3): below 1000 exact; from 1000 three significant digits, half up on the integer; the unit after
    rounding (999 500 -> 1M); no trailing zeros (812 400 -> 812k, 3 100 -> 3.1k, 1 234 -> 1.23k, 1 000 000 -> 1M)."""
    df = mixed_table(20)
    p, report = _node_page(node_session, tmp_path, "stats_rounding", _page(df, mixed_widgets()))
    got = _eval(p, report, FORMAT_JS, {"controls": [], "tables": [], "numbers": ROUNDING})
    if "error" in got:
        raise AssertionError(NOT_YET + ": " + got["error"] if got["error"].startswith("NOT_YET") else got["error"])
    want = [S.round_count(n) for n in ROUNDING]
    bad = [f"{n}: {g!r}, expected {w!r}" for n, g, w in zip(ROUNDING, got["texts"], want) if g != w]
    assert not bad, "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.statistics")
def test_t28_the_oracles_rounding_gives_the_proposals_examples():
    """The examples of 8.3 and 8.4, written out (the check of the check)."""
    assert [S.round_count(n) for n in (999, 1000, 1234, 3100, 812400, 999500, 1000000)] == \
        ["999", "1k", "1.23k", "3.1k", "812k", "1M", "1M"]
    assert S.title_text(812400, 3100, False) == "sel 812k ∅3.1k" and S.title_text(5, 0, False) == "sel 5"
    assert S.title_text(812400, 3100, True) == "∅3.1k" and S.title_text(5, None, True) == ""
    fixture = S.counts([np.r_[np.ones(789400), np.ones(23000), np.zeros(78600), np.zeros(109000)].astype(bool),
                        np.r_[np.ones(789400), np.zeros(23000), np.ones(78600), np.zeros(109000)].astype(bool),
                        np.ones(1000000, bool)], [3100, 12000, 0])
    assert fixture["selected"] == 789400
    assert [(c["selected"], c["rejected"], c["only_here"]) for c in fixture["controls"]] == \
        [(812400, 187600, 78600), (868000, 132000, 23000), (1000000, 0, 0)]


# ============================================================================================== T20
def _many(k: int, n: int) -> tuple:
    """k range controls, each on its own copy of one finite column (so the page builds k sliders)."""
    i = np.arange(n)
    cols = {f"c{j:03d}": ((i * 0.37 + j * 0.011) % 1.0).astype(np.float64) for j in range(k)}
    df = pd.DataFrame({"x": (i % 50) / 50.0, "v": ((i * 0.53) % 1.0).astype(np.float64), **cols})
    spec = {c: ("range", c) for c in cols}
    return df, spec, [["range", [c]] for c in cols]


@pytest.mark.feature("FILTER.statistics")
@_node
@pytest.mark.parametrize("k,n", [pytest.param(k, 33, marks=pytest.mark.slow) for k in (255, 256, 257)]   # ~19 s each
                         + [(3, 0), (3, 1), (3, 31), (3, 32), (3, 33), (3, 64), (3, 255), (3, 256), (3, 257)])
def test_t20_both_counting_forms_and_lengths_across_the_32_row_words(node_session, tmp_path, k, n):
    """T20 (8.1; n = 64 added in iteration 2c for review item 2C-02): k range controls on a table of n rows: every control "¬" (each rejects every row), then the first
    half back to "on" (overlapping), then every control off. The table line and the selection table equal numpy; the
    padding rows of the last 32-row word are never counted."""
    df, spec, widgets = _many(k, n)
    names = list(spec)
    steps = ([{"popup": c, "value": "¬"} for c in names] + [{"popup": c, "value": "on"} for c in names[: (k + 1) // 2]]
             + [{"popup": c, "value": "off"} for c in names])
    marks = [len(names) - 1, len(names) + (k + 1) // 2 - 1, len(steps) - 1]
    got = _run(node_session, tmp_path, f"many_{k}_{n}", _page(df, widgets), spec, steps, look_at=marks)
    bad = []
    for m in [-1] + marks:
        snap = got["steps"][m + 1]
        bad += problems(df, spec, snap, f"after step {m}")
    assert not bad, "\n".join(bad[:8])


# ============================================================================================== T21
@pytest.mark.feature("FILTER.statistics")
@_node
def test_t21_the_numbers_refresh_when_the_intersection_says_nothing(node_session, tmp_path):
    """T21 (8.2): (1) the first load with every control off shows the numbers; (2) a revision of the data that turns
    a rejected finite value into NaN while the control removes missing rows: the same bits, another missing count;
    (3) a revision while the control is off; (4) a control switched on that keeps every row: its numbers appear, while
    the table's intersection emits no change (checked: a statistics listener on the intersection alone would miss
    it)."""
    # 32 rows, one whole word of 32 rows: switching on a control that keeps every row gives the same bits as "off"
    # (in a shorter table the unused bits of the last word would differ and the intersection would emit)
    fill = [0.5] * 28
    df = pd.DataFrame({"x": np.arange(32) / 32.0, "v": np.arange(32) / 32.0, "a": [0.1, 0.5, 0.55, np.nan] + fill})
    page = _page(df, [["range", ["a"], {"toggleable": True}]], table=True)
    spec = {"a": ("range", "a")}
    steps = [{"popup": "a", "value": "+∅"},                                      # (4): on, and it keeps every row
             {"popup": "a", "value": "−∅"},
             {"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.4, 0.6]},
             {"data": {"column": "a", "values": ["nan", 0.5, 0.55, "nan"] + fill}},   # (2): row 0 rejected before and after
             {"popup": "a", "value": "off"},
             {"data": {"column": "a", "values": ["nan", "nan", 0.55, "inf"] + fill}}]  # (3): while off
    got = _run(node_session, tmp_path, "refresh", page, spec, steps)
    frames = [df.copy()]
    for s in steps:
        d = frames[-1].copy()
        if "data" in s:
            d[s["data"]["column"]] = [np.nan if x == "nan" else np.inf if x == "inf" else x for x in s["data"]["values"]]
        frames.append(d)
    bad = []
    for k, (d, snap) in enumerate(zip(frames, got["steps"])):
        bad += problems(d, spec, snap, f"step {k}" + (f" ({snap['step']})" if snap["step"] else " (load, every control off)"))
    if got["steps"][1]["intersection_changes"] != 0:
        bad.append("the check of the check: switching on a control that keeps every row made the intersection emit "
                   "a change; this step must be one a listener on the intersection alone would miss")
    assert not bad, "\n".join(bad)


@pytest.mark.feature("FILTER.statistics")
@_node
def test_t21_other_bits_with_the_same_table_rows(node_session, tmp_path):
    """T21 (8.2): control A's rows change while the table keeps the same rows (B decides them): A's numbers follow."""
    df = pd.DataFrame({"x": [0.1, 0.2, 0.3], "v": [0.1, 0.2, 0.3], "a": [0.1, 0.5, 0.9], "b": [0.1, 0.5, 0.9]})
    page = _page(df, [["range", ["a"]], ["range", ["b"]]])
    spec = {"a": ("range", "a"), "b": ("range", "b")}
    steps = [{"widget": {"type": "RangeSlider", "name": "b"}, "value": [0.8, 1.0]},
             {"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.0, 0.6]},
             {"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.4, 1.0]}]
    got = _run(node_session, tmp_path, "same_rows", page, spec, steps)
    bad = []
    for k, snap in enumerate(got["steps"]):
        bad += problems(df, spec, snap, f"step {k}")
    assert not bad, "\n".join(bad)


# ============================================================================================== T22
# (controlCounts, selection table, numbers shown on the controls, an RIStatistics model): the model exists whenever
# anything shows the numbers
CONFIGS = [(True, True, True, True), (True, False, True, True), (False, True, False, True), (False, False, False, False)]


@UNIT
@pytest.mark.feature("FILTER.statistics")
@pytest.mark.parametrize("counts,table,shown,model", CONFIGS,
                         ids=["counts_table", "counts_no_table", "no_counts_table", "nothing"])
def test_t22_the_four_configurations(counts, table, shown, model):
    """T22 (8.3): controlCounts and the selection table decide what the page holds: title-row numbers and table lines
    when controlCounts is True; an RIStatistics model whenever anything shows the numbers, with only_here only for a
    selection table; no model at all (no scan, no array) when nothing shows them. The legend line stays."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import LEGEND_TEXT
    df = mixed_table(40)
    page = _page(df, mixed_widgets(), table=table, controlCounts=counts)
    names = {m.name for m in page.pAll.select({}) if getattr(m, "name", None)}
    stats = [m for m in page.pAll.select({}) if type(m).__name__ == "RIStatistics"]
    lines = sorted(n for n in names if n.startswith("ri_table_line:"))
    titles = sorted(n for n in names if n.startswith("ri_stats:"))
    bad = []
    if shown and (lines != ["ri_table_line:main"] or len(titles) != len(MIXED)):
        bad.append(f"table lines {lines}, title-row numbers for {len(titles)} controls; expected one line and {len(MIXED)}")
    if not shown and (lines or titles):
        bad.append(f"controlCounts=False, yet table lines {lines} and {len(titles)} title-row numbers")
    if model and (len(stats) != 1 or bool(stats[0].only_here) != table):
        bad.append(f"{len(stats)} RIStatistics models (one expected), only_here "
                   f"{[bool(s.only_here) for s in stats]} (expected {table})")
    if not model and stats:
        bad.append("nothing shows the numbers, yet the page computes them (an RIStatistics model)")
    legends = [m for m in page.pAll.select({}) if getattr(m, "name", None) == "ri_legend" and m.text == LEGEND_TEXT]
    if len(legends) != 1:
        bad.append(f"{len(legends)} legend lines, one expected")
    assert not bad, "; ".join(bad)


@pytest.mark.feature("FILTER.statistics")
@_node
def test_t22_without_control_counts_the_selection_table_still_counts(node_session, tmp_path):
    """T22 (8.3): controlCounts=False with a selection table: no title-row numbers and no table line, but the
    selection table's exact numbers follow every action."""
    df = mixed_table(60)
    got = _run(node_session, tmp_path, "no_counts", _page(df, mixed_widgets(), controlCounts=False), MIXED, MIXED_STEPS[:4])
    bad = []
    for k, snap in enumerate(got["steps"]):
        if any(v is not None for v in snap["texts"].values()) or snap["lines"].get("main") is not None:
            bad.append(f"step {k}: numbers shown although controlCounts=False")
        bad += problems(df, MIXED, snap, f"step {k}", shown=False)
    assert not bad, "\n".join(bad[:8])


# ============================================================================================== T24
@pytest.mark.feature("FILTER.statistics")
@_node
def test_t24_a_filter_inverted_from_code_is_counted_by_its_inverted_rows(node_session, tmp_path):
    """T24 (8.1, 7.4): a range filter inverted from code (`invert`, no control sets it): its selected, rejected and
    "only here" are those of its inverted rows, in the history invert on, the control off, on again, invert off."""
    df = mixed_table(80)
    widgets = [["range", ["a"]], ["range", ["b"]]]
    spec = {"a": ("range", "a"), "b": ("range", "b")}
    steps = [{"widget": {"type": "RangeSlider", "name": "a"}, "value": [0.2, 0.7]},
             {"setv": "a", "props": {"invert": True}}, {"popup": "a", "value": "off"}, {"popup": "a", "value": "+∅"},
             {"setv": "a", "props": {"invert": False}}]
    got = _run(node_session, tmp_path, "inverted", _page(df, widgets), spec, steps)
    bad = []
    for k, snap in enumerate(got["steps"]):
        bad += problems(df, spec, snap, f"step {k}")
    assert not bad, "\n".join(bad[:8])


# ============================================================================================== T25
@pytest.mark.feature("FILTER.statistics")
@_node
def test_t25_two_tables_each_count_their_own_rows(node_session, tmp_path):
    """T25 (8.1): the main table and a second table 'tr' with a control of its own: each table line counts its own
    rows with its own controls only; a cut on one leaves the other's line unchanged; no sum across tables."""
    df = mixed_table(60)
    tr = pd.DataFrame({"pt": ((np.arange(45) * 0.29) % 1.0).astype(np.float64)})
    page = _raw_build(df, [["range", ["a"]], ["range", ["tr.pt"]]],
                      figures=[[["x"], ["v"]], [["pt"], ["pt"], {"source": "tr"}], ["selectionTable", {"name": "seltab"}]],
                      sourceArray=[{"name": "tr", "data": tr}])
    p, report = _node_page(node_session, tmp_path, "stats_two_tables", page)
    js = _wrap(r"""
      const lines = () => ({main: named('ri_table_line:main') ? named('ri_table_line:main').text : null,
                            tr: named('ri_table_line:tr') ? named('ri_table_line:tr').text : null});
      const out = {load: lines()};
      const ws = models.filter(m => m.type === 'RangeSlider');
      const by = n => ws.find(w => w.name === n || w.title === n || (w.title || '').startsWith(n));
      await type(by('a'), [0.2, 0.7]); out.cut_main = lines();
      await type(by('tr.pt'), [0.1, 0.4]); out.cut_tr = lines();
      return out""")
    got = _eval(p, report, js, {"controls": [], "tables": []})
    if "error" in got:
        raise AssertionError(got["error"])
    a = df["a"].to_numpy()
    with np.errstate(invalid="ignore"):
        main_cut = int(((a >= 0.2) & (a <= 0.7) | ~np.isfinite(a)).sum())
    pt = tr["pt"].to_numpy()
    tr_cut = int(((pt >= 0.1) & (pt <= 0.4)).sum())
    want = {"load": {"main": (len(df), len(df)), "tr": (len(tr), len(tr))},
            "cut_main": {"main": (main_cut, len(df)), "tr": (len(tr), len(tr))},
            "cut_tr": {"main": (main_cut, len(df)), "tr": (tr_cut, len(tr))}}
    bad = []
    for step, tables in want.items():
        for t, (sel, n) in tables.items():
            line = S.parse_line(got[step][t])
            if line != (t, sel, n):
                bad.append(f"{step}: the line of table {t} is {got[step][t]!r}, numpy {t}: {sel} / {n} selected")
    assert not bad, "; ".join(bad)
