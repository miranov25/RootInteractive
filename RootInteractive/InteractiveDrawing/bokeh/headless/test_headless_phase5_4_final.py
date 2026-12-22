"""PHASE_5_4 iteration 3a (Claude10.RI, 2026-12-20): the failing witnesses of the combined closing iteration, written
before its fixes (3b).

In plain words. The narrow review of iteration 2c (GPT42.RI consolidated, 2026-12-20, "changes needed") left six
residual groups, called A to F; the Architect decided (2026-12-20, a) to do them in iteration 3 together with the work
already registered for it. This file holds a witness for each, and for the registered items of iteration 3 that a test
can show:
- **A** (2C-01): an incomplete selection must not look complete: while a filter's pass does not cover its table, every
  number of that table (titles, selection table, line) shows that it is not available, the two ways of reading the
  selection agree, and the table gives no rows until it is complete (iteration 4) - never a partial one.
- **B** (2C-11): a statistics model whose association with its controls is wrong (two controls' filters exchanged, a
  filter that is not in the page, an intersection that cannot be computed) must not leave current-looking numbers, in
  every check mode.
- **C** (2C-03): the ordinary decoder of the invariance driver checks a raw selection before converting it, and row ids
  must be whole numbers.
- **D** (2C-06): the selection table's rows are checked for their table and for every field.
- **E** (2C-07): after a sweep, the table lines and the selection table are as before.
- **F** (2C-08): a deliberate fault's acknowledgement names its table, not only its kind.
- **Register** (stage 1b review): a one-bin control on a browser column wider than the largest double gets a finite
  step (R01); an explicitly undefined missing option is refused before anything changes (R03); a control's editor
  follows a change of its column (R04). The basic check counts each pass once (stage 4 review S4-07). The longest
  numbers fit on their title rows (stage 3 review item 8). The list encoding, to be made faster in 3b, keeps exactly
  its codes (stage 2 review item 8): an equivalence test against an independent encoding, which passes now.

Each witness was a strict expected failure in 3a, failing only with the exact wrong result named in its message;
iteration 3b fixed them, and each is now a regression check (driver.regression) that names that wrong result if it
comes back.
"""
from __future__ import annotations

import base64
import math
import re

import numpy as np
import pandas as pd
import pytest

from .dashboards import invariance_compare as C
from .dashboards import invariance_driver as drv
from .dashboards import invariance_sweep as SW
from .oracles import statistics as ST
from .test_headless_phase5_4_closure import FakePage, _fake_reference, _rule, _seltab
from .test_headless_phase5_4_controls import _eval, _node_page, _raw_build, _widget
from .test_headless_phase5_4_statistics import _page as _stats_page
from .test_headless_phase5_4_statistics import _wrap, mixed_table, mixed_widgets

UNIT = pytest.mark.headless_unit
ARG = {"controls": [], "tables": []}


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


# the numbers of one table as published: line, titles of its controls, selection table, and both selection accessors
PUBLISHED = r"""
  const published = (st, x, t) => {
    const name = st.table_names[t];
    const ks = st.control_names.map((c, k) => k).filter(k => st.control_tables[k] === t);
    const vec = x.v_compute(), byVec = [];
    for (let i = 0; i < x.row_count(); i++) if (vec[i]) byVec.push(i);
    return {line: named('ri_table_line:' + name).text, problems: st.ri_problems.slice(),
            titles: ks.map(k => named('ri_stats:' + st.control_names[k]).text), table: tableData(),
            rows: Array.from(x.get_indices()), by_vector: byVec, n: x.row_count(), pending: x.pending_filters};
  };"""


NUMBERS = ("selected", "rejected", "missing", "only_here")      # iteration 4 (R2): every number of a row


def _table_unavailable(pub: dict, fields=NUMBERS) -> list:
    """What is still shown as current for a table that is not available: its line must be marked, every title of its
    controls marked, and every number of the selection table n/a - of each control's row all of `fields`, of the
    "all controls" row selected and rejected (its other fields stay blank). Iteration 3 checked selected and rejected
    only; iteration 4 (GPT49 finding 2) also missing and only here."""
    bad = []
    if not pub["line"].startswith("⚠"):
        bad.append(f"the line {pub['line']!r}")
    bad += [f"a title {t!r}" for t in pub["titles"] if not t.startswith("⚠")]
    tab = pub["table"]
    for k, kind in enumerate(tab["type"]):
        for field in (fields if kind != "all controls" else ("selected", "rejected")):
            if tab[field][k] != "n/a":
                bad.append(f"selection table row {k} ({kind}) {field} {tab[field][k]!r}")
    return bad


# ============================================================================================== A (2C-01)
WA = ("A (2C-01, P0): while a filter's pass does not cover its table, the table's numbers stay current-looking: only "
      "the line is marked; the titles and the selection table show the incomplete counts, and after a change of length "
      "the selection is a partial one (or all rows)")
PENDING_JS = _wrap(PUBLISHED + r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = arg.mode;
  const x = models.find(m => m.id === st.intersections[0]);
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'b'), arg.cut);
  const f = ctrl('b'), own = f.as_bits.bind(f), src = columnOf('b'), data0 = src.data;
  const before = published(st, x, 0);
  f.as_bits = () => new Int32Array(Math.max(1, Math.ceil(x.row_count() / 32) - 1));   // never covers the table
  if (arg.grow) {
    const grown = {};
    for (const [k, v] of Object.entries(data0)) { const a = Array.from(v), o = [];
      for (let i = 0; i < arg.grow; i++) o.push(a[i % a.length]); grown[k] = o }
    await settle([], () => { src.data = grown });
  }
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  if (arg.second) {                     // iteration 4 (GPT49 finding 1): another control changes while b is pending
    await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), arg.second);
    await settle([], () => st.schedule());
  }
  const during = published(st, x, 0);
  f.as_bits = own;
  if (arg.grow) await settle([], () => { src.data = data0 });
  await settle([], () => f.change.emit());
  await settle([], () => st.schedule());
  const after = published(st, x, 0);
  // the reference of the repaired state, independent of the intersection: the AND of every active filter's own pass
  const n = x.row_count(), ref = [];
  const passes = x.filters.filter(g => g.active).map(g => ({bits: g.as_bits(null), vec: null, invert: Boolean(g.invert), g}));
  for (const p of passes) if (p.bits == null) p.vec = p.g.v_compute();     // a filter without bits: its vector
  const keep = (p, i) => (p.bits != null ? ((p.bits[i >> 5] >>> (i & 31)) & 1) === 1 : Boolean(p.vec[i])) !== p.invert;
  for (let i = 0; i < n; i++) if (passes.every(p => keep(p, i))) ref.push(i);
  const ack = acknowledge(['^incomplete: table main: ']);
  return {before, during, after, reference: ref, ack}""")
PENDING_CASES = {"same table": {"cut": [0.2, 0.7], "grow": 0}, "grown to 40": {"cut": [0.2, 0.7], "grow": 40},
                 "rejects all, grown to 65": {"cut": [5.0, 6.0], "grow": 65},
                 "another control changed": {"cut": [0.2, 0.7], "grow": 0, "second": [0.3, 0.9]}}
WA4 = ("iteration 4 (GPT49 findings 1 and 2): while a filter is pending, the table still gives rows - its last pass "
       "with the other filters' new state, a selection that never existed - and its rows of the selection table still "
       "show their old missing count")


@_node
@pytest.mark.parametrize("mode", ["basic", "off"])
@pytest.mark.parametrize("case", list(PENDING_CASES))
def test_a_an_incomplete_selection_never_looks_complete(node_session, tmp_path, case, mode):
    """A (GPT43's compiled page: 33 -> 40 rows gave 15 selected, b "sel 40"; GPT44's model: an all-rejecting filter,
    33 -> 65 rows, gave 65 / 65): control b's pass made too short for good, on the same table or after the table grew.
    While it is pending: the line, every title of the table's controls and every selection-table row of the table show
    it is not available; the two accessors agree; the table gives no rows (iteration 4, GPT49 finding 1: keeping the
    last pass mixed it with later changes of other controls) - never a partial one. Every number of its selection-table
    rows is n/a, the missing counts too (iteration 4, finding 2). Case "another control changed": a's cut changes while
    b is pending; after the repair the rows are the AND of every active filter's own pass. Also with the checks off.
    Repaired, every number is as before (in the other cases)."""
    p, report = _node_page(node_session, tmp_path, f"f_a_{case[:4]}_{mode}", _stats_page(mixed_table(33), mixed_widgets()))
    got = _eval(p, report, PENDING_JS, {**ARG, **PENDING_CASES[case], "mode": mode})
    assert "error" not in got, got
    b, d = got["before"], got["during"]
    assert d["pending"] > 0, f"the short pass was counted: {d}"
    shown = _table_unavailable(d, ("selected", "rejected"))        # what iteration 3 fixed: no current-looking counts
    partial = d["rows"] not in ([], b["rows"]) and not PENDING_CASES[case].get("second")
    drv.regression(bool(shown) or partial,
                   WA + f"; here ({case}, {mode}) {len(d['rows'])} of {d['n']} rows, still current: {shown[:3]}")
    stale = _table_unavailable(d)
    drv.regression(bool(stale) or d["rows"] != [],
                     WA4 + f"; here ({case}, {mode}) {len(d['rows'])} of {d['n']} rows, still shown: {stale[:2]}")
    assert d["rows"] == d["by_vector"] == [], d
    assert any(q.startswith("incomplete: table main") for q in d["problems"]), d["problems"]
    a = got["after"]
    assert a["rows"] == a["by_vector"] == got["reference"], (a["rows"][:10], got["reference"][:10])
    if not PENDING_CASES[case].get("second"):
        assert {k: a[k] for k in ("line", "titles", "rows")} == {k: b[k] for k in ("line", "titles", "rows")}, (a, b)
    assert a["problems"] == [] and got["ack"]["unexpected"] == [] and got["ack"]["unmatched"] == [], got


# ============================================================================================== B (2C-11)
WB = ("B (2C-11, P0/P1): a wrong or failed association of the statistics model leaves current-looking numbers: two "
      "controls' filters exchanged swap their counts without a problem; a filter that is not in the page keeps its old "
      "title and row; an intersection that cannot be computed keeps the old 'all controls' numbers; with the checks off "
      "a lost intersection is not named")
WB4 = ("iteration 4 (GPT49 finding 2): a control or table that is not available still shows its old missing count "
       "(or only-here count) in the selection table")
ASSOC_JS = _wrap(PUBLISHED + r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = arg.mode;
  const x = models.find(m => m.id === st.intersections[0]);
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'b'), [0.4, 0.5]);
  const before = published(st, x, 0);
  const ka = st.control_names.indexOf('a'), kb = st.control_names.indexOf('b');
  const ids = st.filters.slice(), xs = st.intersections.slice(), vc = x.v_compute;
  if (arg.fault === 'exchanged') { const f = ids.slice(); f[ka] = ids[kb]; f[kb] = ids[ka]; st.filters = f }
  else if (arg.fault === 'missing filter') { const f = ids.slice(); f[ka] = 'no-such-model'; st.filters = f }
  else if (arg.fault === 'throws') { x.v_compute = () => { throw new Error('unavailable revision') } }
  else if (arg.fault === 'lost intersection') { st.intersections = ['no-such-model'] }
  await settle([], () => st.schedule());
  const during = arg.fault === 'lost intersection' || arg.fault === 'throws' ?
      {line: named('ri_table_line:main').text, problems: st.ri_problems.slice(), table: tableData(),
       titles: ['a', 'b', 'ms', 'bits', 'q'].map(c => named('ri_stats:' + c).text)} : published(st, x, 0);
  st.filters = ids; st.intersections = xs; x.v_compute = vc;
  await settle([], () => st.schedule());
  const after = published(st, x, 0);
  const ack = acknowledge(['^(association|ids|refresh): ']);
  return {before, during, after, ack, ka, kb}""")
ASSOC_CASES = [("exchanged", "full"), ("exchanged", "off"), ("missing filter", "basic"), ("missing filter", "off"),
               ("throws", "basic"), ("lost intersection", "off")]


@_node
@pytest.mark.parametrize("fault,mode", ASSOC_CASES)
def test_b_a_wrong_association_never_leaves_current_numbers(node_session, tmp_path, fault, mode):
    """B (GPT42, GPT43): 33 rows, a cut to [0.2, 0.7] and b to [0.4, 0.5]. (exchanged) the statistics model's filters of
    a and b exchanged (a property change, both still in the intersection): the popup of each control sets the other
    filter, a problem names it and the two controls show n/a. (missing filter) a's filter not in the page: a shows n/a.
    (throws) the intersection fails when computed: the whole table shows n/a. (lost intersection) with the checks off,
    the lost intersection is still named. In every case a problem is named and nothing current-looking is left for
    what is affected; restored, every number is as before."""
    p, report = _node_page(node_session, tmp_path, f"f_b_{fault[:4]}_{mode}", _stats_page(mixed_table(33), mixed_widgets()))
    got = _eval(p, report, ASSOC_JS, {**ARG, "fault": fault, "mode": mode})
    assert "error" not in got, got
    b, d, ka, kb = got["before"], got["during"], got["ka"], got["kb"]
    tab = d["table"]
    affected = {"exchanged": [ka, kb], "missing filter": [ka]}.get(fault)
    def stale_of(fields):
        if affected is None:                                # the whole table
            return _table_unavailable(d, fields)
        out = [f"title of control {k} {d['titles'][k]!r}" for k in affected if not d["titles"][k].startswith("⚠")]
        return out + [f"selection table row {k} {f} {tab[f][k]!r}" for k in affected for f in fields if tab[f][k] != "n/a"]
    stale = stale_of(("selected", "rejected"))              # what iteration 3 fixed
    drv.regression(bool(stale) or not d["problems"],
                   WB + f"; here ({fault}, {mode}) problems {d['problems'][:1]}, still current: {stale[:3]}")
    old_missing = stale_of(NUMBERS)                         # iteration 4 (GPT49 finding 2): every number of the row
    drv.regression(bool(old_missing), WB4 + f"; here ({fault}, {mode}): {old_missing[:2]}")
    if affected is not None:                                 # what is not affected keeps its valid numbers
        others = [k for k in range(len(d["titles"])) if k not in affected]
        assert [d["titles"][k] for k in others] == [b["titles"][k] for k in others], (d["titles"], b["titles"])
    a = got["after"]
    assert {k: a[k] for k in ("line", "titles", "rows")} == {k: b[k] for k in ("line", "titles", "rows")}, (a, b)
    assert a["table"] == b["table"], "the selection table is not as before after the repair"
    assert a["problems"] == [] and got["ack"]["unexpected"] == [], got["ack"]


# ============================================================================================== C (2C-03)
WC = ("C (2C-03, P0 test gate): the invariance driver's ordinary decoder turns a raw selection shorter than the table, "
      "or holding a value that is not 0/1, into rows; row ids that are not whole numbers are accepted")


def _raw_mask(rows, n, length, invalid):
    return {"rows": base64.b64encode(np.asarray(rows, np.uint8).tobytes()).decode(), "n": n, "padding_selected": 0,
            "length": length, "invalid": invalid, "first_invalid": 0 if invalid else -1}


@UNIT
def test_c_every_decoder_checks_the_raw_selection_and_the_row_ids():
    """C (GPT43, GPT44, GPT42): drv.decode, for the page's mask and for a named mask, refuses [true] for 2 rows (raw
    length 1) and [0.5, 0] (one value that is not 0/1); selected_ids refuses the row ids [10, 10.5]; the valid empty
    mask of a table of 0 rows and a valid 2-row mask are accepted."""
    accepted = []
    for key in ("mask", "mask:target"):
        for name, raw in (("[true] for 2 rows", _raw_mask([1, 0], 2, 1, 0)), ("[0.5, 0]", _raw_mask([1, 0], 2, 2, 1))):
            try:
                drv.decode({key: raw})
                accepted.append(f"{key}: {name}")
            except (AssertionError, ValueError):
                pass
    try:
        C.selected_ids(np.array([1, 0], np.uint8), np.array([10.0, 10.5]), "x")
        accepted.append("row ids [10, 10.5]")
    except C.ComparisonError:
        pass
    drv.regression(bool(accepted), WC + f"; here accepted: {accepted}")
    assert drv.decode({"mask": _raw_mask([], 0, 0, 0)})["mask"].size == 0
    assert drv.decode({"mask": _raw_mask([1, 0], 2, 32, 0)})["mask"].tolist() == [True, False]


# ============================================================================================== D (2C-06)
WD = ("D (2C-06, P0 test gate): the check of the selection table does not check the table of a control's row, nor the "
      "fields that must be blank in an 'all controls' row (missing, only here)")


@UNIT
def test_d_the_selection_table_rows_are_checked_for_their_table_and_every_field():
    """D (GPT42, GPT43, GPT49): the reference's selection table of page D4 passes; then (1) control a's row says it
    belongs to the table other, (2) the main table's "all controls" row shows missing 5, (3) it shows only here 7: each
    must be found. The main table's blank name stays the convention."""
    from . import test_headless_invariance_missing as D4T
    from .dashboards import invariance_missing as M
    t = M.tables(2003)
    states = {c.name: c.background for c in M.CONTROLS}
    exp = {"stats": {tb: M.statistics(t, states, table=tb) for tb in ("main", "other")}}
    tab = _seltab(exp, states)
    lines = {tb: f"{tb}: {st['selected']} / {st['all']} selected" for tb, st in exp["stats"].items()}
    controls = {name: {"text": ST.title_text(c["selected"], c["missing"], False)}
                for st in exp["stats"].values() for name, c in zip(st["names"], st["controls"])}

    def snap(table):
        return SW.Snap("x", {tb: {"line": lines[tb]} for tb in lines}, controls, {}, {}, [], table)

    assert D4T.stats_problems(snap(tab), exp, states, "correct") == [], "the correct table is refused"
    agg = tab["data"]["type"].index("all controls")
    found = {}
    for name, (field, k, value) in {"a in the table other": ("cdsName", tab["data"]["control"].index("a"), "other"),
                                    "aggregate missing 5": ("missing", agg, "5"),
                                    "aggregate only here 7": ("only_here", agg, "7")}.items():
        col = list(tab["data"][field])
        col[k] = value
        found[name] = bool(D4T.stats_problems(snap({**tab, "data": {**tab["data"], field: col}}), exp, states, name))
    drv.regression(not all(found.values()), WD + f"; here found: {found}")


# ============================================================================================== E (2C-07)
WE = ("E (2C-07, P1): after a sweep, back in the background state, a table line or a selection table that differs from "
      "before is not found (only rows, histograms, profiles and controls are compared)")


class FakePageWithStatistics(FakePage):
    """FakePage (closure tests) with the main table's line and a one-row selection table; `fault` 'line' or 'seltab'
    shows 999 there once the sweep is back in the background state."""

    def read_ri(self):
        base = super().read_ri()
        n = int(self._keep().sum())
        back = self.swept and self.state["a"] == "+∅" and self.fault in ("line", "seltab")
        base["tables"]["main"]["line"] = f"main: {999 if back and self.fault == 'line' else n} / 20 selected"
        shown = 999 if back and self.fault == "seltab" else n
        base["seltab"] = {"titles": [], "fields": [], "data": {"type": ["range", "all controls"], "cdsName": ["", ""],
                                                               "control": ["a", ""], "selected": [str(n), str(shown)],
                                                               "rejected": [str(20 - n), str(20 - shown)]}}
        return base


@UNIT
def test_e_after_a_sweep_the_lines_and_the_selection_table_are_as_before():
    """E (GPT42, GPT43, GPT49): on the page without a browser, the sweep of control a with its full reference passes;
    the same sweep where the table line, or the selection table, shows 999 once back in the background must fail."""
    page = FakePageWithStatistics()
    res = SW.sweep(page, "a", "main", SW.SIX, "isolated", hists=["h"], profs=["p"], reference=_fake_reference(page),
                   hist_tables={"h": "main"}, prof_tables={"p": "o"}, back_state="+∅")
    assert res.ledger.problems() == [], res.ledger.problems()[:3]
    escaped = []
    for fault in ("line", "seltab"):
        page = FakePageWithStatistics(fault)
        res = SW.sweep(page, "a", "main", SW.SIX, "isolated", hists=["h"], profs=["p"], reference=_fake_reference(page),
                       hist_tables={"h": "main"}, prof_tables={"p": "o"}, back_state="+∅")
        if not res.ledger.problems():
            escaped.append(fault)
    drv.regression(bool(escaped), WE + f"; here not found: {escaped}")


# ============================================================================================== F (2C-08)
WF = ("F (2C-08, P1): a deliberate fault's acknowledgement recognizes its kind only ('[1] '), so the same kind of problem "
      "of another table is acknowledged with it")


@UNIT
def test_f_an_acknowledgement_names_its_table():
    """F (GPT44): the patterns the consistency tests acknowledge for a fault of kind [1] on the table main recognize
    "[1] rejections: table main: ..." and not "[1] rejections: table other: ..." (same kind, another table)."""
    from .test_headless_phase5_4_consistency import _ack_patterns
    try:
        patterns = _ack_patterns({"[1]"}, "main")
    except TypeError:                                       # the helper does not know tables yet
        patterns = _ack_patterns({"[1]"})
    seen = ["[1] rejections: table main: the rows' counts add up to 5, the filters reject 4",
            "[1] rejections: table other: the rows' counts add up to 5, the filters reject 4"]
    matched = [q for q in seen if any(re.search(p, q) for p in patterns)]
    drv.regression(len(matched) == 2, WF + f"; here {patterns} acknowledge both")
    assert matched == seen[:1], (patterns, matched)


# ============================================================================================== register R01, R03, R04
WR01 = "R01 (stage 1b review, P1): a one-bin control on a browser column wider than the largest double gets an infinite step"
WIDE_JS = r"""
  const f = filterOf(arg.field);
  const ws = editors(arg.field).map(w => ({type: w.type, step: str(w.step), start: str(w.start), end: str(w.end),
                                           disabled: Boolean(w.disabled)}));
  return {widgets: ws, rows: bits(f), selected: selected()}"""


@_node
@pytest.mark.parametrize("kind", ["range", "spinnerRange"])
def test_r01_a_one_bin_control_on_a_too_wide_column_has_a_finite_step(node_session, tmp_path, kind):
    """R01 (GPT43, GPT49): the browser column [-1e308, 1e308, NaN] (its span is not a finite number) with bins=1: every
    editor's step is finite and positive, the editors cannot be moved, and the control keeps every finite row and the
    missing row (+∅)."""
    from .test_headless_phase5_4_controls import ALIAS_FIGURE, ALIAS_HIST, _build
    from .test_headless_phase5_4_controls import _wrap as _cwrap
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    alias = {"name": "al", "variables": ["x"], "func": "return x == 3 ? NaN : (x == 1 ? -1e308 : 1e308)"}
    page = _build(df, [_widget(kind, "al", bins=1)], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=[alias])
    p, report = _node_page(node_session, tmp_path, f"f_r01_{kind}", page)
    got = _eval(p, report, _cwrap(WIDE_JS), {"field": "al"})
    assert "error" not in got, got
    steps = [float(w["step"]) for w in got["widgets"]]
    drv.regression(any(not math.isfinite(s) for s in steps), WR01 + f"; here ({kind}) steps {steps}")
    assert all(s > 0 for s in steps) and all(w["disabled"] for w in got["widgets"]), got["widgets"]
    assert [int(i) for i in got["rows"]] == [0, 1, 2], got["rows"]


WR03 = ("R03 (stage 1b review, P1): setv({outside: true, missing: undefined}) on a range filter is accepted, or "
        "changes outside before it is refused")
UNDEF_JS = r"""
  const f = filterOf(arg.field);
  const props = () => ({missing: f.missing, outside: f.outside, active: f.active, range: Array.from(f.range).map(String)});
  const before = props(), rows0 = bits(f);
  let tried;
  try { f.setv({outside: true, missing: undefined}); tried = 'accepted' } catch (e) { tried = 'refused: ' + String(e && e.message || e) }
  return {tried, before, after: props(), rows_before: rows0, rows_after: bits(f)}"""


@_node
def test_r03_an_undefined_missing_option_is_refused_before_anything_changes(node_session, tmp_path):
    """R03 (GPT42): on a range filter (missing include, outside false), setv({outside: true, missing: undefined}) is
    refused with an error naming the option, and nothing changes: outside stays false, the rows stay."""
    from .test_headless_phase5_4_controls import ALIAS_FIGURE, ALIAS_HIST, _build
    from .test_headless_phase5_4_controls import _wrap as _cwrap
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "b": [1.0, np.nan, 3.0]})
    page = _build(df, [_widget("range", "b")], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=[])
    p, report = _node_page(node_session, tmp_path, "f_r03", page)
    got = _eval(p, report, _cwrap(UNDEF_JS), {"field": "b"})
    assert "error" not in got, got
    drv.regression(not got["tried"].startswith("refused") or got["after"] != got["before"],
                     WR03 + f"; here {got['tried']}, {got['before']} -> {got['after']}")
    assert "missing" in got["tried"] and got["rows_after"] == got["rows_before"], got


WR04 = ("R04 (stage 1b review, P1): a range control whose column is changed in the page keeps the old column's limits "
        "and editability on its editor")
FIELD_JS = r"""
  const f = filterOf('a');
  const lim = (w, a, b) => w.type === 'Spinner' ? str(w[b] === undefined ? null : w[b]) : str(w[a]);
  const look = () => ({widgets: editors('a').map(w => ({type: w.type, start: lim(w, 'start', 'low'),
                         end: lim(w, 'end', 'high'), disabled: Boolean(w.disabled)})), rows: bits(f), field: f.field,
                       cut: Array.from(f.range).map(str)});
  const start = look();
  await settle([], () => { f.field = 'b' });
  const changed = look();
  await settle([], () => { f.field = 'a' });
  return {start, changed, back: look()}"""


@_node
@pytest.mark.parametrize("kind", ["range"])
def test_r04_the_editor_follows_a_change_of_column(node_session, tmp_path, kind):
    """R04 (GPT42, GPT43, GPT49; the stage 1b v0.2 review, section 4): an open range control on a = [10, 20, NaN]; its
    filter's column changed to b = [7, 7, NaN] (a constant): the slider shows the padded limits [6.5, 7.5] and cannot be
    moved, the saved cut does not move (open: all three rows); changed back to a: the limits [10, 20] and the slider
    can be moved again. (The spinners of spinnerRange have no limits: their values are the cut; a list control's
    entries are fixed at build: a change of its column is not supported, which 3b documents - item R04 b.)"""
    from .test_headless_phase5_4_controls import _wrap as _cwrap
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "a": [10.0, 20.0, np.nan], "b": [7.0, 7.0, np.nan]})
    page = _raw_build(df, [_widget(kind, "a")], figures=[[["x"], ["a"]], [["x"], ["b"]]])
    p, report = _node_page(node_session, tmp_path, f"f_r04_{kind}", page)
    got = _eval(p, report, _cwrap(FIELD_JS), ARG)
    assert "error" not in got, got
    s, c, b = got["start"], got["changed"], got["back"]
    limits = lambda look: [(float(w["start"]), float(w["end"])) for w in look["widgets"] if w["start"] not in (None, "null")]
    assert limits(s), f"no limits shown at the start: {s}"
    drv.regression(limits(c) == limits(s), WR04 + f"; here ({kind}) still {limits(c)} after the change to b")
    assert c["field"] == "b" and limits(c) == [(6.5, 7.5)], c
    assert c["cut"] == s["cut"], f"the saved cut moved: {s['cut']} -> {c['cut']}"
    assert all(w["disabled"] for w in c["widgets"]) and [int(i) for i in c["rows"]] == [0, 1, 2], c
    assert limits(b) == limits(s) and [w["disabled"] for w in b["widgets"]] == [w["disabled"] for w in s["widgets"]], b


# ============================================================================================== S4-07
WS407 = ("S4-07 (stage 4 review, P1 scaling): the basic check counts the bits of each filter's pass a second time "
         "(once for its control's numbers, once for the sum of rejections)")
SCANS_JS = _wrap(r"""
  const st = models.find(m => m.type === 'RIStatistics'); st.check_mode = 'basic';
  await type(models.find(m => m.type === 'RangeSlider' && m.name === 'a'), [0.2, 0.7]);
  const S = st.constructor;
  if (S.bit_counts == null) return {counter: false};
  const c0 = S.bit_counts;
  await settle([], () => st.schedule());
  const x = models.find(m => m.id === st.intersections[0]);
  return {counter: true, counted: S.bit_counts - c0, passes: x.old_values.filter(p => p != null).length}""")


@pytest.mark.feature("FILTER.statistics_checks")
@_node
def test_s4_07_the_basic_check_counts_each_pass_once(node_session, tmp_path):
    """S4-07 (GPT42, GPT43, GPT48, GPT49): 150 rows, five controls, the checks in their basic mode: one refresh counts
    the bits of each remembered pass once (the count of a control's own pass is reused for the sum of rejections).
    The statistics model keeps a counter of these counts for this test (RIStatistics.bit_counts)."""
    p, report = _node_page(node_session, tmp_path, "f_s407", _stats_page(mixed_table(150), mixed_widgets()))
    got = _eval(p, report, SCANS_JS, ARG)
    assert "error" not in got, got
    drv.regression(not got["counter"] or got["counted"] > got["passes"],
                     WS407 + (f"; here {got['counted']} counts for {got['passes']} passes" if got["counter"]
                              else "; here no counter (each pass is counted twice: once per control, once for [1])"))
    assert got["counted"] == got["passes"], got


# ============================================================================================== stage 2 item 8 (positive)
def _reference_encoding(values, author=None):
    """An independent list encoding (proposal v0.4, 7.2): entries = the distinct non-missing values sorted (by their
    text if their types cannot be compared), or the author's list without its missing entries; code = the entry's
    index, -1 for a missing value, -2 for a value outside the list. Missing: None, pandas' NA, a number that is not
    finite."""
    def missing(v):
        if v is None or v is pd.NA or v is pd.NaT:
            return True
        return isinstance(v, (float, np.floating)) and not math.isfinite(float(v))
    vals = list(values)                 # numpy's own scalars: their text is the column's (float32 0.1 is '0.1')
    miss = [missing(v) for v in vals]
    if author is None:
        seen = {}
        for v, m in zip(vals, miss):
            if not m and v not in seen:
                seen[v] = v
        try:
            entries = sorted(seen.values())
        except TypeError:
            entries = sorted(seen.values(), key=str)
    else:
        entries = [e for e in dict.fromkeys(author) if not missing(e)]
    index = {}
    for k, e in enumerate(entries):
        index.setdefault(e, k)
    codes = [-1 if m else index.get(v, -2) for v, m in zip(vals, miss)]
    return [str(e) for e in entries], np.asarray(codes, np.int32), np.asarray(miss, bool)


@UNIT
@pytest.mark.parametrize("seed", range(6))
def test_list_encoding_keeps_its_codes(seed):
    """Stage 2 item 8 (kept while 3b makes the encoding faster): on random columns - 12 float32 categories with 5 %
    NaN, integers, texts with None, signed zeros with infinities, small unsigned integers; with and without an author's
    list (ints given for floats, a value not in the column, a text, missing entries) - the encoding gives exactly the
    independent encoding's entries, codes and missing rows."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import _listEncoding
    rng = np.random.default_rng(seed)
    n = 3000
    cats = np.round(rng.normal(size=12), 3).astype(np.float32)
    f = cats[rng.integers(0, 12, n)].astype(np.float32)
    f[rng.random(n) < 0.05] = np.nan
    i = rng.integers(-5, 6, n).astype(np.int64)
    s = np.array(["u", "v", "w", None], dtype=object)[rng.integers(0, 4, n)]
    z = rng.choice(np.array([0.0, -0.0, 1.5, -2.25, np.inf, -np.inf, np.nan]), n)      # signed zeros, infinities
    u = rng.integers(0, 4, n).astype(np.uint8)
    cases = [(f, None), (f, [float(cats[0]), float(cats[3]), 99.0]), (i, None), (i, [0, 1, 2, 7]),
             (s, None), (s, ["v", "w", "z"]), (z, None), (z, [1.5, "x", 0, None, np.nan, -2.25]),
             (i, [2.0, 3, "3x"]), (u, None), (u, [3, 1]), (f.astype(np.float64), [float(cats[5]), -1])]
    for values, author in cases:
        got = _listEncoding(values, author)
        want = _reference_encoding(values, author)
        assert got[0] == want[0], (values.dtype, author, got[0], want[0])
        assert np.array_equal(got[1], want[1]) and np.array_equal(got[2], want[2]), (values.dtype, author)


WR3 = ("iteration 4 (GPT49 finding 3, Claude3 N1; P0 wrong rows of iteration 3b): the fast list encoding compares an "
       "integer column with the author's list as float64, so distinct integers above 2^53 get the same code - an "
       "off-list row is put on the list")


@UNIT
def test_list_encoding_keeps_large_integers_apart():
    """Iteration 4 (GPT49 finding 3, Claude3 N1): integer columns at the edge of exact float64 storage - int64
    [2^53, 2^53 + 1, 2^53 + 2] and [-2^53 - 1, -2^53, 5], uint64 [2^53 + 1, 2^64 - 1, 3], each with and without an
    author's list - give exactly the independent encoding's entries, codes and missing rows. Ordinary columns keep the
    fast path (checked in test_list_encoding_keeps_its_codes)."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import _listEncoding
    big = 2 ** 53
    cases = [(np.array([big, big + 1, big + 2], np.int64), [big]), (np.array([big, big + 1, big + 2], np.int64), None),
             (np.array([-big - 1, -big, 5], np.int64), [-big, 5]), (np.array([big + 1, 2 ** 64 - 1, 3], np.uint64), [big]),
             (np.array([big + 1, 2 ** 64 - 1, 3], np.uint64), [2 ** 64 - 1, 3]), (np.array([big + 1, big], np.uint64), None)]
    wrong = []
    for values, author in cases:
        got, want = _listEncoding(values, author), _reference_encoding(values, author)
        if got[0] != want[0] or not np.array_equal(got[1], want[1]) or not np.array_equal(got[2], want[2]):
            wrong.append(f"{values.dtype} {values.tolist()} list {author}: codes {list(got[1])}, exact {list(want[1])}")
    drv.regression(bool(wrong), WR3 + "; here " + "; ".join(wrong[:3]))


WR5 = ("iteration 4 (both reviewers; capability record): the tests of FILTER.invariance_missing carry their feature "
       "marker only through the helper decorator browser(), which the record's generator cannot read - the record "
       "shows the feature with no tests")


@UNIT
def test_the_record_sees_the_missing_values_invariance_tests():
    """Iteration 4 (GPT49 section 5.2, Claude3 F2): the capability record's own reader (scripts/
    generate_capability_matrix.py, parse_feature_markers_from_files) finds FILTER.invariance_missing on every browser test
    of test_headless_invariance_missing.py (15)."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("ri_matrix_generator", root / "scripts" / "generate_capability_matrix.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    found = gen.parse_feature_markers_from_files(str(Path(__file__).with_name("test_headless_invariance_missing.py")))
    tests = found.get("FILTER.invariance_missing", [])
    drv.regression(len(tests) < 15, WR5 + f"; here {len(tests)} tests found")


# ============================================================================================== stage 3 item 8 (positive)
@pytest.mark.browser_widgets
@pytest.mark.backend("browser")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.statistics")
def test_the_longest_numbers_fit_on_their_title_rows(headless_session, tmp_path):
    """Stage 3 item 8 (GPT42, GPT43, GPT49): 12 range controls in rows of 6 at 1200 px (the narrowest layout of the
    statistics pages); every control's numbers set to the longest text the counts can give ("sel 999k ∅999k"): the
    numbers are whole (not cut), no control row is taller than before, and every popup button can still be clicked
    (it is the element at its own centre). The check's negative control: the same text four times over is found."""
    from .dashboards import phase5_4_stats_page as P
    from .test_headless_phase5_4_popup_browser import BUTTON_CENTRE_JS, VIEWS, _open, _wait
    longest = max((ST.title_text(s, m, False) for s in (999_499, 999_999, 99_999, 9_999) for m in (999_499, 99_999)),
                  key=len)
    path = tmp_path / "f_longest.html"
    P.build(str(path), 12, 6, missing=True)
    js = "(arg) => {" + VIEWS + r"""
      const ms = window.__riH.models();
      const out = [];
      for (const t of ms.filter(m => (m.name || '').startsWith('ri_stats:'))) {
        const c = t.name.slice(9), p = ms.find(m => m.name === 'popup:' + c);
        const tv = view(t.id), te = tv.shadow_el || tv.el, inner = te.querySelector('div') || te, tb = box(tv.el);
        const pv = view(p.id), btn = button(pv), pb = box(btn), cx = pb.x + pb.w / 2, cy = pb.y + pb.h / 2;
        let hit = document.elementFromPoint(cx, cy);               // down through the shadow roots to the element hit
        while (hit && hit.shadowRoot) { const h = hit.shadowRoot.elementFromPoint(cx, cy); if (!h || h === hit) break; hit = h }
        out.push({c, whole: inner.scrollWidth <= Math.ceil(tb.w) + 0.5, height: box(tv.el.parentElement || tv.el).h,
                  clickable: hit != null && (hit === btn || btn.contains(hit))});
      }
      return out }"""
    ctx, page, errors = _open(headless_session, path)
    try:
        page.set_viewport_size({"width": 1200, "height": 2400})     # every control inside the window
        _wait(page, 300)
        before = page.evaluate(js, {})
        page.evaluate("(text) => { for (const t of window.__riH.models().filter(m => (m.name || '').startsWith('ri_stats:')))"
                      " t.text = text }", longest)
        _wait(page, 400)
        after = page.evaluate(js, {})
        # negative control of the check: a text four times as long must be found (cut, taller, or covering)
        page.evaluate("(text) => { for (const t of window.__riH.models().filter(m => (m.name || '').startsWith('ri_stats:')))"
                      " t.text = text }", " ".join([longest] * 4))
        _wait(page, 400)
        too_long = page.evaluate(js, {})
        assert not errors, errors
    finally:
        ctx.close()
    assert all(b["clickable"] and b["whole"] for b in before), f"before the longest numbers: {before[:3]}"
    bad = [f"{a['c']}: numbers cut" for a in after if not a["whole"]]
    bad += [f"{a['c']}: {b['height']:.1f} -> {a['height']:.1f} px" for a, b in zip(after, before) if a["height"] > b["height"] + 0.5]
    bad += [f"{a['c']}: the popup button is covered" for a in after if not a["clickable"]]
    assert not bad, f"{longest!r}: " + "; ".join(bad[:8])
    assert any(not a["whole"] or a["height"] > b["height"] + 0.5 or not a["clickable"] for a, b in zip(too_long, before)), \
        f"the check does not find a text four times too long: {too_long[:2]}"
