"""PHASE_5_4 stage 1a, part 1: the rule of the range filter itself, in Node (Claude10.RI, 2026-12-13).

In plain words: PHASE_5_4 gives every range control one small popup with six states: off; inside the range keeping or
removing the rows with a missing value (NaN, +inf, -inf); outside the range keeping or removing them; only the rows
with a missing value (proposal v0.4, section 6.1). Stage 1b adds two properties to RootInteractive's RangeFilter,
`missing` ("include", "reject" or "only") and `outside` (true or false), and the rule in its two accessors: `as_bits`
(32 rows per word, used by the table's intersection) and `v_compute` (one true/false per row).

These tests are written before that change (part a of stage 1). They build small tables of RootInteractive's own models
in the Node harness and compare the rows each filter keeps with an independent numpy oracle (oracles/range_states.py),
row by row. On today's code they fail where the behaviour changes, with a message that says what is missing, and pass
where it must not change (T6).

    test (proposal 14)  what                                                        today
    ------------------  ----------------------------------------------------------  ---------------------------------
    T2, T3, T9          every state, on columns without, with NaN, +inf, -inf,      fails: no `missing`, `outside`
                        and only missing values; a cut and the open range; both
                        accessors
    T6                  invariance: a column without missing values, default        passes (must stay so)
                        state, a cut and moves, both accessors
    T7                  the default state is "inside, keep missing": a cut and the  fails on columns with missing
                        open range keep NaN and +-inf rows                          values
    T9                  "off" keeps the saved range; switching on gives it back     fails: no `missing`
    T10                 equal ends (an equality cut) and crossed ends (inside       fails: no `outside`, `missing`
                        empty, outside every finite row) in every state, and back
    T16                 the two caches agree: bits then vector and the reverse,     fails: the vector after the bits
                        after every change of a rule property and of the data;      is empty (two-cache defect, 6.6)
                        lengths 0, 31, 32, 33, 63, 64, 65; bits handed out stay
    T17                 one native change signal per direct property change, with  fails: no `missing`, `outside`
                        the final rows at that signal; the warning "Range empty"
                        follows the rows kept

Stage 1b makes all of them pass. Each part of the change taken back alone makes its own tests fail again (the rule:
T2/T3/T9/T10; the default: T7; the caches: T16; the signals and the warning: T17).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as O

N = 1000
CUT = (0.2, 0.6)
OPEN = (float("-inf"), float("inf"))
NO_PROPERTY = ("RangeFilter has no property 'missing' or 'outside' yet (stage 1b adds them, proposal 6.4); "
               "the filter said: ")


def _node():
    """The target, backend and layer marks of a Node test. The feature mark is written out on each test, because
    scripts/generate_capability_matrix.py reads only the literal form @pytest.mark.feature("ID")."""
    def mark(test):
        return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))
    return mark


def _columns(n: int, seed: int = 54) -> dict:
    """The test data of proposal 14: x without missing values; b with 10% NaN; c with 5% +inf; d with 3% -inf and
    2% NaN; m with only missing values; e on a grid of four values (for equal ends)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    pick = lambda frac: rng.choice(n, size=int(round(frac * n)), replace=False)
    b = rng.uniform(0.0, 1.0, n); b[pick(0.10)] = np.nan
    c = rng.uniform(0.0, 1.0, n); c[pick(0.05)] = np.inf
    d = rng.uniform(0.0, 1.0, n); k = pick(0.05); d[k[:len(k) * 3 // 5]] = -np.inf; d[k[len(k) * 3 // 5:]] = np.nan
    m = np.full(n, np.nan); m[::3] = np.inf; m[1::3] = -np.inf
    e = np.array([0.2, 0.4, 0.6, 0.8])[np.arange(n) % 4]
    return {"x": x, "b": b, "c": c, "d": d, "m": m, "e": e}


def _small(n: int) -> dict:
    """A table of n rows (0 .. 65) that holds NaN, +inf and -inf whenever n is large enough."""
    i = np.arange(n)
    v = (i * 0.37) % 1.0
    v[i % 5 == 3] = np.nan
    v[i % 11 == 4] = np.inf
    v[i % 13 == 6] = -np.inf
    w = (i * 0.61) % 1.0
    w[i % 7 == 2] = np.nan
    return {"v": v, "w": w}


def _document(tmp_path: Path, tag: str, data: dict, filters: list) -> Path:
    """One table and the given range filters, each a root of its own (name, field, range), and an intersection over
    the filters whose name starts with 'inter'."""
    from bokeh.document import Document
    from bokeh.models import ColumnDataSource
    from RootInteractive.InteractiveDrawing.bokeh.LazyIntersectionFilter import LazyIntersectionFilter
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    cds = ColumnDataSource(data={k: np.asarray(v, dtype=np.float64) for k, v in data.items()}, name="p54_table")
    doc = Document()
    inter = []
    for name, field, rng in filters:
        f = RangeFilter(source=cds, field=field, range=list(rng), name=name)
        (inter if name.startswith("inter") else []).append(f)
        doc.add_root(f)
    if inter:
        doc.add_root(LazyIntersectionFilter(filters=inter, name="p54_intersection"))
    out = tmp_path / f"p54_range_rule_{tag}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    return out


def _run(node_session, tmp_path, tag, data, filters, js, arg=None):
    report = ScenarioResult(id=f"phase5_4/range_rule/{tag} [node]", outdir=str(tmp_path))
    page = node_session.new_page(report)
    page.goto(_document(tmp_path, tag, data, filters))
    page.wait_for_function(page.load_condition)
    got = page.evaluate(js, arg)
    assert not report.page_errors, report.page_errors
    return got


def _num(x: float):
    """A number for the JSON argument: JSON has no infinity or NaN."""
    return "inf" if x == np.inf else "-inf" if x == -np.inf else "nan" if x != x else float(x)


def _values(v) -> list:
    return [_num(t) for t in np.asarray(v, dtype=np.float64)]


# The JavaScript helpers every test uses: the rows a filter keeps, read through one accessor.
HELPERS = r"""
  const models = window.__riH.models();
  const byName = n => models.filter(m => m.name === n)[0];
  const num = x => x === 'inf' ? Infinity : x === '-inf' ? -Infinity : x === 'nan' ? NaN : x;
  const rowsOf = (f, acc) => {
    if (acc === 'vector') {
      const v = f.v_compute();
      if (v == null) return null;
      const out = []; for (let i = 0; i < v.length; i++) if (v[i]) out.push(i); return out;
    }
    const b = f.as_bits(null);
    if (b == null) return null;
    const n = f.source.get_length(), out = [];
    for (let i = 0; i < n; i++) if ((b[i >> 5] >>> (i & 31)) & 1) out.push(i);
    let pad = 0; for (let i = n; i < 32 * b.length; i++) if ((b[i >> 5] >>> (i & 31)) & 1) pad++;
    return pad ? {rows: out, padding_bits_set: pad} : out;
  };
  const state = (f, s) => {
    const lacking = ['missing', 'outside'].filter(k => !(k in f.properties));
    if (lacking.length) throw new Error('no property ' + lacking.join(', ') + ' in RangeFilter');
    f.setv({missing: s.missing, outside: s.outside});
  };
"""

EVERY_STATE_JS = "async (arg) => {" + HELPERS + r"""
  const out = {};
  for (const s of arg.states) for (const acc of ['vector', 'bits']) {
    const f = byName(acc + '|' + s.name);
    try { state(f, s) } catch (e) { return {error: String(e && e.message || e)} }
    out[s.name + ' ' + acc] = rowsOf(f, acc);
  }
  return out }"""


def _state_arg(names=O.STATES) -> dict:
    return {"states": [{"name": s, "missing": O.PROPERTIES[s][0], "outside": O.PROPERTIES[s][1]} for s in names]}


def _compare(got: dict, want: dict, what: str) -> None:
    if "error" in got:
        raise AssertionError(NO_PROPERTY + got["error"])
    bad = [f"{k} ({O.WORDS.get(k.split()[0], k)}): page {len(got[k]) if isinstance(got[k], list) else got[k]} rows, "
           f"numpy {len(want[k])}" for k in want if got.get(k) != want[k]]
    assert not bad, f"{what}: " + "; ".join(bad)


@pytest.mark.feature("FILTER.range")
@_node()
@pytest.mark.parametrize("column", ["x", "b", "c", "d", "m"],
                         ids=["x_no_missing", "b_10pc_nan", "c_5pc_plus_inf", "d_minus_inf_and_nan", "m_only_missing"])
@pytest.mark.parametrize("where", ["cut", "open"], ids=["cut_0.2_0.6", "open_range"])
def test_t2_t3_t9_every_state_keeps_numpys_rows(node_session, tmp_path, column, where):
    """T2, T3, T9 (proposal 14): each of the five 'on' states, set by the filter's properties, keeps exactly numpy's
    rows, read through v_compute and through as_bits (a fresh filter for each state and accessor, so the caches of
    6.6 play no part here). With the open range, 'outside' keeps no finite row (T7)."""
    data = _columns(N)
    low, high = CUT if where == "cut" else OPEN
    filters = [(f"{acc}|{s}", column, (low, high)) for s in O.STATES for acc in ("vector", "bits")]
    got = _run(node_session, tmp_path, f"states_{column}_{where}", data, filters, EVERY_STATE_JS, _state_arg())
    want = {f"{s} {acc}": O.rows(data[column], low, high, s) for s in O.STATES for acc in ("vector", "bits")}
    _compare(got, want, f"column {column}, range {where}")


INVARIANCE_JS = "async (arg) => {" + HELPERS + r"""
  const out = {};
  for (const acc of ['vector', 'bits']) {
    const f = byName(acc);
    arg.moves.forEach((r, k) => { if (k > 0) f.range = r.map(num); out[k + ' ' + acc] = rowsOf(f, acc) });
  }
  return out }"""


@pytest.mark.feature("FILTER.range")
@_node()
def test_t6_invariance_a_column_without_missing_values_selects_todays_rows(node_session, tmp_path):
    """T6: the control on x (no missing value), in its default state and inside the range, selects exactly the rows
    it selects today: the inclusive cut, at load and after moves, through both accessors. This passes today and must
    pass after stage 1b."""
    data = _columns(N)
    moves = [CUT, (0.1, 0.3), (0.5, 0.9), OPEN, (0.25, 0.25)]
    got = _run(node_session, tmp_path, "invariance_x", data, [("vector", "x", CUT), ("bits", "x", CUT)],
               INVARIANCE_JS, {"moves": [[_num(a), _num(b)] for a, b in moves]})
    for k, (low, high) in enumerate(moves):
        for acc in ("vector", "bits"):
            want = np.flatnonzero((data["x"] >= low) & (data["x"] <= high)).tolist()
            assert got[f"{k} {acc}"] == want, (f"move {k} {moves[k]} through {acc}: the rows changed from today's "
                                               f"inclusive cut ({len(got[f'{k} {acc}'] or [])} rows, {len(want)} expected)")


DEFAULT_JS = "async (arg) => {" + HELPERS + r"""
  const out = {};
  for (const acc of ['vector', 'bits']) out[acc] = rowsOf(byName(acc), acc);
  return out }"""


@pytest.mark.feature("FILTER.range")
@_node()
@pytest.mark.parametrize("column", ["b", "c", "d"], ids=["b_10pc_nan", "c_5pc_plus_inf", "d_minus_inf_and_nan"])
@pytest.mark.parametrize("where", ["cut", "open"], ids=["cut_0.2_0.6", "open_range"])
def test_t7_the_default_state_keeps_the_rows_with_a_missing_value(node_session, tmp_path, column, where):
    """T7 and the default of 6.4: a filter built without `missing` or `outside` is 'inside, keep missing' (+∅). At the
    open range it keeps every row; with a cut it keeps the rows inside plus every NaN, +inf and -inf row. Today the
    filter removes NaN always and +-inf at a cut (only c at the open range passes today: it has no NaN)."""
    data = _columns(N)
    low, high = CUT if where == "cut" else OPEN
    got = _run(node_session, tmp_path, f"default_{column}_{where}", data,
               [("vector", column, (low, high)), ("bits", column, (low, high))], DEFAULT_JS)
    want = O.rows(data[column], low, high, "+0")
    for acc in ("vector", "bits"):
        lost = sorted(set(want) - set(got[acc] or []))
        assert got[acc] == want, (f"column {column}, {where}, through {acc}: the default state is not 'inside, keep "
                                  f"missing': {len(lost)} rows with a missing value (NaN, +-inf) are removed, "
                                  f"e.g. rows {lost[:5]}")


OFF_JS = "async (arg) => {" + HELPERS + r"""
  const f = byName('inter_b'), inter = byName('p54_intersection');
  try { state(f, arg.state) } catch (e) { return {error: String(e && e.message || e)} }
  const out = {on: Array.from(inter.get_indices())};
  f.active = false; out.off = Array.from(inter.get_indices()); out.range_while_off = f.range.map(x => x);
  f.active = true;  out['on again'] = Array.from(inter.get_indices());
  return out }"""


@pytest.mark.feature("FILTER.range")
@_node()
def test_t9_off_keeps_the_saved_range_and_switching_on_gives_it_back(node_session, tmp_path):
    """T9 and 6.1: 'inside, remove missing' on b with the cut; then off: every row, and the range kept; then on
    again: the same rows as before. The table's intersection gives the rows."""
    data = _columns(N)
    got = _run(node_session, tmp_path, "off_b", data, [("inter_b", "b", CUT)], OFF_JS,
               {"state": _state_arg(["-0"])["states"][0]})
    if "error" in got:
        raise AssertionError(NO_PROPERTY + got["error"])
    want = O.rows(data["b"], *CUT, "-0")
    assert got["on"] == want, f"on: {len(got['on'])} rows, numpy {len(want)}"
    assert got["off"] == list(range(N)), f"off: {len(got['off'])} rows, every row ({N}) expected"
    assert got["range_while_off"] == list(CUT), f"off lost the range: {got['range_while_off']}"
    assert got["on again"] == want, f"on again: {len(got['on again'])} rows, numpy {len(want)} (the range was lost)"


ENDS_JS = "async (arg) => {" + HELPERS + r"""
  const out = {};
  for (const s of arg.states) for (const acc of ['vector', 'bits']) {
    const f = byName(acc + '|' + s.name);
    try { state(f, s) } catch (e) { return {error: String(e && e.message || e)} }
    arg.ranges.forEach((r, k) => { if (k > 0) f.range = r.map(num); out[s.name + ' ' + acc + ' ' + k] = rowsOf(f, acc) });
  }
  return out }"""


@pytest.mark.feature("FILTER.range")
@_node()
@pytest.mark.parametrize("column", ["e", "b"], ids=["e_four_values", "b_10pc_nan"])
def test_t10_equal_and_crossed_ends_in_every_state_and_back(node_session, tmp_path, column):
    """T10 and 6.5 (P-D1 a), at the level of the filter: equal ends are an equality cut ('outside' keeps every other
    finite row); crossed ends keep no finite row inside, so 'outside' keeps every finite row; missing values follow
    their own setting; the ends are never swapped; uncrossed again, the normal rule. Both orientations of crossing
    give the same range here; the spinners' own two orientations are tested with the builders (part 2)."""
    data = _columns(N)
    ranges = [CUT, (0.4, 0.4), (0.6, 0.2), (0.9, 0.1), CUT]
    filters = [(f"{acc}|{s}", column, CUT) for s in O.STATES for acc in ("vector", "bits")]
    got = _run(node_session, tmp_path, f"ends_{column}", data, filters, ENDS_JS,
               dict(_state_arg(), ranges=[[_num(a), _num(b)] for a, b in ranges]))
    want = {f"{s} {acc} {k}": O.rows(data[column], lo, hi, s)
            for s in O.STATES for acc in ("vector", "bits") for k, (lo, hi) in enumerate(ranges)}
    _compare(got, want, f"column {column}, ranges {ranges}")


CACHE_JS = "async (arg) => {" + HELPERS + r"""
  const f = byName('cache'), log = [];
  let handed = null, handedCopy = null;
  for (const s of arg.steps) {
    try {
      if (s.op === 'state') state(f, s);
      if (s.op === 'range') f.range = s.range.map(num);
      if (s.op === 'field') f.field = s.field;
      if (s.op === 'active') f.active = s.active;
      if (s.op === 'data') { const d = Object.assign({}, f.source.data); d[s.column] = new Float64Array(s.values.map(num)); f.source.data = d }
    } catch (e) { log.push({step: s.name, error: String(e && e.message || e)}); continue }
    for (const acc of s.reads) {
      const r = rowsOf(f, acc);
      log.push({step: s.name, acc, rows: r});
      if (acc === 'bits' && handed === null) { handed = f.as_bits(null); handedCopy = handed ? Array.from(handed) : null }
    }
  }
  const kept = handed === null || handedCopy === null || Array.from(handed).every((v, i) => v === handedCopy[i]);
  return {log, handed_bits_kept: kept} }"""


def _cache_steps(n: int) -> tuple:
    """The steps of T16 and numpy's rows after each: (steps for JS, expected rows per step)."""
    data = _small(n)
    cur = {"field": "v", "range": CUT, "state": "+0", "values": dict(data)}
    steps, want = [], []

    def add(name, op, reads, **kw):
        steps.append(dict(name=name, op=op, reads=reads, **kw))
        want.append(O.rows(cur["values"][cur["field"]], *cur["range"], cur["state"]))

    add("load: bits, then vector", "none", ["bits", "vector"])
    cur["range"] = (0.1, 0.5); add("range moved: vector, then bits", "range", ["vector", "bits"],
                                   range=[0.1, 0.5])
    cur["state"] = "-0"; add("remove missing: bits, then vector", "state", ["bits", "vector", "bits"],
                             missing="reject", outside=False)
    cur["state"] = "~+0"; add("outside, keep missing: vector, then bits", "state", ["vector", "bits", "vector"],
                              missing="include", outside=True)
    cur["state"] = "0"; add("only missing: bits, then vector", "state", ["bits", "vector"], missing="only",
                            outside=False)
    add("off, then on: vector, then bits", "active", ["vector"], active=False)
    add("on again: bits, then vector", "active", ["bits", "vector"], active=True)
    cur["state"] = "~-0"; add("outside, remove missing: vector, then bits", "state", ["vector", "bits"],
                              missing="reject", outside=True)
    cur["field"] = "w"; add("field changed to w: bits, then vector", "field", ["bits", "vector"], field="w")
    new = (np.arange(n) * 0.13) % 1.0
    new[np.arange(n) % 3 == 1] = np.nan
    cur["values"] = dict(cur["values"], w=new)
    add("same-length data replaced: vector, then bits", "data", ["vector", "bits"], column="w", values=_values(new))
    return data, steps, want


@pytest.mark.feature("FILTER.range")
@_node()
@pytest.mark.parametrize("n", [0, 31, 32, 33, 63, 64, 65])
def test_t16_the_two_caches_agree_after_every_change(node_session, tmp_path, n):
    """T16 and 6.6: one filter, read alternately through as_bits and v_compute, after loading, a range move, each
    state, off and on, a change of field and a same-length replacement of the data. Every read equals numpy's rows,
    the unused bits of the last word stay 0, and the bits handed out first keep their values. Today the vector read
    after the bits (and the bits after the vector) are stale or empty: the two-cache defect of 6.6."""
    data, steps, want = _cache_steps(n)
    got = _run(node_session, tmp_path, f"cache_{n}", data, [("cache", "v", CUT)], CACHE_JS, {"steps": steps})
    by_step = {s["name"]: w for s, w in zip(steps, want)}
    errors = [f"{e['step']}: {e['error']}" for e in got["log"] if "error" in e]
    wrong = [f"{e['step']} [{e['acc']}]: page {e['rows'] if not isinstance(e['rows'], list) else len(e['rows'])} "
             f"rows, numpy {len(by_step[e['step']])}"
             for e in got["log"] if "rows" in e and e["rows"] != by_step[e["step"]]]
    msg = []
    if errors:
        msg.append(NO_PROPERTY + "; ".join(errors[:2]))
    if wrong:
        msg.append(f"{len(wrong)} stale or wrong reads (6.6: each cache must be valid on its own): " + "; ".join(wrong[:4]))
    if not got["handed_bits_kept"]:
        msg.append("bits handed out earlier changed later (6.6: new bits go into a new buffer)")
    assert not msg, f"{n} rows: " + " | ".join(msg)


SIGNAL_JS = "async (arg) => {" + HELPERS + r"""
  const f = byName('sig'), out = {};
  let emitted = 0, seen = [];
  f.change.connect(() => { emitted++; seen.push(rowsOf(f, 'vector')) });
  for (const s of arg.changes) {
    emitted = 0; seen = [];
    try {
      if (s.op === 'state') state(f, s);
      if (s.op === 'range') f.range = s.range.map(num);
    } catch (e) { return {error: String(e && e.message || e)} }
    out[s.name] = {emitted, seen, after: rowsOf(f, 'vector')};
  }
  return out }"""

WARN_JS = "async (arg) => {" + HELPERS + r"""
  const warns = [], old = console.warn;
  console.warn = (...a) => warns.push(a.map(String).join(' '));
  const out = {};
  try {
    for (const s of arg.states) for (const acc of ['vector', 'bits']) {
      const f = byName(acc + '|' + s.name);
      try { state(f, s) } catch (e) { return {error: String(e && e.message || e)} }
      const before = warns.length;
      const r = rowsOf(f, acc);
      out[s.name + ' ' + acc] = {rows: r === null ? null : (Array.isArray(r) ? r.length : r), warned: warns.length > before};
    }
  } finally { console.warn = old }
  return out }"""


@pytest.mark.feature("FILTER.range")
@_node()
def test_t17_one_change_signal_per_direct_property_change_with_the_final_rows(node_session, tmp_path):
    """T17 and 6.6: a direct change of `missing`, of `outside`, of both at once, or of the range, from code, gives
    exactly one native change signal, and at that signal the filter already keeps its final rows (no wrong
    intermediate rows)."""
    data = _columns(N)
    changes = [dict(name="remove missing", op="state", missing="reject", outside=False, want=("-0", CUT)),
               dict(name="outside", op="state", missing="reject", outside=True, want=("~-0", CUT)),
               dict(name="both at once", op="state", missing="include", outside=False, want=("+0", CUT)),
               dict(name="range moved", op="range", range=[0.3, 0.7], want=("+0", (0.3, 0.7)))]
    arg = {"changes": [{k: v for k, v in c.items() if k != "want"} for c in changes]}
    got = _run(node_session, tmp_path, "signals_b", data, [("sig", "b", CUT)], SIGNAL_JS, arg)
    if "error" in got:
        raise AssertionError(NO_PROPERTY + got["error"])
    for c in changes:
        st, (lo, hi) = c["want"]
        want, g = O.rows(data["b"], lo, hi, st), got[c["name"]]
        assert g["emitted"] == 1, f"{c['name']}: {g['emitted']} change signals, exactly one expected"
        assert all(s == want for s in g["seen"]), f"{c['name']}: wrong rows at the change signal (an intermediate state)"
        assert g["after"] == want, f"{c['name']}: {len(g['after'] or [])} rows after the change, numpy {len(want)}"


@pytest.mark.feature("FILTER.range")
@_node()
@pytest.mark.parametrize("column", ["b", "x"], ids=["b_10pc_nan", "x_no_missing"])
def test_t17_the_warning_range_empty_follows_the_rows_kept(node_session, tmp_path, column):
    """T17 and 6.5: the console warning 'Range empty' is printed exactly when the filter keeps no row by its whole
    rule. With the range [5, 6] (no value inside) on b: 'inside, remove missing' warns; 'inside, keep missing',
    'outside' and 'only missing' keep rows and do not warn. On x (no missing value) 'only missing' keeps nothing and
    warns."""
    data = _columns(N)
    empty = (5.0, 6.0)
    filters = [(f"{acc}|{s}", column, empty) for s in O.STATES for acc in ("vector", "bits")]
    got = _run(node_session, tmp_path, f"warning_{column}", data, filters, WARN_JS, _state_arg())
    if "error" in got:
        raise AssertionError(NO_PROPERTY + got["error"])
    bad = []
    for s in O.STATES:
        n_kept = len(O.rows(data[column], *empty, s))
        for acc in ("vector", "bits"):
            g = got[f"{s} {acc}"]
            if g["rows"] != n_kept or g["warned"] != (n_kept == 0):
                bad.append(f"{s} ({O.WORDS[s]}) {acc}: {g['rows']} rows, warned {g['warned']}; numpy {n_kept} rows, "
                           f"warning expected {n_kept == 0}")
    assert not bad, f"column {column}, range {empty}: " + "; ".join(bad)
