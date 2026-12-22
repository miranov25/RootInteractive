"""PHASE_5_4 stage 1b v0.2: the tests of the corrections the consolidated review of stage 1b v0.1 asks for (Claude10.RI,
2026-12-17).

In plain words: the review of stage 1b v0.1 (GPT42.RI, 2026-12-17, four reviewers) found cases where a range control
keeps the wrong rows or shows invalid numbers, and one fault test that no longer sees its fault. Its items are named
H01 to H09; this file holds the tests of H01, H02, H03, H05 and H06 (H04 is in test_headless_batch1_selection.py,
H07 to H09 are not tests of rows). The tests of the defects (the witnesses) failed on stage 1b v0.1 and pass once the
correction is in. The positive controls (a right result the check accepts) and the negative controls (a wrong result
the check must refuse, so that a check that cannot fail is seen) pass before and after the correction, on purpose
(wording corrected in PHASE_5_4 iteration 3, the stage 1b v0.2 review, item H09).

- H01: a control on a column computed in the browser (an alias) takes its limits in the browser. A finite constant
  column must keep its rows (a constant at the largest double lost its rows), a column whose span is wider than the
  largest double must give finite numbers and keep its rows (it gave an infinite step), and a missing column must stop
  with an error naming it (it stopped on a null value). The limits of a constant column are the same as Python's for
  the same values: the same padding, and the single slider stands on the constant itself.
- H02: the automatic type `unique` gives the step "span / (number of distinct finite values - 1)"; in the browser it
  was "span / bins", so the single slider on [10, 20, NaN] cut [14.83, 15.17] and kept only the NaN row. The same
  values as a column known to Python and as an alias must give the same control.
- H03: explicit limits [start, end] in Python: a span wider than the largest double is refused by name (as for the
  automatic limits); a span of two subnormal numbers gets a positive step; explicit limits on a column of text are
  refused by name.
- H05: the filter in the browser refuses a missing-value option that is not "include", "reject" or "only" (the
  constructor and a direct change, with nothing changed); in Python an explicit missing=None is refused by name.
- H06: after a change of the data the editors follow: a constant column that becomes varying can be edited again, a
  varying one that becomes constant cannot; the popup's off and on keep that rule; a change of the filter's table
  shows the new table's limits; the spinner pair takes the new step without moving the cut the user entered.

Run time: about 1 minute (Node pages, no browser window).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as O
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import slider_limits as L
from .test_headless_phase5_4_controls import (ALIAS_FIGURE, ALIAS_HIST, KINDS, TO_ORACLE, UNIT, _build, _close,
                                              _eval, _named, _node_page, _raise_on_error, _raw_build, _refused,
                                              _widget, _wrap)

NODE = [pytest.mark.node_widgets, pytest.mark.backend("node"), pytest.mark.layer("integration"),
        pytest.mark.feature("FILTER.range")]


def _node(fn):
    """The marks of a Node test of a page (no browser window)."""
    for m in reversed(NODE):
        fn = m(fn)
    return fn
MAX = float(np.finfo(np.float64).max)


def _num(s):
    return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}.get(s, s) if isinstance(s, str) else s


# What one control shows and keeps: its editors, its filter, its own rows (bits), the table's selection, the histogram
LOOK_JS = r"""
  const f = filterOf(arg.field);
  const look = () => {
    const ws = editors(arg.field).map(w => ({type: w.type, start: str(w.start === undefined ? null : w.start),
        end: str(w.end === undefined ? null : w.end), step: str(w.step), disabled: Boolean(w.disabled),
        value: Array.isArray(w.value) ? Array.from(w.value).map(str) : str(w.value)}));
    const hist = models.filter(m => m.name === 'hx');
    return {widgets: ws, props: props(f), rows: bits(f), selected: selected(),
            hist: hist.length ? Array.from(hist[0].get_column('bin_count')) : null};
  };
"""


def _page(node_session, tmp_path, tag, df, widget, aliases=()):
    page = _build(df, [widget], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=list(aliases))
    return _node_page(node_session, tmp_path, tag, page)


def _x_table(extra=None):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    for k, v in (extra or {}).items():
        df[k] = v
    return df


def _alias(expr: str) -> dict:
    return {"name": "al", "variables": ["x"], "func": f"return x == 3 ? NaN : ({expr})"}


def _editor_numbers_problems(look) -> list:
    bad = []
    for w in look["widgets"]:
        nums = [_num(w[k]) for k in ("start", "end", "step") if w[k] is not None]
        nums += [_num(v) for v in (w["value"] if isinstance(w["value"], list) else [w["value"]])]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in nums):
            bad.append(f"{w['type']}: a number that is not finite: {w}")
        elif not _num(w["step"]) > 0:
            bad.append(f"{w['type']}: step {w['step']} is not positive")
    return bad


# ================================================================== H01: limits computed in the browser
CONSTANTS = {"constant_largest_double": MAX, "constant_most_negative": -MAX, "constant_subnormal": 5e-324,
             "constant_ordinary": 7.0}
STATES = {"+∅": {}, "−∅": {"missing": "reject"}}


def _h01_problems(look, values, label, kind, constant=None) -> list:
    """What is wrong with a control on `values` (finite constant or too wide a span) in state `label`: its own rows
    must be every finite row, with the missing row under +∅ (numpy), the numbers finite, the step positive, the editors
    disabled (no two distinct finite values to edit between, or a span no finite step can divide); a single slider on a
    constant stands on the constant and its cut holds it."""
    want = O.rows(np.asarray(values, float), -math.inf, math.inf, TO_ORACLE[label])
    bad = _editor_numbers_problems(look)
    if look["rows"] != want:
        bad.append(f"the control keeps rows {look['rows']}, numpy {want}")
    if look["selected"] != want:
        bad.append(f"the table selects {look['selected']}, numpy {want}")
    if not all(w["disabled"] for w in look["widgets"]):
        bad.append(f"an editor can be moved: {[w['type'] for w in look['widgets'] if not w['disabled']]}")
    if constant is not None and kind == "slider":
        lo, hi = (_num(t) for t in look["props"]["range"])
        w = look["widgets"][0]
        if _num(w["value"]) != constant:
            bad.append(f"the single slider stands on {w['value']}, not on the constant {constant!r}")
        if not lo <= constant <= hi:
            bad.append(f"the single slider's cut [{lo!r}, {hi!r}] does not hold the constant {constant!r}")
    return bad


@_node
@pytest.mark.parametrize("label", list(STATES))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", list(CONSTANTS))
def test_h01_a_finite_constant_alias_keeps_its_rows(node_session, tmp_path, case, kind, label):
    """H01: an alias [c, c, NaN] for a finite constant c (the largest double, its negative, the smallest subnormal,
    7): the control keeps both finite rows, and the NaN row under +∅; its numbers are finite with a positive step; it
    cannot be edited; a single slider stands on c. On v0.1 the constant at the largest double lost its rows: the
    slider stood below it, the padding being one-sided."""
    c = CONSTANTS[case]
    df, alias = _x_table(), _alias(repr(c))
    p, report = _page(node_session, tmp_path, f"h01_{case}_{kind}", df, _widget(kind, "al", **STATES[label]), [alias])
    got = _eval(p, report, _wrap(LOOK_JS + "return look()"), {"field": "al"})
    _raise_on_error(got, case)
    bad = _h01_problems(got, [c, c, np.nan], label, kind, constant=c)
    assert not bad, f"{case}, {kind}, {label}: " + "; ".join(bad)


@_node
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", list(CONSTANTS))
def test_h01_a_constant_alias_gets_the_same_limits_as_the_same_known_column(node_session, tmp_path, case, kind):
    """H01 (one rule in Python and in the browser): the same values [c, c, NaN] as a column Python knows and as an
    alias give the same start, end, step, value and cut."""
    c = CONSTANTS[case]
    looks = []
    for field, aliases in (("k", ()), ("al", [_alias(repr(c))])):
        df = _x_table({"k": [c, c, np.nan]})
        p, report = _page(node_session, tmp_path, f"h01_parity_{case}_{kind}_{field}", df, _widget(kind, field),
                          aliases)
        got = _eval(p, report, _wrap(LOOK_JS + "return look()"), {"field": field})
        _raise_on_error(got, f"{case} {field}")
        looks.append(got)
    known, alias = looks
    keys = ("type", "start", "end", "step", "value")
    a = [{k: w[k] for k in keys} for w in known["widgets"]]
    b = [{k: w[k] for k in keys} for w in alias["widgets"]]
    assert a == b, f"{case}, {kind}: the known column shows {a}, the alias {b}"
    assert known["props"]["range"] == alias["props"]["range"], \
        f"{case}, {kind}: the known column cuts {known['props']['range']}, the alias {alias['props']['range']}"
    if kind != "spinnerRange":         # the padding itself, against the independent oracle
        bad = L.padding_problems(c, _num(a[0]["start"]), _num(a[0]["end"]))
        assert not bad, f"{case}, {kind}: {bad}"


@_node
@pytest.mark.parametrize("label", list(STATES))
@pytest.mark.parametrize("kind", KINDS)
def test_h01_an_alias_wider_than_the_largest_double_keeps_its_rows(node_session, tmp_path, kind, label):
    """H01: an alias [-1e308, 1e308, NaN], whose span 2e308 is not a finite number (Python refuses such a column by
    name; the browser cannot refuse at build): the control's numbers stay finite with a positive step, it keeps every
    finite row (and the NaN row under +∅), and it cannot be edited. On v0.1 the step was infinite."""
    values = [-1e308, 1e308, np.nan]
    df, alias = _x_table(), {"name": "al", "variables": ["x"], "func": "return x == 3 ? NaN : (x == 1 ? -1e308 : 1e308)"}
    p, report = _page(node_session, tmp_path, f"h01_wide_{kind}", df, _widget(kind, "al", **STATES[label]), [alias])
    got = _eval(p, report, _wrap(LOOK_JS + "return look()"), {"field": "al"})
    _raise_on_error(got, "wide")
    bad = _h01_problems(got, values, label, kind)
    assert not bad, f"{kind}, {label}: " + "; ".join(bad)


@UNIT
@pytest.mark.parametrize("spoil", ["right", "row_lost", "infinite_step", "editable", "slider_off_constant"])
def test_h01_the_check_refuses_wrong_controls(spoil):
    """H01, negative controls of _h01_problems: the right control passes; a lost row, an infinite step, an editor that
    can be moved, and a single slider standing beside the constant are each refused."""
    c = MAX
    good = {"widgets": [{"type": "Slider", "start": c - 8e292, "end": c, "step": 1e292, "value": c, "disabled": True}],
            "props": {"range": [c - 5e291, c]}, "rows": [0, 1, 2], "selected": [0, 1, 2]}
    got = {**good, "widgets": [dict(good["widgets"][0])], "props": dict(good["props"])}
    if spoil == "row_lost":
        got["rows"] = got["selected"] = [2]
    elif spoil == "infinite_step":
        got["widgets"][0]["step"] = "inf"
    elif spoil == "editable":
        got["widgets"][0]["disabled"] = False
    elif spoil == "slider_off_constant":
        got["widgets"][0]["value"] = c - 4e292
        got["props"]["range"] = [c - 8e292, c - 1e292]
    bad = _h01_problems(got, [c, c, np.nan], "+∅", "slider", constant=c)
    assert (bad == []) == (spoil == "right"), f"{spoil}: {bad}"


MISSING_FIELD_JS = _wrap(LOOK_JS + r"""
  const F = f.constructor;
  const C = models.find(m => m.type === 'ColumnDataSource').constructor;
  const g = new F({source: new C({data: {x: [1, 2, 3]}}), field: 'no_such_column', range: [0, 1],
                   limits_from_data: true, display_kind: 'range', display: []});
  let error = null, rows = null;
  try { rows = bits(g) } catch (e) { error = String(e && e.message || e) }
  return {error_text: error, rows}""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_h01_a_filter_on_a_missing_column_stops_with_an_error_that_names_it(node_session, tmp_path):
    """H01: a filter whose limits come from the browser, on a column its table (a plain ColumnDataSource) does not
    have, stops with an error naming the column (on v0.1: a TypeError on a null value, after the limits were marked
    as taken)."""
    p, report = _page(node_session, tmp_path, "h01_missing_column", _x_table(), _widget("range", "al"),
                      [_alias("10 * x")])
    got = _eval(p, report, MISSING_FIELD_JS, {"field": "al"})
    _raise_on_error(got, "missing column")
    assert got["error_text"] and "no_such_column" in got["error_text"], got


# ================================================================== H02: the automatic type `unique` in the browser
UNIQUE_VALUES = [10.0, 20.0, np.nan]


@_node
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", ["unique", "auto"])
def test_h02_unique_and_auto_on_an_alias_give_the_same_control_as_on_the_known_column(node_session, tmp_path, type_,
                                                                                      kind):
    """H02: the values [10, 20, NaN] as a column Python knows (k) and as an alias (al = 10 x, NaN at x = 3) give the
    same start, end, step, value, cut, own rows, selection and histogram; with `unique` the step is 10 (two distinct
    finite values), so the single slider stands on 15 and cuts [10, 20], keeping all three rows (+∅); `auto` is the
    positive control (step 10/30, both paths already equal on v0.1). On v0.1 the alias with `unique` got the step
    10/30 and the single slider kept only the NaN row."""
    looks = {}
    for field, aliases in (("k", ()), ("al", [_alias("10 * x")])):
        df = _x_table({"k": UNIQUE_VALUES})
        p, report = _page(node_session, tmp_path, f"h02_{type_}_{kind}_{field}", df, _widget(kind, field, type=type_),
                          aliases)
        got = _eval(p, report, _wrap(LOOK_JS + "return look()"), {"field": field})
        _raise_on_error(got, f"{type_} {field}")
        looks[field] = got
    keys = ("type", "start", "end", "step", "value")
    a = [{k: w[k] for k in keys} for w in looks["k"]["widgets"]]
    b = [{k: w[k] for k in keys} for w in looks["al"]["widgets"]]
    bad = [] if a == b else [f"the known column shows {a}, the alias {b}"]
    for what in ("range",):
        if looks["k"]["props"][what] != looks["al"]["props"][what]:
            bad.append(f"the known column cuts {looks['k']['props'][what]}, the alias {looks['al']['props'][what]}")
    for what in ("rows", "selected", "hist"):
        if looks["k"][what] != looks["al"][what]:
            bad.append(f"{what}: known column {looks['k'][what]}, alias {looks['al'][what]}")
    # independent of either page: the expected step and, for the single slider, the cut and the rows
    start, end, step = L.expected(np.asarray(UNIQUE_VALUES), type_)
    w = looks["al"]["widgets"][0]
    if kind != "spinnerRange" and not _close(_num(w["step"]), step):
        bad.append(f"the alias's step is {w['step']}, the oracle's {step}")
    if kind == "slider":
        mid = L.midpoint(start, end)
        want = O.rows(np.asarray(UNIQUE_VALUES), mid - step / 2, mid + step / 2, TO_ORACLE["+∅"])
        if looks["al"]["rows"] != want:
            bad.append(f"the alias's single slider keeps rows {looks['al']['rows']}, the oracle {want}")
    assert not bad, f"{type_}, {kind}: " + "; ".join(bad)


# ================================================================== H03: explicit limits in Python
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_h03_explicit_limits_wider_than_the_largest_double_are_refused_by_name(kind):
    """H03: explicit limits [-1e308, 1e308] span 2e308, which is not a finite number (on v0.1: an infinite step);
    refused by name as the automatic limits of such a column are. The spinner pair takes the column's own limits even
    when limits are written (the Architect's decision of 2026-12-13): it is built with the column's [0, 1]."""
    df = pd.DataFrame({"x": [0.0, 1.0], "w": [0.0, 1.0]})
    if kind == "spinnerRange":
        from .test_headless_phase5_4_controls import _shown
        got = _shown(_build(df, [[kind, ["w", -1e308, 1e308, 1.0]]]), "w", kind)
        assert (got["start"], got["end"]) == (0.0, 1.0) and got["step"] > 0, got
        return
    _refused(lambda: _raw_build(df, [[kind, ["w", -1e308, 1e308, 1.0]]]), [_named("w")],
             f"{kind}: explicit limits -1e308 .. 1e308")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_h03_explicit_subnormal_limits_get_a_positive_step(kind):
    """H03: explicit limits [5e-324, 1e-323] (two adjacent subnormal numbers): the span divided by the bins is 0 in
    float64 (on v0.1: a zero step); the control gets a positive step and keeps the limits as given."""
    from .test_headless_phase5_4_controls import _shown
    df = pd.DataFrame({"x": [0.0, 1.0], "w": [5e-324, 1e-323]})
    page = _build(df, [[kind, ["w", 5e-324, 1e-323, 5e-324]]])
    got = _shown(page, "w", kind)
    assert got["step"] > 0, f"{kind}: step {got['step']!r}"
    if kind == "range":
        assert tuple(got["value"]) == (5e-324, 1e-323), got
    if kind == "spinnerRange":
        assert (got["start"], got["end"]) == (5e-324, 1e-323), got


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_h03_explicit_limits_on_a_text_column_are_refused_by_name(kind):
    """H03: a range control needs numbers; explicit limits do not make a column of text numeric (on v0.1 the page was
    built, with numeric limits for a text column)."""
    df = pd.DataFrame({"x": [0.0, 1.0], "s": ["a", "b"]})
    _refused(lambda: _raw_build(df, [[kind, ["s", 0.0, 1.0, 0.1]]]), [_named("s")], f"{kind}: explicit limits on text")


# ================================================================== H05: the missing-value option
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_h05_an_explicit_missing_none_is_refused_by_name(kind):
    """H05: missing=None written in the control's options is not the same as no option (which takes the page's
    default): it is refused by name (on v0.1 it was taken as the page's default)."""
    df = pd.DataFrame({"x": [0.0, 1.0], "b": [0.0, np.nan]})
    _refused(lambda: _raw_build(df, [[kind, ["b"], {"missing": None}]]), [_named("b"), "missing"],
             f"{kind}: missing=None")


INVALID_JS = _wrap(LOOK_JS + r"""
  const before = props(f);
  const tries = {};
  const attempt = (name, act) => { try { act(); tries[name] = 'accepted' } catch (e) { tries[name] = 'refused: ' + String(e && e.message || e) } };
  attempt('direct', () => { f.missing = 'rejct' });
  attempt('setv_two', () => { f.setv({outside: true, missing: 'bogus'}) });
  const F = f.constructor;
  attempt('constructor', () => { new F({source: f.source, field: f.field, range: [0, 1], missing: 'none'}) });
  attempt('valid', () => { f.missing = 'reject'; f.missing = 'include' });
  return {tries, before, after: props(f)}""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_h05_the_filter_in_the_browser_refuses_an_invalid_missing_option(node_session, tmp_path):
    """H05: in the browser, missing = 'rejct' (a direct change), {outside: true, missing: 'bogus'} (two changes at
    once) and a new filter with missing 'none' are refused with an error naming the option, and nothing changes (no
    partial change: `outside` stays false); valid values are still accepted (positive control). On v0.1 they were
    accepted and an unknown value kept missing rows as "include" does."""
    df = _x_table({"b": [1.0, np.nan, 3.0]})
    p, report = _page(node_session, tmp_path, "h05_invalid", df, _widget("range", "b"))
    got = _eval(p, report, INVALID_JS, {"field": "b"})
    _raise_on_error(got, "invalid")
    t = got["tries"]
    bad = [f"{k}: {t[k]}" for k in ("direct", "setv_two", "constructor")
           if not (t[k].startswith("refused") and "missing" in t[k])]
    if t["valid"] != "accepted":
        bad.append(f"valid values: {t['valid']}")
    if got["after"] != got["before"]:
        bad.append(f"the filter changed from {got['before']} to {got['after']}")
    assert not bad, "; ".join(bad)


# ================================================================== H06: editors and display after a change of data
EDIT_JS = _wrap(LOOK_JS + r"""
  const d = popup(arg.field);
  const srcs = models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data && !('al' in m.data));
  const out = {start: look()};
  for (const [k, step] of arg.steps.entries()) {
    if (step.x) await settle([], () => { srcs[0].data = {...srcs[0].data, x: step.x} });
    else await choose(d, step.choose);
    out['step' + k] = look();
  }
  return out""")

# the alias al = x == 3 ? NaN : (x < 10 ? 7 : x): x = [1, 2, 3] gives [7, 7, NaN] (constant); x = [10, 20, 3] gives
# [10, 20, NaN] (two distinct finite values)
EDIT_ALIAS = {"name": "al", "variables": ["x"], "func": "return x == 3 ? NaN : (x < 10 ? 7 : x)"}
CONSTANT_X, VARYING_X = [1.0, 2.0, 3.0], [10.0, 20.0, 3.0]
EDIT_CASES = [
    # (name, x at load, steps, whether the editors can be edited at load and after each step)
    ("constant_then_varying", CONSTANT_X, [{"x": VARYING_X}, {"choose": "off"}, {"choose": "+∅"}],
     [False, True, False, True]),
    ("varying_then_constant", VARYING_X, [{"x": CONSTANT_X}, {"choose": "off"}, {"choose": "+∅"}],
     [True, False, False, False]),
    ("constant_off_on", CONSTANT_X, [{"choose": "off"}, {"choose": "−∅"}], [False, False, False]),
]


@_node
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,x0,steps,editable", [pytest.param(*c, id=c[0]) for c in EDIT_CASES])
def test_h06_editors_follow_the_data_and_the_popup(node_session, tmp_path, name, x0, steps, editable, kind):
    """H06: whether the editors of a control on an alias can be moved follows the data (two distinct finite values:
    yes; a constant: no) after each revision, and the popup's off (never) and on (as the data allow) keep that rule.
    On v0.1 a constant that became varying stayed disabled, and the popup's on enabled a constant (it used Python's
    view at build, where an alias is not known)."""
    df = pd.DataFrame({"x": x0})
    p, report = _page(node_session, tmp_path, f"h06_{name}_{kind}", df, _widget(kind, "al"), [EDIT_ALIAS])
    got = _eval(p, report, EDIT_JS, {"field": "al", "steps": steps})
    _raise_on_error(got, name)
    looks = [got["start"]] + [got[f"step{k}"] for k in range(len(steps))]
    bad = []
    for k, (look, want) in enumerate(zip(looks, editable)):
        can = [not w["disabled"] for w in look["widgets"]]
        if can != [want] * len(can):
            bad.append(f"{'at load' if k == 0 else f'after {steps[k - 1]}'}: editable {can}, expected {want}")
        bad += [f"state {k}: {b}" for b in _editor_numbers_problems(look)]
    assert not bad, f"{name}, {kind}: " + "; ".join(bad)


SPINNER_REVISION_JS = _wrap(LOOK_JS + r"""
  const srcs = models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data && !('al' in m.data));
  const lo = spinner('min(' + arg.field + ')');
  const start = look();
  await type(lo, 12);
  const typed = look();
  await settle([], () => { srcs[0].data = {...srcs[0].data, x: arg.varying} });
  const varying = look();
  await settle([], () => { srcs[0].data = {...srcs[0].data, x: arg.constant} });
  return {start, typed, varying, constant: look()}""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_h06_the_spinner_pair_follows_the_data_without_moving_the_entered_cut(node_session, tmp_path):
    """H06: the spinner pair on the alias al ([10, 20, NaN] at load); the user enters 12 as the minimum (the step
    becomes 8 x the relative step 0.05 = 0.4, the approved rule of the spinner pair); the data change to al = [20, 40,
    NaN]: the cut [12, 20] and the step stay, the spinners stay editable; the data change to a constant [7, 7, NaN]:
    the spinners can no longer be edited, the cut still does not move. On v0.1 the spinners stayed editable on the
    constant."""
    df = pd.DataFrame({"x": VARYING_X})
    p, report = _page(node_session, tmp_path, "h06_spinner_revision", df, _widget("spinnerRange", "al"), [EDIT_ALIAS])
    got = _eval(p, report, SPINNER_REVISION_JS, {"field": "al", "varying": [20.0, 40.0, 3.0],
                                                 "constant": CONSTANT_X})
    _raise_on_error(got, "spinner revision")
    bad = []
    if got["typed"]["props"]["range"] != [12, 20]:
        bad.append(f"the entered cut is {got['typed']['props']['range']}, expected [12, 20]")
    for when in ("varying", "constant"):
        look = got[when]
        if look["props"]["range"] != got["typed"]["props"]["range"]:
            bad.append(f"{when}: the cut moved to {look['props']['range']}")
        steps = [_num(w["step"]) for w in look["widgets"]]
        if not all(_close(s, 0.4) for s in steps):
            bad.append(f"{when}: the spinners' steps are {steps}, expected 0.4 (the entered cut's)")
        editable = [not w["disabled"] for w in look["widgets"]]
        if editable != [when == "varying"] * 2:
            bad.append(f"{when}: editable {editable}, expected {when == 'varying'}")
    assert not bad, "; ".join(bad)


SOURCE_JS = _wrap(LOOK_JS + r"""
  const old = f.source;
  const C = models.find(m => m.type === 'ColumnDataSource').constructor;
  const other = new C({data: {[arg.field]: arg.values.map(num)}});
  const before = look();
  f.source = other;
  const after = look();
  // a change of the old table (its alias computed from x) no longer moves this control's display
  const srcs = models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data && !('al' in m.data));
  await settle([], () => { srcs[0].data = {...srcs[0].data, x: arg.old_x} });
  const old_now = Array.from(old.get_column(arg.field)).map(str);
  return {before, after, after_old: look(), old_now, rows_new: bits(f)}""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_h06_a_new_table_of_the_filter_shows_its_limits_and_keeps_the_open_cut(node_session, tmp_path):
    """H06: the range slider on al ([10, 20, NaN]); the filter's table is replaced by one whose al is [30, 40, NaN]: the
    slider shows the new finite limits [30, 40], the cut stays the open range (its own rows follow the new table: all
    three under +∅), and a later change of the old table does not move the display. On v0.1 the display kept [10, 20].
    Refreshing the table's intersection after such a change stays in stage 2 and is not checked here."""
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    p, report = _page(node_session, tmp_path, "h06_source", df, _widget("range", "al"), [_alias("10 * x")])
    # NaN goes to the page as the text 'nan' (the harness speaks JSON, which has no NaN)
    got = _eval(p, report, SOURCE_JS, {"field": "al", "values": [30.0, 40.0, "nan"], "old_x": [5.0, 6.0, 3.0]})
    _raise_on_error(got, "source")
    w = got["after"]["widgets"][0]
    bad = []
    if (_num(w["start"]), _num(w["end"])) != (30.0, 40.0):
        bad.append(f"after the change of table the slider shows [{w['start']}, {w['end']}], expected [30, 40]")
    if got["after"]["props"]["range"] != got["before"]["props"]["range"]:
        bad.append(f"the cut moved from {got['before']['props']['range']} to {got['after']['props']['range']}")
    if got["rows_new"] != [0, 1, 2]:
        bad.append(f"the control keeps {got['rows_new']} of the new table, expected [0, 1, 2]")
    if got["old_now"] != [50, 60, "nan"]:
        bad.append(f"the old table did not change as planned: al = {got['old_now']} (not a witness)")
    if got["after_old"]["widgets"][0] != w:
        bad.append(f"a change of the old table moved the display: {got['after_old']['widgets'][0]}")
    assert not bad, "; ".join(bad)

