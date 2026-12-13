"""PHASE_5_4 stage 1a, part 2: the controls on a page, built by RootInteractive's own page builder (Claude10.RI,
2026-12-13).

In plain words: PHASE_5_4 gives every range control (a range slider, a single slider, a pair of spinners) one small
popup button with the states off; inside the range keeping or removing the rows with a missing value (NaN, +inf,
-inf); outside the range keeping or removing them; only the rows with a missing value (proposal v0.4, 6.1). Part 1
tested the rule of the range filter alone. This part builds whole pages with `bokehDrawSA.fromArray`, as a user does,
and tests what the page builder must do in stage 1b (proposal 6.2, 6.4, 6.7):
- the options `missing` (per control and page-wide) and `outside`, the order in which they set the start state, and
  the errors for options a control cannot use;
- the popup button and its menu;
- the slider limits: from the finite values only, valid in every degenerate case, `sigmaTM` by SciPy, settings
  validated, and columns computed in the browser (aliases) never cut by a neutral display interval;
- the live edits of the spinner pair: equal and crossed ends, a typed value that is not a finite number, a zero step.

The Python tests read the models the page builder makes. The Node tests open the page in the Node harness (jsdom with
the page's own models) and compare the rows each filter keeps with numpy (oracles/range_states.py); the expected
limits come from numpy and SciPy (oracles/slider_limits.py).

THE POPUP CONTRACT these tests fix for stage 1b (proposal 6.1, 6.2; for the review of stage 1a):
- each control on a column has one Bokeh `Dropdown` (or a subclass of it, such as a Dropdown made usable by
  keyboard), the popup button; a page with one control has one; its `name` is "popup:" and the control's name
  (the option `name`, else the column);
- its `menu` is a list of (text, value) pairs, the value being the state's short label:
    a column that can have a missing value:  off  +∅  −∅  ¬+∅  ¬−∅  ∅      (six items, texts of 6.1)
    a column Python proves has none:         off  on  ¬                    (three items)
- its `label` is the current state's short label; a choice is the Dropdown's `menu_item_click` event with that value;
- the old 70 px "disable" button (a `Toggle`) is gone.
"Python proves has none": a float column whose values are all finite, or an integer column, not compressed lossily and
not computed in the browser.

    test (proposal 14)  what                                                          where
    ------------------  ------------------------------------------------------------  ------
    T4, T5              the page-wide `missing` and the local one: who wins, both     Python, Node
                        ways; the rows of every control
    T8                  limits from the finite values for every automatic type and    Python
                        kind of control; degenerate columns (constant, one value, no
                        finite value, empty, 2^53, 1e20, 1e308, the largest double);
                        subnormal, wide and same-sign extreme spans; the midpoint;
                        `sigmaTM` against SciPy; invalid settings refused by name
    T9                  the start state by the precedence of 6.4; the items of the    Python, Node
                        popup on each kind of column; each popup choice gives numpy's
                        rows; "off" keeps the range; the menu stays while the data
                        changes
    T10                 the spinner pair: equal ends keep the last positive step;     Node
                        crossed ends in both orientations (not swapped, the problem
                        colour) and back; a non-finite typed value refused; a zero
                        step never switches the filter off
    T12                 the alias [10, 20, NaN]: open range keeps all three rows;     Python, Node
                        slider and spinners start at the true limits; sigma types
                        refused at page build; an explicit cut unchanged; after a
                        revision the display follows, no cut moves; an unrelated
                        histogram counts the expected selection; a known column as
                        positive control
    T13                 errors at page build, by name                                  Python
    T17                 `toggleable` (also {'toggleable': False}) starts the control  Python, Node
                        off; the old "disable" button gone; layout names kept; one
                        change signal per popup choice, with the final rows

Today (before stage 1b) most of these fail, each with a message saying what is missing. The ones that pass today
guard what must not change: the limits of ordinary columns, a column of known limits next to an alias, explicit
limits, a page-wide value on a page without controls, named layouts, and the spinner pair taking the column's own
limits even when limits are written (['spinnerRange', ['b', 0.2, 0.6, 0.01]] starts at b's minimum and maximum: the
Architect uses the spinner pair this way and keeps it, decision of 2026-12-13).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import range_states as O
from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import slider_limits as L

UNIT = pytest.mark.headless_unit
N = 200
KINDS = ("range", "slider", "spinnerRange")
OPEN_TYPES = ("auto", "minmax", "unique")       # a range slider of these types keeps its open ends [-inf, +inf]
SIX = ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]
THREE = ["off", "on", "¬"]
TEXTS = {"off": "off: all rows", "+∅": "inside the range, keep missing values",
         "−∅": "inside the range, remove missing values", "¬+∅": "outside the range, keep missing values",
         "¬−∅": "outside the range, remove missing values", "∅": "only the rows with missing values"}
TO_ORACLE = {"+∅": "+0", "−∅": "-0", "¬+∅": "~+0", "¬−∅": "~-0", "∅": "0"}
NO_POPUP = "no popup button (a Bokeh Dropdown) for the control; stage 1b adds it (proposal 6.2)"
NO_PROPERTY = "RangeFilter has no property 'missing' or 'outside' yet (stage 1b adds them, proposal 6.4)"


# ================================================================== data and pages
def _table(n: int = N, seed: int = 54) -> pd.DataFrame:
    """The test data of proposal 14: x without missing values; b with 10% NaN; c with 5% +inf; d with 3% -inf and
    2% NaN; e on a grid of four values with 10% NaN; k constant 3.0 with 10% NaN; an integer column; a text column."""
    rng = np.random.default_rng(seed)
    pick = lambda frac: rng.choice(n, size=int(round(frac * n)), replace=False)
    x = rng.uniform(0.0, 1.0, n)
    b = rng.uniform(0.0, 1.0, n); b[pick(0.10)] = np.nan
    c = rng.uniform(0.0, 1.0, n); c[pick(0.05)] = np.inf
    d = rng.uniform(0.0, 1.0, n); k = pick(0.05); d[k[:len(k) * 3 // 5]] = -np.inf; d[k[len(k) * 3 // 5:]] = np.nan
    e = np.array([0.2, 0.4, 0.6, 0.8])[np.arange(n) % 4]; e[pick(0.10)] = np.nan
    kc = np.full(n, 3.0); kc[pick(0.10)] = np.nan
    return pd.DataFrame({"x": x, "b": b, "c": c, "d": d, "e": e, "k": kc, "i": np.arange(n, dtype=np.int64) % 7,
                         "flags": (np.arange(n, dtype=np.int64) % 4) - 1,
                         "particle": np.array(["pi", "K", "p", "e"])[np.arange(n) % 4]})


V = "z9"     # the column of the one-column tables: a name no message contains by chance


def _one(values) -> pd.DataFrame:
    """A table with one column z9 (and x, for the figure)."""
    v = np.asarray(values, dtype=np.float64)
    return pd.DataFrame({V: v, "x": np.arange(len(v), dtype=np.float64)})


def _raw_build(df, widgets, figures=None, histograms=(), aliases=(), parameters=(), layout=None, **page):
    """The page, built by the public builder as a user builds it (without opening a browser)."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    figures = figures or [[["x"], ["x"]]]
    before = sa.show
    sa.show = lambda *a, **kw: None
    try:
        return sa.bokehDrawSA.fromArray(df, None, list(figures), list(widgets), histogramArray=list(histograms),
                                        aliasArray=list(aliases), parameterArray=list(parameters),
                                        layout=[list(range(len(figures)))],
                                        widgetLayout=layout or [list(range(len(widgets)))], **page)
    finally:
        sa.show = before


def _build(df, widgets, *args, **kwargs):
    """The page, where the build must succeed: any error becomes a test failure that names the controls."""
    try:
        return _raw_build(df, widgets, *args, **kwargs)
    except Exception as e:                                       # noqa: BLE001 - the error is the finding
        raise AssertionError(f"the page build failed for the controls {widgets}: {type(e).__name__}: {e}") from None


def _models(page, name: str) -> list:
    import bokeh.models as bm
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    cls = RangeFilter if name == "RangeFilter" else getattr(bm, name)
    return list(page.pAll.select({"type": cls}))


def _filter(page, field: str):
    fs = [f for f in _models(page, "RangeFilter") if f.field == field]
    assert len(fs) == 1, f"{len(fs)} range filters on the column {field}, one expected"
    return fs[0]


def _state_of(f) -> dict:
    """The filter's own state; `missing`/`outside` are None when the filter does not have them (today)."""
    props = f.properties()
    return {"active": f.active, "range": list(f.range),
            "missing": f.missing if "missing" in props else None, "outside": f.outside if "outside" in props else None}


def _shown(page, field: str, kind: str) -> dict:
    """What a control shows: start, end, step, value, disabled; and its filter."""
    if kind == "spinnerRange":
        sp = {s.title: s for s in _models(page, "Spinner")}
        lo, hi = sp[f"min({field})"], sp[f"max({field})"]
        got = dict(start=lo.value, end=hi.value, step=lo.step, step_max=hi.step, value=(lo.value, hi.value),
                   disabled=bool(lo.disabled and hi.disabled))
    else:
        cls = "RangeSlider" if kind == "range" else "Slider"
        ws = [w for w in _models(page, cls) if w.name == field]
        assert len(ws) == 1, f"{len(ws)} {cls} on {field}"
        w = ws[0]
        got = dict(start=w.start, end=w.end, step=w.step, value=w.value, disabled=bool(w.disabled))
    got["filter"] = _state_of(_filter(page, field))
    return got


def _popup(page):
    ds = _models(page, "Dropdown")
    if not ds:
        raise AssertionError(NO_POPUP)
    assert len(ds) == 1, f"{len(ds)} popup buttons on a page with one control"
    return ds[0]


def _close(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-300)


def _named(name: str) -> tuple:
    """A control or value named in a message, in quotes: 'b' or "b" (a bare letter would be found in any text)."""
    return (f"'{name}'", f'"{name}"')


def _refused(build, words, what: str) -> None:
    """A named refusal at page build (proposal 6.4, 6.7): a ValueError whose message names each of `words`; a word
    given as a tuple is found when one of its forms is."""
    try:
        build()
    except ValueError as e:
        text = str(e)
        missing = [w[0] if isinstance(w, tuple) else w for w in words
                   if not (any(f in text for f in w) if isinstance(w, tuple) else str(w) in text)]
        assert not missing, f"{what}: the refusal does not name {missing}: {text}"
        return
    except Exception as e:                                       # noqa: BLE001 - the kind of error is the finding
        raise AssertionError(f"{what}: a {type(e).__name__} instead of a named refusal (a ValueError naming "
                             f"{list(map(str, words))}): {e}") from None
    raise AssertionError(f"{what}: the page build accepted it; stage 1b refuses it by name, naming "
                         f"{list(map(str, words))}")


def _limits_problems(got: dict, kind: str, start, end, step, open_ends: bool) -> list:
    """Compare what a control shows with the expected start, end, step (proposal 6.7)."""
    bad = [f"{k} {got[k]!r}, expected {w!r}" for k, w in (("start", start), ("end", end), ("step", step))
           if not (isinstance(got[k], (int, float)) and _close(got[k], w))]
    lo, hi = got["filter"]["range"]
    if kind == "range":
        if not (_close(got["value"][0], start) and _close(got["value"][1], end)):
            bad.append(f"value {got['value']!r}, expected ({start!r}, {end!r})")
        want = (-math.inf, math.inf) if open_ends else (start, end)
    elif kind == "slider":
        mid = L.midpoint(start, end)
        if not _close(got["value"], mid):
            bad.append(f"value {got['value']!r}, expected the midpoint start/2 + end/2 = {mid!r}")
        want = (mid - 0.5 * step, mid + 0.5 * step)
    else:
        if not _close(got["step_max"], step):
            bad.append(f"step of max {got['step_max']!r}, expected {step!r}")
        want = (start, end)
    if not all(a == b or _close(a, b) for a, b in zip((lo, hi), want)):
        bad.append(f"filter range [{lo!r}, {hi!r}], expected [{want[0]!r}, {want[1]!r}]")
    return bad


def _widget(kind, column, **options):
    return [kind, [column], options] if options else [kind, [column]]


# ================================================================== T8: limits from the finite values
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("column", ["x", "b", "c", "d", "e"],
                         ids=["x_no_missing", "b_nan", "c_plus_inf", "d_minus_inf_nan", "e_grid_nan"])
@pytest.mark.parametrize("type_", L.AUTOMATIC)
def test_t8_automatic_limits_come_from_the_finite_values(type_, column, kind):
    """T8, 6.7: every automatic type takes its start, end, mean and spread from the finite values only: min and max
    (auto, minmax), the number of distinct finite values (unique), mean or median and the standard deviation (sigma,
    sigmaMed), SciPy's trimmed mean and trimmed standard deviation (sigmaTM). Each kind of control shows them as today:
    the range slider at (start, end) with open ends for auto/minmax/unique; the single slider at the midpoint, cutting
    half a step around it; the spinner pair at start and end. On x (no missing value) everything but sigmaTM already
    holds today."""
    df = _table()
    page = _build(df, [_widget(kind, column, type=type_)])
    start, end, step = L.expected(df[column], type_)
    bad = _limits_problems(_shown(page, column, kind), kind, start, end, step, kind == "range" and type_ in OPEN_TYPES)
    assert not bad, f"{kind} on {column}, type {type_}: " + "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", L.AUTOMATIC)
def test_t8_valid_custom_settings_are_used(type_, kind):
    """T8, 6.7: normal data with valid custom settings always succeeds and uses them: 7 bins, sigma 2.5, trim limits
    (0.1, 0.2)."""
    df = _table()
    page = _build(df, [_widget(kind, "b", type=type_, bins=7, sigma=2.5, limits=(0.1, 0.2))])
    start, end, step = L.expected(df["b"], type_, bins=7, sigma=2.5, limits=(0.1, 0.2))
    if type_ == "unique":
        step = (end - start) / (np.unique(L.finite(df["b"])).size - 1)
    bad = _limits_problems(_shown(page, "b", kind), kind, start, end, step, kind == "range" and type_ in OPEN_TYPES)
    assert not bad, f"{kind} on b, type {type_}, bins 7, sigma 2.5, limits (0.1, 0.2): " + "; ".join(bad)


DEGENERATE = {
    "constant_3": np.full(50, 3.0),
    "constant_3_with_nan_inf": np.where(np.arange(50) % 5 == 0, np.nan, np.where(np.arange(50) % 7 == 0, np.inf, 3.0)),
    "one_finite_value": np.array([np.nan, np.inf, 3.0, -np.inf, np.nan]),
    "no_finite_value": np.array([np.nan, np.inf, -np.inf, np.nan]),
    "empty_table": np.array([], dtype=np.float64),
    "constant_2p53": np.full(20, 2.0 ** 53),
    "constant_1e20": np.full(20, 1e20),
    "constant_1e308": np.full(20, 1e308),
    "constant_largest_double": np.full(20, np.finfo(np.float64).max),
    "constant_most_negative_double": np.full(20, -np.finfo(np.float64).max),
}


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", L.AUTOMATIC)
@pytest.mark.parametrize("case", list(DEGENERATE))
def test_t8_degenerate_columns_get_valid_limits_and_stay_on(case, type_, kind):
    """T8, 6.7, degenerate cases: a column without a finite value or an empty table gets the neutral display 0 to 1;
    a constant column (or one finite value v) gets [v - 0.5, v + 0.5], or a padding of a few float spacings where
    those two numbers are equal (2^53, 1e20, 1e308), one-sided at the largest double. In every case: finite,
    distinct start and end, a positive step, editing disabled, and the filter stays on (a zero step never switches it
    off); the filter's cut keeps the value v."""
    values = DEGENERATE[case]
    page = _build(_one(values), [_widget(kind, V, type=type_)])
    got = _shown(page, V, kind)
    bad = L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
    fin = L.finite(values)
    if not bad:
        if fin.size == 0:
            if (got["start"], got["end"]) != (0, 1):
                bad.append(f"[{got['start']!r}, {got['end']!r}], expected the neutral display [0, 1]")
        else:
            v = float(fin[0])
            bad += L.padding_problems(v, float(got["start"]), float(got["end"]))
            lo, hi = got["filter"]["range"]
            if not lo <= v <= hi:
                bad.append(f"the filter's cut [{lo!r}, {hi!r}] does not keep the value {v!r}")
    if not got["disabled"]:
        bad.append("editing is not disabled")
    if not got["filter"]["active"]:
        bad.append("the filter is switched off (a zero step must never switch it off)")
    assert not bad, f"{kind}, type {type_}, {case}: " + "; ".join(bad)


SPANS = {
    "adjacent_subnormals": (np.array([5e-324, 1e-323] * 10), ("auto", "minmax", "unique")),
    "same_sign_extreme_positive": (np.linspace(1e308, 1.7e308, 20), ("auto", "minmax")),
    "same_sign_extreme_negative": (np.linspace(-1.7e308, -1e308, 20), ("auto", "minmax")),
    "negative_and_zero_ends": (np.linspace(-5.0, 0.0, 21), ("auto", "minmax", "unique")),
}


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", list(SPANS))
def test_t8_extreme_spans_keep_their_true_ends(case, kind):
    """T8, 6.7: adjacent subnormal values (a span too small to divide into 30 bins: the step is the smallest
    positive step that keeps the span), same-sign extreme spans (the midpoint start/2 + end/2 stays finite where
    (start + end)/2 overflows), and finite negative and zero ends keep their true start and end, with a valid step."""
    values, types = SPANS[case]
    bad = []
    for type_ in types:
        page = _build(_one(values), [_widget(kind, V, type=type_)])
        got = _shown(page, V, kind)
        fin = L.finite(values)
        problems = L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
        if not problems and (got["start"], got["end"]) != (float(fin.min()), float(fin.max())):
            problems.append(f"[{got['start']!r}, {got['end']!r}], expected [{fin.min()!r}, {fin.max()!r}]")
        if not problems and kind == "slider" and got["value"] != L.midpoint(got["start"], got["end"]):
            problems.append(f"value {got['value']!r}, expected the midpoint {L.midpoint(got['start'], got['end'])!r}")
        bad += [f"type {type_}: {p}" for p in problems]
    assert not bad, f"{kind}, {case}: " + "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", L.AUTOMATIC)
def test_t8_a_span_too_wide_to_represent_is_refused_by_name(type_, kind):
    """T8, 6.7: the span -1e308 to +1e308 (or mean +- 4 sigma beyond the largest double) cannot be represented: a
    named refusal at page build, naming the control."""
    values = np.array([-1e308, 0.0, 1e308] * 7)          # (np.linspace would overflow to NaN here)
    _refused(lambda: _raw_build(_one(values), [_widget(kind, V, type=type_)]), [_named(V)],
             f"{kind}, type {type_}, span -1e308 to 1e308")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t8_the_display_midpoint_is_not_the_mean():
    """T8, 6.7 (C32): the single slider of [0, 0, 9] sits at the midpoint 4.5, not at the mean 3 (holds today)."""
    page = _build(_one([0.0, 0.0, 9.0]), [_widget("slider", V)])
    got = _shown(page, V, "slider")
    assert got["value"] == 4.5, f"value {got['value']!r}, expected the midpoint 4.5 (the mean is 3)"


BAD_SETTINGS = [
    ("bins_0", {"bins": 0}, "bins"), ("bins_negative", {"bins": -3}, "bins"), ("bins_2.5", {"bins": 2.5}, "bins"),
    ("bins_nan", {"bins": float("nan")}, "bins"), ("bins_text", {"bins": "30"}, "bins"),
    ("sigma_0", {"type": "sigma", "sigma": 0}, "sigma"), ("sigma_negative", {"type": "sigma", "sigma": -1}, "sigma"),
    ("sigma_inf", {"type": "sigmaMed", "sigma": float("inf")}, "sigma"),
    ("sigma_nan", {"type": "sigmaTM", "sigma": float("nan")}, "sigma"),
    ("limits_negative", {"type": "sigmaTM", "limits": (-0.1, 0.1)}, "limits"),
    ("limits_text", {"type": "sigmaTM", "limits": ("a", 0)}, "limits"),
    ("limits_one_number_in_a_tuple", {"type": "sigmaTM", "limits": (0.05,)}, "limits"),
    ("limits_nan", {"type": "sigmaTM", "limits": (float("nan"), 0.1)}, "limits"),
]
BAD_EXPLICIT = [("reversed", [1.0, 0.0, 0.1]), ("end_inf", [0.0, float("inf"), 0.1]), ("start_nan", [float("nan"), 1.0, 0.1]),
                ("step_0", [0.0, 1.0, 0.0]), ("step_negative", [0.0, 1.0, -0.1]), ("step_inf", [0.0, 1.0, float("inf")])]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,options,word", BAD_SETTINGS, ids=[s[0] for s in BAD_SETTINGS])
def test_t8_invalid_settings_are_refused_by_name(name, options, word, kind):
    """T8, 6.7: bins must be a positive integer, sigma positive and finite, and the trim limits accepted by SciPy;
    anything else is refused at page build, naming the control and the setting."""
    if word == "limits":
        assert L.scipy_refuses(options["limits"]), f"non-vacuity: SciPy accepts the limits {options['limits']!r}"
    _refused(lambda: _raw_build(_table(), [_widget(kind, "b", **options)]), [_named("b"), word], f"{kind} on b, {options}")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", ["range", "slider"])
@pytest.mark.parametrize("name,limits", BAD_EXPLICIT, ids=[s[0] for s in BAD_EXPLICIT])
def test_t8_invalid_explicit_limits_are_refused_by_name(name, limits, kind):
    """T8, 6.7: explicit limits or a step that are not finite, not positive or reversed are refused at page build,
    naming the control. (The step given as the fourth number is not used today: the step is the span divided by the
    bins. Only its validity is tested here.) The spinner pair is not tested here: it does not use written limits
    (the next test)."""
    _refused(lambda: _raw_build(_table(), [[kind, ["b", *limits]]]), [_named("b")], f"{kind} on b with explicit {limits}")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t8_the_spinner_pair_takes_the_columns_limits_even_when_limits_are_written():
    """T8 (the Architect's decision of 2026-12-13, kept as today): the spinner pair starts at the column's own finite
    minimum and maximum, whatever limits are written after the column name; its filter cuts there (holds today)."""
    df = _table()
    page = _build(df, [["spinnerRange", ["b", 0.2, 0.6, 0.01]]])
    got = _shown(page, "b", "spinnerRange")
    fin = L.finite(df["b"])
    assert (got["start"], got["end"]) == (float(fin.min()), float(fin.max())), (got["start"], got["end"])
    assert list(got["filter"]["range"]) == [float(fin.min()), float(fin.max())], got["filter"]["range"]


# ------------------------------------------------------------------ sigmaTM against SciPy
TM_VALUES = np.concatenate([np.arange(100.0), [np.nan, np.inf]])


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t8_the_scipy_oracle_gives_the_measured_numbers():
    """Non-vacuity of the sigmaTM oracle: on 0..99 plus NaN and +inf, SciPy's trimmed mean and spread with the
    default limits (0.05, 0.05) are 49.5 and 25.979158 (MEASURED in the proposal, 6.7, SciPy 1.10.1)."""
    mean, spread = L.trimmed(TM_VALUES)
    assert mean == 49.5 and abs(spread - 25.979158) < 1e-6, (mean, spread)


TM_CASES = [("default", {}), ("asymmetric_low", {"limits": (0.1, 0.0)}), ("asymmetric_high", {"limits": (0.0, 0.2)}),
            ("custom", {"limits": (0.2, 0.2)}), ("sigma_2", {"sigma": 2})]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,options", TM_CASES, ids=[c[0] for c in TM_CASES])
def test_t8_sigma_tm_follows_scipy(name, options, kind):
    """T8, 6.7: sigmaTM is mean +- sigma x spread with SciPy's trimmed_mean and trimmed_std of the finite values,
    with the control's limits (default (0.05, 0.05)) and sigma (default 4). Today it fails on every column: pandas has
    no `trimmed_mean`."""
    limits, sigma = options.get("limits", L.LIMITS), options.get("sigma", L.SIGMA)
    page = _build(_one(TM_VALUES), [_widget(kind, V, type="sigmaTM", **options)])
    mean, spread = L.trimmed(TM_VALUES, limits)
    start, end = mean - sigma * spread, mean + sigma * spread
    bad = _limits_problems(_shown(page, V, kind), kind, start, end, (end - start) / L.BINS, False)
    assert not bad, f"{kind}, sigmaTM {options}: " + "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t8_sigma_tm_small_and_empty_trimmed_samples(kind):
    """T8, 6.7: a trimmed sample of one value ([1, 2, 3] with limits (0.4, 0.4): mean 2, spread 0) falls under the
    constant column: [1.5, 2.5]. An empty trimmed sample (limits (0.5, 0.5), SciPy returns a masked value) gives
    valid limits or a named refusal, never NaN."""
    mean, spread = L.trimmed([1.0, 2.0, 3.0], (0.4, 0.4))
    assert (mean, spread) == (2.0, 0.0), (mean, spread)
    page = _build(_one([1.0, 2.0, 3.0]), [_widget(kind, V, type="sigmaTM", limits=(0.4, 0.4))])
    got = _shown(page, V, kind)
    bad = (L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
           or L.padding_problems(2.0, got["start"], got["end"]))
    assert not bad, f"{kind}, sigmaTM on [1, 2, 3], limits (0.4, 0.4): " + "; ".join(bad)
    assert math.isnan(L.trimmed(np.arange(100.0), (0.5, 0.5))[0])
    try:
        page = _raw_build(_one(np.arange(100.0)), [_widget(kind, V, type="sigmaTM", limits=(0.5, 0.5))])
    except ValueError as e:
        assert any(f in str(e) for f in _named(V)), f"the refusal does not name the control {V!r}: {e}"
        return
    except Exception as e:                                       # noqa: BLE001
        raise AssertionError(f"{kind}, empty trimmed sample: a {type(e).__name__} instead of valid limits or a "
                             f"named refusal: {e}") from None
    got = _shown(page, V, kind)
    bad = L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
    assert not bad, f"{kind}, sigmaTM on 0..99, limits (0.5, 0.5) (empty trimmed sample): " + "; ".join(bad)


# ================================================================== T13: errors at page build
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t13_an_unknown_local_missing_value_is_refused_by_name(kind):
    """T13, 6.4: `missing` accepts "include", "reject" and "only"; any other value stops the page build with an
    error naming the control, the value and the accepted values."""
    _refused(lambda: _raw_build(_table(), [_widget(kind, "b", missing="drop")]),
             [_named("b"), _named("drop"), "include", "reject", "only"], f"{kind} on b, missing='drop'")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("value", ["only", "yes"])
def test_t13_an_invalid_page_value_is_refused_by_name(value):
    """T13, 6.4: the page-wide `missing` accepts "include" and "reject"; anything else (also "only") is refused,
    naming the value and the accepted values."""
    _refused(lambda: _raw_build(_table(), [_widget("range", "b")], missing=value), [_named(value), "include", "reject"],
             f"page-wide missing={value!r}")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t13_outside_must_be_true_or_false(kind):
    """T13, 6.4: `outside` is validated as on the filter model: a value that is not True or False is refused,
    naming the control and the option."""
    _refused(lambda: _raw_build(_table(), [_widget(kind, "b", outside="yes")]), [_named("b"), "outside"], f"{kind}, outside='yes'")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("column", ["x", "i"], ids=["x_finite_float", "i_integer"])
def test_t13_only_on_a_column_proven_without_missing_values_is_refused(column, kind):
    """T13, 6.4: missing="only" on a column that Python proves has no missing value would keep no row: refused,
    naming the control and the value."""
    _refused(lambda: _raw_build(_table(), [_widget(kind, column, missing="only")]), [_named(column), _named("only")],
             f"{kind} on {column}, missing='only'")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("option", [{"missing": "reject"}, {"outside": True}], ids=["missing", "outside"])
@pytest.mark.parametrize("kind", ["range", "slider"])
def test_t13_missing_or_outside_on_a_parameter_control_is_refused(kind, option):
    """T13, 6.4: a control of a parameter selects no rows; `missing` or `outside` on it is refused, naming the
    control and the option."""
    parameters = [{"name": "p", "value": [0.2, 0.8] if kind == "range" else 0.5, "range": [0, 1]}]
    word = next(iter(option))
    _refused(lambda: _raw_build(_table(), [[kind, ["p"], option]], parameters=parameters), [_named("p"), word],
             f"{kind} on the parameter p, {option}")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t13_missing_on_the_text_query_is_refused():
    """T13, 6.4: the text query has no missing-value setting; `missing` on it is refused, naming it."""
    _refused(lambda: _raw_build(_table(), [["textQuery", {"name": "tq", "value": "return true", "missing": "reject"}]]),
             [_named("tq"), "missing"], "textQuery with missing='reject'")


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t13_missing_on_a_bitmask_control_is_refused():
    """T13, 6.4: `multiSelectBitmask` has no missing-value setting; `missing` on it is refused, naming it."""
    mapping = {"a": 1, "b": 2}
    _refused(lambda: _raw_build(_table(), [["multiSelectBitmask", ["flags"],
                                        {"mapping": mapping, "how": "any", "title": "flags", "missing": "reject"}]]),
             [_named("flags"), "missing"], "multiSelectBitmask with missing='reject'")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t13_a_non_numeric_range_column_is_refused_by_name(kind):
    """T13, 6.5: the range rule is written for numeric columns; a text column under a range control is refused at
    page build, naming the control."""
    _refused(lambda: _raw_build(_table(), [_widget(kind, "particle")]), [_named("particle")], f"{kind} on the text column particle")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("value", ["include", "reject"])
def test_t13_a_page_value_is_accepted_on_a_page_without_controls(value):
    """T13, 6.4: a valid page-wide value is accepted even on a page without controls (holds today)."""
    _build(_table(), [], missing=value)


# ================================================================== T4, T5: the page-wide default and the local one
PAGE = [("range", "b"), ("slider", "c"), ("spinnerRange", "d")]


def _page_controls(local: dict | None = None):
    local = local or {}
    return [_widget(kind, col, **local.get(col, {})) for kind, col in PAGE]


T4_CASES = [
    ("page_reject_local_include", {"missing": "reject"}, {"b": {"missing": "include"}}, {"b": "+∅", "c": "−∅", "d": "−∅"}),
    ("page_default_local_reject", {}, {"b": {"missing": "reject"}}, {"b": "−∅", "c": "+∅", "d": "+∅"}),
    ("page_include_local_reject", {"missing": "include"}, {"c": {"missing": "reject"}}, {"b": "+∅", "c": "−∅", "d": "+∅"}),
    ("page_reject_local_only", {"missing": "reject"}, {"d": {"missing": "only"}}, {"b": "−∅", "c": "−∅", "d": "∅"}),
    ("page_reject_local_outside", {"missing": "reject"}, {"b": {"outside": True}}, {"b": "¬−∅", "c": "−∅", "d": "−∅"}),
]
T5_CASES = [("page_reject_everywhere", {"missing": "reject"}, {}, {"b": "−∅", "c": "−∅", "d": "−∅"}),
            ("page_default_include", {}, {}, {"b": "+∅", "c": "+∅", "d": "+∅"})]


def _check_properties(page, want: dict) -> list:
    bad = []
    for col, label in want.items():
        s = _state_of(_filter(page, col))
        if s["missing"] is None:
            return [NO_PROPERTY]
        missing, outside = O.PROPERTIES[TO_ORACLE[label]]
        if (s["missing"], bool(s["outside"])) != (missing, outside) or not s["active"]:
            bad.append(f"{col}: missing={s['missing']!r}, outside={s['outside']!r}, active={s['active']}; "
                       f"expected {label} (missing={missing!r}, outside={outside})")
    return bad


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,page_options,local,want", T4_CASES + T5_CASES,
                         ids=[c[0] for c in T4_CASES + T5_CASES])
def test_t4_t5_the_local_setting_wins_over_the_page_default(name, page_options, local, want):
    """T4, T5, 6.4: the page-wide `missing` ("include" if not given) applies to every range control; a control's own
    `missing` wins over it, both ways; `outside` combines with either."""
    page = _build(_table(), _page_controls(local), **page_options)
    bad = _check_properties(page, want)
    assert not bad, f"{name}: " + "; ".join(bad)


# ================================================================== T9: start state, popup items (Python)
PRECEDENCE = [
    ("none", {}, "+∅", ("include", False), True),
    ("reject", {"missing": "reject"}, "−∅", ("reject", False), True),
    ("outside", {"outside": True}, "¬+∅", ("include", True), True),
    ("outside_reject", {"outside": True, "missing": "reject"}, "¬−∅", ("reject", True), True),
    ("only", {"missing": "only"}, "∅", ("only", None), True),
    ("only_wins_over_outside", {"missing": "only", "outside": True}, "∅", ("only", None), True),
    ("toggleable", {"toggleable": True}, "off", ("include", False), False),
    ("toggleable_false_counts_too", {"toggleable": False}, "off", ("include", False), False),
    ("toggleable_wins_over_all", {"toggleable": True, "missing": "only", "outside": True}, "off", ("only", None), False),
    ("toggleable_keeps_reject_outside", {"toggleable": True, "missing": "reject", "outside": True}, "off",
     ("reject", True), False),
]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,options,label,props,active", PRECEDENCE, ids=[p[0] for p in PRECEDENCE])
def test_t9_the_start_state_follows_the_precedence(name, options, label, props, active, kind):
    """T9, 6.4: the start state: `toggleable` (starts off) first, then missing="only", then `outside`, then
    `missing`. The popup's label shows it; the filter holds the state it returns to when switched on."""
    page = _build(_table(), [_widget(kind, "b", **options)])
    s = _state_of(_filter(page, "b"))
    if s["missing"] is None:
        raise AssertionError(f"{kind}, {options}: " + NO_PROPERTY)
    bad = []
    if s["active"] != active:
        bad.append(f"the filter is {'on' if s['active'] else 'off'}, expected {'on' if active else 'off'}")
    if s["missing"] != props[0] or (props[1] is not None and bool(s["outside"]) != props[1]):
        bad.append(f"missing={s['missing']!r}, outside={s['outside']!r}; expected missing={props[0]!r}"
                   + (f", outside={props[1]}" if props[1] is not None else ""))
    p = _popup(page)
    if p.label != label:
        bad.append(f"the popup shows {p.label!r}, expected {label!r}")
    assert not bad, f"{kind} on b, {options}: " + "; ".join(bad)


PROVEN = [("none", {}, "on"), ("reject", {"missing": "reject"}, "on"), ("outside", {"outside": True}, "¬"),
          ("toggleable", {"toggleable": True}, "off")]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,options,label", PROVEN, ids=[p[0] for p in PROVEN])
def test_t9_the_start_state_on_a_column_without_missing_values(name, options, label, kind):
    """T9, 6.1 (P-D2 a): on a column Python proves has no missing value the popup has three states, off, on and ¬;
    the start state follows the same precedence."""
    page = _build(_table(), [_widget(kind, "x", **options)])
    p = _popup(page)
    assert p.label == label, f"{kind} on x, {options}: the popup shows {p.label!r}, expected {label!r}"


COLUMN_KINDS = [("b_nan", "b", {}, (), SIX), ("c_plus_inf", "c", {}, (), SIX), ("x_finite", "x", {}, (), THREE),
                ("i_integer", "i", {}, (), THREE),
                ("x_lossy_compressed", "x", {"arrayCompression": [("^x$", [("relative", 8), "code", "zip"])]}, (), SIX),
                ("alias_in_the_browser", "al", {}, ({"name": "al", "variables": ["x"], "func": "return 2 * x"},), SIX)]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,column,page_options,aliases,items", COLUMN_KINDS, ids=[c[0] for c in COLUMN_KINDS])
def test_t9_the_popup_items_follow_what_the_column_can_contain(name, column, page_options, aliases, items, kind):
    """T9, 6.1 (P-D2 a): a column Python proves has no missing value shows three items (off, on, ¬); every other
    column shows six: one with missing values, and one that could get them (lossy compression, an alias computed in
    the browser), even if it has none now. The texts are those of 6.1."""
    page = _build(_table(), [_widget(kind, column)], aliases=aliases, **page_options)
    menu = _popup(page).menu
    values = [m[1] if isinstance(m, (tuple, list)) else m for m in menu]
    assert values == items, f"{kind} on {column}: the menu {values}, expected {items}"
    if items == SIX:
        texts = [m[0] for m in menu]
        assert texts == [TEXTS[v] for v in SIX], f"{kind} on {column}: the texts {texts}, expected those of 6.1"


# ================================================================== T12: an alias computed in the browser (Python)
ALIAS = {"name": "al", "variables": ["x"], "func": "return x == 3 ? NaN : 10 * x"}


def _alias_table():
    return pd.DataFrame({"x": [1.0, 2.0, 3.0]})


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", ["sigma", "sigmaMed", "sigmaTM"])
def test_t12_sigma_types_on_an_alias_are_refused_at_page_build(type_, kind):
    """T12, 6.7 (C31, N41): sigma, sigmaMed and sigmaTM need statistics only Python computes; on a column computed in
    the browser they are refused at page build, naming the control and the type - never a page that starts with a
    dummy cut."""
    _refused(lambda: _raw_build(_alias_table(), [_widget(kind, "al", type=type_)], aliases=[ALIAS]), [_named("al"), _named(type_)],
             f"{kind} on the alias al, type {type_}")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", ["range", "slider"])
def test_t12_explicit_limits_on_an_alias_build(kind):
    """T12, 6.7: with explicit limits a control on an alias builds (also with a sigma type named), and its cut is
    the given one (holds today). The spinner pair does not use written limits (the Architect's decision of
    2026-12-13)."""
    page = _build(_alias_table(), [[kind, ["al", 12.0, 18.0, 1.0], {"type": "sigma"}]], aliases=[ALIAS])
    lo, hi = _filter(page, "al").range
    if kind == "slider":
        assert 12.0 <= lo <= hi <= 18.0, (lo, hi)
    else:
        assert (lo, hi) == (12.0, 18.0), (lo, hi)


# ================================================================== T17: toggleable, the old button, layout names
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [True, False], ids=["toggleable_true", "toggleable_false"])
def test_t17_toggleable_starts_the_control_off_and_the_old_button_is_gone(value, kind):
    """T17, 6.2: `toggleable` keeps its meaning - its presence counts, so {'toggleable': False} too - and now only
    sets that the control starts off: the filter is off, the slider or spinners cannot be edited, the popup shows
    "off". The old 70 px "disable" button is replaced by the popup."""
    page = _build(_table(), [_widget(kind, "b", toggleable=value)])
    got = _shown(page, "b", kind)
    assert not got["filter"]["active"], f"{kind}, toggleable={value}: the filter is on (holds today)"
    assert got["disabled"], f"{kind}, toggleable={value}: the control can be edited while off (holds today)"
    old = [t for t in _models(page, "Toggle") if t.label == "disable"]
    assert not old, f"{kind}, toggleable={value}: the old 70 px 'disable' button is still there (6.2: the popup " \
                    f"replaces it)"
    assert _popup(page).label == "off", f"{kind}, toggleable={value}: the popup does not show 'off'"


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t17_a_named_control_keeps_its_layout_name(kind):
    """T17, 6.2: custom layout names of controls are kept: a control named 'ctl_b' placed by that name in the
    widget layout is on the page, with its filter (holds today)."""
    page = _build(_table(), [_widget(kind, "b", name="ctl_b")], layout=[["ctl_b"]])
    assert "ctl_b" in page.plotDict, sorted(page.plotDict)[:10]
    _filter(page, "b")


# ================================================================== the Node tests: pages opened in the harness
def _node_page(node_session, tmp_path, tag, page):
    from bokeh.document import Document
    doc = Document()
    doc.add_root(page.pAll)
    out = tmp_path / f"p54_controls_{tag}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    report = ScenarioResult(id=f"phase5_4/controls/{tag} [node]", outdir=str(tmp_path))
    p = node_session.new_page(report)
    p.goto(out)
    p.wait_for_function(p.load_condition)
    return p, report


def _eval(p, report, js, arg=None):
    got = p.evaluate(js, arg)
    assert not report.page_errors, report.page_errors
    return got


# The JavaScript helpers of every Node test of this file.
HELPERS = r"""
  const models = window.__riH.models();
  const str = x => x === Infinity ? 'inf' : x === -Infinity ? '-inf' : (x !== x ? 'nan' : x);
  const num = x => x === 'inf' ? Infinity : x === '-inf' ? -Infinity : x === 'nan' ? NaN : x;
  const filterOf = field => {
    const fs = models.filter(m => m.type === 'RangeFilter' && m.field === field);
    if (fs.length !== 1) throw Error(fs.length + ' range filters on ' + field);
    return fs[0];
  };
  const bits = f => {
    const b = f.as_bits(null), n = f.source.get_length(), out = [];
    if (b == null) return null;
    for (let i = 0; i < n; i++) if ((b[i >> 5] >>> (i & 31)) & 1) out.push(i);
    return out;
  };
  const props = f => ({range: Array.from(f.range).map(str), active: f.active,
                       missing: 'missing' in f.properties ? f.missing : null,
                       outside: 'outside' in f.properties ? f.outside : null});
  const column = f => Array.from(f.source.get_column(f.field)).map(str);
  const popup = () => {
    // a Bokeh Dropdown or a subclass of it: the models that have both properties of a Dropdown
    const ds = models.filter(m => m.properties && 'menu' in m.properties && 'split' in m.properties);
    if (ds.length !== 1) throw Error('NO_POPUP ' + ds.length + ' popup buttons');
    return ds[0];
  };
  const spinner = title => {
    const s = models.filter(m => m.type === 'Spinner' && m.title === title);
    if (s.length !== 1) throw Error(s.length + ' spinners ' + title);
    return s[0];
  };
  // run an action and wait for every CustomJS it starts (they run asynchronously)
  const settle = async (cbs, act) => {
    const pending = [], methods = [];
    for (const cb of cbs) {
      const original = cb.execute;
      methods.push([cb, original]);
      cb.execute = function (...a) { const r = Promise.resolve(original.apply(this, a)); pending.push(r); return r };
    }
    try {
      act();
      const done = await Promise.allSettled(pending);
      const bad = done.filter(x => x.status === 'rejected');
      if (bad.length) throw Error('a callback failed: ' + String(bad[0].reason));
      await new Promise(r => setTimeout(r, 0));
    } finally { for (const [cb, original] of methods) cb.execute = original }
  };
  const choose = async (d, value) => {
    const cbs = (d.js_event_callbacks || {})['menu_item_click'] || [];
    if (!cbs.length) throw Error('NO_POPUP the popup has no menu_item_click callback');
    const {MenuItemClick} = Bokeh.require('core/bokeh_events');
    await settle(cbs, () => d.trigger_event(new MenuItemClick(value)));
  };
  const type = async (w, value) => {
    const cbs = (w.js_property_callbacks || {})['change:value'] || [];
    await settle(cbs, () => { w.value = value });
  };
"""


def _wrap(body: str) -> str:
    return "async (arg) => {" + HELPERS + "\ntry {\n" + body + "\n} catch (e) { return {error: String(e && e.message || e)} }\n}"


def _raise_on_error(got, what: str) -> None:
    if isinstance(got, dict) and "error" in got:
        e = got["error"]
        raise AssertionError(f"{what}: " + (NO_POPUP + ": " + e if e.startswith("NO_POPUP") else e))


def _rows(values, lo, hi, label) -> list:
    v = [np.nan if s == "nan" else np.inf if s == "inf" else -np.inf if s == "-inf" else float(s) for s in values]
    lo = -np.inf if lo == "-inf" else np.inf if lo == "inf" else float(lo)
    hi = -np.inf if hi == "-inf" else np.inf if hi == "inf" else float(hi)
    return O.rows(np.asarray(v), lo, hi, TO_ORACLE[label])


ROWS_JS = _wrap(r"""
  const out = {};
  for (const field of arg.fields) { const f = filterOf(field); out[field] = {props: props(f), rows: bits(f), column: column(f)} }
  return out""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,page_options,local,want", T4_CASES + T5_CASES,
                         ids=[c[0] for c in T4_CASES + T5_CASES])
def test_t4_t5_every_control_keeps_numpys_rows_on_the_page(node_session, tmp_path, name, page_options, local, want):
    """T4, T5 in Node: on the built page, each control's filter keeps numpy's rows for its state (the page-wide or
    the local `missing`, and `outside`), at the range the page set."""
    p, report = _node_page(node_session, tmp_path, f"t4_{name}", _build(_table(), _page_controls(local),
                                                                         **page_options))
    got = _eval(p, report, ROWS_JS, {"fields": list(want)})
    _raise_on_error(got, name)
    bad = []
    for col, label in want.items():
        g = got[col]
        if g["props"]["missing"] is None:
            raise AssertionError(f"{name}: " + NO_PROPERTY)
        expect = _rows(g["column"], *g["props"]["range"], label)
        if g["rows"] != expect:
            bad.append(f"{col} ({label}): {len(g['rows'] or [])} rows, numpy {len(expect)}")
    assert not bad, f"{name}: " + "; ".join(bad)


CHOICES_JS = _wrap(r"""
  const d = popup(), f = filterOf(arg.field), out = {menu_before: d.menu.map(m => m[1]), steps: [], column: column(f)};
  const w = models.filter(m => (m.type === 'RangeSlider' || m.type === 'Slider') && m.name === arg.field)[0];
  for (const value of arg.sequence) {
    let emitted = 0, at = [];
    const slot = () => { emitted++; at.push(bits(f)) };
    f.change.connect(slot);
    await choose(d, value);
    f.change.disconnect(slot);
    out.steps.push({value, label: d.label, props: props(f), rows: bits(f), emitted, at, disabled: w ? w.disabled : null});
  }
  // the menu stays while the data changes (P-D2 a): the column's missing values replaced by finite ones
  const src = f.source, col = Array.from(src.get_column(arg.field)).map(x => (x - x) !== 0 ? 0.5 : x);
  src.data = {...src.data, [arg.field]: col};
  out.menu_after = d.menu.map(m => m[1]);
  return out""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", ["range", "slider"])
def test_t9_t17_each_popup_choice_sets_the_state_with_one_signal(node_session, tmp_path, kind):
    """T9, T17 in Node: on a page with one control on b (10% NaN), each popup choice sets the label, the filter's
    state and numpy's rows, with exactly one change signal of the filter, at which the rows are already the final
    ones. "off" switches the filter off and the slider cannot be edited; switching on again keeps the range. The menu
    does not change when the column's missing values are replaced by finite ones (P-D2 a)."""
    page = _build(_table(), [[kind, ["b", 0.2, 0.6, 0.01]]])
    p, report = _node_page(node_session, tmp_path, f"t9_choices_{kind}", page)
    sequence = ["−∅", "¬+∅", "off", "¬−∅", "∅", "off", "+∅"]
    got = _eval(p, report, CHOICES_JS, {"field": "b", "sequence": sequence})
    _raise_on_error(got, f"{kind} on b")
    bad = []
    for st in got["steps"]:
        v, pr = st["value"], st["props"]
        if pr["missing"] is None:
            raise AssertionError(f"{kind} on b: " + NO_PROPERTY)
        if st["label"] != v:
            bad.append(f"{v}: the popup shows {st['label']!r}")
        if st["emitted"] != 1:
            bad.append(f"{v}: {st['emitted']} change signals, exactly one expected")
        if v == "off":
            if pr["active"]:
                bad.append("off: the filter is still on")
            if st["disabled"] is False:
                bad.append("off: the slider can still be edited")
            continue
        if not pr["active"]:
            bad.append(f"{v}: the filter is off")
        if st["disabled"]:
            bad.append(f"{v}: the slider cannot be edited")
        expect = _rows(got["column"], *pr["range"], v)
        if st["rows"] != expect:
            bad.append(f"{v}: {len(st['rows'] or [])} rows, numpy {len(expect)}")
        if any(a != expect for a in st["at"]):
            bad.append(f"{v}: other rows at the change signal (an intermediate state)")
    ranges = {tuple(st["props"]["range"]) for st in got["steps"]}
    if len(ranges) != 1:
        bad.append(f"the range changed across the choices (off must keep it): {sorted(ranges)}")
    if got["menu_after"] != got["menu_before"]:
        bad.append(f"the menu changed with the data: {got['menu_before']} -> {got['menu_after']}")
    assert not bad, f"{kind} on b: " + "; ".join(bad)


# ------------------------------------------------------------------ T10: live edits of the spinner pair
SPINNER_JS = _wrap(r"""
  const f = filterOf(arg.field), lo = spinner('min(' + arg.field + ')'), hi = spinner('max(' + arg.field + ')');
  const look = () => ({lo: str(lo.value), hi: str(hi.value), step_lo: str(lo.step), step_hi: str(hi.step),
                       problem: [lo, hi].map(s => (s.css_classes || []).includes('ri-problem')),
                       props: props(f), rows: bits(f)});
  const out = {start: look(), steps: []};
  for (const e of arg.edits) {
    await type(e.which === 'min' ? lo : hi, num(e.value));
    out.steps.push({edit: e, ...look()});
  }
  out.column = column(f);
  return out""")

SPINNER_EDITS = [
    ("equal_ends", [{"which": "min", "value": 0.5}, {"which": "max", "value": 0.5}],
     [("normal", 0.5, None), ("equal", 0.5, 0.5)]),
    ("min_above_max_and_back", [{"which": "min", "value": 1.5}, {"which": "max", "value": 2.0}],
     [("crossed", None, None), ("normal", 1.5, 2.0)]),
    ("max_below_min_and_back", [{"which": "max", "value": 0.0}, {"which": "max", "value": 0.7}],
     [("crossed", None, None), ("normal", None, 0.7)]),
    ("non_finite_typed_values", [{"which": "min", "value": "nan"}, {"which": "max", "value": "inf"},
                                 {"which": "min", "value": "-inf"}],
     [("refused", None, None), ("refused", None, None), ("refused", None, None)]),
]


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,edits,expect", SPINNER_EDITS, ids=[s[0] for s in SPINNER_EDITS])
def test_t10_live_edits_of_the_spinner_pair(node_session, tmp_path, name, edits, expect):
    """T10, 6.5, 6.7 (P-D1 a) in Node: typed edits of the spinner pair on b (10% NaN), default state +∅.
    - equal ends (low = high): an equality cut; both spinners keep their last positive step (today it becomes 0);
    - crossed ends, in both orientations: the ends are not swapped, inside keeps no finite row (so +∅ keeps only the
      missing rows), the steps stay positive, both spinners show the problem colour `ri-problem`; uncrossed again,
      the normal rule and no problem colour;
    - a typed value that is not a finite number (NaN, +inf, -inf) is not accepted: the spinner keeps its previous
      value and the filter its range.
    The rows are numpy's for the filter's range after each edit."""
    p, report = _node_page(node_session, tmp_path, f"t10_{name}", _build(_table(), [_widget("spinnerRange", "b")]))
    got = _eval(p, report, SPINNER_JS, {"field": "b", "edits": edits})
    _raise_on_error(got, name)
    if got["start"]["props"]["missing"] is None:
        raise AssertionError(f"{name}: " + NO_PROPERTY)
    bad, before = [], got["start"]
    col = got["column"]
    for st, (what, lo_want, hi_want) in zip(got["steps"], expect):
        e = f"{st['edit']['which']} := {st['edit']['value']}"
        lo, hi = st["props"]["range"]
        steps = (float(st["step_lo"]), float(st["step_hi"]))
        if not all(s > 0 for s in steps):
            bad.append(f"{e}: steps {steps}, positive expected (the last positive step is kept)")
        if what == "refused":
            if (st["lo"], st["hi"]) != (before["lo"], before["hi"]) or st["props"]["range"] != before["props"]["range"]:
                bad.append(f"{e}: accepted ({st['lo']}, {st['hi']}), filter [{lo}, {hi}]; the previous value "
                           f"({before['lo']}, {before['hi']}) expected")
        elif what == "crossed":
            if not float(lo) > float(hi):
                bad.append(f"{e}: the filter range [{lo}, {hi}] is not crossed (the ends must not be swapped)")
            if not all(st["problem"]):
                bad.append(f"{e}: no problem colour ri-problem on the spinners")
        else:
            if lo_want is not None and float(lo) != lo_want or hi_want is not None and float(hi) != hi_want:
                bad.append(f"{e}: the filter range [{lo}, {hi}], expected [{lo_want}, {hi_want}]")
            if any(st["problem"]):
                bad.append(f"{e}: the problem colour stays on normal ends")
        expect_rows = _rows(col, lo, hi, "+∅")
        if st["rows"] != expect_rows:
            bad.append(f"{e}: {len(st['rows'] or [])} rows, numpy {len(expect_rows)}")
        before = st
    assert not bad, f"{name}: " + "; ".join(bad)


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t10_a_zero_step_never_switches_the_filter_or_remove_missing_off(node_session, tmp_path):
    """T10, 6.7 in Node: the spinner pair on k (constant 3.0 with 10% NaN) with missing="reject": the step of the
    constant column is never 0, the filter stays on, and the rows kept are exactly the finite ones (today the filter
    starts off and keeps every row)."""
    page = _build(_table(), [_widget("spinnerRange", "k", missing="reject")])
    p, report = _node_page(node_session, tmp_path, "t10_zero_step", page)
    got = _eval(p, report, SPINNER_JS, {"field": "k", "edits": []})
    _raise_on_error(got, "k")
    st = got["start"]
    assert st["props"]["active"], "the spinner pair on a constant column switched its filter off"
    if st["props"]["missing"] is None:
        raise AssertionError(NO_PROPERTY)
    assert float(st["step_lo"]) > 0 and float(st["step_hi"]) > 0, (st["step_lo"], st["step_hi"])
    expect = _rows(got["column"], *st["props"]["range"], "−∅")
    assert st["rows"] == expect, f"{len(st['rows'] or [])} rows, numpy {len(expect)} (the finite rows)"


# ------------------------------------------------------------------ T12: the alias [10, 20, NaN] in Node
ALIAS_JS = _wrap(r"""
  const f = filterOf(arg.field);
  const ws = models.filter(m => ['RangeSlider', 'Slider'].includes(m.type) && m.name === arg.field);
  const sp = models.filter(m => m.type === 'Spinner' && (m.title === 'min(' + arg.field + ')' || m.title === 'max(' + arg.field + ')'));
  const hist = models.filter(m => m.name === 'hx')[0];
  const look = () => ({props: props(f), rows: bits(f), column: column(f),
                       widget: ws.length ? {start: str(ws[0].start), end: str(ws[0].end), step: str(ws[0].step),
                                            value: Array.isArray(ws[0].value) ? Array.from(ws[0].value).map(str) : str(ws[0].value)} : null,
                       spinners: sp.map(s => str(s.value)),
                       hist: Array.from(hist.get_column('bin_count'))});
  const out = {load: look()};
  if (arg.revise) {
    const srcs = models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data && !('al' in m.data));
    const src = srcs[0];
    await settle([], () => { src.data = {...src.data, x: [2, 4, 3]} });
    out.revised = look();
  }
  return out""")

ALIAS_PAGES = [
    ("range_auto", ["range", ["al"]], True),
    ("slider_auto", ["slider", ["al"]], True),
    ("spinner_pair_auto", ["spinnerRange", ["al"]], False),
    ("explicit_cut_12_18", ["range", ["al", 12.0, 18.0, 1.0]], True),
    ("known_column_x", ["range", ["x"]], False),
]
ALIAS_HIST = [{"name": "hx", "variables": ["x"], "nbins": 3, "range": [0.5, 3.5]}]
ALIAS_FIGURE = [[["bin_center"], ["bin_count"], {"source": "hx"}]]


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,widget,revise", ALIAS_PAGES, ids=[a[0] for a in ALIAS_PAGES])
def test_t12_a_control_on_an_alias_never_cuts_by_a_neutral_interval(node_session, tmp_path, name, widget, revise):
    """T12, 6.7 (C31, N42) in Node: x = [1, 2, 3] and the alias al = [10, 20, NaN], computed in the browser; one
    control per page and an unrelated histogram of x (3 bins on [0.5, 3.5]).
    - the range slider at its automatic limits keeps all three rows (open range, +∅);
    - the single slider starts at the true limits 10 to 20 (value 15, step 10/30), the spinner pair at 10 and 20
      (all three rows kept);
    - an explicit cut [12, 18] stays as given (+∅ keeps the NaN row only);
    - the histogram of x counts exactly the rows of the expected selection;
    - after a revision (x := [2, 4, 3], so al = [20, 40, NaN]) the single slider's display follows (20 to 40) and
      no cut moves;
    - the range on x, whose limits Python knows, behaves as today (positive control)."""
    field = widget[1][0]
    page = _build(_alias_table(), [widget], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=[ALIAS])
    p, report = _node_page(node_session, tmp_path, f"t12_{name}", page)
    got = _eval(p, report, ALIAS_JS, {"field": field, "revise": revise})
    _raise_on_error(got, name)
    ld = got["load"]
    bad = []
    lo, hi = ld["props"]["range"]
    if name == "slider_auto":
        w = ld["widget"]
        if (w["start"], w["end"]) != (10, 20):
            bad.append(f"the slider starts at [{w['start']}, {w['end']}], expected the true limits [10, 20]")
        step = 10 / 30
        if not (_close(float(lo), 15 - step / 2) and _close(float(hi), 15 + step / 2)):
            bad.append(f"the slider's cut [{lo}, {hi}], expected 15 +- half a step {step}")
    if name == "spinner_pair_auto" and ld["spinners"] != [10, 20]:
        bad.append(f"the spinners start at {ld['spinners']}, expected the true limits [10, 20]")
    if name == "explicit_cut_12_18" and (lo, hi) != (12, 18):
        bad.append(f"the explicit cut became [{lo}, {hi}]")
    if name in ("range_auto", "known_column_x") and (lo, hi) != ("-inf", "inf"):
        bad.append(f"the automatic range is [{lo}, {hi}], not open")
    if field == "al" and ld["column"] != [10, 20, "nan"]:
        bad.append(f"non-vacuity: the alias is {ld['column']}")
    expect = _rows(ld["column"], lo, hi, "+∅")
    if ld["rows"] != expect:
        bad.append(f"{len(ld['rows'] or [])} rows kept {ld['rows']}, expected {expect}")
    counts = np.histogram(np.array([1.0, 2.0, 3.0])[expect], bins=3, range=(0.5, 3.5))[0].tolist()
    if ld["hist"] != counts:
        bad.append(f"the histogram of x counts {ld['hist']}, the expected selection gives {counts}")
    if revise:
        rv = got["revised"]
        if rv["props"]["range"] != ld["props"]["range"]:
            bad.append(f"after the revision the cut moved: {ld['props']['range']} -> {rv['props']['range']}")
        if name == "slider_auto" and (rv["widget"]["start"], rv["widget"]["end"]) != (20, 40):
            bad.append(f"after the revision the slider shows [{rv['widget']['start']}, {rv['widget']['end']}], "
                       f"expected [20, 40]")
        if name == "range_auto" and rv["rows"] != [0, 1, 2]:
            bad.append(f"after the revision the open range keeps {rv['rows']}, expected all three rows")
    assert not bad, f"{name}: " + "; ".join(bad)
