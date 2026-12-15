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
    """Equal to 12 significant digits; no absolute tolerance, so 0 is not close to 5e-324 (review C10)."""
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)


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
    distinct start and end, a positive step (both spinners' steps for the pair), editing disabled, and the filter stays
    on (a zero step never switches it off); the filter's cut keeps the value v. At the largest and the most negative
    double a named refusal, or the neutral display 0 to 1 with a cut that keeps v, are accepted too (review C10)."""
    values = DEGENERATE[case]
    extreme = case in ("constant_largest_double", "constant_most_negative_double")
    if extreme:
        try:
            page = _raw_build(_one(values), [_widget(kind, V, type=type_)])
        except ValueError as e:
            assert any(f in str(e) for f in _named(V)), f"{kind}, {case}: the refusal does not name {V!r}: {e}"
            return
    else:
        page = _build(_one(values), [_widget(kind, V, type=type_)])
    got = _shown(page, V, kind)
    bad = L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
    if kind == "spinnerRange":
        bad += [f"max spinner: {b}" for b in L.valid(got["start"], got["end"], got["step_max"], spinner=True)]
    fin = L.finite(values)
    if not bad:
        if fin.size == 0 or (extreme and (got["start"], got["end"]) == (0, 1)):
            if (got["start"], got["end"]) != (0, 1):
                bad.append(f"[{got['start']!r}, {got['end']!r}], expected the neutral display [0, 1]")
            if fin.size:
                lo, hi = got["filter"]["range"]
                if not lo <= float(fin[0]) <= hi:
                    bad.append(f"the neutral display cuts the value: the filter's cut [{lo!r}, {hi!r}]")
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
    """T8, 6.7: adjacent subnormal values (a span too small to divide into 30 bins: the true ends with the smallest
    positive step that keeps the span, or a padding of a few float spacings - both accepted, review C10), same-sign
    extreme spans (the midpoint start/2 + end/2 stays finite where
    (start + end)/2 overflows), and finite negative and zero ends keep their true start and end, with a valid step."""
    values, types = SPANS[case]
    bad = []
    for type_ in types:
        page = _build(_one(values), [_widget(kind, V, type=type_)])
        got = _shown(page, V, kind)
        fin = L.finite(values)
        problems = L.valid(got["start"], got["end"], got["step"], spinner=kind == "spinnerRange")
        if kind == "spinnerRange":
            problems += [f"max spinner: {b}" for b in L.valid(got["start"], got["end"], got["step_max"], spinner=True)]
        if not problems:
            problems += L.span_problems(fin.min(), fin.max(), got["start"], got["end"])
        lo, hi = got["filter"]["range"]
        if not problems and kind != "slider" and not (lo <= fin.min() and hi >= fin.max()):
            problems.append(f"the filter's cut [{lo!r}, {hi!r}] does not keep every finite value")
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


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("bins", [np.int64(7), 7.0], ids=["numpy_int64", "float_7.0"])
def test_t8_integer_like_bins_are_accepted(bins):
    """T8, 6.7 (review C10): bins given as numpy's int64 or as an integer-valued float are a valid number of bins."""
    df = _table()
    page = _build(df, [_widget("range", "b", type="minmax", bins=bins)])
    start, end, step = L.expected(df["b"], "minmax", bins=7)
    bad = _limits_problems(_shown(page, "b", "range"), "range", start, end, step, True)
    assert not bad, f"bins {bins!r}: " + "; ".join(bad)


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
    lo, hi = got["filter"]["range"]
    if got["filter"]["active"] and not (lo <= 0.0 and hi >= 99.0):
        bad.append(f"the filter cuts [{lo!r}, {hi!r}]: without a trimmed sample there is no centre, so the control "
                   f"must not cut (review C10: a valid display alone is not enough)")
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
@pytest.mark.parametrize("prop,value", [("missing", "drop"), ("missing", "yes"), ("outside", "yes")])
def test_t13_the_filter_model_refuses_an_invalid_value(prop, value):
    """T13, 6.4 (review C12): RangeFilter's `missing` takes "include", "reject" or "only", `outside` True or False;
    the model itself refuses any other value (a ValueError from the property's validation)."""
    from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
    if prop not in RangeFilter.properties():
        raise AssertionError(NO_PROPERTY)
    with pytest.raises(ValueError):
        RangeFilter(**{prop: value})


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t13_an_invalid_page_value_is_refused_on_a_page_without_controls():
    """T13, 6.4 (review C12): an invalid page-wide value is refused also when the page has no control."""
    _refused(lambda: _raw_build(_table(), [], missing="yes"), [_named("yes"), "include", "reject"],
             "page-wide missing='yes' without controls")


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", ["range", "slider"])
def test_t13_a_parameter_control_gets_no_popup(kind):
    """6.2 (review C12): a control of a parameter selects no rows; it gets no popup button and no filter (holds
    today)."""
    parameters = [{"name": "p", "value": [0.2, 0.8] if kind == "range" else 0.5, "range": [0, 1]}]
    page = _build(_table(), [[kind, ["p"]]], parameters=parameters)
    names = [d.name for d in _models(page, "Dropdown")]
    assert "popup:p" not in names, f"a popup for the parameter p: {names}"
    assert not [f for f in _models(page, "RangeFilter") if f.field == "p"], "a range filter on the parameter p"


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
# the same cases with the options written in the reverse order (review C12): the order of writing never matters
PRECEDENCE += [(name + "_reversed", dict(reversed(list(options.items()))), label, props, active)
               for name, options, label, props, active in PRECEDENCE if len(options) > 1]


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
                # review D11: a lossless compression keeps Python's proof that x has no missing value
                ("x_lossless_compressed", "x", {"arrayCompression": [(".*", [("code", 0), "zip"])]}, (), THREE),
                ("alias_in_the_browser", "al", {}, ({"name": "al", "variables": ["x"], "func": "return 2 * x"},), SIX)]


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name,column,page_options,aliases,items", COLUMN_KINDS, ids=[c[0] for c in COLUMN_KINDS])
def test_t9_the_popup_items_follow_what_the_column_can_contain(name, column, page_options, aliases, items, kind):
    """T9, 6.1 (P-D2 a): a column Python proves has no missing value shows three items (off, on, ¬); every other
    column shows six: one with missing values, and one that could get them (lossy compression, an alias computed in
    the browser), even if it has none now; a lossless compression keeps the proof (three). The texts are those of
    6.1."""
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
    # the cut, computed here (review C06): the range slider cuts [12, 18]; the single slider stands at the middle 15
    # with the builder's step (18 - 12) / 30 and cuts half a step around it
    want = (12.0, 18.0) if kind == "range" else (15 - 0.1, 15 + 0.1)
    assert _close(lo, want[0]) and _close(hi, want[1]), f"{kind}: the cut [{lo}, {hi}], expected {want}"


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
    if (b.length !== Math.ceil(n / 32)) return {wrong_shape: b.length + ' words for ' + n + ' rows'};
    for (let i = 0; i < n; i++) if ((b[i >> 5] >>> (i & 31)) & 1) out.push(i);
    return out;
  };
  const selected = () => {               // the rows the table's intersection keeps (what the figures receive)
    const s = models.filter(m => m.type === 'LazyIntersectionFilter');
    if (s.length !== 1) throw Error(s.length + ' intersections of filters');
    return Array.from(s[0].get_indices());
  };
  const editors = field => models.filter(m => ((m.type === 'RangeSlider' || m.type === 'Slider') && m.name === field)
                                            || (m.type === 'Spinner' && (m.title === 'min(' + field + ')' || m.title === 'max(' + field + ')')));
  const props = f => ({range: Array.from(f.range).map(str), active: f.active,
                       missing: 'missing' in f.properties ? f.missing : null,
                       outside: 'outside' in f.properties ? f.outside : null});
  const column = f => Array.from(f.source.get_column(f.field)).map(str);
  const popup = (control) => {
    // a Bokeh Dropdown or a subclass of it: the models that have both properties of a Dropdown; with a control's
    // name, the one named "popup:<control>"
    const ds = models.filter(m => m.properties && 'menu' in m.properties && 'split' in m.properties
                                  && (control === undefined || m.name === 'popup:' + control));
    if (ds.length !== 1) throw Error('NO_POPUP ' + ds.length + ' popup buttons' + (control === undefined ? '' : ' named popup:' + control));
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
  // a menu choice as the user makes it (a MenuItemClick event); a CustomJS callback is waited for when there is one,
  // but none is required: a popup model that handles the event itself is as good (review D11)
  const choose = async (d, value) => {
    const cbs = (d.js_event_callbacks || {})['menu_item_click'] || [];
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
  const d = popup(arg.field), f = filterOf(arg.field), ed = editors(arg.field);
  const out = {menu_before: d.menu.map(m => m[1]), steps: [], column: column(f), other: arg.other ? column(filterOf(arg.other)) : null,
               start: {props: props(f), selected: selected()}};
  for (const value of arg.sequence) {
    let emitted = 0, at = [];
    const slot = () => { emitted++; at.push(bits(f)) };
    f.change.connect(slot);
    await choose(d, value);
    f.change.disconnect(slot);
    out.steps.push({value, label: d.label, props: props(f), rows: bits(f), selected: selected(), emitted, at,
                    disabled: ed.map(w => w.disabled)});
  }
  // the menu stays while the data changes (P-D2 a): the column's missing values replaced by finite ones
  const src = f.source, col = Array.from(src.get_column(arg.field)).map(x => (x - x) !== 0 ? 0.5 : x);
  src.data = {...src.data, [arg.field]: col};
  out.menu_after = d.menu.map(m => m[1]);
  return out""")

# The logical cut each kind of control sets at build for [b, 0.2, 0.6, 0.01], computed here, not read from the page
# (review C05): the range slider cuts [0.2, 0.6]; the single slider stands at the middle 0.4 with the builder's step
# (0.6 - 0.2) / 30 and cuts half a step around it; the spinner pair takes b's finite minimum and maximum (decision 1).
def _pinned_cut(kind: str, column: str = "b") -> tuple:
    if kind == "range":
        return (0.2, 0.6)
    if kind == "slider":
        step = (0.6 - 0.2) / 30
        return (0.4 - step / 2, 0.4 + step / 2)
    v = _table()[column].to_numpy()
    v = v[np.isfinite(v)]
    return (float(v.min()), float(v.max()))


OTHER_CUT = (0.1, 0.9)            # a second, active control on x, so "off" is checked with another filter on


def _check_choices(got: dict, cut: tuple, kind: str) -> list:
    """The findings of the popup-choice test, given what the page reported and the pinned cut (a function of its own,
    so the negative controls below can feed it wrong pages)."""
    bad = []
    col = got["column"]
    other = O.rows(np.asarray([_num(v) for v in got["other"]]), *OTHER_CUT, "+0") if got.get("other") else None
    for st in got["steps"]:
        v, pr = st["value"], st["props"]
        if pr["missing"] is None:
            return [NO_PROPERTY]
        if st["label"] != v:
            bad.append(f"{v}: the popup shows {st['label']!r}")
        if st["emitted"] != 1:
            bad.append(f"{v}: {st['emitted']} change signals, exactly one expected")
        lo, hi = (_num(t) for t in pr["range"])
        if not (_close(lo, cut[0]) and _close(hi, cut[1])):
            bad.append(f"{v}: the cut is [{lo}, {hi}], the control was built with [{cut[0]}, {cut[1]}] (a choice "
                       f"must keep the cut)")
        if v == "off":
            if pr["active"]:
                bad.append("off: the filter is still on")
            if not all(st["disabled"]):
                bad.append("off: the control can still be edited")
            want_sel = other if other is not None else list(range(len(col)))
            if st["selected"] != want_sel:
                bad.append(f"off: {len(st['selected'])} rows selected, expected {len(want_sel)} (the other filters only)")
            continue
        missing, outside = O.PROPERTIES[TO_ORACLE[v]]
        if pr["missing"] != missing or (v != "∅" and bool(pr["outside"]) != outside):
            bad.append(f"{v}: missing={pr['missing']!r}, outside={pr['outside']!r}; expected missing={missing!r}"
                       + ("" if v == "∅" else f", outside={outside}"))
        if not pr["active"]:
            bad.append(f"{v}: the filter is off")
        if any(st["disabled"]):
            bad.append(f"{v}: the control cannot be edited")
        expect = _rows(col, cut[0], cut[1], v)
        if st["rows"] != expect:
            bad.append(f"{v}: {len(st['rows']) if isinstance(st['rows'], list) else st['rows']} rows, numpy {len(expect)}")
        want_sel = sorted(set(expect) & set(other)) if other is not None else expect
        if st["selected"] != want_sel:
            bad.append(f"{v}: {len(st['selected'])} rows selected by the table, numpy {len(want_sel)}")
        if any(a != expect for a in st["at"]):
            bad.append(f"{v}: other rows at the change signal (an intermediate state)")
    if got["menu_after"] != got["menu_before"]:
        bad.append(f"the menu changed with the data: {got['menu_before']} -> {got['menu_after']}")
    return bad


def _num(t):
    return np.nan if t == "nan" else np.inf if t == "inf" else -np.inf if t == "-inf" else float(t)


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t9_t17_each_popup_choice_sets_the_state_with_one_signal(node_session, tmp_path, kind):
    """T9, T17 in Node: a page with a control on b (10% NaN), built with [b, 0.2, 0.6, 0.01], and a second control on
    x cut to [0.1, 0.9]. Each choice of b's popup ("popup:b") sets the label, the filter's `missing` and `outside`,
    and numpy's rows for the cut the control was built with (computed here, not read back: review C05), with exactly
    one change signal, at which the rows are already the final ones. The table selects the rows of both filters.
    "off" switches b's filter off (the table then keeps x's rows), the editors cannot be edited, and the cut is kept;
    switching on gives it back. The menu does not change when the column's missing values are replaced by finite
    ones (P-D2 a)."""
    page = _build(_table(), [[kind, ["b", 0.2, 0.6, 0.01]], ["range", ["x", *OTHER_CUT, 0.01]]])
    p, report = _node_page(node_session, tmp_path, f"t9_choices_{kind}", page)
    sequence = ["−∅", "¬+∅", "off", "¬−∅", "∅", "off", "+∅"]
    got = _eval(p, report, CHOICES_JS, {"field": "b", "other": "x", "sequence": sequence})
    _raise_on_error(got, f"{kind} on b")
    bad = _check_choices(got, _pinned_cut(kind), kind)
    assert not bad, f"{kind} on b: " + "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t9_the_choice_check_catches_a_lost_cut_and_a_wrong_state():
    """Review C05, negative controls: the check of the test above fails a page whose first choice resets the cut to
    [0, 1] (the rows then follow the wrong cut), and a page whose filter keeps the old `missing`. Passes today."""
    col = [0.1, 0.3, 0.5, 0.9, "nan"]
    good = {"column": col, "menu_before": SIX, "menu_after": SIX, "other": None,
            "steps": [{"value": "−∅", "label": "−∅", "emitted": 1, "disabled": [False],
                       "props": {"range": [0.2, 0.6], "active": True, "missing": "reject", "outside": False},
                       "rows": [1, 2], "selected": [1, 2], "at": [[1, 2]]}]}
    assert _check_choices(good, (0.2, 0.6), "range") == [], _check_choices(good, (0.2, 0.6), "range")
    lost = json.loads(json.dumps(good))
    lost["steps"][0]["props"]["range"] = [0.0, 1.0]
    lost["steps"][0]["rows"] = lost["steps"][0]["selected"] = [0, 1, 2, 3]
    lost["steps"][0]["at"] = [[0, 1, 2, 3]]
    assert _check_choices(lost, (0.2, 0.6), "range"), "a choice that reset the cut to [0, 1] passed the check"
    stale = json.loads(json.dumps(good))
    stale["steps"][0]["props"]["missing"] = "include"
    assert _check_choices(stale, (0.2, 0.6), "range"), "a filter that kept the old `missing` passed the check"


THREE_JS = CHOICES_JS


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
def test_t9_the_three_choices_on_a_column_without_missing_values(node_session, tmp_path, kind):
    """T9, 6.1 (P-D2 a) in Node: on x (finite, three items) "¬" keeps the finite rows outside the cut, "off" every row,
    "on" the rows inside; "on" is never "only missing" (review C12). The cut is kept."""
    page = _build(_table(), [[kind, ["x", 0.2, 0.6, 0.01]]])
    p, report = _node_page(node_session, tmp_path, f"t9_three_{kind}", page)
    got = _eval(p, report, THREE_JS, {"field": "x", "sequence": ["¬", "off", "on"]})
    _raise_on_error(got, f"{kind} on x")
    cut = _pinned_cut(kind, "x")
    bad = []
    for st in got["steps"]:
        v, pr = st["value"], st["props"]
        if pr["missing"] is None:
            raise AssertionError(f"{kind} on x: " + NO_PROPERTY)
        if st["label"] != v:
            bad.append(f"{v}: the popup shows {st['label']!r}")
        lo, hi = (_num(t) for t in pr["range"])
        if not (_close(lo, cut[0]) and _close(hi, cut[1])):
            bad.append(f"{v}: the cut is [{lo}, {hi}], built with {cut}")
        if v == "off":
            if pr["active"] or st["selected"] != list(range(N)):
                bad.append(f"off: active={pr['active']}, {len(st['selected'])} rows selected, every row expected")
            continue
        if pr["missing"] == "only":
            bad.append(f"{v}: the filter is set to 'only missing' on a column without missing values")
        expect = _rows(got["column"], cut[0], cut[1], "¬+∅" if v == "¬" else "+∅")
        if st["rows"] != expect or st["selected"] != expect:
            bad.append(f"{v}: {len(st['rows'])} rows, {len(st['selected'])} selected; numpy {len(expect)}")
    assert not bad, f"{kind} on x: " + "; ".join(bad)


START_JS = _wrap(r"""
  const f = filterOf('b');
  return {props: props(f), rows: bits(f), selected: selected(), column: column(f)}""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,options,label,props,active", PRECEDENCE, ids=[p[0] for p in PRECEDENCE])
def test_t9_the_start_state_keeps_numpys_rows(node_session, tmp_path, name, options, label, props, active):
    """T9, 6.4 in Node (review C12): the range slider on b, cut [0.2, 0.6], with the options of each case: the table
    selects numpy's rows of the start state - every row when the control starts off; only the missing rows for
    missing="only", also together with outside=True (only wins)."""
    page = _build(_table(), [["range", ["b", 0.2, 0.6, 0.01], options]])
    p, report = _node_page(node_session, tmp_path, f"t9_start_{name}", page)
    got = _eval(p, report, START_JS)
    _raise_on_error(got, name)
    if got["props"]["missing"] is None:
        raise AssertionError(f"{options}: " + NO_PROPERTY)
    want = list(range(N)) if label == "off" else _rows(got["column"], 0.2, 0.6, label)
    assert got["selected"] == want, f"{options}: {len(got['selected'])} rows selected, numpy {len(want)} ({label})"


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
    ("equal_ends", [{"which": "min", "value": 0.5}, {"which": "max", "value": 0.5}]),
    ("min_above_max_and_back", [{"which": "min", "value": 1.5}, {"which": "max", "value": 2.0}]),
    ("max_below_min_and_back", [{"which": "max", "value": 0.0}, {"which": "max", "value": 0.7}]),
    ("non_finite_typed_values", [{"which": "min", "value": "nan"}, {"which": "max", "value": "inf"},
                                 {"which": "min", "value": "-inf"}]),
]
SPINNER_STATES = [("+∅", {}), ("−∅", {"missing": "reject"}), ("¬+∅", {"outside": True}),
                  ("¬−∅", {"outside": True, "missing": "reject"}), ("∅", {"missing": "only"})]


def _spinner_expectations(edits, start: tuple) -> list:
    """The pair's values after each typed edit, computed here (review C13): a finite value replaces its end, a value
    that is not a finite number is refused (both ends stay); the ends are never swapped."""
    lo, hi = start
    out = []
    for e in edits:
        v = _num(e["value"]) if isinstance(e["value"], str) else float(e["value"])
        refused = not math.isfinite(v)
        if not refused:
            lo, hi = (v, hi) if e["which"] == "min" else (lo, v)
        out.append((lo, hi, refused))
    return out


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("label,options", SPINNER_STATES, ids=["keep", "remove", "outside_keep", "outside_remove",
                                                               "only"])
@pytest.mark.parametrize("name,edits", SPINNER_EDITS, ids=[s[0] for s in SPINNER_EDITS])
def test_t10_live_edits_of_the_spinner_pair(node_session, tmp_path, name, edits, label, options):
    """T10, 6.5, 6.7 (P-D1 a) in Node: typed edits of the spinner pair on b (10% NaN), in each 'on' state of the
    popup (review C13). After each edit, both spinners show exactly the values computed here and the filter's range
    is the same; the state (`missing`, `outside`) is unchanged; the rows are numpy's for that range and state.
    - equal ends (low = high): an equality cut; each spinner keeps its last positive step (today it becomes 0);
    - crossed ends, in both orientations: the ends are not swapped, inside keeps no finite row, the steps stay those
      before the edit, both spinners show the problem colour `ri-problem`; uncrossed again, no problem colour;
    - a typed value that is not a finite number (NaN, +inf, -inf) is refused: both spinners and the range keep their
      previous values."""
    p, report = _node_page(node_session, tmp_path, f"t10_{name}_{options}",
                           _build(_table(), [_widget("spinnerRange", "b", **options)]))
    got = _eval(p, report, SPINNER_JS, {"field": "b", "edits": edits})
    _raise_on_error(got, name)
    if got["start"]["props"]["missing"] is None:
        raise AssertionError(f"{name}: " + NO_PROPERTY)
    start = _pinned_cut("spinnerRange")
    bad, before = [], got["start"]
    if not (_close(_num(before["lo"]), start[0]) and _close(_num(before["hi"]), start[1])):
        bad.append(f"the pair starts at ({before['lo']}, {before['hi']}), b's finite limits are {start}")
    col = got["column"]
    for st, (lo_w, hi_w, refused) in zip(got["steps"], _spinner_expectations(edits, start)):
        e = f"{st['edit']['which']} := {st['edit']['value']}"
        shown = (_num(st["lo"]), _num(st["hi"]))
        lo, hi = (_num(t) for t in st["props"]["range"])
        if not (_close(shown[0], lo_w) and _close(shown[1], hi_w)):
            bad.append(f"{e}: the spinners show {shown}, expected ({lo_w}, {hi_w})" + (" (refused)" if refused else ""))
        if not (_close(lo, lo_w) and _close(hi, hi_w)):
            bad.append(f"{e}: the filter range [{lo}, {hi}], expected [{lo_w}, {hi_w}]")
        if (st["props"]["missing"], st["props"]["outside"]) != (before["props"]["missing"], before["props"]["outside"]) \
                or not st["props"]["active"]:
            bad.append(f"{e}: the state changed to {st['props']}")
        steps = (_num(st["step_lo"]), _num(st["step_hi"]))
        crossed_or_equal = lo_w >= hi_w
        if crossed_or_equal and steps != (_num(before["step_lo"]), _num(before["step_hi"])):
            bad.append(f"{e}: steps {steps}, the last positive steps ({before['step_lo']}, {before['step_hi']}) expected")
        if not all(x > 0 for x in steps):
            bad.append(f"{e}: steps {steps}, positive expected")
        if lo_w > hi_w and not all(st["problem"]):
            bad.append(f"{e}: crossed ends without the problem colour ri-problem on both spinners")
        if lo_w <= hi_w and any(st["problem"]):
            bad.append(f"{e}: the problem colour stays on ends that are not crossed")
        expect_rows = _rows(col, lo_w, hi_w, label)
        if st["rows"] != expect_rows:
            bad.append(f"{e}: {len(st['rows']) if isinstance(st['rows'], list) else st['rows']} rows, numpy "
                       f"{len(expect_rows)}")
        before = st
    assert not bad, f"{name}, {label}: " + "; ".join(bad)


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


# ------------------------------------------------------------------ T8 in Node: extreme limits survive serialisation
EXTREME_JS = _wrap(r"""
  const ws = models.filter(m => ['RangeSlider', 'Slider', 'Spinner'].includes(m.type));
  const fs = models.filter(m => m.type === 'RangeFilter');
  const f = fs.length === 1 ? fs[0] : null;
  return {widgets: ws.map(w => ({type: w.type, start: str(w.start === undefined ? w.low : w.start), end: str(w.end === undefined ? w.high : w.end),
                       step: str(w.step), value: Array.isArray(w.value) ? Array.from(w.value).map(str) : str(w.value)})),
          filter: f ? {range: Array.from(f.range).map(str), active: f.active, rows: bits(f), n: f.source.get_length()} : null}""")
EXTREME_PAGES = {"constant_largest_double": np.full(20, np.finfo(np.float64).max),
                 "constant_1e308": np.full(20, 1e308),
                 "adjacent_subnormals": np.array([5e-324, 1e-323] * 10),
                 "same_sign_extreme_positive": np.linspace(1e308, 1.7e308, 20),
                 "no_finite_value": np.array([np.nan, np.inf, -np.inf, np.nan])}


def _extreme_cut_problems(got, values, kind) -> list:
    """Review D12: the filter's logical cut on an extreme column, apart from what the widgets display."""
    f = got.get("filter")
    if f is None:
        return ["no single range filter on the page"]
    if not f["active"]:
        return ["the filter is switched off (an extreme column must not switch it off)"]
    lo, hi = (_num(t) for t in f["range"])
    n = len(values)
    if kind in ("range", "spinnerRange"):
        fin = values[np.isfinite(values)]
        if fin.size and not (lo <= fin.min() and fin.max() <= hi):
            return [f"the cut [{lo!r}, {hi!r}] narrows the column's true ends [{fin.min()!r}, {fin.max()!r}]"]
        if f["rows"] != list(range(n)):
            return [f"the open range keeps rows {f['rows']}, expected all {n} (+∅)"]
        return []
    w = next((w for w in got["widgets"] if w["type"] == "Slider"), None)
    if w is None:
        return ["no single slider"]
    v, step = _num(w["value"]), _num(w["step"])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [f"the single slider's cut [{lo!r}, {hi!r}] is not finite"]
    a, b = v - step / 2, v + step / 2
    if math.isfinite(a) and math.isfinite(b) and a < b:
        # review E01: half a step on each side is representable (two distinct finite ends): the cut must be exactly
        # that, and the rows expected come from those ends, never from the cut the page returned
        if not (_close(lo, a) and _close(hi, b)):
            return [f"the single slider's cut [{lo!r}, {hi!r}] is not half a step ({step!r}) around its value {v!r}: "
                    f"[{a!r}, {b!r}] expected"]
    else:
        # half a step is not representable next to v (it rounds onto v, as at the largest double or between adjacent
        # subnormals): any finite cut that holds v and is at most one step wide is allowed, as before
        if not (lo <= v <= hi and hi - lo <= step * (1 + 1e-12)):
            return [f"the single slider's cut [{lo!r}, {hi!r}] is not around its value {v!r} within one step "
                    f"({step!r})"]
        a, b = lo, hi
    want = O.rows(np.asarray(values, float), a, b, TO_ORACLE["+∅"])
    return [] if f["rows"] == want else [f"the single slider keeps rows {f['rows']}, half a step around its value "
                                         f"gives {want}"]


def _extreme_got(lo, hi, v, step, rows):
    """What EXTREME_JS returns for a single slider whose filter cuts [lo, hi] and keeps `rows` (review E01)."""
    return {"filter": {"range": [lo, hi], "active": True, "rows": rows},
            "widgets": [{"type": "Slider", "start": 0.0, "end": 1.0, "step": step, "value": v}]}


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("cut", ["right", "wrong_point", "wrong_shifted", "rounded_onto_v"])
def test_t8_the_extreme_cut_check_requires_half_a_step(cut):
    """Review E01, negative and positive controls of _extreme_cut_problems: on the column 1e308 .. 1.7e308 (20 values,
    30 bins), the single slider's value 1.35e308 and step 2.333e306 give the cut [1.3383e308, 1.3617e308]; that cut
    passes; the point cut [1.35e308, 1.35e308] (the false pass of v0.3, which keeps the same rows here) and a cut
    shifted by a quarter step are refused; on adjacent subnormals, where half a step rounds onto the value, the point
    cut stays allowed. Passes before and after stage 1b (it checks the check)."""
    values = EXTREME_PAGES["same_sign_extreme_positive"]
    v, step = 1.35e308, (1.7e308 - 1e308) / 30
    a, b = v - step / 2, v + step / 2
    rows = [i for i, x in enumerate(values) if a <= x <= b]
    if cut == "right":
        assert _extreme_cut_problems(_extreme_got(a, b, v, step, rows), values, "slider") == []
    elif cut == "wrong_point":
        got = _extreme_got(v, v, v, step, [i for i, x in enumerate(values) if x == v])
        assert got["filter"]["rows"] == rows, "the witness no longer keeps the same rows as the right cut"
        assert _extreme_cut_problems(got, values, "slider"), "the point cut [v, v] passed (review E01)"
    elif cut == "wrong_shifted":
        got = _extreme_got(a + step / 4, b + step / 4, v, step, rows)
        assert _extreme_cut_problems(got, values, "slider"), "a cut shifted by a quarter step passed"
    else:
        sub = EXTREME_PAGES["adjacent_subnormals"]
        got = _extreme_got(5e-324, 5e-324, 5e-324, 5e-324, [i for i, x in enumerate(sub) if x == 5e-324])
        assert _extreme_cut_problems(got, sub, "slider") == [], "a cut that cannot be wider was refused"


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", list(EXTREME_PAGES))
def test_t8_extreme_limits_reach_the_page_as_finite_numbers(node_session, tmp_path, case, kind):
    """T8, 6.7 in Node (reviews C10, D12): the limits of extreme columns reach the page's widgets as finite numbers with
    a positive step, with no page error (no NaN step, no blank page). A spinner's `low` and `high` may also be empty
    (no bound). The logical cut is checked apart from the display (review D12): the range slider and the spinner pair
    at their automatic limits keep every row (the true ends, never a narrowed range; +∅ keeps the missing ones); the
    single slider cuts half a step around its value, finite. A page refused by name at build passes."""
    try:
        page = _raw_build(_one(EXTREME_PAGES[case]), [_widget(kind, V)])
    except ValueError as e:
        assert any(f in str(e) for f in _named(V)), f"{kind}, {case}: the refusal does not name {V!r}: {e}"
        return
    p, report = _node_page(node_session, tmp_path, f"t8_extreme_{case}_{kind}", page)
    got = _eval(p, report, EXTREME_JS)
    _raise_on_error(got, case)
    bad = _extreme_cut_problems(got, EXTREME_PAGES[case], kind)
    got = got["widgets"]
    for w in got:
        bounds = [w["start"], w["end"]] if w["type"] != "Spinner" else [b for b in (w["start"], w["end"]) if b is not None]
        nums = bounds + [w["step"]] + (w["value"] if isinstance(w["value"], list) else [w["value"]])
        if any(x is None or isinstance(x, str) for x in nums):
            bad.append(f"{w['type']}: a number that is not finite in the page: {w}")
        elif not w["step"] > 0:
            bad.append(f"{w['type']}: step {w['step']} is not positive")
    assert got and not bad, f"{kind}, {case}: " + ("; ".join(bad) or "no widget on the page")


# ------------------------------------------------------------------ T12: the alias [10, 20, NaN] in Node
# The page: x = [1, 2, 3] and the alias al = 10 x, NaN where x = 3, computed in the browser; one control and an
# unrelated histogram of x (4 bins on [0.5, 4.5], so that every row of every revision lies in a bin: review D05). Two
# supported revisions of the data (the source's data replaced): x := [2, 4, 3] gives al = [20, 40, NaN] (the values
# change), x := [3, 1, 2] gives al = [NaN, 10, 20] (which row is missing changes), and x := [1, 2, 4] gives
# al = [10, 20, 40] (no missing value left: the popup's menu stays that of a column that can have missing values,
# review D11).
ALIAS_REVISIONS = [[2.0, 4.0, 3.0], [3.0, 1.0, 2.0], [1.0, 2.0, 4.0]]
ALIAS_X0 = [1.0, 2.0, 3.0]
ALIAS_JS = _wrap(r"""
  const f = filterOf(arg.field);
  const ws = models.filter(m => ['RangeSlider', 'Slider'].includes(m.type) && m.name === arg.field);
  const sp = models.filter(m => m.type === 'Spinner' && (m.title === 'min(' + arg.field + ')' || m.title === 'max(' + arg.field + ')'));
  const hist = models.filter(m => m.name === 'hx')[0];
  const menuOf = () => { try { const d = popup(arg.field); return {values: d.menu.map(m => Array.isArray(m) ? m[1] : m), label: d.label} }
                         catch (e) { return null } };
  const look = () => ({props: props(f), rows: bits(f), column: column(f), selected: selected(), menu: menuOf(),
                       widget: ws.length ? {start: str(ws[0].start), end: str(ws[0].end), step: str(ws[0].step),
                                            value: Array.isArray(ws[0].value) ? Array.from(ws[0].value).map(str) : str(ws[0].value)} : null,
                       spinners: sp.map(s => str(s.value)),
                       hist: Array.from(hist.get_column('bin_count'))});
  const out = {states: [look()]};
  const srcs = models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data && !('al' in m.data));
  for (const x of arg.revisions) {
    await settle([], () => { srcs[0].data = {...srcs[0].data, x: x} });
    out.states.push(look());
  }
  return out""")


class StaleSelection(AssertionError):
    """The one known defect of stage 2 (proposal 7.4): after a revision of the data the table's intersection of
    filters keeps its old rows, so a figure of the table counts rows the control no longer keeps. Raised only after
    the control's own rows were checked correct."""


def _alias_values(x) -> list:
    return [np.nan if v == 3 else 10.0 * v for v in x]


STEP_AL = 10 / 30
# (name, widget, revise, the logical cut pinned here, the state): the cut is computed from the alias's true values
# [10, 20, NaN], never read back from the page (review C06)
ALIAS_CASES = [
    ("range_auto", ["range", ["al"]], True, (-np.inf, np.inf), "+∅"),
    ("slider_auto", ["slider", ["al"]], True, (15 - STEP_AL / 2, 15 + STEP_AL / 2), "+∅"),
    ("spinner_pair_auto", ["spinnerRange", ["al"]], True, (10.0, 20.0), "+∅"),
    ("explicit_cut_12_18", ["range", ["al", 12.0, 18.0, 1.0]], True, (12.0, 18.0), "+∅"),
    ("explicit_cut_5_15_remove_missing", ["range", ["al", 5.0, 15.0, 1.0], {"missing": "reject"}], True, (5.0, 15.0),
     "−∅"),
    ("range_auto_only_missing", ["range", ["al"], {"missing": "only"}], True, (-np.inf, np.inf), "∅"),
    ("known_column_x", ["range", ["x"]], False, (-np.inf, np.inf), "+∅"),
]
ALIAS_HIST = [{"name": "hx", "variables": ["x"], "nbins": 4, "range": [0.5, 4.5]}]
ALIAS_FIGURE = [[["bin_center"], ["bin_count"], {"source": "hx"}]]


def _alias_states(field, revise):
    """[(x, the control's column)] at load and after each revision."""
    xs = [ALIAS_X0] + (ALIAS_REVISIONS if revise else [])
    return [(x, _alias_values(x) if field == "al" else list(x)) for x in xs]


def _alias_expected_rows(field, revise, cut, label) -> list:
    return [O.rows(np.asarray(v, float), cut[0], cut[1], TO_ORACLE[label]) for _, v in _alias_states(field, revise)]


def _alias_page(node_session, tmp_path, name, widget, revise):
    field = widget[1][0]
    page = _build(_alias_table(), [widget], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=[ALIAS])
    p, report = _node_page(node_session, tmp_path, f"t12_{name}", page)
    got = _eval(p, report, ALIAS_JS, {"field": field, "revisions": ALIAS_REVISIONS if revise else []})
    _raise_on_error(got, name)
    return field, got["states"]


def _alias_own_problems(name, field, states, revise, cut, label) -> list:
    """What the control itself does at load and after each revision: its logical cut, the alias's values, its own
    rows (bits), its popup's items and label (the same in every state: review D11); never the downstream figure."""
    bad = []
    if states[0]["props"]["missing"] is None and label != "+∅":
        return [NO_PROPERTY]
    items, start = (SIX, label) if field == "al" else (THREE, "on")
    for k, st in enumerate(states):
        if st["menu"] is None:
            bad.append(f"state {k}: {NO_POPUP}")
            break
        if st["menu"] != {"values": items, "label": start}:
            bad.append(f"state {k}: the popup shows {st['menu']}, expected the items {items} and the label {start!r} "
                       f"(the capability and the state do not change with the data)")
    for k, ((x, values), want, st) in enumerate(zip(_alias_states(field, revise),
                                                     _alias_expected_rows(field, revise, cut, label), states)):
        when = "at load" if k == 0 else f"after revision {k} (x = {x})"
        lo, hi = (_num(t) for t in st["props"]["range"])
        if not (_close(lo, cut[0]) and _close(hi, cut[1])):
            bad.append(f"{when}: the cut is [{lo}, {hi}], expected [{cut[0]}, {cut[1]}]")
        if not np.array_equal(np.asarray([_num(v) for v in st["column"]], float), np.asarray(values, float),
                              equal_nan=True):
            bad.append(f"{when}: the control's column is {st['column']}, expected {values}")
        if st["rows"] != want:
            bad.append(f"{when}: the control keeps rows {st['rows']}, expected {want}")
    return bad


def _alias_display_problems(name, states, revise) -> list:
    """The display at automatic limits follows the alias's finite values: [10, 20], then [20, 40], then [10, 20]
    (the range slider and the single slider); the spinner pair shows its cut [10, 20] at load."""
    bad = []
    if name in ("range_auto", "slider_auto", "range_auto_only_missing"):
        for k, (x, values) in enumerate(_alias_states("al", revise)):
            fin = [v for v in values if np.isfinite(v)]
            w = states[k]["widget"]
            if (w["start"], w["end"]) != (min(fin), max(fin)):
                bad.append(f"{'at load' if k == 0 else f'after revision {k}'}: the slider shows "
                           f"[{w['start']}, {w['end']}], expected the alias's finite limits [{min(fin)}, {max(fin)}]")
    if name == "spinner_pair_auto" and states[0]["spinners"] != [10, 20]:
        bad.append(f"the spinners start at {states[0]['spinners']}, expected the true limits [10, 20]")
    return bad


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,widget,revise,cut,label", [pytest.param(*a, id=a[0]) for a in ALIAS_CASES])
def test_t12_a_control_on_an_alias_never_cuts_by_a_neutral_interval(node_session, tmp_path, name, widget, revise,
                                                                     cut, label):
    """T12, 6.7 (C31, N42) in Node, the control's own work (no expected failure here, review D05): the expected cut of
    each control is computed here from the alias's true values (review C06), and its rows from that cut:
    - the range slider at its automatic limits: the open range, all three rows (+∅), only the NaN row (∅);
    - the single slider starts at the true limits 10 to 20 (value 15, step 10/30) and cuts half a step around 15;
    - the spinner pair shows 10 and 20 and cuts [10, 20];
    - explicit cuts stay as given ([12, 18] with +∅ keeps the NaN row; [5, 15] with −∅ keeps row 0, then none, then
      row 1);
    - after each revision the alias's values follow, no cut moves, the control's own rows follow the new values, and
      the display at automatic limits follows the alias's finite values;
    - at load, the unrelated histogram of x counts exactly the selected rows;
    - the range on x, whose limits Python knows, behaves as today (positive control)."""
    field, states = _alias_page(node_session, tmp_path, name, widget, revise)
    bad = _alias_own_problems(name, field, states, revise, cut, label) + _alias_display_problems(name, states, revise)
    want = _alias_expected_rows(field, revise, cut, label)[0]
    counts = np.histogram(np.asarray(ALIAS_X0)[want], bins=4, range=(0.5, 4.5))[0].tolist()
    if states[0]["selected"] != want or states[0]["hist"] != counts:
        bad.append(f"at load: the table selects {states[0]['selected']} and the histogram of x counts "
                   f"{states[0]['hist']}; expected {want} and {counts}")
    assert not bad, f"{name}: " + "; ".join(bad)


def _rows_change(a) -> bool:
    """Whether the rows a control keeps change with the revisions (then the stage 2 defect is visible downstream)."""
    rows = _alias_expected_rows(a[1][1][0], a[2], a[3], a[4])
    return any(r != rows[0] for r in rows)


DOWNSTREAM_CASES = [pytest.param(*a, id=a[0], marks=[pytest.mark.xfail(strict=True, raises=StaleSelection, reason=(
                        "stage 2 (proposal 7.4): after a revision of the data the table's intersection of filters keeps "
                        "its old rows; raised only after the control's own rows were checked"))] if _rows_change(a) else [])
                    for a in ALIAS_CASES if a[2]]


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("name,widget,revise,cut,label", DOWNSTREAM_CASES)
def test_t12_after_a_revision_the_tables_figures_count_the_controls_rows(node_session, tmp_path, name, widget, revise,
                                                                         cut, label):
    """T12 downstream (N42, review D05): after each revision the table's selection and the unrelated histogram of x
    follow the rows the control keeps. Only the cases whose rows change with the revision are expected to fail, and
    only with StaleSelection (the stage 2 defect, proposal 7.4), raised after the control's own rows were checked: a
    wrong cut, a wrong alias, wrong own rows, a build error or a missing property fail normally, never as an expected
    failure; a downstream success where the defect is expected is reported (strict)."""
    field, states = _alias_page(node_session, tmp_path, name, widget, revise)
    own = _alias_own_problems(name, field, states, revise, cut, label)
    assert not own, f"{name}: " + "; ".join(own)
    stale = []
    for k, ((x, _), want) in enumerate(zip(_alias_states(field, revise), _alias_expected_rows(field, revise, cut, label))):
        counts = np.histogram(np.asarray(x)[want], bins=4, range=(0.5, 4.5))[0].tolist()
        if states[k]["selected"] != want or states[k]["hist"] != counts:
            stale.append(f"state {k} (x = {x}): the table selects {states[k]['selected']} and the histogram counts "
                         f"{states[k]['hist']}; the control keeps {want}, which gives {counts}")
    if stale:
        raise StaleSelection(f"{name}: " + "; ".join(stale))


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("kind", ["range", "slider", "spinnerRange"])
def test_t12_an_alias_without_a_finite_value_fails_safely(node_session, tmp_path, kind):
    """N41 (review D05): an alias whose limits cannot be resolved in the browser (no finite value: NaN, +inf, -inf)
    either fails visibly, with an error that names it, or stays inactive: no row is cut by a neutral display interval
    (the default +∅ keeps the three rows), and the widget shows finite numbers with a positive step."""
    alias = {"name": "al", "variables": ["x"], "func": "return x == 1 ? NaN : (x == 2 ? Infinity : -Infinity)"}
    try:
        page = _build(_alias_table(), [[kind, ["al"]]], figures=ALIAS_FIGURE, histograms=ALIAS_HIST, aliases=[alias])
    except ValueError as e:
        assert any(f in str(e) for f in _named("al")), f"a refusal that does not name 'al': {e}"
        return
    p, report = _node_page(node_session, tmp_path, f"t12_no_finite_{kind}", page)
    got = _eval(p, report, ALIAS_JS, {"field": "al", "revisions": []})
    if isinstance(got, dict) and "error" in got:
        assert any(f in got["error"] for f in _named("al")) or "al" in got["error"].split(), \
            f"{kind}: the page failed without naming the alias: {got['error']}"
        return
    st = got["states"][0]
    nums = [st["widget"][k] for k in ("start", "end", "step")] if st["widget"] else \
        [v for v in st["spinners"] if v is not None]
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in nums), f"{kind}: not finite: {st}"
    if st["widget"]:
        assert st["widget"]["step"] > 0, f"{kind}: step {st['widget']['step']}"
    assert st["rows"] == [0, 1, 2] and st["selected"] == [0, 1, 2], f"{kind}: rows cut: {st['rows']}, {st['selected']}"
