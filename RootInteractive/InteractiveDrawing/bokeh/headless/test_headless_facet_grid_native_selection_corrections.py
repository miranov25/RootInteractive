"""PHASE_5_6 delivery 2, group 2, corrections v0.2: selections and weights give the right rows, or are refused.

In plain words.
- An expression is calculated in Python, or, when it needs a slider or an alias, in the browser. Both must give what pandas
  and numpy give. The reviews of group 2 (Claude3.RI, Claude20.RI, GPT44.RI) found expressions where they do not.
- "Browser" below means that the expression is translated to JavaScript; "slider" that it is calculated again when moved.
- The tests, by number:
  - t1: Node, every page (not only the grid): text, whole division and remainder, comparison with true and false, a
    condition times a number, each as an alias, against numpy; and expressions that are right today, which stay the same;
  - t2: whole numbers of 8, 16 and 32 bits calculated in Python: no overflow; a right result keeps its type;
  - t3: Node: each selection of the reviews against pandas' own query, without a slider and with one, before and after it
    moves;
  - t4: Node: conditions given as numbers 1 and 0, a missing value, "in" and "not in";
  - t5: Node: menus whose entries are "None", "a & b", "not a", for selections and for weights;
  - t6: Node: a column of the browser that is not a condition draws no curve and is named in the cells;
  - t7: how it looks: caps, axes without a curve, dashes in the legend (Chromium);
  - t8: three tests that the reviews missed (right before the correction, too).
- Before the code, each test in KNOWN_WRONG fails with KnownDefect, raised only for a wrong number, a wrong look or a
  refusal at the marked places.
Author: Claude10.RI, 2026-12-26.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native_drawing import GRID, KnownDefect, _models, _node, _python
from .test_headless_facet_grid_native_several_selections import SIDE0, SIDE1, _check, _curve, _open, _vectors, _want
from .test_headless_facet_grid_native_several_y import Y1, _data, _drawn, _several
from .test_headless_node_aliases import _build, _complete, _num, _run, _same, read

FEATURE = pytest.mark.feature("DISPLAY.nd_grid_drawing")
DSL = pytest.mark.feature("DSL.server_client_parity")
KNOWN_WRONG = {"test_t7_a_chosen_curve_without_rows": "blank cells, axes without numbers"}


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect,
                                 reason=f"REVIEW OF GROUP 2 (PHASE_5_6 delivery 2): {KNOWN_WRONG[f.__name__]}")(f)
    return f


@contextlib.contextmanager
def _wrong_today(what):
    """The marked place: a wrong number, a wrong look or a refusal here is the known defect of the review."""
    try:
        yield
    except AssertionError as err:
        raise KnownDefect(f"{what}: {str(err)[:150]}") from err


def _draw(session, df, arrays, tmp_path):
    err = F.build_error(df, arrays)
    assert err is None, err
    return _open(session, df, arrays, tmp_path)


def _slide(session, value):
    F.node_eval(session, "([v]) => { const m = window.__riH.models().find(m => m.type === 'Slider'); m.value = v; return v }",
                [value])


def _choose(session, contains, value):
    F.node_eval(session, """([c, v]) => { const m = window.__riH.models().find(m => m.type === 'Select'
      && m.options.map(String).join('|').includes(c)); m.value = v; return v }""", [contains, value])


def _with(arrays, *parameters):
    """Sliders and menus for parameters: (name, value, options or range)."""
    for name, value, choice in parameters:
        menu = isinstance(choice[0], (str, type(None)))
        arrays["parameters"].append({"name": name, "value": value, "options" if menu else "range": list(choice)})
        arrays["widgets"].append(["select" if menu else "slider", [name], {"name": name}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    return arrays


def _table(rows=6000):
    df, rng = _data(rows), np.random.default_rng(56)
    df["det"] = np.array(["TPC", "IT'S", 'a "b" \\ c'], dtype=object)[rng.integers(0, 3, rows)]
    df["k"] = rng.integers(-9, 10, rows).astype(np.int32)
    df["q"] = rng.integers(0, 6, rows).astype(np.int8)
    df["pion"] = rng.random(rows) < .5
    df["nCl"], df["nSh"] = rng.integers(20, 160, rows).astype(np.uint8), rng.integers(0, 90, rows).astype(np.uint8)
    df["flagf"] = (rng.random(rows) < .6).astype(float)
    df["gap"] = np.where(rng.random(rows) < .2, np.nan, df["flagf"])
    return df


# ========================================================================= t1: the translation, on every page
X = np.array([-7.5, -3.0, -1.0, -0.5, -0.0, 0.0, 0.3, 1.0, 3.0, 7.5, 6e9, np.nan, np.inf])
T = pd.DataFrame({"x": X, "k": np.array([-7, -3, -2, -1, 0, 0, 1, 2, 3, 6, 7, 8, 0], np.int32),
                  "det": np.array(["TPC", "IT'S", 'a "b" \\ c', "None", "1", "", "TPC ", "tpc", "é", "TPC", "x", "y", "z"], object),
                  "pion": np.arange(13) % 3 == 0, "other": np.arange(13) % 2 == 0})
with np.errstate(all="ignore"):
    WRONG = {
        "det == 'TPC'": T.det == "TPC", "det != 'TPC'": T.det != "TPC", "det == \"IT'S\"": T.det == "IT'S",
        "det == 'a \"b\" \\\\ c'": T.det == 'a "b" \\ c', "det == 'é'": T.det == "é", "det == ''": T.det == "",
        "x % 2": np.mod(X, 2), "x % -2": np.mod(X, -2), "x % 0.1": np.mod(X, 0.1), "k % 3 == 1": np.mod(T.k, 3) == 1,
        "x // 2": np.floor_divide(X, 2), "x // -2": np.floor_divide(X, -2), "x // 0.1": np.floor_divide(X, 0.1),
        "k // 2 == -1": np.floor_divide(T.k, 2) == -1, "2 * (k % 5) - k // 3": 2 * np.mod(T.k, 5) - np.floor_divide(T.k, 3),
        "pion == True": T.pion, "pion != True": ~T.pion, "pion == False": ~T.pion, "(x > 1) == 0": ~(X > 1),
        "(x > 1) == pion": (X > 1) == T.pion, "yes == 1": T.k > 0, "yes != 1": T.k <= 0, "1 == yes": T.k > 0,
        # a condition times a number is a number: 0 where the condition fails, not "false" (missing for false * infinity)
        "(k > 1) * x": (T.k > 1) * X, "(k > 1) * (x + 1)": (T.k > 1) * (X + 1), "(k > 1) * 1": (T.k > 1) * 1,
    }
    RIGHT = {
        "x * 2 + k": X * 2 + T.k, "x > 1": X > 1, "0 < x < 5": (X > 0) & (X < 5), "x == 3": X == 3, "k != 3": T.k != 3,
        "(x > 1) & (k < 9)": (X > 1) & (T.k < 9), "(x > 1) | (k == 0)": (X > 1) | (T.k == 0), "1 - (x > 1)": 1 - (X > 1),
        "x * (k > 1)": X * (T.k > 1), "x / k": X / T.k, "sqrt(abs(x))": np.sqrt(np.abs(X)), "-x": -X, "det == det": T.det == T.det,
        "det == 1": np.zeros(13, bool), "det != 1": np.ones(13, bool),                              # "1" is a text
        "k * k - 1": T.k * T.k - 1, "(x > 1) * (k > 1)": (X > 1) & (T.k > 1),
    }


def _alias(node_session, tmp_path, expr, kinds=("number", "boolean")):
    path = _build(tmp_path, T, [[["x"], ["al"]]], aliasArray=[("yes", "k > 0"), ("al", expr)])
    r = _run(node_session, path, [read("cdsFull", "al")])[0]
    _complete(r, ["al"], kinds)
    return _num(r["columns"]["al"])


@_node()
@DSL
@_known
@pytest.mark.parametrize("expr", list(WRONG))
def test_t1_the_browser_gives_numpys_result(node_session, tmp_path, expr):
    with _wrong_today(expr):
        try:
            got = _alias(node_session, tmp_path, expr, ("number",) if expr.startswith("(k > 1) *") else ("number", "boolean"))
        except pytest.fail.Exception as err:             # "TPC is not defined" in the browser
            raise AssertionError(str(err)[:200]) from None
        assert _same(got, WRONG[expr]), (expr, list(got), list(np.asarray(WRONG[expr], float)))


@_node()
@DSL
@_known
@pytest.mark.parametrize("expr", list(RIGHT))
def test_t1_what_is_right_today_stays(node_session, tmp_path, expr):
    got = _alias(node_session, tmp_path, expr)
    assert _same(got, RIGHT[expr], 1e-15), (expr, list(got), list(np.asarray(RIGHT[expr], float)))


# ========================================================================= t2: whole numbers in Python
SMALL = pd.DataFrame({"a": np.array([10, 20, 159, 200], np.uint8), "b": np.array([30, 5, 80, 100], np.uint8),
                      "s": np.array([-100, 100, 5, 6], np.int8), "m": np.array([60000, 2, 3, 4], np.uint16),
                      "i": np.array([2_000_000_000, 2, -3, 4], np.int32), "u": np.array([1, 2, 3, 4], np.uint64),
                      "f": np.array([.5, 1.5, 2.5, 3.5], np.float32)})


def _server(expr):
    """The column as Python makes it for the page."""
    from RootInteractive.InteractiveDrawing.bokeh.compileVarName import getOrMakeColumns
    data = {c: SMALL[c].to_numpy() for c in SMALL}
    columns, _, _, _ = getOrMakeColumns([expr], [None], {None: {"data": data, "type": "source", "name": None}})
    assert columns[0]["type"] == "server_derived_column", columns
    return np.asarray(columns[0]["value"])


@_python
@DSL
@_known
@pytest.mark.parametrize("expr", ["a - b > 20", "a - b", "a * a", "a + b", "s + s", "-s * 2", "m * m", "i + i", "i * 3", "u - 3",
                                  "sqrt(a)", "(a - b) * f", "abs(s - 100)", "a - b if False else a - b"])
def test_t2_small_whole_numbers_do_not_overflow(expr):
    got = _server(expr)
    env = {c: SMALL[c].to_numpy().astype(np.float64) for c in SMALL} | {"sqrt": np.sqrt, "abs": np.abs}
    want = np.asarray(eval(expr, {}, env), np.float64)
    with _wrong_today(expr):
        assert np.allclose(got.astype(np.float64), want, rtol=1e-6, atol=0), (expr, got, want)


@_python
@DSL
@_known
@pytest.mark.parametrize("expr, dtype", [("a & 1", np.uint8), ("a - 5", np.uint8), ("a > b", np.bool_), ("f * 2", np.float32),
                                         ("i - 1", np.int32), ("a * f", np.float32), ("u + 1", np.uint64), ("a / b", np.float64)])
def test_t2_a_right_result_keeps_its_type(expr, dtype):
    """The page gets no larger, and old pages get the same numbers."""
    assert _server(expr).dtype == dtype, (expr, _server(expr).dtype)


# ========================================================================= t3: selections against pandas
PANDAS = {
    "text": ("det == 'TPC'", "det != \"IT'S\""),
    "text with quotes": ("det == 'a \"b\" \\\\ c'", "not (det == 'TPC')"),
    "remainder": ("k % 3 == 1", "k % 3 != 1"),
    "whole division": ("k // 4 == -1", "k // -4 == 1"),
    "true and false": ("pion == True", "pion == False"),
    "8 bits": ("nCl - nSh > 20", "nCl + nSh > 100"),
}


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("case", list(PANDAS))
def test_t3_a_selection_takes_pandas_rows(node_session, tmp_path, case):
    """Each selection alone, and joined with a slider ("... and w2 > cut"), before and after the slider moves."""
    df = _table()
    if case == "whole division":                                       # pandas' own query has no "//"
        rows = [np.floor_divide(df.k, 4) == -1, np.floor_divide(df.k, -4) == 1]
    elif case == "8 bits":                                             # pandas' query overflows, too: see the bug report
        rows = [df.nCl.astype(int) - df.nSh > 20, df.nCl.astype(int) + df.nSh > 100]
    else:
        rows = [df.index.isin(df.query(t, engine="python").index) for t in PANDAS[case]]
    texts = list(PANDAS[case])
    arrays = _with(_vectors(extra={"selection_vector": texts + [f"{t} and w2 > cut" for t in texts],
                                   "vector_style": "marker"}), ("cut", 1.0, (.5, 2.)))
    w2 = df["w2"].to_numpy(np.float64)
    with _wrong_today(case):
        _draw(node_session, df, arrays, tmp_path)
        for cut in (1.0, 1.4):
            if cut != 1.0:
                _slide(node_session, cut)
            n = _check(node_session, [_curve(df, Y1, r) for r in rows] + [_curve(df, Y1, r & (w2 > cut)) for r in rows], GRID,
                       f"{case}, cut {cut}")
            assert min(n) > 50, n


@_node()
@FEATURE
@_known
def test_t3_weights_of_8_bits_and_a_condition_as_a_weight(node_session, tmp_path):
    df = _table()
    arrays = _with(_vectors(extra={"weights_vector": ["nCl * nCl", "nCl * nCl * (w2 > cut)", "(w2 > cut) * nCl"],
                                   "vector_style": "marker"}), ("cut", 1.0, (.5, 2.)))
    w2, n2 = df["w2"].to_numpy(np.float64), df["nCl"].to_numpy(np.float64)
    with _wrong_today("weights"):
        _draw(node_session, df, arrays, tmp_path)
        for cut in (1.0, 1.4):
            if cut != 1.0:
                _slide(node_session, cut)
            _check(node_session, [_curve(df, Y1, None, n2 * n2), _curve(df, Y1, None, n2 * n2 * (w2 > cut)),
                                  _curve(df, Y1, None, (w2 > cut) * n2)], GRID, f"cut {cut}")


@_node()
@FEATURE
@_known
def test_t3_a_condition_times_one_as_the_histograms_own_weight(node_session, tmp_path):
    """P11: rows outside the condition counted as rows with weight "false"."""
    df = _table(4000)
    arrays = _with(_vectors(), ("cut", 1.0, (.5, 2.)))
    arrays["histograms"][0].update(weights="(w2 > cut)*1", series_kind={"(w2 > cut)*1": "unweighted"})
    with _wrong_today("(w2 > cut)*1"):
        _draw(node_session, df, arrays, tmp_path)
        _check(node_session, [_curve(df, Y1, df["w2"].to_numpy(np.float64) > 1.0)], GRID, "own weight")


# ========================================================================= t4: numbers as conditions, "in"
def _is(v):
    return np.asarray(v, float) == 1


@_node()
@FEATURE
@_known
def test_t4_columns_of_one_and_zero_are_conditions(node_session, tmp_path):
    """A row whose value is missing is in no selection that needs the value: neither "gap" nor "not gap"; it is in
    "gap or b" where b is true."""
    df = _table()
    f, g, b, w2 = _is(df.flagf), _is(df.gap), df.pion.to_numpy(), df.w2.to_numpy(np.float64)
    no_gap = df.gap.to_numpy() == 0
    cases = {"flagf and pion": f & b, "flagf & side": f & (df.side == 1), "gap or pion": g | b, "not gap and pion": no_gap & b,
             "not (gap or pion)": no_gap & ~b, "not (gap and pion)": no_gap | ~b, "~flagf | gap": ~f | g,
             "not not gap": g, "flagf and w2 > cut": f & (w2 > 1), "not (gap and w2 > cut)": no_gap | ~(w2 > 1)}
    for part in (list(cases)[:5], list(cases)[5:]):
        arrays = _with(_vectors(extra={"selection_vector": part, "vector_style": "marker"}), ("cut", 1.0, (.5, 2.)))
        with _wrong_today(str(part)):
            _draw(node_session, df, arrays, tmp_path)
            assert min(_check(node_session, [_curve(df, Y1, cases[t]) for t in part], GRID, str(part))) > 50


@_node()
@FEATURE
@_known
def test_t4_in_and_not_in(node_session, tmp_path):
    df = _table()
    w2 = df["w2"].to_numpy(np.float64)
    texts = ["q in [1, 3]", "q not in (1, 3)", "det in ['TPC', \"IT'S\"]", "q == [1, 3]", "not (q in [1, 3]) and det not in ['TPC']"]
    rows = [df.index.isin(df.query(t, engine="python").index) for t in texts]
    for cut in (None, 1.0):
        part = texts if cut is None else [f"{t} and w2 > cut" for t in texts]
        arrays = _with(_vectors(extra={"selection_vector": part, "vector_style": "marker"}), ("cut", 1.0, (.5, 2.)))
        with _wrong_today(str(part)):
            _draw(node_session, df, arrays, tmp_path)
            _check(node_session, [_curve(df, Y1, r if cut is None else r & (w2 > cut)) for r in rows], GRID, str(cut))
            if cut is not None:
                _slide(node_session, 1.4)
                _check(node_session, [_curve(df, Y1, r & (w2 > 1.4)) for r in rows], GRID, "after the slider")
    # an empty list holds no value
    with _wrong_today("empty list"):
        _draw(node_session, df, _vectors(extra={"selection_vector": ["q in [] or pion", "q not in []"]}), tmp_path)
        _check(node_session, [_curve(df, Y1, df.pion), _curve(df)], GRID, "empty list")


@_python
@FEATURE
@_known
@pytest.mark.parametrize("text, words", [("q in side", ["q in side", "list of values"]), ("q in []", []),
                                         ("w and pion", ["'w'", "true and false"]), ("not w", ["'w'", "true and false"]),
                                         ("side == 0 and w2", ["'w2'", "true and false"]),
                                         ("q & 4", ["'q & 4'", "true and false", '"(q & 4) > 0"'])])
def test_t4_what_cannot_be_a_selection_is_named(text, words):
    err = F.build_error(_table(500), _vectors(extra={"selection_vector": [text, SIDE1]}))
    with _wrong_today(text):
        assert (err is None) == (not words) and (err is None or err[0] == "ValueError"), err
        assert all(w in err[1] for w in words), err


# ========================================================================= t5: menus
@_node()
@FEATURE
@_known
def test_t5_each_entry_of_a_menu_is_an_entry_of_the_list(node_session, tmp_path):
    df = _table()
    s, b = _is(df.side), df.pion.to_numpy()
    entries = {"side": s, "None": None, "side & pion": s & b, "not side": ~s, "q in [1, 3]": df.q.isin([1, 3]).to_numpy(),
               "det == 'TPC'": (df.det == "TPC").to_numpy(), "w2 > cut": df.w2.to_numpy(np.float64) > 1}
    arrays = _with(_vectors(extra={"selection_vector": ["which", "which and pion", "not which"]}),
                   ("which", "side", list(entries)), ("cut", 1.0, (.5, 2.)))
    with _wrong_today("menu"):
        _draw(node_session, df, arrays, tmp_path)
        for text, rows in entries.items():
            _choose(node_session, "side & pion", text)
            r = np.ones(len(df), bool) if rows is None else rows
            _check(node_session, [_curve(df, Y1, r), _curve(df, Y1, r & b), _curve(df, Y1, ~r)], GRID, text)


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("error", ["std", "sem"])
def test_t5_a_menu_of_weights_with_none(node_session, tmp_path, error):
    """The entry "None" is the profile without a weight, with its own statistics (n - 1), not one with the weight 1."""
    df = _table()
    entries = {"w": df.w, "None": None, "w * w2": df.w * df.w2}
    arrays = _with(_vectors(extra={"weights_vector": ["mass", "w2"], "error": error}), ("mass", "w", list(entries)))
    with _wrong_today("menu of weights"):
        _draw(node_session, df, arrays, tmp_path)
        for text in ("w", "None", "w * w2", "None"):
            _choose(node_session, "w * w2", text)
            _check(node_session, [_curve(df, Y1, None, entries[text]), _curve(df, Y1, None, df.w2)], GRID, text, error=error)


# ========================================================================= t6: not a condition
CELLS = """() => window.__riH.models().filter(m => m.name === 'facet_cell_text').map(m => [m.visible, m.text])"""


@_node()
@FEATURE
@_known
def test_t6_a_browser_column_that_is_not_a_condition_is_not_drawn(node_session, tmp_path):
    """An alias with values other than true, false, 1, 0 and missing: no curve, and the cells name the selection; the other
    curves stay. "side * cut" is a condition only where the slider is at 1."""
    df = _table(4000)
    side = _is(df.side)
    arrays = _with(_vectors(extra={"selection_vector": ["cSide", "raw", "side * cut", "raw and pion"], "vector_style": "marker"}),
                   ("cut", 1.0, (.5, 2.)))
    arrays["aliases"] += [{"name": "cSide", "variables": ["gap"], "func": "return gap"},
                          {"name": "raw", "variables": ["w"], "func": "return w"}]
    with _wrong_today("not a condition"):
        _draw(node_session, df, arrays, tmp_path)
        for cut in (1.0, 1.5, 1.0):
            _slide(node_session, cut)
            drawn = _drawn(node_session)
            for v, rows in enumerate([_is(df.gap), None, side if cut == 1.0 else None, None]):
                got = np.concatenate([d["y"] for key, d in drawn.items() if key.endswith(f":{v}")])
                want = 0 if rows is None else 30
                assert (np.isfinite(got).sum() == 0) if rows is None else np.isfinite(got).sum() > want, (cut, v)
            for (r, c, k), (_, y, _, _) in _want(_curve(df, Y1, _is(df.gap)), GRID).items():
                F.assert_close(drawn[f"{r},{c}:{k}:0"]["y"], y, f"the condition, cut {cut}")
            named = F.node_eval(node_session, """() => window.__riH.models().filter(m => m.type === 'HistoNdProfile')
              .flatMap(m => m.not_conditions ?? [])""")
            assert sorted(named) == sorted(["raw", "raw and pion"] + ([] if cut == 1.0 else ["side * cut"])), (cut, named)


@pytest.mark.browser_display
@FEATURE
@_known
def test_t6_the_cells_name_what_is_not_a_condition(headless_session, tmp_path):
    """In each cell, when the page opens and after each move of the slider; the text goes when all are conditions."""
    from .test_headless_facet_grid_native_description import _open as open_page
    arrays = _with(_vectors(extra={"selection_vector": ["yes", "side * cut", "not (side * cut)"], "vector_style": "marker"}),
                   ("cut", 1.5, (.5, 2.)))
    arrays["aliases"] += [{"name": "yes", "variables": ["w"], "func": "return w > 0.8"}]
    with _wrong_today("the text in the cells"):
        ctx, page, errors = open_page(headless_session, F.from_array(_table(4000), arrays), tmp_path)
        try:
            page.set_viewport_size({"width": 1300, "height": 900})
            page.wait_for_timeout(700)
            for cut in (1.5, 1.0, 0.5):
                page.evaluate("""v => { [...Bokeh.documents[0]._all_models.values()].find(m => m.type === 'Slider').value = v }""", cut)
                page.wait_for_timeout(600)
                texts = page.evaluate("""() => [...Bokeh.documents[0]._all_models.values()].filter(m =>
                    m.name === 'facet_cell_text').map(m => [m.visible, m.text])""")
                want = "not drawn, not a condition:\nside * cut\nnot (side * cut)"
                assert len(texts) == 4 and not errors, (texts, errors)
                assert all(v == (cut != 1.0) and (cut == 1.0 or t == want) for v, t in texts), (cut, texts)
        finally:
            ctx.close()


@_node()
@FEATURE
@_known
def test_t6_conditions_leave_the_cells_without_a_text(node_session, tmp_path):
    df = _table(4000)
    arrays = _with(_vectors(extra={"selection_vector": ["yes", "one and w2 > cut"]}), ("cut", 1.0, (.5, 2.)))
    arrays["aliases"] += [{"name": "yes", "variables": ["w"], "func": "return w > 0.8"},
                          {"name": "one", "variables": ["w"], "func": "return w > 0.8 ? 1 : null"}]
    _draw(node_session, df, arrays, tmp_path)
    w, w2 = df.w.to_numpy(np.float64), df.w2.to_numpy(np.float64)
    _check(node_session, [_curve(df, Y1, w > .8), _curve(df, Y1, (w > .8) & (w2 > 1))], GRID, "conditions")
    assert not any(t[0] for t in F.node_eval(node_session, CELLS))


# ========================================================================= t7: how it looks
@pytest.mark.browser_display
@FEATURE
@_known
def test_t7_a_short_error_bar_does_not_change_the_marker(headless_session, tmp_path):
    """Where the bar is not longer than the marker, the cap would stick out at its corners, and a circle looks like a
    square: the picture of the cells equals the one without error bars. A long bar keeps its caps."""
    from .test_headless_facet_grid_native_description import _open as open_page

    def picture(df, error):
        arrays = _vectors(extra={"selection_vector": [SIDE0, SIDE1], "error": error})
        ctx, page, errors = open_page(headless_session, F.from_array(df, arrays), tmp_path)
        try:
            page.set_viewport_size({"width": 1300, "height": 900})
            page.wait_for_timeout(600)
            page.evaluate("""([a, b]) => { for (const m of Bokeh.documents[0]._all_models.values())
                if (m.type === 'Figure') { m.y_range.start = a; m.y_range.end = b } }""", list(F.Y_RANGE))
            page.wait_for_timeout(500)
            out = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB"), int)
            assert not errors, errors
            return out
        finally:
            ctx.close()
    differ = {}
    for what, rows in (("long bars", 3000), ("short bars", 20000)):                   # about 7 px and 3 px; the marker: 4 px
        df = _data(rows)
        df[Y1] = .76 + .1 * np.floor((df["mdEdxExp"].to_numpy(float) - 40) / 12) + .05 * df["side"].to_numpy() \
            + .5 * (np.random.default_rng(7).random(rows) - .5)
        without, with_bars = picture(df, "none"), picture(df, "sem")
        assert without.shape == with_bars.shape
        assert (np.abs(without - [31, 119, 180]).sum(axis=2) < 9).sum() > 500                      # curves are drawn
        differ[what] = int((np.abs(without - with_bars).max(axis=2) > 40).sum())
    assert differ["long bars"] > 2000, differ
    with _wrong_today("caps"):
        assert differ["short bars"] < 0.05 * differ["long bars"], differ


@pytest.mark.browser_display
@FEATURE
@_known
def test_t7_the_axes_stay_when_no_curve_is_shown(headless_session, tmp_path):
    """All curves switched off: the Y axis keeps its last range; switched on again, it follows the curves. Also when the
    page opens without a curve: the range is a number."""
    from .test_headless_facet_grid_native_description import _open as open_page
    df = _data(4000)
    ranges = """() => [...Bokeh.documents[0]._all_models.values()].filter(m => m.type === 'Figure')
        .map(m => [m.y_range.start, m.y_range.end])"""
    for start in ([SIDE0, SIDE1], []):
        arrays = _vectors(extra={"selection_vector": [SIDE0, SIDE1], "curve_shown": "curvesOn"})
        arrays["parameters"].append({"name": "curvesOn", "value": start, "options": [SIDE0, SIDE1]})
        arrays["widgets"].append(["multiSelect", ["curvesOn"], {"name": "curves"}])
        arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
        ctx, page, errors = open_page(headless_session, F.from_array(df, arrays), tmp_path)
        try:
            def show(names):
                page.evaluate("""names => { const m = [...Bokeh.documents[0]._all_models.values()].find(m =>
                    m.type === 'MultiSelect' && m.options.length === 2); m.value = names }""", names)
                page.wait_for_timeout(400)
                return page.evaluate(ranges)
            page.wait_for_timeout(500)
            with _wrong_today("axes"):
                assert all(v is not None and np.isfinite(v) for r in page.evaluate(ranges) for v in r), "at the start"
                one = show([SIDE0])
                assert show([]) == one and all(v is not None and np.isfinite(v) for r in one for v in r)
                both = show([SIDE0, SIDE1])
                assert both != one and show([SIDE0]) == one, (one, both)
                assert not errors, errors
        finally:
            ctx.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_t7_a_chosen_curve_without_rows(headless_session, tmp_path):
    """Review of Claude20.RI: only a curve without rows is chosen: every cell says "(no data)", and the axes keep their
    numbers; also after a cut that leaves no row at all. The other curve chosen again: the page is as before."""
    from .test_headless_facet_grid_native_description import _open as open_page
    names = ["with rows", "without rows"]
    arrays = _vectors(extra={"selection_vector": [SIDE0, "side > 5"], "curve_labels": names, "curve_shown": "curvesOn"})
    arrays["parameters"].append({"name": "curvesOn", "value": names, "options": names})
    arrays["widgets"].append(["multiSelect", ["curvesOn"], {"name": "curves"}])
    arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
    state = """() => { const M = [...Bokeh.documents[0]._all_models.values()], f = M.filter(m => m.type === 'Figure'
        && /\\[\\d+,\\d+\\]$/.test(m.name ?? ''))
      return {axes: f.map(m => [m.x_range.start, m.x_range.end, m.y_range.start, m.y_range.end]),
              text: M.filter(m => m.type === 'Label' && m.text === '(no data)').map(m => m.visible)} }"""
    ctx, page, errors = open_page(headless_session, F.from_array(_data(4000), arrays), tmp_path)
    try:
        def do(js, value):
            page.evaluate("v => { const M = [...Bokeh.documents[0]._all_models.values()]; " + js + " }", value)
            page.wait_for_timeout(500)
            return page.evaluate(state)

        def show(chosen):
            return do("M.find(m => m.type === 'MultiSelect' && m.options.length === 2).value = v", chosen)
        page.wait_for_timeout(500)
        first = page.evaluate(state)
        assert first["axes"] and first["text"] and not any(first["text"]), first
        with _wrong_today("without rows"):
            none = show(names[1:])
            assert all(none["text"]) and none["axes"] == first["axes"], none
            assert show(names[:1]) == first and show(names) == first
            slider = "const s = M.find(m => m.type === 'RangeSlider'); s.value = v ?? [s.start, s.end]"
            cut = do(slider, [-1e9, -9e8])
            assert all(cut["text"]) and cut["axes"] == first["axes"], cut
            assert do(slider, None) == first
            assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.browser_display
@FEATURE
@_known
def test_t7_the_legend_shows_the_dashes(headless_session, tmp_path):
    """Each line style of the legend shows its pattern at least twice; a legend of full lines stays as it is."""
    from .test_headless_facet_grid_native_description import _open as open_page
    ctx, page, errors = open_page(headless_session, F.from_array(_data(500), _several()), tmp_path)
    try:
        page.wait_for_timeout(600)
        lines = page.evaluate("""() => { const all = [];
            const walk = n => { if (n.shadowRoot) walk(n.shadowRoot); for (const c of n.children ?? []) {
              if (c.classList?.contains('ri-legend')) all.push([...c.querySelectorAll('line')].map(l => [
                +l.getAttribute('x2') - +l.getAttribute('x1'), l.getAttribute('stroke-dasharray') || '']));
              walk(c) } };
            walk(document.body); return all }""")
    finally:
        ctx.close()
    assert len(lines) == 2 and not errors, (lines, errors)
    assert all(d == "" for _, d in lines[0]) and any(d for _, d in lines[1]), lines
    with _wrong_today("dashes"):
        for length, dash in lines[1]:
            period = sum(float(v) for v in dash.split()) if dash else 0
            assert length >= 2 * period, (length, dash)
    assert lines[0][0][0] < 40, lines[0]


# ========================================================================= t8: tests that the reviews missed
@_node()
@FEATURE
@_known
def test_t8_two_grids_without_a_name_keep_their_own_selections(node_session, tmp_path):
    """Two figures on one page and one profile, each with its own selections."""
    import copy
    df = _table(3000)
    arrays = _vectors(extra={"selection_vector": [SIDE0, None]})
    second = copy.deepcopy(arrays["figures"][0])
    arrays["figures"][0][2].pop("name", None)
    second[2].pop("name", None)
    second[2]["selection_vector"] = ["pion", SIDE1]
    arrays["figures"].insert(1, second)
    arrays["layout"] = [[0, 1]]
    page = _draw(node_session, df, arrays, tmp_path)
    kinds = [tuple(m.weights) for m in page.pAll.references() if type(m).__name__ == "HistoNdProfile" and m.weights]
    assert len(kinds) == 2 and len(set(kinds)) == 2, kinds
    names = {m.name.split("[")[0] for m in page.pAll.references() if "/markers" in (getattr(m, "name", None) or "")}
    print("GRIDS", names, kinds)
    side = df.side.to_numpy()
    want = [_want(c, GRID) for c in (_curve(df, Y1, side == 0), _curve(df), _curve(df, Y1, df.pion), _curve(df, Y1, side == 1))]
    lines = F.node_eval(node_session, """() => window.__riH.encode(window.__riH.models().filter(m => m.type === 'GlyphRenderer'
      && /\\[0,0\\]:0:[01]$/.test(m.name ?? '')).map(m => { const s = m.data_source; if (s.update && s._needs_update) s.update();
      return Array.from(s.get_column(m.glyph.y.field)) }))""")
    lines = [F.decode_numbers(v) for v in lines]
    assert len(lines) == 4, len(lines)
    left = list(range(4))
    for got in lines:                                    # each line is one of the four curves, and none is drawn twice
        found = [i for i in left if np.allclose(got, want[i][(0, 0, 0)][1], rtol=1e-9, equal_nan=True)]
        assert len(found) == 1, found
        left.remove(found[0])


@_python
@FEATURE
@_known
def test_t8_a_text_column_is_not_a_selection():
    err = F.build_error(_table(500), _vectors(extra={"selection_vector": ["det", SIDE1]}))
    assert err is not None and err[0] == "ValueError" and "'det'" in err[1], err


@_python
@FEATURE
@_known
def test_t8_only_the_new_grids_follow_the_shown_curves():
    """The Y range of a grid without the options of PHASE_5_6 counts all curves, as before; a new one the shown ones."""
    df = _data(500)
    for extra, follows in (({"selection_vector": [SIDE0, SIDE1]}, True), (None, None)):
        figures = [m for m in _models(df, _vectors(extra=extra)).values() if type(m).__name__ in ("figure", "Figure")]
        seen = {f.y_range.only_visible for f in figures if hasattr(f.y_range, "only_visible")}
        assert len(seen) == 1, seen
        if follows:
            assert seen == {True}
