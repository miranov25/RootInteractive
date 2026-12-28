"""Invariance tests of the native facet and group grid (PHASE_5_6 delivery 2, group 2 v0.3).

In plain words.
- An invariance compares two ways to draw the same thing. It needs no reference result, so that the selections, cuts and
  weights can be built at random (with fixed seeds: a failure can be repeated). What it cannot see is a result that is
  wrong in the same way both times; the tests against numpy, pandas and dfdraw are for that.
- The rows of every drawn line are read from the page: number of rows, sum of weights, mean, standard deviation, its error,
  median. They are compared bin by bin, exactly where the two ways calculate the same numbers in the same order.
- The families (the letters of dashboards/README_invariance_catalogue.md):
  - S, selections: a + not a = all rows; b and a = a and b; not (a and b) = not a or not b; "in" = "or"; Python = browser;
  - S8, equivalent controls: a number = a slider = an entry of a menu = the same condition as a cut on the page;
  - W, weights: three times the weight, weight 1, weight 0 or 1, weight 3 = the row three times, weights that add up;
  - F2, facets and groups: the sum over them is the plot without them; facet and group exchanged give the same points;
  - F4, several Y: a curve is the same alone and beside others, in every order of the list;
  - Y, X: 2 Y + 1 gives 2 mean + 1 and doubled errors; two fine X bins together are one coarse bin;
  - R3, data: another order of the rows; every row twice;
  - S6, controls: moved in any order and moved back, the page is as before.
- Before the code, the tests in KNOWN_WRONG fail with KnownDefect: a column of 32-bit numbers compared in the browser.
Author: Claude10.RI, 2026-12-26; idea and priorities: Marian Ivanov.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .test_headless_facet_grid_native import _set_range
from .test_headless_facet_grid_native_drawing import GRID, KnownDefect, _node, _python
from .test_headless_facet_grid_native_selection_corrections import _choose, _slide, _table, _with
from .test_headless_facet_grid_native_several_selections import _open, _vectors
from .test_headless_facet_grid_native_several_y import GRIDS, Y1, Y2, Y3, _several
from .test_headless_node_aliases import _build, _complete, _num, _run, read

FEATURE = pytest.mark.feature("DISPLAY.nd_grid_drawing")
KNOWN_WRONG = {"test_s_bits_of_large_numbers": "the browser calculates bits with 32-bit numbers"}
COLUMNS = ("count", "entries", "sum_w2", "mean", "std", "sem", "quantile_0")
READ = """([name, columns]) => { const out = {}
  for (const m of window.__riH.models()) {
    const k = /^(.*)\\[(\\d+),(\\d+)\\]:(\\d+)(?::(\\d+))?$/.exec(m.name ?? '')
    if (m.type !== 'GlyphRenderer' || k == null || k[1] !== name) continue
    const s = m.data_source
    if (s.update && s._needs_update) s.update()
    out[k.slice(2).map(v => v ?? 0).join(',')] = columns.map(c => Array.from(s.get_column(c) ?? []))
  }
  return window.__riH.encode(out) }"""


def _known(f):
    if f.__name__ in KNOWN_WRONG:
        return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=KNOWN_WRONG[f.__name__])(f)
    return f


# ================================================================================== what is read, compared and added up
def _read(session, name=F.ENTRY):
    """{curve: {column: array(row, column, group, X bin)}} of the drawn lines."""
    raw = {tuple(int(i) for i in k.split(",")): [F.decode_numbers(c) for c in v]
           for k, v in F.node_eval(session, READ, [name, list(COLUMNS)]).items()}
    assert raw, "no line is drawn"
    shape = tuple(max(k[i] for k in raw) + 1 for i in range(3))
    out = {}
    for curve in sorted({k[3] for k in raw}):
        rows = np.array([[[raw[(r, c, g, curve)] for g in range(shape[2])] for c in range(shape[1])] for r in range(shape[0])])
        out[curve] = {c: rows[:, :, :, i] for i, c in enumerate(COLUMNS)}
    return out


def _same(a, b, what, tol=0.0, columns=COLUMNS):
    """The two curves are equal in every bin; missing where missing."""
    for c in columns:
        x, y = a[c], b[c]
        assert x.shape == y.shape, (what, c, x.shape, y.shape)
        ok = (x == y) | (np.isnan(x) & np.isnan(y)) if tol == 0 else np.isclose(x, y, rtol=tol, atol=tol, equal_nan=True)
        assert ok.all(), (what, c, f"{int((~ok).sum())} of {ok.size} bins differ", x[~ok][:3], y[~ok][:3])


def _sums(a):
    """Sums that add up: rows, weights, squared weights, weighted Y and Y squared (from mean and standard deviation of
    curves without a weight)."""
    n, m = a["count"], np.where(a["count"] > 0, a["mean"], 0)
    return {"count": n, "entries": a["entries"], "sum_w2": a["sum_w2"], "y": a["entries"] * m,
            "yy": np.where(n > 1, a["std"] ** 2 * (n - 1), 0) + n * m ** 2}


def _add_up(parts, whole, what, axis=None, columns=("count", "entries", "sum_w2", "y", "yy")):
    """The parts together (curves, or the bins along `axis` of one curve) are the whole."""
    whole = _sums(whole)
    sums = [_sums(p) for p in parts] if axis is None else None
    for c in columns:
        x = sum(s[c] for s in sums) if axis is None else _sums(parts)[c].sum(axis=axis)
        y = np.squeeze(whole[c])
        x = np.squeeze(x)
        assert x.shape == y.shape, (what, c, x.shape, y.shape)
        ok = np.isclose(x, y, rtol=1e-10, atol=1e-9)
        assert ok.all(), (what, c, f"{int((~ok).sum())} of {ok.size} bins differ", x[~ok][:3], y[~ok][:3])


def _cut(session, low, high, column="fCutVar"):
    names = F.node_eval(session, """() => window.__riH.models().filter(m => m.type === 'HistoNdProfile').map(m => ({n: m.name}))""")
    _set_range(session, column, (low, high), [[m["n"], "entries", ["HistoNdProfile"]] for m in names])


def _limits(df, low, high):
    """Limits between two values of the column, so that no rounding decides about a row."""
    v = np.unique(df["fCutVar"].to_numpy(np.float64))
    return tuple(float((v[i] + v[i + 1]) / 2) for i in (int(low * len(v)), int(high * len(v))))


def _rows(rows=3000):
    """The table of the selection tests, only rows inside all axes; with a rounded 32-bit column and a random weight."""
    df = _table(rows)
    for column, _, (low, high) in F.axes(GRID):
        df = df[(df[column] >= low) & (df[column] < high)]
    rng = np.random.default_rng(3)
    df = df.reset_index(drop=True)
    df["r32"] = (rng.integers(0, 10, len(df)) / 10).astype(np.float32)
    df["r64"] = rng.integers(0, 10, len(df)) / 10
    df["q32"] = np.float32(.1) * rng.integers(0, 10, len(df)).astype(np.float32)          # 3 * 0.1 is not 0.3
    df["wa"], df["wb"] = rng.uniform(.1, 3, len(df)), rng.uniform(.1, 3, len(df))
    return df


def _curves(selections=None, weights=None, grid=GRID, **extra):
    n = len(selections or weights)
    vectors = {k: v for k, v in (("selection_vector", selections), ("weights_vector", weights)) if v is not None}
    return _vectors(grid, extra={**vectors, "vector_style": "marker" if grid["groups"] else "color",
                                 "curve_labels": [f"curve {i}" for i in range(n)], **extra})


# ================================================================================== S: selections, at random
def _condition(rng):
    def one(*values):
        return values[rng.integers(len(values))]
    return one(f"w {one('>', '<', '>=')} {rng.uniform(.6, 1.4):.3f}", f"w2 {one('>', '<=')} {rng.uniform(.8, 1.5):.3f}",
               f"k % {one(3, 4, -5)} == {one(0, 1)}", f"k // {one(2, -3)} {one('>', '==')} {one(-1, 0)}", "pion",
               f"pion {one('==', '!=')} {one('True', 'False')}", "flagf", f"nCl - nSh > {rng.integers(0, 60)}",
               f"q in [{rng.integers(3)}, {rng.integers(3, 6)}]", "det == 'TPC'", "det not in ['TPC', \"IT'S\"]",
               f"0.8 < w <= {rng.uniform(1, 1.5):.2f}")


def _expression(rng, depth):
    """A random selection: conditions joined by and, or, &, | and not."""
    if depth == 0:
        return _condition(rng)
    kind = rng.integers(5)
    if kind == 0:
        return f"not ({_expression(rng, depth - 1)})"
    return f"({_expression(rng, depth - 1)}) {('and', 'or', '&', '|')[kind - 1]} ({_expression(rng, depth - 1)})"


def _selection_relations(session, df, a, b, tmp_path):
    """The relations of two selections a and b, at the start and after a cut on the page. `cut > 0` is always true: it only
    makes the browser calculate the expression."""
    browser = "({}) and cut > 0".format
    texts = [a, f"not ({a})", browser(a), browser(f"not (({a}) and ({b}))"), f"(not ({a})) or (not ({b}))",
             f"({b}) and ({a})", browser(f"({a}) and ({b})"), None]
    _open(session, df, _with(_curves(texts), ("cut", 1.0, (.5, 2.))), tmp_path)
    low, high = _limits(df, .1, .7)
    found = []
    for state in ("start", "cut"):
        if state == "cut":
            _cut(session, low, high)
        c = _read(session)
        what = f"a = {a}; b = {b}; {state}"
        _add_up([c[0], c[1]], c[7], f"a + not a = all rows; {what}")
        _same(c[0], c[2], f"Python = browser; {what}")
        _same(c[3], c[4], f"not (a and b) = not a or not b; {what}")
        _same(c[5], c[6], f"b and a = a and b; {what}")
        _add_up([c[3], c[5]], c[7], f"(a and b) + not (a and b) = all rows; {what}")
        found.append((int(c[0]["count"].sum()), int(c[7]["count"].sum())))
    assert found[0][1] == len(df) and 0 < found[1][1] < len(df), found          # the cut acts, no row is lost
    return found


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("seed", range(12))
def test_s_random_selections(node_session, tmp_path, seed):
    rng = np.random.default_rng(seed)
    a, b = _expression(rng, 2), _expression(rng, 1)
    found = _selection_relations(node_session, _rows(), a, b, tmp_path)
    print(f"INVARIANCE selections {seed}: {a} | {b}: rows {found}")


@_python
@FEATURE
def test_s_the_random_selections_are_not_empty():
    """Not vacuous: in most of the random cases the selection holds some, but not all rows; every kind of condition occurs."""
    df, partial, texts = _rows(), 0, []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        a = _expression(rng, 2)
        texts += [a, _expression(rng, 1)]
        text = a.replace("nCl - nSh", "nCl - nSh.astype('int64')").replace("k // 2", "((k - k % 2) / 2)").replace(
            "k // -3", "((k - k % -3) / -3)")
        n = len(df.astype({"nCl": int, "nSh": int, "flagf": bool}).query(text.replace(".astype('int64')", ""), engine="python"))
        partial += 0 < n < len(df)
    assert partial >= 10, partial
    assert all(any(w in t for t in texts) for w in ("k %", "k //", "pion", "flagf", "nCl", "q in", "det ==", "det not in", "0.8 <"))


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("a", ["r32 > 0.3", "r32 >= 0.7", "r32 == 0.6", "r32 != 0.1", "r32 < 0.9", "0.2 < r32 <= 0.8", "r32 in [0.1, 0.4]",
                               "r32 * 2 >= 1.4", "r32 + 0.1 > 0.4", "sqrt(r32) >= 0.8366600265340756", "abs(-r32) > 0.3",
                               "(r32 > 0.35) * r32 == 0.4", "r32 * pion == 0.3"])
def test_s_columns_of_32_bits(node_session, tmp_path, a):
    """A column of 32 bits holds 0.3 as 0.300000012. Python (numpy, pandas) rounds the number of the selection to 32 bits,
    too, before it compares; the browser must do the same. Each case has rows exactly at its limit."""
    df = _rows()
    try:
        _selection_relations(node_session, df, a, "pion", tmp_path)
    except AssertionError as err:
        if "Python = browser" in str(err):
            raise KnownDefect(str(err)[:200]) from err
        raise


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("a", ["r64 > 0.3", "r32 > q32", "r32 // 0.1 == 3", "r32 % 0.2 < 0.05", "r32 * 1.0 > r64", "r32 + k > 0.3", "r32 * r64 >= 0.09", "(r32 > 0.35) * 1 == 1",
                               "r32 - q * 0.1 >= 0.1", "k * 0.1 == 0.3"])
def test_s_where_python_calculates_with_64_bits(node_session, tmp_path, a):
    """A column of 32 bits together with one of 64 bits (or a whole number of 32 bits): Python calculates with 64 bits, and
    the browser does not round. Right before the correction, too."""
    _selection_relations(node_session, _rows(), a, "pion", tmp_path)


@_node()
@FEATURE
@_known
def test_s_bits_of_a_number(node_session, tmp_path):
    """"&" and "|" of whole numbers inside a comparison calculate with bits (review C2), in Python, in the browser and with
    the bits given by a slider; the rows with and without a bit are all rows."""
    df = _rows()
    df["sec"] = (np.arange(len(df)) * 7 % 36).astype(np.uint8)
    sec = df["sec"].to_numpy(int)
    want = [(sec & 4) > 0, (sec & 12) == 4, (sec | 1) == 5, ((sec & 4) > 0) & df["pion"].to_numpy()]
    texts = ["(sec & 4) > 0", "(sec & 12) == 4", "(sec | 1) == 5", "(sec & 4) > 0 & pion"]
    arrays = _with(_curves(texts[:3] + ["(sec & four) > 0", "not ((sec & four) > 0)", f"{texts[3]} and cut > 0", texts[3], None]),
                   ("cut", 1.0, (.5, 2.)))
    arrays["parameters"].append({"name": "four", "value": 4, "range": [0, 8]})
    err = F.build_error(df, arrays)
    if err is not None:
        raise KnownDefect(f"refused: {err[1][:150]}")
    _open(node_session, df, arrays, tmp_path)
    c = _read(node_session)
    assert [int(c[i]["count"].sum()) for i in (0, 1, 2, 6)] == [int(w.sum()) for w in want]
    _same(c[0], c[3], "the number 4 = a slider at 4")
    _same(c[5], c[6], "Python = browser")
    _add_up([c[3], c[4]], c[7], "with the bit + without it = all rows")


BITS = {"uint8": (np.uint8, [0, 7]), "int16, negative": (np.int16, [0, 9, 15]), "uint32": (np.uint32, [0, 30, 31]),
        "int32, negative": (np.int32, [0, 30, 31]), "int64": (np.int64, [0, 31, 32, 40, 51]), "int64, negative": (np.int64, [0, 31, 40, 51])}


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("kind", BITS)
def test_s_bits_of_large_numbers(node_session, tmp_path, kind):
    """Review of GPT43.RI: the bits of a whole number of any size, up to 2^52: a mask written as a number = the same mask on
    a slider = numpy, for "&", "|", "^", "~", "<<" and ">>"; also for negative numbers."""
    dtype, bits = BITS[kind]
    df, rng = _rows(), np.random.default_rng(6)
    info = np.iinfo(dtype)
    top = min(int(info.max), 2 ** 52 - 1)
    sec = rng.integers(max(int(info.min), -top) if "negative" in kind else 0, top, len(df), endpoint=True)
    df["sec"] = sec.astype(dtype)
    forms = [("(sec & {m}) != 0", lambda m, b: (sec & m) != 0), ("(sec | {m}) == sec", lambda m, b: (sec | m) == sec),
             ("(sec ^ {m}) > sec", lambda m, b: (sec ^ m) > sec), ("(sec & ~{m}) == sec", lambda m, b: (sec & ~m) == sec),
             ("(sec >> {b}) % 2 == 1", lambda m, b: (sec >> b) % 2 == 1), ("(sec & (1 << {b})) != 0", lambda m, b: (sec & (1 << b)) != 0)]
    wrong = []
    for b in bits:
        arrays = _curves([t.format(m="mask", b="bit") for t, _ in forms] + [f"(sec & {2 ** b}) != 0", None])
        arrays["parameters"] += [{"name": "mask", "value": 2 ** b, "range": [0, 2 ** 52]}, {"name": "bit", "value": b, "range": [0, 52]}]
        _open(node_session, df, arrays, tmp_path)
        c = _read(node_session)
        for i, (text, numpy_) in enumerate(forms):
            want, got = int(numpy_(2 ** b, b).sum()), int(c[i]["count"].sum())
            wrong += [f"{text.format(m=2 ** b, b=b)}: {got} rows, numpy {want}"] if want != got else []
        assert int(c[6]["count"].sum()) == int(((sec & 2 ** b) != 0).sum()) > 0
        if not wrong:
            _same(c[0], c[6], f"bit {b}: a number = a slider")
    if wrong:
        raise KnownDefect(f"{len(wrong)}: {wrong[:4]}")


@_node()
@FEATURE
@_known
def test_a_a_missing_value_may_be_null_or_nan(node_session, tmp_path):
    """An alias that returns null, NaN or nothing for a missing value (review C1): the same rows in every selection, weight and
    range; flag + not flag + missing = all rows."""
    df = _rows()
    body = "return w > 1.2 ? {} : (w > 0.6 ? 1 : 0)"
    names = {"withNaN": "NaN", "withNull": "null", "withNothing": "undefined"}
    aliases = [{"name": k, "variables": ["w"], "func": body.format(v)} for k, v in names.items()]
    aliases.append({"name": "asVector", "variables": ["w"], "v_func": "return Array.from(w, v => v > 1.2 ? null : (v > 0.6 ? 1 : 0))"})
    forms = ["{}", "not {}", "not ({} and pion)", "not ({} or pion)", "{} < 1", "{} * 2 + 1 <= 1", "{} == 0 or pion"]
    kinds = list(names) + ["asVector"]
    wrong = []

    def compare(c, what):
        for i, k in enumerate(kinds[1:], 1):
            try:
                _same(c[i], c[0], f"{k}: {what}")
            except AssertionError as err:
                wrong.append(str(err)[:90])
    for form in forms:
        arrays = _curves([form.format(k) for k in kinds] + [None])
        arrays["aliases"] = aliases
        _open(node_session, df, arrays, tmp_path)
        c = _read(node_session)
        compare(c, form)
        if form == "{}":
            flag = c
        elif form == "not {}":
            both = int(flag[0]["count"].sum() + c[0]["count"].sum())
            assert both == int((df["w"] <= 1.2).sum()) < len(df)
    arrays = _curves(None, [f"{k} + 0.5" for k in kinds])
    arrays["aliases"] = aliases
    _open(node_session, df, arrays, tmp_path)
    compare(_read(node_session), "as a weight")
    seen = []
    for k in kinds:
        arrays = _curves([None, "pion"])
        arrays["aliases"] = aliases
        arrays["widgets"].append(["range", [k], {"missing": "reject"}])
        arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
        _open(node_session, df, arrays, tmp_path)
        seen.append(int(_read(node_session)[0]["count"].sum()))
    wrong += [f"{k}: {n} rows with a value, not {seen[0]}" for k, n in zip(kinds, seen) if n != seen[0]]
    assert seen[0] == int((df["w"] <= 1.2).sum())
    if wrong:
        raise KnownDefect(f"{len(wrong)} differences: {wrong[:3]}")


@_node()
@FEATURE
@_known
def test_a_an_alias_is_its_expression(node_session, tmp_path):
    """An alias of the page, used in a selection, selects the rows that its expression selects."""
    df = _rows()
    alias = {"same": "r32", "double": "r32 * 2", "root": "sqrt(r32)", "other": "same", "whole": "k // 2", "wide": "r32 * r64"}
    pairs = [("same > 0.3", "r32 > 0.3"), ("double >= 1.4", "r32 * 2 >= 1.4"), ("other == cut", "r32 == 0.6"),
             ("whole == -1 and wide > 0.2", "k // 2 == -1 and r32 * r64 > 0.2")]
    arrays = _with(_curves([t for p in pairs for t in p]), ("cut", .6, (0., 1.)))
    arrays["aliases"] = [(k, v) for k, v in alias.items()]
    _open(node_session, df, arrays, tmp_path)
    c = _read(node_session)
    try:
        for i, (a, b) in enumerate(pairs):
            assert 0 < c[2 * i + 1]["count"].sum() < len(df)
            _same(c[2 * i], c[2 * i + 1], f"{a} = {b}")
    except AssertionError as err:
        raise KnownDefect(str(err)[:200]) from err


@_node()
@FEATURE
@_known
def test_a_columns_of_another_table(node_session, tmp_path):
    """A 32-bit column read from another table by row number, and through a join: the rows are those of the column itself."""
    held = (np.arange(10) / 10).astype(np.float32)
    df = pd.DataFrame({"id": np.arange(40) * 7 % 10, "x": np.arange(40.0)})
    df["own"] = held[df["id"]]
    tables = [{"name": "ev", "data": {"key": np.arange(10), "ex": held}},
              {"name": "J", "left": None, "right": "ev", "left_on": ["id"], "right_on": ["key"]}]
    path = _build(tmp_path, df, [[["x"], ["g", "h", "o", "p"]], [["ev.key"], ["ev.ex"]], [["J.x"], ["J.j", "J.m"]]],
                  sourceArray=tables, aliasArray=[("g", "ev.ex[id] > 0.3"), ("h", "ev.ex[id] * 2 == 1.2"), ("o", "own > 0.3"),
                                                  ("p", "own * 2 == 1.2"), ("j", "ex > 0.3", "J"), ("m", "ev.ex <= 0.6", "J")])
    main, joined = _run(node_session, path, [read("cdsFull", "g", "h", "o", "p"), read("J_full", "j", "m")])
    _complete(main, ["g", "h", "o", "p"], ("number", "boolean"))
    _complete(joined, ["j", "m"], ("number", "boolean"))
    got = {k: _num(v) for r in (main, joined) for k, v in r["columns"].items()}
    python = {"g": df["own"] > 0.3, "h": df["own"] * 2 == 1.2, "j": df["own"] > 0.3, "m": df["own"] <= 0.6}
    wrong = [k for k, v in {**python, "o": python["g"], "p": python["h"]}.items()
             if (np.sort(got[k]) != np.sort(v)).any() or (k not in "jm" and (got[k] != v).any())]
    assert all(0 < v.sum() < len(df) for v in python.values())
    if wrong:
        raise KnownDefect(f"other rows than in Python: {wrong}")


# ================================================================================== S8: four ways to give one condition
@_node()
@FEATURE
@_known
def test_s8_a_number_a_slider_a_menu_and_a_cut(node_session, tmp_path):
    df = _rows()
    low, high = _limits(df, .2, .6)
    numbers = f"{low!r} <= fCutVar <= {high!r}"
    entries = [numbers, "None", "q in [1, 3]", "q == 1 or q == 3"]
    arrays = _with(_curves([numbers, "low <= fCutVar and fCutVar <= high", "which", "not which", None]),
                   ("which", numbers, entries), ("low", low, (0, 1)), ("high", high, (0, 1)))
    _open(node_session, df, arrays, tmp_path)
    c = _read(node_session)
    assert 0 < c[0]["count"].sum() < len(df)
    _same(c[0], c[1], "a number = a slider")
    _same(c[0], c[2], "a number = an entry of a menu")
    _add_up([c[2], c[3]], c[4], "the menu + not the menu = all rows")
    _choose(node_session, "q in", "None")
    _same(_read(node_session)[2], c[4], "the entry None = all rows")
    _choose(node_session, "q in", "q in [1, 3]")
    one = _read(node_session)
    _choose(node_session, "q in", "q == 1 or q == 3")
    two = _read(node_session)
    _same(one[2], two[2], "q in [1, 3] = q == 1 or q == 3")
    _choose(node_session, "q in", numbers)
    _cut(node_session, low, high)
    d = _read(node_session)
    _same(d[4], c[0], "all rows after the cut on the page = the selection before it")
    _same(d[0], c[0], "the selection does not change when the page cuts the same rows")


@_node()
@FEATURE
@_known
def test_s8_a_menu_of_weights(node_session, tmp_path):
    """Each entry of a menu of weights draws what the same entry of the list draws, with its error bars and median; "None" is
    the plot without a weight."""
    df = _rows()
    entries = ["wa", "None", "wa * wb"]
    _open(node_session, df, _with(_curves(None, ["mass", "wa", None, "wa * wb"]), ("mass", "wa", entries)), tmp_path)
    for entry, curve in (("wa", 1), ("None", 2), ("wa * wb", 3), ("None", 2)):
        _choose(node_session, "wa * wb", entry)
        c = _read(node_session)
        _same(c[0], c[curve], f"the menu at {entry} = the list's {entry}")
    assert not np.allclose(c[1]["std"], c[2]["std"], equal_nan=True)                  # the two statistics do differ


@_node()
@FEATURE
@_known
def test_s8_a_slider_on_a_column_of_32_bits(node_session, tmp_path):
    """The slider stands at the values of the rounded column, one after the other: the same rows as with the number."""
    df = _rows()
    values, texts = (.1, .3, .6, .7, .9), ("r32 > {}", "r32 == {}", "r32 <= {}")
    selections, menus = [], [("cut", .1, (0., 1.))]
    for i, t in enumerate(texts):
        selections += [f"m{i}", t.format("cut")]
        menus.append((f"m{i}", t.format(.1), [t.format(v) for v in values]))
    _open(node_session, df, _with(_curves(selections), *menus), tmp_path)
    wrong = []
    for v in values:
        _slide(node_session, v)
        for t in texts:
            _choose(node_session, t.format(.1), t.format(v))
        c = _read(node_session)
        _add_up([c[0], c[4]], {k: x + 0 for k, x in _all(c).items()}, f"more than {v} + up to {v} = all rows", columns=("count",))
        for i, t in enumerate(texts):
            a, b = (int(c[2 * i + j]["count"].sum()) for j in (0, 1))
            if a != b:
                wrong.append(f"{t.format(v)}: {a} rows, with the slider {b}")
            else:
                _same(c[2 * i], c[2 * i + 1], f"{t}, slider at {v}")
    if wrong:
        raise KnownDefect("; ".join(wrong))


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("control", ["range", "spinnerRange"])
def test_s8_the_pages_range_control_on_a_column_of_32_bits(node_session, tmp_path, control):
    """The range of r32 keeps the rows that the selection with the same limits keeps, also for an alias of the column; the
    limits stand at values of the rounded column."""
    df = _rows()
    for column, at in (("r32", lambda v: v), ("twice", lambda v: 2 * v), ("more", lambda v: round(v + .1, 1))):
        for low, high in ((.1, .3), (.3, .6), (.7, .9)):
            low, high = at(low), at(high)
            arrays = _curves([f"{low} <= {column} <= {high}", None])
            arrays["aliases"] = [("twice", "r32 * 2"), ("more", "r32 + 0.1")]
            arrays["widgets"].append([control, [column]])
            arrays["widgetLayout"] = [list(range(len(arrays["widgets"])))]
            _open(node_session, df, arrays, tmp_path)
            want = _read(node_session)[0]
            F.node_eval(node_session, """([field, a, b]) => { const f = window.__riH.models().find(m => m.type === 'RangeFilter'
              && m.field === field); f.range = [a, b]; return 1 }""", [column, low, high])
            got = _read(node_session)[1]
            assert 0 < want["count"].sum() < len(df)
            if got["count"].sum() < want["count"].sum():
                raise KnownDefect(f"{column} from {low} to {high}: {int(got['count'].sum())} rows, the selection has "
                                  f"{int(want['count'].sum())}")
            _same(got, want, f"range = selection: {column}, {low} to {high}")


def _all(c):
    """All rows per bin, from the menu's curves "more than" and "up to"."""
    return {k: (c[0][k] + c[4][k] if k == "count" else c[0][k]) for k in COLUMNS}


# ================================================================================== W: weights
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("selection", [None, "pion"])
def test_w_weights(node_session, tmp_path, selection):
    df = _rows()
    df["one"] = 1.0
    weights = ["wa", "wa * 3", "wb", "wa + wb", "one", None, "side", "wa * (q > 2)"]
    c_extra = {} if selection is None else {"selection_vector": [selection] * 8}
    _open(node_session, df, _curves(None, weights, **c_extra), tmp_path)
    low, high = _limits(df, .1, .7)
    for state in ("start", "cut"):
        if state == "cut":
            _cut(node_session, low, high)
        c = _read(node_session)
        assert c[0]["count"].sum() > 500
        what = f"{state}, selection {selection}"
        _same(c[0], c[1], f"three times the weight: {what}", 1e-9, ("count", "mean", "std", "sem", "quantile_0"))
        for k, factor in (("entries", 3), ("sum_w2", 9)):
            assert np.allclose(c[1][k], factor * c[0][k], rtol=1e-12), (k, what)
        _same(c[4], c[5], f"weight 1 = no weight: {what}", 1e-12, ("count", "entries", "sum_w2", "mean"))
        _add_up([c[0], c[2]], c[3], f"two weights add up: {what}", columns=("entries", "y"))
        assert (c[0]["count"] == c[3]["count"]).all()
        part = c[7]["count"]
        assert 0 < part.sum() < c[0]["count"].sum() and (part <= c[0]["count"]).all(), what


@_node()
@FEATURE
@_known
def test_w_a_weight_of_0_or_1_is_a_selection(node_session, tmp_path):
    df = _rows()
    _open(node_session, df, _curves(["side", None, "side", "side == 1", None], [None, "side", "wa", "wa", "wa * side"]), tmp_path)
    c = _read(node_session)
    _same(c[0], c[1], "weight 0 or 1 = selection", 1e-12, ("count", "entries", "sum_w2", "mean"))
    _same(c[2], c[3], "side = (side == 1)")
    _same(c[2], c[4], "selection and weight = their product as the weight", 1e-12)


@_node()
@FEATURE
@_known
@pytest.mark.parametrize("algorithm", ["automatic", "counted"])
def test_w_rows_that_do_not_count_may_be_removed(node_session, tmp_path, algorithm):
    """Review of GPT44.RI: rows with weight 0, with a weight that is missing or infinite, or without Y change nothing: the
    page is the same as with a table without these rows, also after a cut."""
    df = _rows()
    rng = np.random.default_rng(9)
    kind = rng.integers(0, 8, len(df))
    for k, value in ((0, 0.0), (1, np.nan), (2, np.inf), (3, 0.0)):
        df.loc[kind == k, "wa"] = value
    df.loc[kind == 4, Y1] = np.nan
    low, high = _limits(df, .1, .7)
    c = []
    for table in (df, df[kind > 4].reset_index(drop=True)):
        arrays = _curves(["pion", None], ["wa", "wa"])
        arrays["histograms"][0].update(quantile_algorithm=algorithm, quantile_steps=20)
        _open(node_session, table, arrays, tmp_path)
        c.append([_read(node_session)])
        _cut(node_session, low, high)
        c[-1].append(_read(node_session))
    for state in range(2):
        for v in range(2):
            assert c[0][state][v]["count"].sum() > 100
            _same(c[0][state][v], c[1][state][v], f"rows removed, curve {v}, {('start', 'cut')[state]}")


@_node()
@FEATURE
@_known
def test_w_a_row_of_weight_3_is_the_row_three_times(node_session, tmp_path):
    """The whole number n as the weight, against a table that holds the row n times with the weight 1: the same sum of
    weights, mean, standard deviation and weighted median."""
    df = _rows()
    df["n"], df["one"] = df["q"].to_numpy(int) + 1, 1.0
    c = []
    for table, weight in ((df, "n"), (df.loc[df.index.repeat(df["n"])].reset_index(drop=True), "one")):
        _open(node_session, table, _curves(["pion", None], [weight, weight]), tmp_path)
        c.append(_read(node_session))
    for v in range(2):
        _same(c[0][v], c[1][v], f"weight n = n rows, curve {v}", 1e-10, ("entries", "mean", "std", "quantile_0"))
        assert (c[0][v]["count"] < c[1][v]["count"]).any()


# ================================================================================== F2: facets and groups
def _exchange(grid):
    return {"facets": grid["groups"], "groups": grid["facets"]}


@_node()
@FEATURE
@_known
def test_f2_facets_and_groups_add_up(node_session, tmp_path):
    """4 facets x 5 groups against the plots with only one of them, against facet and group exchanged, and with two facet
    variables in both orders. Two selections and a weight in each."""
    df = _rows()
    grid = GRIDS["4x5"]
    two = GRIDS["4x3x5"]
    pages = {"both": grid, "facets only": {**grid, "groups": []}, "groups only": {**grid, "facets": []}, "exchanged": _exchange(grid),
             "two facets": two, "two facets, other order": {**two, "facets": two["facets"][::-1]}}
    c = {}
    for name, g in pages.items():
        _open(node_session, df, _curves(["pion", None, None], [None, None, "wa"], g), tmp_path)
        c[name] = _read(node_session)
        assert int(c[name][1]["count"].sum()) == len(df), name
    for v, columns in ((0, None), (1, None), (2, ("count", "entries", "sum_w2", "y"))):
        kw = {} if columns is None else {"columns": columns}
        both = c["both"][v]                                                     # (1, 4, 5, X)
        _add_up(both, c["facets only"][v], f"the groups add up, curve {v}", axis=2, **kw)
        _add_up(both, c["groups only"][v], f"the facets add up, curve {v}", axis=1, **kw)
        turned = {k: np.swapaxes(x, 1, 2) for k, x in c["exchanged"][v].items()}
        _same(both, turned, f"facet and group exchanged, curve {v}")
        many = c["two facets"][v]
        assert many["count"].shape[:3] == (4, 3, 5)
        summed = _sums(many)
        for k in columns or ("count", "entries", "sum_w2", "y", "yy"):
            assert np.allclose(summed[k].sum(axis=1), _sums(both)[k][0], rtol=1e-10, atol=1e-9), (k, v)
        other = {k: np.swapaxes(x, 0, 1) for k, x in c["two facets, other order"][v].items()}
        _same(many, other, f"two facet variables exchanged, curve {v}")


# ================================================================================== F4: several Y
@_node()
@FEATURE
@_known
def test_f4_several_y_alone_and_in_every_order(node_session, tmp_path):
    df = _rows()
    selections = {Y1: "pion", Y2: None, Y3: "q in [1, 3]"}
    ys, alone = [Y1, Y2, Y3], {}
    for y in ys:
        _open(node_session, df, _vectors(GRID, (y,), {"selection_vector": [selections[y], None], "curve_labels": ["a", "b"]}), tmp_path)
        alone[y] = _read(node_session)[0]
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        names = [ys[i] for i in order]
        extra = {"error": "sem", "selection_vector": [selections[y] for y in names]}
        _open(node_session, df, _several(GRID, names, extra=extra), tmp_path)
        c = _read(node_session)
        for v, y in enumerate(names):
            _same(c[v], alone[y], f"{y} at place {v} of {names} = {y} alone")
    assert len({float(np.nansum(alone[y]["mean"])) for y in ys}) == 3


# ================================================================================== Y and X
@_node()
@FEATURE
@_known
def test_y_twice_the_values_plus_one(node_session, tmp_path):
    df = _rows()
    df["yLinear"] = 2 * df[Y1].to_numpy(np.float64) + 1
    arrays = _curves(["pion", None, None], [None, None, "wa"])
    _open(node_session, df, arrays, tmp_path)
    c = _read(node_session)
    h = arrays["histograms"][0]
    low, high = h["range"][0]
    h["variables"][0], h["range"][0] = "yLinear", [2 * low + 1, 2 * high + 1]
    _open(node_session, df, arrays, tmp_path)
    d = _read(node_session)
    for v in range(3):
        _same(c[v], d[v], f"the rows, curve {v}", columns=("count", "entries", "sum_w2"))
        for k, factor, plus in (("mean", 2, 1), ("quantile_0", 2, 1), ("std", 2, 0), ("sem", 2, 0)):
            assert np.allclose(d[v][k], factor * c[v][k] + plus, rtol=1e-9, atol=1e-9, equal_nan=True), (k, v)


@_node()
@FEATURE
@_known
def test_x_two_fine_bins_are_one_coarse_bin(node_session, tmp_path):
    df = _rows()
    arrays = _curves(["pion", "q in [1, 3]", None])
    h = arrays["histograms"][0]
    pages = {}
    for n in (5, 10, 20):
        h["nbins"][1] = n
        _open(node_session, df, arrays, tmp_path)
        pages[n] = _read(node_session)
        assert pages[n][0]["count"].shape[-1] == n
    for fine, coarse in ((10, 5), (20, 10)):
        for v in range(3):
            a, b = _sums(pages[fine][v]), _sums(pages[coarse][v])
            for k in a:
                assert np.allclose(a[k].reshape(*a[k].shape[:-1], -1, 2).sum(-1), b[k], rtol=1e-10, atol=1e-9), (fine, v, k)


# ================================================================================== R3: the order and number of the rows
@_node()
@FEATURE
@_known
def test_r3_the_order_of_the_rows_and_every_row_twice(node_session, tmp_path):
    df = _rows()
    arrays = _with(_curves(["pion", "w2 > cut", None], [None, None, "wa"]), ("cut", 1.1, (.5, 2.)))
    c = {}
    for name, table in (("as it is", df), ("mixed", df.sample(frac=1, random_state=1).reset_index(drop=True)),
                        ("twice", pd.concat([df, df], ignore_index=True))):
        _open(node_session, table, arrays, tmp_path)
        c[name] = _read(node_session)
    for v in range(3):
        a, twice = c["as it is"][v], c["twice"][v]
        _same(a, c["mixed"][v], f"another order of the rows, curve {v}", 1e-10)
        assert (twice["count"] == 2 * a["count"]).all() and a["count"].sum() > 500
        assert np.allclose(twice["entries"], 2 * a["entries"], rtol=1e-12) and np.allclose(twice["sum_w2"], 2 * a["sum_w2"], rtol=1e-12)
        _same(a, twice, f"every row twice, curve {v}", 1e-10, ("mean", "quantile_0"))
        if v == 2:
            _same(a, twice, "every row twice, with a weight", 1e-9, ("std",))
        else:
            assert np.allclose(_sums(twice)["yy"], 2 * _sums(a)["yy"], rtol=1e-10)


# ================================================================================== S6: controls moved and moved back
@_node()
@FEATURE
@_known
@pytest.mark.parametrize("seed", range(3))
def test_s6_controls_in_any_order_and_back(node_session, tmp_path, seed):
    """A slider, two menus (selection and weight) and a cut are moved at random. The page depends only on where they stand,
    not on the way there; at the end all go back, and every number is as at the start."""
    df = _rows()
    entries = {"which": ["pion", "None", "not pion", "q in [1, 3]", "w2 > cut"], "mass": ["wa", "None", "wa * wb"]}
    arrays = _with(_curves(["which", "w2 > cut & pion", None, "not which"], [None, None, "mass", "mass"]),
                   ("cut", 1.1, (.5, 2.)), *[(k, v[0], v) for k, v in entries.items()])
    _open(node_session, df, arrays, tmp_path)
    rng = np.random.default_rng(seed)
    places = {"cut": [1.1, .8, 1.5], "which": entries["which"], "mass": entries["mass"],
              "page": [_limits(df, 0.0, .98), _limits(df, .1, .5), _limits(df, .4, .9)]}

    def put(control, i):
        value = places[control][i]
        if control == "cut":
            _slide(node_session, value)
        elif control == "page":
            _cut(node_session, *value)
        else:
            _choose(node_session, {"which": "not pion", "mass": "wa * wb"}[control], value)

    def go(target, order):
        for control in order:
            put(control, target[control])
        return _read(node_session)
    names = list(places)
    start = dict.fromkeys(names, 0)
    first = go(start, names)
    seen = set()
    for _ in range(4):
        target = {k: int(rng.integers(len(places[k]))) for k in names}
        one = go(target, list(rng.permutation(names)))
        go({k: int(rng.integers(len(places[k]))) for k in names}, list(rng.permutation(names)))           # somewhere else
        two = go(target, list(rng.permutation(names)))
        for v in one:
            _same(one[v], two[v], f"curve {v}: the same places {target} by another way")
        seen.add(str([float(np.nansum(one[v]["count"])) for v in one]))
    assert len(seen) > 2, seen                                                   # the controls do change the page
    last = go(start, names[::-1])
    for v in first:
        _same(first[v], last[v], f"curve {v}: everything moved back")


# ================================================================================== the comparisons themselves
@_python
@FEATURE
def test_the_comparisons_notice_one_wrong_bin():
    """One row too many in one bin, one mean changed by 1e-6, one value missing: each is noticed."""
    rng = np.random.default_rng(0)
    a = {k: rng.uniform(1, 2, (1, 2, 3, 4)) for k in COLUMNS}
    a["count"] = a["entries"] = a["sum_w2"] = np.full((1, 2, 3, 4), 10.0)
    none = {k: np.where(k in ("mean", "std", "sem", "quantile_0"), np.nan, 0) * np.ones((1, 2, 3, 4)) for k in COLUMNS}
    _same(a, copy.deepcopy(a), "itself")
    _add_up([a, none], a, "with an empty part")
    for k, value in (("count", 11.0), ("mean", a["mean"][0, 1, 2, 3] + 1e-6), ("std", np.nan), ("quantile_0", 0.0)):
        b = copy.deepcopy(a)
        b[k][0, 1, 2, 3] = value
        with pytest.raises(AssertionError, match="1 of 24 bins differ"):
            _same(a, b, "one bin")
        if k in ("count", "mean"):
            with pytest.raises(AssertionError, match="1 of 24 bins differ"):
                _add_up([b, none], a, "one bin")
