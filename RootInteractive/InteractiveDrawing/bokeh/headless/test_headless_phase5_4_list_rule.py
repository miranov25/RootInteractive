"""PHASE_5_4 stage 2a, parts 1 and 2: list controls, bit-mask controls and the text query, built by RootInteractive's
own page builder (Claude10.RI, 2026-12-17).

In plain words: stage 1 gave every range control one small popup with the states off, keep or remove the rows with a
missing value (NaN, ±inf; no value in a text), "outside" and "only missing". Stage 2 gives the same popup to the other
controls (proposal v0.4, section 7):
- a list control (`select`: one value; `multiSelect`: several values): off; the selected values keeping (+∅) or
  removing (−∅) the missing rows; all except the selected values (¬+∅, ¬−∅); only the missing rows (∅). On a column
  that Python proves has no missing value the popup has three items: off, on, ¬;
- a bit-mask control (`multiSelectBitmask`, raw integer masks, every integer valid): off, on, ¬;
- the text query (a typed condition): off, on (the rows where it is true), ¬ (where it is false).
"Missing" is decided on the original values, before any list of choices (7.2): a synthetic "nan" entry disappears;
a real text "nan" stays an entry; a value outside the author's list of choices is "off-list", neither missing nor
selectable.

These tests are written before the change (part a of stage 2). They build pages with `bokehDrawSA.fromArray` as a user
does, open them in the Node harness, choose the popup's states as a user does (a menu choice), and compare the rows
the table keeps (what the figures receive) and the filter's own rows, through both of its accessors (one true/false
per row, and bits, 32 rows per word), with numpy computed from the original values (oracles/list_states.py).

THE CONTRACT these tests fix for stage 2b (for the review of stage 2a):
- each list, bit-mask or text-query control has one popup button, a Bokeh `Dropdown` (or a subclass) named
  "popup:" + the control's name (the option `name`, else the column), whose menu values are the short labels;
- the control's filter carries the same name as the control; a list filter has the properties `missing`
  ("include", "reject", "only") and `outside` (true/false), as the range filter; the text query's filter has
  `outside`; "off" sets the filter's `active` to false;
- the options `missing` and `outside`, the page-wide `missing`, `toggleable` and their order are those of the range
  controls (6.4); `missing` on a bit-mask control or the text query stays refused (stage 1);
- the page may encode a list column as it likes (codes, one-bit masks): the tests never read the encoding.

    test (proposal 14)  what                                                           today
    ------------------  -------------------------------------------------------------  ------------------------------
    T31                 `select`: every state on a numeric column with NaN and ±inf,   fails: no popup; missing rows
                        a text column with None, the fixture of 7.2 (off-list values,  dropped by default; "inf" is an
                        the literal 'nan'); the default keeps missing rows; no         entry
                        synthetic entry; empty and all-missing columns safe; an old
                        "nan" default translated to ∅ or refused by name
    T32                 `multiSelect` with 29, 30, 31 and 32 values and missing        fails: "nan" entry; no popup
                        values (both encodings); a restricted list; a `select` and a
                        `multiSelect` on one column; every state
    T33                 `multiSelectBitmask`, each mode, raw 0 and -1: off, on, ¬;      fails: no popup
                        both accessors; three items
    T34                 the text query: off, on, ¬; empty query; a row made false by   fails: no popup
                        a missing value kept by ¬; an invalid query keeps its marking
    T13, T17 (stage 2)  options by name; page default; toggleable starts off and the   fails where new
                        old "disable" button is gone
    T6 (stage 2)        invariance: default state on columns without missing values,  passes (must stay so)
                        and the bit-mask default, keep today's rows
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.oracles import list_states as O
from .test_headless_phase5_4_controls import HELPERS as RANGE_HELPERS
from .test_headless_phase5_4_controls import _build, _eval, _models, _named, _node_page, _raw_build

UNIT = pytest.mark.headless_unit
NO_POPUP = "no popup button for the control (stage 2b adds it, proposal 7.1)"


def _refused(build, words, what: str) -> None:
    """A named refusal at page build (6.4 for lists): a ValueError whose message names each of `words` (a word given
    as a tuple is found when one of its forms is)."""
    try:
        build()
    except ValueError as e:
        text = str(e)
        missing = [w[0] if isinstance(w, tuple) else w for w in words
                   if not (any(f in text for f in w) if isinstance(w, tuple) else str(w) in text)]
        assert not missing, f"{what}: the refusal does not name {missing}: {text}"
        return
    except Exception as e:                                       # noqa: BLE001 - the kind of error is the finding
        raise AssertionError(f"{what}: a {type(e).__name__} instead of a named refusal: {e}") from None
    raise AssertionError(f"{what}: the page build accepted it; stage 2b refuses it by name, naming "
                         f"{[w[0] if isinstance(w, tuple) else w for w in words]}")


def _node(test):
    return pytest.mark.node_widgets(pytest.mark.backend("node")(pytest.mark.layer("integration")(test)))


# ============================================================================================== the tables
def _numeric(n: int = 120) -> np.ndarray:
    """Five values on a grid, with NaN, +inf and -inf rows."""
    v = np.array([0.5, 1.0, 1.5, 2.0, 2.5])[np.arange(n) % 5].astype(np.float64)
    v[np.arange(n) % 11 == 3] = np.nan
    v[np.arange(n) % 13 == 4] = np.inf
    v[np.arange(n) % 17 == 5] = -np.inf
    return v


def _text(n: int = 120) -> np.ndarray:
    t = np.array(["pi", "K", "p", "e"], dtype=object)[np.arange(n) % 4]
    t[np.arange(n) % 9 == 2] = None
    return t


FIXTURE = np.array(["pi", "K", "p", None, "nan"], dtype=object)     # proposal 7.2: author's list ['pi', 'K']


def _frame(**cols) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    return pd.DataFrame({"x": np.arange(n, dtype=np.float64), **cols})


# ============================================================================================== the JavaScript
HELPERS = RANGE_HELPERS + r"""
  const isFilter = m => m.type === 'MultiSelectFilter' || m.type === 'ColumnFilter';
  const listFilter = name => {
    let fs = models.filter(m => isFilter(m) && m.name === name);
    if (fs.length === 0 && arg.single) fs = models.filter(isFilter);   // today: the page's one list filter, unnamed
    if (fs.length !== 1) throw Error('NO_FILTER ' + fs.length + ' filters named ' + name);
    return fs[0];
  };
  const listProps = f => ({active: f.active, missing: 'missing' in f.properties ? f.missing : null,
                           outside: 'outside' in f.properties ? f.outside : null});
  const table = () => models.filter(m => m.type === 'ColumnDataSource' && m.data && 'x' in m.data)[0];
  const ownRows = f => {
    const n = table().get_length(), v = f.v_compute(), out = {vector: [], bits: null, shape: ''};
    if (v.length !== n) out.shape = 'vector of ' + v.length + ' for ' + n + ' rows';
    for (let i = 0; i < Math.min(n, v.length); i++) if (v[i]) out.vector.push(i);
    const b = f.as_bits(null);
    if (b != null) {
      if (b.length !== Math.ceil(n / 32)) out.shape += ' bits of ' + b.length + ' words for ' + n + ' rows';
      out.bits = []; for (let i = 0; i < n; i++) if ((b[i >> 5] >>> (i & 31)) & 1) out.bits.push(i);
    }
    return out;
  };
  const widgetOf = (type, title) => {
    const ws = models.filter(m => m.type === type && (title == null || m.title === title));
    if (ws.length !== 1) throw Error(ws.length + ' ' + type + ' titled ' + title);
    return ws[0];
  };
"""


def _wrap(body: str) -> str:
    return "async (arg) => {" + HELPERS + "\ntry {\n" + body + "\n} catch (e) { return {error: String(e && e.message || e)} }\n}"


STATES_JS = _wrap(r"""
  const f = listFilter(arg.name);
  const out = {start: {props: listProps(f), rows: selected(), own: ownRows(f)}, steps: []};
  if (arg.widget) {
    const w = widgetOf(arg.widget, arg.title);
    out.start.value = Array.isArray(w.value) ? Array.from(w.value) : w.value;
    out.options = Array.from(w.options).map(o => Array.isArray(o) ? o[1] : o);
    if (arg.value !== undefined) await type(w, arg.value);
    out.value = Array.isArray(w.value) ? Array.from(w.value) : w.value;
  }
  if (arg.query !== undefined) await type(widgetOf('TextAreaInput', null), arg.query);
  out.after_value = {rows: selected(), own: ownRows(f)};
  const d = popup(arg.name);
  out.menu = d.menu.map(m => Array.isArray(m) ? m[1] : m);
  out.texts = d.menu.map(m => Array.isArray(m) ? m[0] : m);
  out.label = d.label;
  for (const s of arg.states) {
    await choose(d, s);
    out.steps.push({state: s, label: d.label, props: listProps(f), rows: selected(), own: ownRows(f),
                    marked: arg.query !== undefined ? (widgetOf('TextAreaInput', null).css_classes || []).includes('ri-problem') : null});
  }
  return out""")


def _run(node_session, tmp_path, tag, page, arg) -> dict:
    p, report = _node_page(node_session, tmp_path, f"list_{tag}", page)
    got = _eval(p, report, STATES_JS, arg)
    if isinstance(got, dict) and "error" in got:
        e = got["error"]
        raise AssertionError(NO_POPUP + ": " + e if e.startswith("NO_POPUP") else
                             "the control's filter carries no name (stage 2b names it after the control): " + e
                             if e.startswith("NO_FILTER") else e)
    return got


def _props_problems(state: str, props: dict, what: str) -> list:
    active, missing, outside = O.PROPERTIES[state]
    bad = []
    if props["active"] != active:
        bad.append(f"{what}: active {props['active']}, expected {active}")
    if missing is not None and props["missing"] != missing:
        bad.append(f"{what}: missing {props['missing']!r}, expected {missing!r}")
    if outside is not None and props["outside"] != outside:
        bad.append(f"{what}: outside {props['outside']!r}, expected {outside!r}")
    return bad


def _rows_problems(step: dict, want: list, what: str, own: bool = True) -> list:
    bad = []
    if step["rows"] != want:
        bad.append(f"{what}: the table keeps {len(step['rows'])} rows {step['rows'][:8]}, numpy {len(want)} {want[:8]}")
    if own:
        o = step["own"]
        if o["shape"]:
            bad.append(f"{what}: wrong shape: {o['shape']}")
        if o["vector"] != want:
            bad.append(f"{what}: the filter's vector keeps {len(o['vector'])} rows, numpy {len(want)}")
        if o["bits"] is not None and o["bits"] != want:
            bad.append(f"{what}: the filter's bits keep {len(o['bits'])} rows, numpy {len(want)}")
    return bad


def _check_states(got: dict, expect, menu: list, texts: dict | None, start_state: str, start_rows) -> list:
    """`expect(state)` gives numpy's rows for a state with the value chosen in the widget."""
    bad = []
    if got["menu"] != menu:
        bad.append(f"the popup's items are {got['menu']}, expected {menu}")
    if texts is not None:
        want = [texts[v] for v in menu]
        if got["texts"] != want:
            bad.append(f"the popup's texts are {got['texts']}, expected {want}")
    if got["label"] != start_state:
        bad.append(f"the popup starts at {got['label']!r}, expected {start_state!r}")
    if start_rows is not None and got["start"]["rows"] != start_rows:
        bad.append(f"at the start the table keeps {len(got['start']['rows'])} rows, numpy {len(start_rows)} "
                   f"(the default state {start_state})")
    for s in got["steps"]:
        what = f"state {s['state']}"
        if s["label"] != s["state"]:
            bad.append(f"{what}: the popup shows {s['label']!r}")
        bad += _props_problems(s["state"], s["props"], what)
        bad += _rows_problems(s, expect(s["state"]), what, own=s["state"] != "off")
    return bad


SEQUENCE = ["−∅", "¬+∅", "¬−∅", "∅", "off", "+∅"]


# ============================================================================================== T31: select
SELECT_CASES = {
    "numeric_nan_inf": (lambda: _numeric(), None, "1.5"),
    "text_none": (lambda: _text(), None, "K"),
    "fixture_7_2": (lambda: FIXTURE.copy(), ["pi", "K"], "pi"),
}


@pytest.mark.feature("FILTER.select")
@_node
@pytest.mark.parametrize("case", list(SELECT_CASES))
def test_t31_select_every_state_keeps_numpys_rows(node_session, tmp_path, case):
    """T31 (proposal 7.1, 7.2): a `select` on a column with missing values. At the start (+∅, the default) the table
    keeps the first entry's rows AND the missing rows (today they are dropped). After choosing one value, every
    popup state keeps numpy's rows from the original values, in the table and in the filter's two accessors; the
    filter's properties follow the state; off-list values (7.2 fixture: 'p' and the literal 'nan') are never kept by
    +∅ or −∅ and always by ¬."""
    make, author, value = SELECT_CASES[case]
    v = make()
    params = ["c", *author] if author else ["c"]
    page = _build(_frame(c=v), [["select", params]])
    got = _run(node_session, tmp_path, f"t31_{case}", page,
               {"name": "c", "single": True, "widget": "Select", "title": "c", "value": value, "states": SEQUENCE})
    start = O.rows(v, "+∅", [got["start"]["value"]], author)
    bad = _check_states(got, lambda s: O.rows(v, s, [value], author), O.SIX, O.LIST_TEXTS, "+∅", start)
    assert not bad, f"select on {case}: " + "; ".join(bad)


@UNIT
@pytest.mark.feature("FILTER.select")
@pytest.mark.parametrize("kind", ["select", "multiSelect"])
@pytest.mark.parametrize("case", ["numeric_nan_inf", "text_none", "literal_nan"])
def test_t31_t32_the_list_has_no_synthetic_entry(kind, case):
    """T31, T32 (7.2): the entries are the distinct non-missing values: no "nan" for a missing value, no "inf" or
    "-inf" (they are missing); a real text "nan" stays, once."""
    v = {"numeric_nan_inf": _numeric(), "text_none": _text(),
         "literal_nan": np.array(["pi", "nan", None, "K", "nan"], dtype=object)}[case]
    page = _build(_frame(c=v), [[kind, ["c"]]])
    w = _models(page, "Select" if kind == "select" else "MultiSelect")
    assert len(w) == 1, f"{len(w)} widgets"
    options = [o[1] if isinstance(o, (tuple, list)) else o for o in w[0].options]
    want = O.entries(v)
    assert sorted(options) == want and len(options) == len(set(options)), \
        f"{kind} on {case}: the list shows {options}, expected the entries {want} (no synthetic entry, each once)"


@UNIT
@pytest.mark.feature("FILTER.select")
@pytest.mark.parametrize("kind", ["select", "multiSelect"])
@pytest.mark.parametrize("case", ["all_missing", "empty"])
def test_t31_t32_empty_and_all_missing_columns_are_safe(kind, case):
    """T31, T32 (7.2): a list control on a column of only missing values, or on an empty table, builds without an
    index error, has its popup, and selects nothing (no phantom default)."""
    v = np.array([np.nan, np.inf, -np.inf]) if case == "all_missing" else np.array([], dtype=np.float64)
    page = _build(_frame(c=v), [[kind, ["c"]]])
    if not [d for d in _models(page, "Dropdown") if d.name == "popup:c"]:
        raise AssertionError(NO_POPUP)
    from RootInteractive.InteractiveDrawing.bokeh.MultiSelectFilter import MultiSelectFilter
    fs = list(page.pAll.select({"type": MultiSelectFilter}))
    assert len(fs) == 1 and list(fs[0].selected) == [], f"{kind} on {case}: selected {[list(f.selected) for f in fs]}"


@UNIT
@pytest.mark.feature("FILTER.select")
def test_t31_an_old_nan_default_is_translated_or_refused_by_name():
    """T31 (7.2): `select` with default="nan" on a column with missing values (the old pseudo-entry): either the page
    builds and the control starts at ∅ (only the missing rows), or the build is refused naming the control and
    'nan'. Never silently ignored, never a bare index error."""
    df = _frame(c=_numeric())
    try:
        page = _raw_build(df, [["select", ["c"], {"default": "nan"}]])
    except ValueError as e:
        text = str(e)
        assert any(f in text for f in _named("c")) and "nan" in text, \
            f"refused, but the message does not name the control 'c' and 'nan': {text}"
        return
    except Exception as e:                                       # noqa: BLE001 - the kind of error is the finding
        raise AssertionError(f"a {type(e).__name__} instead of a translation to ∅ or a refusal by name: {e}") from None
    ds = [d for d in _models(page, "Dropdown") if d.name == "popup:c"]
    assert ds and ds[0].label == "∅", f"the build accepted default='nan' but the control starts at " \
                                      f"{ds[0].label if ds else 'no popup'!r}, not ∅"


# ============================================================================================== T32: multiSelect
def _many(k: int, n: int = 140) -> np.ndarray:
    """k distinct values with missing rows: the boundary of the one-bit form (fewer than 31 entries) and the code
    form."""
    v = (np.arange(n) % k).astype(np.float64) / 10.0
    v[np.arange(n) % 19 == 7] = np.nan
    v[np.arange(n) % 23 == 8] = np.inf
    return v


@pytest.mark.feature("FILTER.multiSelect")
@_node
@pytest.mark.parametrize("k", [29, 30, 31, 32])
def test_t32_multiselect_every_state_with_29_to_32_values(node_session, tmp_path, k):
    """T32 (7.1 - 7.3): a `multiSelect` on k distinct values plus missing ones (k = 29 .. 32 crosses the switch between
    its one-bit and its code encodings today, where the "nan" entry counts as one more). At the start all entries are
    selected (+∅): every row. After selecting every third entry, every state keeps numpy's rows."""
    v = _many(k)
    labels = O.entries(v)
    chosen = labels[::3]
    page = _build(_frame(c=v), [["multiSelect", ["c"]]])
    got = _run(node_session, tmp_path, f"t32_{k}", page,
               {"name": "c", "single": True, "widget": "MultiSelect", "title": "c", "value": chosen, "states": SEQUENCE})
    bad = _check_states(got, lambda s: O.rows(v, s, chosen), O.SIX, O.LIST_TEXTS, "+∅",
                        O.rows(v, "+∅", got["start"]["value"]))
    assert not bad, f"multiSelect with {k} values: " + "; ".join(bad)


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_t32_a_restricted_list_keeps_off_list_values_apart(node_session, tmp_path):
    """T32 (7.2): `multiSelect` with the author's list ['pi', 'K'] on the fixture of 7.2, repeated: 'p' and the literal
    'nan' are off-list (kept only by ¬), None is missing."""
    v = np.concatenate([FIXTURE] * 8)
    page = _build(_frame(c=v), [["multiSelect", ["c", "pi", "K"]]])
    got = _run(node_session, tmp_path, "t32_restricted", page,
               {"name": "c", "single": True, "widget": "MultiSelect", "title": "c", "value": ["K"], "states": SEQUENCE})
    bad = _check_states(got, lambda s: O.rows(v, s, ["K"], ["pi", "K"]), O.SIX, O.LIST_TEXTS, "+∅",
                        O.rows(v, "+∅", got["start"]["value"], ["pi", "K"]))
    assert not bad, "multiSelect ['pi', 'K']: " + "; ".join(bad)


TWO_JS = _wrap(r"""
  const out = {};
  for (const c of arg.controls) {
    const w = widgetOf(c.widget, 'p');
    await type(w, c.value);
    await choose(popup(c.name), c.state);
    out[c.name] = {props: listProps(listFilter(c.name)), own: ownRows(listFilter(c.name))};
  }
  out.rows = selected();
  return out""")


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_t32_a_select_and_a_multiselect_on_one_column(node_session, tmp_path):
    """T32 (7.2): a `select` named 'sel' and a `multiSelect` named 'ms' on the same column p: each keeps its own rows
    (no derived column shared by two encodings), and the table keeps both conditions."""
    v = np.concatenate([_text(60), np.array(["e", None, "pi"], dtype=object)])
    page = _build(_frame(p=v), [["select", ["p"], {"name": "sel"}], ["multiSelect", ["p"], {"name": "ms"}]])
    p, report = _node_page(node_session, tmp_path, "list_t32_two", page)
    got = _eval(p, report, TWO_JS, {"controls": [
        {"name": "sel", "widget": "Select", "value": "K", "state": "¬−∅"},
        {"name": "ms", "widget": "MultiSelect", "value": ["K", "p"], "state": "+∅"}]})
    if "error" in got:
        raise AssertionError(got["error"])
    sel, ms = O.rows(v, "¬−∅", ["K"]), O.rows(v, "+∅", ["K", "p"])
    bad = []
    if got["sel"]["own"]["vector"] != sel:
        bad.append(f"the select keeps {len(got['sel']['own']['vector'])} rows, numpy {len(sel)}")
    if got["ms"]["own"]["vector"] != ms:
        bad.append(f"the multiSelect keeps {len(got['ms']['own']['vector'])} rows, numpy {len(ms)}")
    both = sorted(set(sel) & set(ms))
    if got["rows"] != both:
        bad.append(f"the table keeps {len(got['rows'])} rows, numpy {len(both)}")
    assert not bad, "; ".join(bad)


@pytest.mark.feature("FILTER.multiSelect")
@_node
def test_t32_two_lists_of_choices_on_one_column(node_session, tmp_path):
    """T32 (7.2): two `multiSelect` controls on one column, one with the author's list ['pi', 'K'] (named 'short') and
    one with every value (named 'all'): each reads its own codes (another list, another derived column), so each
    keeps its own rows, and the table keeps both conditions."""
    v = np.concatenate([FIXTURE] * 8)
    page = _build(_frame(p=v), [["multiSelect", ["p", "pi", "K"], {"name": "short"}], ["multiSelect", ["p"], {"name": "all"}]])
    p, report = _node_page(node_session, tmp_path, "list_t32_two_lists", page)
    js = _wrap(r"""
      const out = {};
      for (const c of arg.controls) {
        const ws = models.filter(m => m.type === 'MultiSelect' && m.title === 'p' &&
                                      Array.from(m.options).length === c.entries);
        if (ws.length !== 1) throw Error(ws.length + ' lists with ' + c.entries + ' entries');
        await type(ws[0], c.value);
        await choose(popup(c.name), c.state);
        out[c.name] = ownRows(listFilter(c.name)).vector;
      }
      out.rows = selected();
      return out""")
    got = _eval(p, report, js, {"controls": [{"name": "short", "entries": 2, "value": ["K"], "state": "¬+∅"},
                                             {"name": "all", "entries": 4, "value": ["p", "nan"], "state": "−∅"}]})
    if "error" in got:
        raise AssertionError(got["error"])
    short, every = O.rows(v, "¬+∅", ["K"], ["pi", "K"]), O.rows(v, "−∅", ["p", "nan"])
    bad = []
    if got["short"] != short:
        bad.append(f"the list ['pi', 'K'] keeps {len(got['short'])} rows, numpy {len(short)}")
    if got["all"] != every:
        bad.append(f"the full list keeps {len(got['all'])} rows, numpy {len(every)}")
    if got["rows"] != sorted(set(short) & set(every)):
        bad.append(f"the table keeps {len(got['rows'])} rows, numpy {len(set(short) & set(every))}")
    assert not bad, "; ".join(bad)


# ============================================================================================== T33: bit masks
MAPPING = {"a": 1, "b": 2, "c": 4}
BITS = np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, 8, 16, 12], dtype=np.int64)


@pytest.mark.feature("FILTER.multiSelectBitmask")
@_node
@pytest.mark.parametrize("how", ["any", "all", "whitelist", "neither", "eq"])
def test_t33_bitmask_off_on_and_not_in_every_mode(node_session, tmp_path, how):
    """T33 (7.1): a `multiSelectBitmask` on raw masks (0 and -1 included, every integer valid) with the entries a, c
    selected: the popup has three items; on keeps the mode's rows, ¬ the others, off every row; both accessors."""
    v = np.tile(BITS, 5)
    page = _build(_frame(flags=v), [["multiSelectBitmask", ["flags"], {"mapping": MAPPING, "how": how, "title": "flags"}]])
    got = _run(node_session, tmp_path, f"t33_{how}", page,
               {"name": "flags", "single": True, "widget": "MultiSelect", "title": "flags", "value": ["a", "c"],
                "states": ["¬", "off", "on"]})
    bad = _check_states(got, lambda s: O.bitmask_rows(v, how, MAPPING, ["a", "c"], s), O.THREE, None, "on",
                        O.bitmask_rows(v, how, MAPPING, got["start"]["value"], "on"))
    assert not bad, f"bit mask, mode {how}: " + "; ".join(bad)


# ============================================================================================== T34: the text query
def _query_page(v, query: str, **options):
    # the figure shows v: a query gets only the columns the page loads (PHASE_5 group 4)
    return _build(_frame(v=v), [["textQuery", {"name": "q", "value": query, **options}]], figures=[[["x"], ["v"]]])


@pytest.mark.feature("FILTER.text_query")
@_node
def test_t34_the_text_query_off_on_and_not(node_session, tmp_path):
    """T34 (7.1, 7.3): the query `return v > 0.5` on a column with NaN: on keeps the rows where it is true; ¬ the rows
    where it is false, including the NaN rows (NaN > 0.5 is false); off every row. Three items, texts of 7.1."""
    v = np.array([0.1, 0.7, np.nan, 0.9, 0.3, np.nan, 0.6, 0.2] * 5)
    got = _run(node_session, tmp_path, "t34_query", _query_page(v, "return v > 0.5"),
               {"name": "q", "states": ["¬", "off", "on"]})
    with np.errstate(invalid="ignore"):
        truth = v > 0.5
    bad = _check_states(got, lambda s: O.query_rows(truth, s), O.THREE, O.QUERY_TEXTS, "on", O.query_rows(truth, "on"))
    assert not bad, "text query: " + "; ".join(bad)


@pytest.mark.feature("FILTER.text_query")
@_node
def test_t34_an_empty_query_keeps_every_row_and_its_opposite_none(node_session, tmp_path):
    """T34 (7.1): an empty query is no condition: on keeps every row, ¬ none. (The field is typed as one space: the
    page's field starts empty, so typing "" would change nothing; white space alone is an empty query.)"""
    v = np.array([0.1, 0.7, np.nan, 0.9] * 5)
    got = _run(node_session, tmp_path, "t34_empty", _query_page(v, "return v > 0.5"),
               {"name": "q", "query": " ", "states": ["¬", "on"]})
    bad = _check_states(got, lambda s: O.query_rows(np.ones(len(v), bool), s), O.THREE, O.QUERY_TEXTS, "on", None)
    assert not bad, "empty query: " + "; ".join(bad)


@pytest.mark.feature("FILTER.text_query")
@_node
def test_t34_an_invalid_query_keeps_its_marking_in_every_state(node_session, tmp_path):
    """T34 (7.1): a query that does not compile keeps its problem marking (PHASE_5 group 6c) when the popup changes
    state; no page error."""
    v = np.array([0.1, 0.7, 0.9] * 5)
    got = _run(node_session, tmp_path, "t34_invalid", _query_page(v, "return v > 0.5"),
               {"name": "q", "query": "return v >", "states": ["¬", "off", "on"]})
    bad = [f"state {s['state']}: the query field lost its problem marking" for s in got["steps"] if not s["marked"]]
    assert not bad, "; ".join(bad)


# ============================================================================================== T13, T17 for stage 2
@UNIT
@pytest.mark.feature("FILTER.select")
@pytest.mark.parametrize("kind", ["select", "multiSelect"])
@pytest.mark.parametrize("options,page_options,label", [
    ({}, {}, "+∅"), ({"missing": "reject"}, {}, "−∅"), ({}, {"missing": "reject"}, "−∅"),
    ({"missing": "include"}, {"missing": "reject"}, "+∅"), ({"outside": True}, {}, "¬+∅"),
    ({"missing": "only"}, {}, "∅"), ({"toggleable": True}, {}, "off"), ({"toggleable": False, "missing": "only"}, {}, "off"),
], ids=["default", "local_reject", "page_reject", "local_wins", "outside", "only", "toggleable", "toggleable_first"])
def test_t13_t17_the_start_state_of_a_list_control(kind, options, page_options, label):
    """T13, T17 (6.4 for lists): the options `missing`, `outside`, `toggleable` and the page-wide `missing` set the
    popup's start label by the order of 6.4 (toggleable, missing='only', outside, missing); the filter's own state
    agrees; the old 70 px "disable" button is gone."""
    page = _build(_frame(c=_text()), [[kind, ["c"], options]], **page_options)
    ds = [d for d in _models(page, "Dropdown") if d.name == "popup:c"]
    if not ds:
        raise AssertionError(NO_POPUP)
    assert ds[0].label == label, f"{kind} {options} {page_options}: starts at {ds[0].label!r}, expected {label!r}"
    old = [t for t in _models(page, "Toggle") if t.label == "disable"]
    assert not old, "the old 'disable' button is still there"
    from RootInteractive.InteractiveDrawing.bokeh.MultiSelectFilter import MultiSelectFilter
    f = [m for m in page.pAll.select({"type": MultiSelectFilter}) if m.name == "c"]
    assert len(f) == 1, "the list filter is not named after its control"
    active, missing, outside = O.PROPERTIES[label]
    assert f[0].active == active and (missing is None or f[0].missing == missing) \
        and (outside is None or f[0].outside == outside), f"the filter's state {f[0].active, f[0].missing, f[0].outside}"


@UNIT
@pytest.mark.feature("FILTER.select")
@pytest.mark.parametrize("kind", ["select", "multiSelect"])
def test_t13_list_options_are_refused_by_name(kind):
    """T13 (6.4 for lists): an unknown `missing`, a non-boolean `outside`, and missing='only' on a column Python proves
    has no missing value are refused, naming the control."""
    df = _frame(c=_text(), k=np.array(["a", "b", "c"] * 40, dtype=object))
    _refused(lambda: _raw_build(df, [[kind, ["c"], {"missing": "drop"}]]), [_named("c"), "drop"], "missing='drop'")
    _refused(lambda: _raw_build(df, [[kind, ["c"], {"outside": "yes"}]]), [_named("c"), "outside"], "outside='yes'")
    _refused(lambda: _raw_build(df, [[kind, ["k"], {"missing": "only"}]]), [_named("k"), "only"],
             "missing='only' on a text column without missing values")


@UNIT
@pytest.mark.feature("FILTER.select")
@pytest.mark.parametrize("kind", ["select", "multiSelect"])
def test_t31_t32_a_column_without_missing_values_has_three_items(kind):
    """7.1: a list control on a column Python proves has no missing value (a text column without None, an integer
    column) has three items: off, on, ¬."""
    df = _frame(k=np.array(["a", "b", "c"] * 40, dtype=object), i=np.arange(120, dtype=np.int64) % 4)
    page = _build(df, [[kind, ["k"]], [kind, ["i"]]])
    for name in ("k", "i"):
        ds = [d for d in _models(page, "Dropdown") if d.name == f"popup:{name}"]
        if not ds:
            raise AssertionError(NO_POPUP)
        menu = [m[1] for m in ds[0].menu]
        assert menu == O.THREE, f"{kind} on {name}: items {menu}, expected {O.THREE}"


@UNIT
@pytest.mark.feature("FILTER.text_query")
def test_t17_the_text_query_toggleable_starts_off_and_has_no_disable_button():
    """T17 (7.1): a toggleable text query starts off in its popup; the old 'disable' button is gone."""
    page = _query_page(np.array([0.1, 0.7, 0.9] * 5), "return v > 0.5", toggleable=True)
    ds = [d for d in _models(page, "Dropdown") if d.name == "popup:q"]
    if not ds:
        raise AssertionError(NO_POPUP)
    assert ds[0].label == "off", f"starts at {ds[0].label!r}"
    assert not [t for t in _models(page, "Toggle") if t.label == "disable"], "the old 'disable' button is still there"


REFUSE_JS = _wrap(r"""
  const f = listFilter(arg.name);
  const before = listProps(f), rows = ownRows(f).vector, out = {before, cases: []};
  for (const bad of [{outside: true, missing: 'drop'}, {outside: true, missing: null}, {outside: true, missing: undefined}]) {
    let refused = false;
    try { f.setv(bad) } catch (e) { refused = true }
    out.cases.push({given: String(bad.missing), refused, props: listProps(f), same_rows: JSON.stringify(ownRows(f).vector) === JSON.stringify(rows)});
  }
  return out""")


@pytest.mark.feature("FILTER.select")
@_node
def test_t13_the_list_filter_refuses_an_invalid_missing_value_before_anything_changes(node_session, tmp_path):
    """T13 for stage 2 (7.3; review item R03 of stage 1b, fixed here for the list filters): `setv` with an unknown
    `missing` ('drop'), null, or an explicitly given undefined is refused, and the other property given in the same
    call (`outside`) is not changed: the filter's state and rows stay as they were."""
    page = _build(_frame(c=_text()), [["multiSelect", ["c"]]])
    p, report = _node_page(node_session, tmp_path, "list_t13_refuse", page)
    got = _eval(p, report, REFUSE_JS, {"name": "c", "single": True})
    assert "error" not in got, got.get("error")
    bad = [f"missing={c['given']}: refused {c['refused']}, state {c['props']}, rows kept {c['same_rows']}"
           for c in got["cases"] if not (c["refused"] and c["props"] == got["before"] and c["same_rows"])]
    if got["before"]["missing"] is None:
        bad.insert(0, "the list filter has no property `missing` (stage 2b adds it)")
    assert not bad, "; ".join(bad)


# ============================================================================================== T6 for stage 2
INVARIANCE_JS = _wrap(r"""
  const f = listFilter(arg.name);
  const w = widgetOf(arg.widget, arg.title);
  return {value: Array.isArray(w.value) ? Array.from(w.value) : w.value, rows: selected(), own: ownRows(f)}""")


@pytest.mark.feature("FILTER.select")
@_node
@pytest.mark.parametrize("kind,widget", [("select", "Select"), ("multiSelect", "MultiSelect")])
def test_t6_a_list_control_without_missing_values_keeps_todays_rows(node_session, tmp_path, kind, widget):
    """T6 for stage 2 (invariance): on a column without missing values, the default state keeps the rows of the
    default selection, as today (select: its first entry; multiSelect: every entry). Passes today."""
    k = np.array(["a", "b", "c"] * 40, dtype=object)
    page = _build(_frame(k=k), [[kind, ["k"]]])
    p, report = _node_page(node_session, tmp_path, f"list_t6_{kind}", page)
    got = _eval(p, report, INVARIANCE_JS, {"name": "k", "single": True, "widget": widget, "title": "k"})
    assert "error" not in got, got.get("error")
    value = got["value"] if isinstance(got["value"], list) else [got["value"]]
    want = O.rows(k, "on", value)
    assert got["rows"] == want and got["own"]["vector"] == want, \
        f"{kind}: the table keeps {len(got['rows'])} rows, the filter {len(got['own']['vector'])}, numpy {len(want)}"


@pytest.mark.feature("FILTER.multiSelectBitmask")
@_node
@pytest.mark.parametrize("how", ["any", "all", "whitelist", "neither", "eq"])
def test_t6_the_bitmask_default_keeps_todays_rows(node_session, tmp_path, how):
    """T6 for stage 2 (invariance): a bit-mask control in its default selection keeps its mode's rows, as today."""
    v = np.tile(BITS, 5)
    page = _build(_frame(flags=v), [["multiSelectBitmask", ["flags"], {"mapping": MAPPING, "how": how, "title": "flags"}]])
    p, report = _node_page(node_session, tmp_path, f"list_t6_bits_{how}", page)
    got = _eval(p, report, INVARIANCE_JS, {"name": "flags", "single": True, "widget": "MultiSelect", "title": "flags"})
    assert "error" not in got, got.get("error")
    want = O.bitmask_rows(v, how, MAPPING, got["value"], "on")
    assert got["rows"] == want and got["own"]["vector"] == want, \
        f"mode {how}: the table keeps {len(got['rows'])} rows, the filter {len(got['own']['vector'])}, numpy {len(want)}"


# ============================================================================================== the oracle itself
@UNIT
@pytest.mark.feature("FILTER.select")
def test_the_oracle_gives_the_rows_of_the_proposals_fixture():
    """The table of 7.2 (COMPUTED by GPT42.RI): the column ['pi', 'K', 'p', None, 'nan'], the list ['pi', 'K'], both
    selected."""
    want = {"off": [0, 1, 2, 3, 4], "+∅": [0, 1, 3], "−∅": [0, 1], "¬+∅": [2, 3, 4], "¬−∅": [2, 4], "∅": [3]}
    got = {s: O.rows(FIXTURE, s, ["pi", "K"], ["pi", "K"]) for s in O.SIX}
    assert got == want, got
    assert O.entries(np.array([1.0, np.nan, np.inf, -np.inf, 1.0])) == ["1.0"]
    assert O.bitmask_rows([0, -1, 5], "any", MAPPING, ["a"], "on") == [1, 2]
