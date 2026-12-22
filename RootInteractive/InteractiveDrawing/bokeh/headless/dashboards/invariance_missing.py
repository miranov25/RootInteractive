"""PHASE_5_4 iteration 2a: the invariance page D4 "missing values and popups", its reference and its witness rows
(Claude10.RI, 2026-12-18; combined implementation proposal v0.1, approved 2026-12-18).

In plain words: a RootInteractive page with one control of each kind, every control with its popup (off, inside or
outside, missing values kept or removed, only missing), on 20,011 rows of exact numbers. The tests set the controls,
read the rows, the counts and the histograms of the page, and compare them with this module's reference, computed with
numpy from the original typed data and the requested settings only (never from the page's output). The same page can
be opened by a person: its first tab, "Invariances", explains what to check by eye.

The tables (built by `tables`, deterministic):
- main, 20,011 rows = 625 full words of 32 rows and a last word of 11 rows (21 unused bits). `rid` is a unique row id.
  - x in [0, 32) and y in [0, 16): finite multiples of 1/8 (the figures);
  - a (range control), s (single-value slider), d (spinner pair): multiples of 1/8 with NaN, +inf and -inf;
  - t1 (select) and t2 (multiple list): texts with genuine missing values (None), the empty text "" and the literal
    text "nan" (both ordinary values);
  - f: raw integer bit masks (a bit-mask control, "any" of a=1, b=2, c=4), with 0, -1 and 8;
  - qv: numbers with NaN, read by the text query "return qv > 5" (true / false);
  - w (weights 0.5 .. 2, nonnegative) and ws (signed weights 2, -1, 1, -1);
- other, 20,011 rows: rid, x and a2 with other values, its own range control (a second table of the same length:
  a mistaken table association changes its rows).
- The first WITNESS rows are built by hand: for every control, rows that are inside, outside and missing for that
  control and pass every other control in the conditioned state (missing values elsewhere are kept by the default
  state "+∅", the bit mask is 7, the query is true), so every part of every partition holds rows in the isolated and
  in the combined mode. `witness_parts` proves it with the reference before any browser test runs.

Exact sums (approval 3.4): every value and weight is a multiple of 1/8 with |value| <= 32, and 20,011 rows give a
scaled sum below 2**53 by a wide margin (`exact_sums` checks the accumulated bound).

Build the page yourself:

    python -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.invariance_dashboards missing \\
        --rows 20011 --output /tmp/invariance_missing.html
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..oracles import list_states as LS
from ..oracles import range_states as RS
from ..oracles import statistics as ST
from . import invariance_compare as C
from . import invariance_oracle as O

ROWS = 20_011
STEP = 0.125
WITNESS = 96
LABELS = ["pi", "K", "p", "e"]
T2_LABELS = ["c0", "c1", "c2", "c3", "c4", "c5"]
BITS = {"a": 1, "b": 2, "c": 4}
QUERY = "return qv > 5"
NBINS = 16                      # the bin-count parameter at load
NBINS_RANGE = (4, 64)

# the popup state codes (bokehTools._makeControlPopup)
SIX = ("off", "+∅", "−∅", "¬+∅", "¬−∅", "∅")
THREE = ("off", "on", "¬")
RANGE_CODE = {"off": "off", "+∅": "+0", "−∅": "-0", "¬+∅": "~+0", "¬−∅": "~-0", "∅": "0", "on": "+0", "¬": "~+0"}


@dataclass(frozen=True)
class Control:
    """One control of D4: its name (the popup is popup:<name>), kind, table and column, and its conditioned cut."""
    name: str
    kind: str               # range, slider, spinnerRange, select, multiSelect, bitmask, query
    table: str
    column: str
    states: tuple
    cut: object             # the conditioned value: (lo, hi), a value, a label, a list of labels, or None (query)
    background: str         # the conditioned popup state in the combined mode


CONTROLS = [
    Control("a", "range", "main", "a", SIX, (3.0, 9.0), "+∅"),
    Control("s", "slider", "main", "s", SIX, 4.0, "+∅"),
    Control("d", "spinnerRange", "main", "d", SIX, (2.0, 7.5), "+∅"),
    Control("t1", "select", "main", "t1", SIX, "pi", "+∅"),
    Control("t2", "multiSelect", "main", "t2", SIX, ["c0", "c1", "c2"], "+∅"),
    Control("f", "bitmask", "main", "f", THREE, ["a"], "on"),
    Control("q", "query", "main", "qv", THREE, None, "on"),
    Control("other.a2", "range", "other", "a2", SIX, (4.0, 10.0), "+∅"),
]
BY_NAME = {c.name: c for c in CONTROLS}
SLIDER = {"s": (0.0, 8.0, 0.5)}           # the slider's start, end and step: it keeps value +- step/2


# ------------------------------------------------------------------ the tables
def _eighths(i, mult, mod, shift=0):
    return (((i * mult + shift) % mod) / 8.0).astype(np.float64)


def tables(rows: int = ROWS, variant: str = "base") -> Dict[str, pd.DataFrame]:
    """The two tables. variant "base" is the page's data; "changed" has the same length and other values (used for
    the replacement of a table by one of the same length)."""
    if rows < 2 * WITNESS:
        raise ValueError(f"D4 needs at least {2 * WITNESS} rows")
    i = np.arange(rows, dtype=np.int64)
    k = 1 if variant == "base" else 3                       # the changed variant shifts every generated value
    main = pd.DataFrame({
        "rid": i,
        "x": _eighths(i, 37, 256, k),
        "y": _eighths(i, 11, 128, k),
        "a": _eighths(i, 13 * k, 128, i // 97),
        "s": _eighths(i, 7, 64, k),
        "d": _eighths(i, 5, 96, k),
        "qv": _eighths(i, 3 * k, 80),
        "w": (1 + i % 4) / 2.0,
        "ws": np.array([2.0, -1.0, 1.0, -1.0])[(i + k) % 4],
        "f": np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, 8], dtype=np.int64)[(i + k) % 10],
    })
    main.loc[i % 31 == 7, "a"] = np.nan
    main.loc[i % 31 == 8, "a"] = np.inf
    main.loc[i % 31 == 9, "a"] = -np.inf
    main.loc[i % 29 == 3, "s"] = np.nan
    main.loc[i % 37 == 5, "d"] = np.nan
    main.loc[i % 37 == 6, "d"] = -np.inf
    main.loc[i % 17 == 1, "qv"] = np.nan
    t1 = np.array(LABELS, dtype=object)[(i + k) % 4]
    t1[i % 23 == 4] = None
    t1[i % 23 == 5] = ""
    t1[i % 23 == 6] = "nan"
    t2 = np.array(T2_LABELS, dtype=object)[((i + k) // 3) % 6]
    t2[i % 19 == 2] = None
    t2[i % 19 == 3] = ""
    main["t1"], main["t2"] = t1, t2
    other = pd.DataFrame({"rid": i, "x": _eighths(i, 41, 256, k), "a2": _eighths(i, 29, 128, 3 * k)})
    other.loc[i % 43 == 11, "a2"] = np.nan
    _witness(main, other)
    return {"main": main, "other": other}


def _neutral(row: dict) -> dict:
    """A row that every control of the main table keeps in its conditioned state: missing where a missing value is
    kept (+∅), the bit mask 7 (any of a), the query true."""
    base = {"a": np.nan, "s": np.nan, "d": np.nan, "t1": None, "t2": None, "f": 7, "qv": 8.0}
    base.update(row)
    return base


# for each control: rows inside, outside and missing for it, neutral for the others (three of each)
_WITNESS_ROWS = {
    "a": [{"a": 3.0}, {"a": 9.0}, {"a": 6.0}, {"a": 2.875}, {"a": 9.125}, {"a": 15.875},
          {"a": np.nan}, {"a": np.inf}, {"a": -np.inf}],
    "s": [{"s": 3.75}, {"s": 4.25}, {"s": 4.0}, {"s": 3.625}, {"s": 4.375}, {"s": 0.0},
          {"s": np.nan}, {"s": np.inf}, {"s": -np.inf}],
    "d": [{"d": 2.0}, {"d": 7.5}, {"d": 5.0}, {"d": 1.875}, {"d": 7.625}, {"d": 11.875},
          {"d": np.nan}, {"d": np.inf}, {"d": -np.inf}],
    "t1": [{"t1": "pi"}, {"t1": "pi"}, {"t1": "pi"}, {"t1": "K"}, {"t1": ""}, {"t1": "nan"},
           {"t1": None}, {"t1": None}, {"t1": None}],
    "t2": [{"t2": "c0"}, {"t2": "c1"}, {"t2": "c2"}, {"t2": "c3"}, {"t2": ""}, {"t2": "c5"},
           {"t2": None}, {"t2": None}, {"t2": None}],
    "f": [{"f": 1}, {"f": 3}, {"f": -1}, {"f": 0}, {"f": 2}, {"f": 8}],
    "q": [{"qv": 5.125}, {"qv": 9.875}, {"qv": 7.0}, {"qv": 5.0}, {"qv": 0.0}, {"qv": np.nan}],
}


def _witness(main: pd.DataFrame, other: pd.DataFrame) -> None:
    rows = [_neutral(r) for name in ("a", "s", "d", "t1", "t2", "f", "q") for r in _WITNESS_ROWS[name]]
    # the other table: inside, outside, missing for its control
    o = [4.0, 10.0, 7.0, 3.875, 10.125, 0.0, np.nan, np.nan, np.nan]
    assert len(rows) <= WITNESS
    for r, row in enumerate(rows):
        for c, v in row.items():
            main.at[r, c] = v
    for r, v in enumerate(o):
        other.at[r, "a2"] = v


def table_sha256(t: Dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for name in sorted(t):
        for c in t[name].columns:
            h.update(f"{name}.{c}\n".encode())
            col = t[name][c]
            if col.dtype.kind in "fiub":
                h.update(np.ascontiguousarray(col.to_numpy(dtype=np.float64), dtype="<f8").tobytes())
            else:
                h.update("\x1f".join("\x00" if v is None else str(v) for v in col.tolist()).encode())
    return h.hexdigest()


# ------------------------------------------------------------------ the page
HISTOGRAMS = [
    {"name": "hx", "variables": ["x"], "nbins": "nb", "range": [0, 32]},
    {"name": "hxw", "variables": ["x"], "nbins": 16, "range": [0, 32], "weights": "w"},
    {"name": "hxs", "variables": ["x"], "nbins": 16, "range": [0, 32], "weights": "ws"},
    {"name": "hxy", "variables": ["x", "y"], "nbins": [16, 16], "range": [[0, 32], [0, 16]], "axis": [1],
     "unbinned_projections": True},
    {"name": "hid", "variables": ["rid"], "nbins": 10, "range": [0, ROWS]},
    {"name": "hox", "variables": ["x"], "nbins": 16, "range": [0, 32], "source": "other"},
]
# (name, column, nbins as a number or the parameter, range, weights column or None, table)
HIST_SPEC = {"hx": ("x", "nb", (0.0, 32.0), None, "main"), "hxw": ("x", 16, (0.0, 32.0), "w", "main"),
             "hxs": ("x", 16, (0.0, 32.0), "ws", "main"), "hid": ("rid", 10, (0.0, float(ROWS)), None, "main"),
             "hox": ("x", 16, (0.0, 32.0), None, "other")}
PROFILE = ("hxy_1", ("x", "y"), (16, 16), ((0.0, 32.0), (0.0, 16.0)))


def widgets() -> list:
    return [
        ["range", ["a", 0.0, 16.0], {"name": "a", "bins": 128}],
        ["slider", ["s", SLIDER["s"][0], SLIDER["s"][1]], {"name": "s", "bins": 16}],
        ["spinnerRange", ["d", 0.0, 12.0], {"name": "d", "bins": 96}],
        ["select", ["t1"], {"name": "t1"}],
        ["multiSelect", ["t2"], {"name": "t2"}],
        ["multiSelectBitmask", ["f"], {"mapping": BITS, "how": "any", "title": "f", "name": "f"}],
        ["textQuery", {"name": "q", "value": QUERY}],
        ["range", ["other.a2", 0.0, 16.0], {"name": "other.a2", "bins": 128}],
        ["slider", ["nb"], {"name": "nb"}],
    ]


EXPLANATION = """<h3>D4: missing values and popups (PHASE_5_4 invariance page)</h3>
<p>Every control has a popup (the small button at its title): off; inside or outside (¬); missing values kept (+∅)
or removed (−∅); only missing (∅). For one control, with the others as they are, three states split the rows that
"off" keeps into parts that do not overlap: <b>inside −∅ + outside −∅ + only missing = off</b>. Check it by eye:
note the table line and the histogram "rows by id" for each of the four states; the three parts add up to "off", bin
by bin. Also: +∅ = −∅ + only missing. The bit-mask control and the text query have on and ¬: on + ¬ = off.</p>
<p>The slider "nb" changes the number of bins of the first histogram over the same range [0, 32): its total does not
change. Rows with a missing value of a control are counted on its title row (∅) whatever its state.</p>"""


def page_arrays(rows: int = ROWS):
    figures = [
        [["bin_center"], ["bin_count"], {"source": "hx", "name": "f_hx", "plotTitle": "x (bins: nb)"}],
        [["bin_center"], ["bin_count"], {"source": "hxw", "name": "f_hxw", "plotTitle": "x weighted by w"}],
        [["bin_center"], ["bin_count"], {"source": "hxs", "name": "f_hxs", "plotTitle": "x weighted by ws (signed)"}],
        [["bin_center_0"], ["mean"], {"source": "hxy_1", "name": "f_hxy", "errY": "std", "plotTitle": "profile of y"}],
        [["bin_center"], ["bin_count"], {"source": "hid", "name": "f_hid", "plotTitle": "rows by id"}],
        [["bin_center"], ["bin_count"], {"source": "hox", "name": "f_hox", "plotTitle": "other: x"}],
        ["selectionTable", {"name": "seltab"}],
        [["x"], ["a2"], {"source": "other", "name": "f_oa2", "plotTitle": "other: a2 against x"}],
        [["x"], ["qv"], {"name": "f_qv", "plotTitle": "qv against x (read by the text query)"}],
    ]
    hist = [dict(h) for h in HISTOGRAMS]
    for h in hist:
        if h["name"] == "hid":
            h["range"] = [0, rows]
    layout = {"Invariances": [[4, 0], [1, 2], {"plot_height": 260}], "Profile and other table": [[3, 5, 7], [8],
              {"plot_height": 260}], "Selection table": [[6], {"plot_height": 300}]}
    widget_layout = {"Main table": [["a", "s", "d"], ["t1", "t2", "f"], ["q", "nb"]], "Other table": [["other.a2"]]}
    params = [{"name": "nb", "value": NBINS, "range": list(NBINS_RANGE)}]
    return figures, hist, layout, widget_layout, params


def build_page(output: Path, rows: int = ROWS) -> dict:
    """Build D4 into `output` (inline resources) and write <output>.manifest.json."""
    import bokeh
    from bokeh.io import save
    from bokeh.models import Div
    from bokeh.layouts import column
    from bokeh.plotting import output_file
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from ..engine import compile_cache
    compile_cache.install()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    t = tables(rows)
    figures, hist, layout, widget_layout, params = page_arrays(rows)
    output_file(str(output), mode="inline", title="RootInteractive invariance dashboard D4: missing values and popups")
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(t["main"], None, figures, widgets(), histogramArray=hist, layout=layout,
                                        widgetLayout=widget_layout, parameterArray=params,
                                        sourceArray=[{"name": "other", "data": t["other"]}],
                                        statisticsCheck="full")
    finally:
        sa.show = show
    save(column(Div(text=EXPLANATION, name="explanation", width=900), page.pAll), filename=str(output),
         title="RootInteractive invariance dashboard D4: missing values and popups")
    manifest = {"dashboard": "D4 missing values and popups", "rows": rows, "table_sha256": table_sha256(t),
                "page": output.name, "page_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "page_bytes": output.stat().st_size, "seconds": round(time.perf_counter() - t0, 2),
                "versions": {"python": sys.version.split()[0], "bokeh": bokeh.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__}}
    Path(str(output) + ".manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ the reference
def missing_count(t: Dict[str, pd.DataFrame], c: Control) -> Optional[int]:
    if c.kind in ("bitmask", "query"):
        return None
    v = t[c.table][c.column].to_numpy()
    return int(LS.missing(v).sum())


def kept(t: Dict[str, pd.DataFrame], c: Control, state: str, value=None) -> np.ndarray:
    """The rows (True/False) control c keeps in `state` with `value` (its conditioned cut when None), from the
    original typed data and the requested settings only."""
    value = c.cut if value is None else value
    v = t[c.table][c.column].to_numpy()
    n = len(v)
    if state == "off":
        return np.ones(n, dtype=bool)
    if c.kind in ("range", "spinnerRange"):
        lo, hi = value
        return RS.kept(v, lo, hi, RANGE_CODE[state])
    if c.kind == "slider":
        _start, _end, step = SLIDER[c.name]
        return RS.kept(v, value - step / 2, value + step / 2, RANGE_CODE[state])
    out = np.zeros(n, dtype=bool)
    if c.kind in ("select", "multiSelect"):
        labels = [value] if isinstance(value, str) else list(value)
        out[LS.rows(v, state, labels)] = True
    elif c.kind == "bitmask":
        out[LS.bitmask_rows(v, "any", BITS, list(value), state)] = True
    elif c.kind == "query":
        with np.errstate(invalid="ignore"):
            truth = np.asarray(v, np.float64) > 5
        out[LS.query_rows(truth, state)] = True
    return out


def selection(t, states: Dict[str, str], values: Dict[str, object] = None, table: str = "main") -> np.ndarray:
    """The rows a table keeps: the AND of its controls in `states` (a control not named is off)."""
    values = values or {}
    n = len(t[table])
    keep = np.ones(n, dtype=bool)
    for c in CONTROLS:
        if c.table == table and states.get(c.name, "off") != "off":
            keep &= kept(t, c, states[c.name], values.get(c.name))
    return keep


def conditioned_states(mode: str, focus: str) -> Dict[str, str]:
    """The background states: "isolated" - every other control off; "combined" - every other control at its
    conditioned cut in its background state."""
    if mode == "isolated":
        return {focus: "off"}
    return {c.name: c.background for c in CONTROLS if c.name != focus} | {focus: "off"}


def parts_of(c: Control) -> List[str]:
    return ["−∅", "¬−∅", "∅"] if c.states == SIX else ["on", "¬"]


def witness_parts(t, mode: str) -> Dict[str, Dict[str, int]]:
    """For each control: the number of rows in each part of its partition, in `mode`. Every one must be > 0."""
    out = {}
    for c in CONTROLS:
        base = selection(t, conditioned_states(mode, c.name), table=c.table)
        out[c.name] = {s: int((base & kept(t, c, s)).sum()) for s in parts_of(c)}
        out[c.name]["off"] = int(base.sum())
    return out


def statistics(t, states: Dict[str, str], values: Dict[str, object] = None, table: str = "main") -> dict:
    """The numbers the page must show for `table`: its line and, per control, selected, rejected, missing and only
    here (oracles/statistics.py)."""
    values = values or {}
    cs = [c for c in CONTROLS if c.table == table]
    passes = [kept(t, c, states.get(c.name, "off"), values.get(c.name)) for c in cs]
    got = ST.counts(passes, [missing_count(t, c) for c in cs])
    got["names"] = [c.name for c in cs]
    return got


def histogram(t, name: str, keep: np.ndarray, nbins: int = None) -> dict:
    """The page's histogram `name` for the rows `keep`, by the independent histogram reference of group 7
    (invariance_oracle.histogram: the page's documented edge rule on fixed ranges; non-finite and out-of-range values
    are not counted)."""
    col, nb, (lo, hi), weights, table = HIST_SPEC[name]
    nb = int(nbins if nbins is not None else (NBINS if nb == "nb" else nb))
    v = t[table][col].to_numpy(dtype=np.float64)
    w = None if weights is None else t[table][weights].to_numpy(dtype=np.float64)
    h = O.histogram([v], [nb], keep, weights=w, ranges=[(lo, hi)])
    return {"nbins": [nb], "edges": [np.asarray(h["edges"][0], np.float64)], "count": np.asarray(h["count"], np.float64)}


def profile(t, keep: np.ndarray) -> dict:
    """The profile hxy_1 (y along the x bins) for the rows `keep`: entries, mean and std. The page's estimator is the
    unbinned profile (unbinned_projections: the mean and the population standard deviation of the rows' own y values
    in each x bin), as the group 7 reference computes it and its test T14 checks it; the mean and the width are compared
    with the declared relative tolerance 1e-12 (summation order), the entries exactly."""
    _name, (cx, cy), nbins, ranges = PROFILE
    m = t["main"]
    p = O.profile([m[cx].to_numpy(np.float64), m[cy].to_numpy(np.float64)], list(nbins), keep, 1, [], ranges=list(ranges))
    edges = np.linspace(ranges[0][0], ranges[0][1], nbins[0] + 1)
    entries = np.asarray(p["entries"], np.float64)
    return {"nbins": [nbins[0]], "edges": [edges], "count": entries, "entries": entries,
            "mean": np.asarray(p["mean"], np.float64), "std": np.asarray(p["std"], np.float64)}


def exact_sums(t) -> None:
    """Approval 3.4: the accumulated magnitude of every weighted sum stays below 2**53 in units of 1/8."""
    m = t["main"]
    for col in ("x", "y", "w", "ws"):
        C.exact_sum_bound(m[col].to_numpy(), f"main.{col}")
    C.exact_sum_bound(m["x"].to_numpy() * m["w"].to_numpy(), "main.x*w", scale=64)
    C.exact_sum_bound(m["x"].to_numpy() * m["ws"].to_numpy(), "main.x*ws", scale=64)
