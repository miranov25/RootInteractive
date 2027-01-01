"""PHASE_5_3 stage 1: the tests of a facet grid with groups drawn from ONE histogram, written before the code.

In plain words.
- A facet grid shows one profile (the median or the mean of Y in bins of X) in many cells, one line per group in each
  cell. Today the compiler writes one histogram per cell and C x G columns of 0/1 weights ("the old way"). Stage 2
  adds the native way: one histogram over Y, X, the facet and the group variables, and one figure entry with the keys
  facet_by and group_by (proposal v0.6, section 4). The grid draws dfdraw's statistics (v0.6, section 3.3): std
  with n - 1, the error bar sem, the median by numpy's "linear" (with weights dfdraw's "inverted_cdf" or "linear"),
  and one value in a bin gives no std and no sem, or 0 with one_row_std="zero" (the Architect, 2027-01-01; before: 0).
- Weights in all three forms (none, one column, a vector) and selection vectors: each curve is one weight series of
  the same histogram, an alias computed in the browser, with its kind ("unweighted" or "weighted").
- Every test of the native way fails today with exactly one named reason: the page builds, the keys facet_by and
  group_by are silently ignored, and the entry gives one figure instead of the cells (KnownDefect, a strict expected
  failure). Since stage 2 they are ordinary tests.
- Test N13 fails today for a second reason, on an ordinary profile too: every selection change cuts all rows into
  bins again (HistoNdCDS.ts: change_selection marks the range stale, update_range marks the bins dirty).
- The parts on today's way already run and pass: they show that the oracles, the readers and the old way agree.
- Every expected failure is matched to its own exact signature: the missing grid as the page builder shows it, or,
  for a few refusals, today's exact exception, message and place, for that case only (review of part 2, F1).
- The numbers are judged against independent oracles (review C-V4-8): dfdraw's statistics written again in numpy
  (facet_grid_native.dfdraw_profile; dfdraw is not imported), the group 7 oracle (invariance_oracle.profile, today's
  statistics) and plain numpy sums. Old way against new way to the last bit is a strict extra check (entries and mean),
  never the reference.

The tests (v0.4 numbering; the review's comments C-V4-1 to C-V4-9 inside them):
  N1  every bin's numbers equal the oracle; each line draws its cell and group      N2  empty cells and groups
  N3  rows outside the grid are counted nowhere                                       N4  min_entries
  N5  a selection changed and set back                                                N6  old way against new way
  N7  one histogram and one set of per-row arrays                                     N9  float16 decodes
  N10 a cell chosen by its bin number                                                 N11 the grid adds up to the plain profile
  N12 showing and hiding groups recomputes nothing                                    N13 a selection change keeps the bins
  N14 the checks in Python, refused by name                                           N15 the bin numbers
  N16 a 7-dimension histogram
  W1-W12 weights, weight vectors and selection vectors (W9 in Chromium)
  B1 the drawn grid, B2 the group control, B8 a live number of X bins, B9 the same lines as today (Chromium; B4, no
  page error, is checked in each). B3 memory and B7 10^7 rows: test_headless_facet_grid_native_heavy.py.
  N8 (Node times) is not a test here: the stage 0 benchmark reports Node's times (decision D3a, review C-V4-9).
Author: Claude10.RI, 2026-12-05.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .dashboards import facet_grid_native as F
from .dashboards import invariance_oracle as io
from .engine.runner import SET_JS, SETTLE_ROUNDS


class KnownDefect(AssertionError):
    """Raised only when production shows the exact signature of a registered defect or missing feature."""


def known_defect(condition: bool, message: str) -> None:
    if condition:
        raise KnownDefect(message)


STRICT = dict(strict=True, raises=KnownDefect)
UNIT = pytest.mark.headless_unit
ROWS = 200_000                       # the numbers (v0.4 section 5)
ROWS_SMALL = 50_000                  # the other grids and the control tests


def _node(*marks):
    def wrap(f):
        for m in reversed([pytest.mark.node_histograms, pytest.mark.backend("node"), pytest.mark.layer("integration"),
                           pytest.mark.feature("HIST.facet_grid_native")] + list(marks)):
            f = m(f)
        return f
    return wrap


def _browser(f):
    for m in reversed([pytest.mark.browser_display, pytest.mark.feature("HIST.facet_grid_native")]):
        f = m(f)
    return f


_TABLES = {}


def _table(rows=ROWS, sparse=False) -> pd.DataFrame:
    key = (rows, sparse)
    if key not in _TABLES:
        _TABLES[key] = F.table(rows, sparse=sparse)
    return _TABLES[key].copy()


def _dict_rule_refusal(quantile_method) -> tuple:
    """Today's exact refusal of a median rule per series (a dict as quantile_method): exception, message, place."""
    return ("ValueError", f"histogram 'hGrid': unknown quantile_method {quantile_method!r}; the accepted methods are "
                          f"'subbin', 'linear', 'inverted_cdf'", "bokehTools.py:checkQuantileMethod")


def _build_native(df, grid, compression, kw):
    """The native page; KnownDefect only for today's exact refusal of the rule per series this page asks for."""
    arrays = F.native_arrays(grid, **kw)
    err = F.build_error(df, arrays, compression)
    if err is not None:
        qm = arrays["histograms"][0].get("quantile_method")
        known_defect(isinstance(qm, dict) and err == _dict_rule_refusal(qm),
                     f"a median rule per series is not accepted yet (PHASE_5_3 stage 2): {err[1]}")
        raise AssertionError(f"the page does not build: {err}")
    return F.from_array(df, arrays, compression)


def _native(tmp_path, df, grid, name="native", compression="none", **kw):
    """The native page as JSON for Node; KnownDefect while facet_by / group_by do not exist."""
    obj = _build_native(df, grid, compression, kw)
    sig = F.missing_native(obj, grid)
    known_defect(sig is not None, sig or "")
    return F.write_json(obj, tmp_path / f"{name}.json")


STATS = ("entries", "count", "mean", "std", "sem", "sum_w2", "quantile_0")


def _projection_columns(grid, series=False):
    n = len(F.axes(grid))
    return (list(STATS) + [f"bin_center_{j}" for j in range(1, n)] + [f"bin_index_{j}" for j in range(1, n)]
            + (["weights"] if series else []))


def _read_projection(session, grid, hist=F.HIST, series=None):
    """The grid's profile; with `series`, only the rows of that weight series (curve)."""
    got = F.node_eval(session, F.PROJECTION_JS, [f"{hist}_0", _projection_columns(grid, series is not None)])
    missing = [k for k, v in got.items() if v is None]
    assert not missing, f"the projection {hist}_0 has no column {missing}"
    if series is None:
        return {k: F.decode_numbers(v) for k, v in got.items()}
    keep = np.asarray([str(x) for x in got["weights"]]) == series
    assert keep.any(), f"no rows of the series {series}"
    return {k: F.decode_numbers(v)[keep] for k, v in got.items() if k != "weights"}


def _lines(session, name=F.ENTRY):
    raw = F.node_eval(session, F.LINES_JS, [name])
    assert len(raw["names"]) == len(set(raw["names"])), "two lines with the same name (review F8)"
    got = raw["lines"]
    out = {}
    for key, v in got.items():
        parts = key.split(":")
        r, c = (int(x) for x in parts[0].split(","))
        out[(r, c) + tuple(int(x) for x in parts[1:])] = {
            "x": F.decode_numbers(v["x"]), "y": F.decode_numbers(v["y"]), "visible": v["visible"],
            "color": v["color"], "dash": v.get("dash")}
    return out


def _assert_projection(got, ref, what, weighted=False):
    """Every column the oracle has: entries and count exact (entries of a weighted curve = sum of weights: to 1e-9),
    the statistics to 1e-9 with an atol scaled to the data, NaN only where NaN."""
    if weighted:
        F.assert_close(got["entries"], ref["entries"], what + " entries")
    else:
        np.testing.assert_array_equal(got["entries"], np.asarray(ref["entries"], float), err_msg=what + " entries")
    if "count" in ref:
        np.testing.assert_array_equal(got["count"], np.asarray(ref["count"], float), err_msg=what + " count")
    for k in ("mean", "std", "sem", "sum_w2", "quantile_0"):
        if k in ref:
            F.assert_close(got[k], ref[k], f"{what} {k}")


def _assert_lines(lines, expected, what):
    assert sorted(lines) == sorted(expected), (what, sorted(set(lines) ^ set(expected))[:6])
    for key, (x, y) in expected.items():
        F.assert_close(lines[key]["x"], x, f"{what} line {key} x", rtol=1e-12)
        F.assert_close(lines[key]["y"], y, f"{what} line {key} y")


def _check_visibility(lines, names, shown):
    """Review F4: every expected line exists, no other, and each line's visibility is shown(key) - at every state."""
    assert set(lines) == set(names), ("not exactly the expected lines", len(lines), len(names),
                                      sorted(set(lines) ^ set(names))[:6])
    wrong = [k for k in names if bool(lines[k]["visible"]) != bool(shown(k))]
    assert not wrong, ("lines with the wrong visibility", wrong[:6])


def _check_lines_kept(lines, before, names, shown):
    """Review C3: after a show/hide change, the visibility is right (as _check_visibility) and every line keeps its X,
    Y, colour and dash exactly (NaN where NaN)."""
    _check_visibility(lines, names, shown)
    for key in names:
        for k in ("x", "y"):
            np.testing.assert_array_equal(lines[key][k], before[key][k], err_msg=f"{k} of {key} changed")
        for k in ("color", "dash"):
            assert lines[key][k] == before[key][k], (f"{k} of {key} changed", before[key][k], lines[key][k])


WIDGETS_JS = r"""() => window.__riH.encode(window.__riH.models()
  .filter(m => ['RangeSlider', 'Slider', 'MultiSelect', 'Select', 'MultiChoice'].includes(m.type))
  .map(m => [m.type, m.title, Array.isArray(m.value) ? Array.from(m.value) : m.value]))"""


# review R1 C, S1-5-R1C: the rows the histogram actually uses - its own copy `view` of the selection, which it counts
# (HistoNdCDS.view; null means every row when no filter is active) - and, separately, its filter's output. For each:
# the number selected among the table's rows, a hash (FNV-1a, both directions) of their 0/1 vector, and the selected
# entries past the table (the vectors are padded to whole words, as invariance_driver.bits reads them). An active
# filter without a view is reported as such (view_missing), never as a full selection.
MASK_JS = r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
  if (h == null || h.filter == null) return null;
  const n = h.source.get_length();
  const read = v => { let a = 0x811c9dc5, b = 0x050c5d1f, sel = 0, extra = 0;
    for (let i = 0; i < n; i++) {
      const x = v == null || v[i] ? 1 : 0; sel += x;
      a = Math.imul(a ^ x, 0x01000193) >>> 0; b = Math.imul(b ^ (v == null || v[n - 1 - i] ? 1 : 0), 0x01000193) >>> 0 }
    if (v != null) for (let i = n; i < v.length; i++) if (v[i]) extra++;
    return {selected: sel, hash: a.toString(16) + '-' + b.toString(16), padding_selected: extra}; };
  const active = !!h.filter.active, missing = active && h.view == null;
  const used = missing ? {selected: null, hash: null, padding_selected: null} : read(h.view);
  return {rows: n, selected: used.selected, hash: used.hash, padding_selected: used.padding_selected,
          view_missing: missing, filter_active: active, filter: read(h.filter.v_compute())}; }"""


def _full_selection(mask, n):
    """Review S1-5-R1C: at load every row of the table is used by the histogram (its view), and the view equals its
    filter's output."""
    assert mask is not None and not mask["view_missing"], ("no selection the histogram uses", mask)
    assert mask["rows"] == mask["selected"] == n, mask
    used = {k: mask[k] for k in ("selected", "hash", "padding_selected")}
    assert used == mask["filter"], ("the histogram's view differs from its filter", mask)


def _page_state(session, grid, series=False, arrays=False):
    """Review C3, R1: what a show/hide control must not change: the lines, the whole profile (every column of every
    row), the weight series of every profile row in order (not only their set) and their list, the rows the
    histogram selects, and the widgets' values. arrays=True: also whether the bin and sorted-row arrays are still the
    ones saved by SAVE_ARRAYS_JS, with the same contents - read at this state, not only at the end (R1 B)."""
    cols = _projection_columns(grid, series)
    got = F.node_eval(session, F.PROJECTION_JS, [f"{F.HIST}_0", cols])
    missing = [k for k, v in got.items() if v is None]
    assert not missing, f"the projection has no column {missing}"
    rows = [str(x) for x in got.pop("weights")] if series else None
    widgets = {(t, title): v for t, title, v in F.node_eval(session, WIDGETS_JS)}
    state = {"lines": _lines(session), "projection": {k: F.decode_numbers(v) for k, v in got.items()},
             "series_rows": rows, "series": sorted(set(rows)) if series else None,
             "mask": F.node_eval(session, MASK_JS), "widgets": widgets}
    if arrays:
        state["arrays"] = F.node_eval(session, SAME_ARRAYS_JS)
    return state


def _check_state(now, before, names, shown, control):
    """Review C3, R1: the lines as _check_lines_kept; the profile, the series of every row in order, the list of
    series, the selected rows and every widget other than the control (title `control`) unchanged; where read, the
    bin and sorted-row arrays the same arrays with the same contents."""
    _check_lines_kept(now["lines"], before["lines"], names, shown)
    assert sorted(now["projection"]) == sorted(before["projection"])
    for k, v in before["projection"].items():
        np.testing.assert_array_equal(now["projection"][k], v, err_msg=f"profile column {k} changed")
    assert now["series_rows"] == before["series_rows"], "the weight series of some profile rows changed"
    assert now["series"] == before["series"], ("the weight series changed", before["series"], now["series"])
    assert before["mask"] is not None and now["mask"] == before["mask"], ("the selected rows changed",
                                                                          before["mask"], now["mask"])
    other = {k: v for k, v in before["widgets"].items() if k[1] != control}
    assert {k: v for k, v in now["widgets"].items() if k[1] != control} == other, "another widget changed"
    if "arrays" in now:
        assert now["arrays"] is True, "the bin or sorted-row arrays changed (identity or contents)"


GRID_LINES = {(r, c, k) for r in range(4) for c in range(4) for k in range(5)}
CURVE_LINES = {(r, c, k, v) for r in range(4) for c in range(4) for k in range(5) for v in range(2)}


def _expected_bin_index(got, grid):
    """The ordinal bin number of each projection row from its centre, on the histogram's own axis numbering."""
    out = {}
    for j, (_, nb, rng) in enumerate(F.axes(grid)):
        if j == 0:
            continue
        width = (rng[1] - rng[0]) / nb
        out[j] = np.floor((got[f"bin_center_{j}"] - rng[0]) / width).astype(int)
    return out


def _settle(session, probes):
    return F.node_eval(session, "async ([p, r]) => await window.__riH.settle(p, r)", [probes, SETTLE_ROUNDS])


def _set_range(session, column, value, probes):
    r = F.node_eval(session, SET_JS, [column, list(value) if value != "full" else value, probes, SETTLE_ROUNDS])
    assert r.get("settled") is True and not r.get("error"), r


def _probes(hist=F.HIST):
    return [[f"{hist}_0", "entries", ["HistoNdProfile"]]]


def _mask(df, cuts):
    """Rows selected by range widgets: low <= v <= high, compared in float64 as in the page."""
    m = np.ones(len(df), bool)
    for col, (lo, hi) in cuts.items():
        v = df[col].to_numpy().astype(np.float64)
        m &= (v >= lo) & (v <= hi)
    return m


# ====================================================================================== Python only: the oracles
@UNIT
@pytest.mark.parametrize("grid", ["16x5", "4x3x2", "codes", "12cells"])
def test_the_two_oracles_agree(grid):
    """The group 7 oracle and plain numpy sums give the same entries, mean and std on every grid; the oracle's lines
    are one per cell and group. Not vacuous: the bins hold rows."""
    df = _table(ROWS_SMALL)
    g = F.GRIDS[grid]
    ref, chk = F.oracle(df, g), F.numpy_moments(df, g)
    np.testing.assert_array_equal(np.asarray(ref["entries"], float), chk["entries"])
    for k in ("mean", "std"):
        F.assert_close(ref[k], chk[k], k, rtol=1e-12)
    assert len(F.oracle_lines(ref, g)) == F.n_cells(g) * F.n_groups(g)
    assert (np.asarray(ref["entries"]) > 0).mean() > 0.9
    d = F.dfdraw_profile(df, g)                       # dfdraw's statistics: the same entries and means; std with n - 1
    np.testing.assert_array_equal(d["entries"], chk["entries"])
    F.assert_close(d["mean"], chk["mean"], "mean", rtol=1e-12)
    n = chk["entries"]
    F.assert_close(d["std"], np.where(n > 1, chk["std"] * np.sqrt(n / np.where(n > 1, n - 1, 1)),
                                      np.where(n == 1, 0.0, np.nan)), "std n - 1", rtol=1e-12)


@UNIT
def test_the_12_cell_centres_are_not_their_decimal_text():
    """N10's reason (review of v0.2, C3): on 12 bins of [0, 1.2] some float bin centres differ from the decimal text
    a page author would compare them with (0.15000000000000002 is not 0.15), so a cell is chosen by its bin number."""
    edges = np.linspace(0, 1.2, 13)
    centres = 0.5 * (edges[:-1] + edges[1:])
    assert any(c != float(f"{c:.2f}") for c in centres), centres


# ====================================================================================== N14: refused by name
def _refusal_cases():
    """{case: (figure options to add, histogram keys to replace, the word the refusal must name)} on the 16 x 5
    grid."""
    return {
        "a facet variable not in the histogram": ({"facet_by": ["fHadronicRate", "nope"]}, None, "facet_by"),
        "the profile's own axis Y as a facet": ({"facet_by": ["qMaxExpR0", "aTgl"]}, None, "facet_by"),
        "the figure's X as a facet": ({"facet_by": ["fFt0Occ", "aTgl"]}, None, "facet_by"),
        "three facet variables": ({"facet_by": ["fHadronicRate", "aTgl", "mdEdxExp"], "group_by": "fCutVar"},
                                  {"variables": ["qMaxExpR0", "fFt0Occ", "fHadronicRate", "aTgl", "mdEdxExp", "fCutVar"],
                                   "nbins": [8, 10, 4, 4, 5, 2],
                                   "range": [[0.5, 1.5], [0, 200000], [0, 50], [0, 1], [40, 100], [0, 1]]}, "facet_by"),
        "a variable in facet_by and in group_by": ({"group_by": "aTgl"}, None, "group_by"),
        "a facet axis without a given range": ({}, {"range": [[0.5, 1.5], [0, 200000], None, [0, 1], [40, 100]]},
                                               "range"),
        "a parameter as the number of facet bins": ({}, {"nbins": [8, 10, "nbinsF", 4, 5]}, "nbins"),
        "more than 10^6 dense bins": ({}, {"nbins": [8, 10, 100, 100, 20]}, "bins"),
        "an axis neither X nor a facet nor a group": ({}, {"variables": ["qMaxExpR0", "fFt0Occ", "fHadronicRate", "aTgl",
                                                                         "mdEdxExp", "fCutVar"],
                                                           "nbins": [8, 10, 4, 4, 5, 2],
                                                           "range": [[0.5, 1.5], [0, 200000], [0, 50], [0, 1],
                                                                     [40, 100], [0, 1]]}, "fCutVar"),
        "group_labels of the wrong length": ({"group_labels": ["a", "b"]}, None, "group_labels"),
        "group_colors of the wrong length": ({"group_colors": ["red"]}, None, "group_colors"),
        "group_shown naming a parameter without a list": ({"group_shown": "minEntries"}, None, "group_shown"),
        "columnHeadings of the wrong length": ({"facetGrid": {"columnHeadings": ["a", "b"]}}, None, "columnHeadings"),
        "the source is not a projection": ({"source": None}, None, "source"),
        "a uint8 code column with a range beyond 254.5": ({"group_by": "cat3"},
                                                          {"variables": ["qMaxExpR0", "fFt0Occ", "fHadronicRate", "aTgl",
                                                                         "cat3"],
                                                           "nbins": [8, 10, 4, 4, 300],
                                                           "range": [[0.5, 1.5], [0, 200000], [0, 50], [0, 1],
                                                                     [-0.5, 299.5]]}, "cat3"),
        # v0.6 section 4.9, item 5 (C-S1-04) and item 6 (weights and statistics)
        "groupsShown holding a value that is not a group": ({}, None, "groupsShown"),
        "an unknown statistics": ({}, {"statistics": "nope"}, "statistics"),
        "series_kind without one of the series": ({}, {"series_kind": {"cSide0": "unweighted"}}, "series_kind"),
        "series_kind with an unknown kind": ({}, {"series_kind": {"cSide0": "unweighted", "cSide1": "bad"}},
                                             "series_kind"),
        "an unknown median rule for one series": ({}, {"quantile_method": {"cSide0": "nope", "cSide1": "linear"}},
                                                  "nope"),
        "a weighted median rule for an unweighted series": ({}, {"quantile_method": {"cSide0": "inverted_cdf",
                                                                                     "cSide1": "linear"}},
                                                            "unweighted"),
        "an empty list of curves": ({}, None, "curves"),
        # decision F5 and review F5: an "unweighted" curve's weights are 0 or 1
        "an unweighted kind on a weight column that is not 0 or 1": ({}, {"weights": "w",
                                                                           "series_kind": {"w": "unweighted"}},
                                                                      "unweighted"),
    }


def _n14_arrays(case):
    """The page description of one refusal case."""
    figure_extra, hist_update, _ = REFUSALS[case]
    curves = ["cSide0", "cSide1"] if case in CURVE_CASES else None
    arrays = F.native_arrays(F.GRIDS["16x5"], extra=figure_extra, curves=curves)
    if hist_update:
        arrays["histograms"][0].update(hist_update)
    if case == "a parameter as the number of facet bins":
        arrays["parameters"].append({"name": "nbinsF", "value": 4, "options": [2, 4, 8]})
    if case == "groupsShown holding a value that is not a group":
        shown = next(p for p in arrays["parameters"] if p["name"] == "groupsShown")
        shown["value"], shown["options"] = [0, 7], [0, 1, 2, 3, 4, 7]
    if case == "an empty list of curves":
        for name in ("curves", "curvesShown"):
            parameter = next(p for p in arrays["parameters"] if p["name"] == name)
            parameter["value"], parameter["options"] = [], []
        arrays["histograms"][0]["series_kind"] = {}
    return arrays


# Today's exact signature of each refusal case (review F1): the page builds and the grid is missing, except these
# four, which today fail in the page builder for another reason - each matched exactly, for its own case only.
N14_TODAY = {
    "the source is not a projection": ("KeyError", "'Column bin_center_1 not found in data source None'",
                                       "compileVarName.py:visit_Attribute"),
    "an unknown median rule for one series": _dict_rule_refusal({"cSide0": "nope", "cSide1": "linear"}),
    "a weighted median rule for an unweighted series": _dict_rule_refusal({"cSide0": "inverted_cdf",
                                                                          "cSide1": "linear"}),
    "an empty list of curves": ("IndexError", "list index out of range", "bokehTools.py:getOrMakeCdsOrig"),
}


def _n14_today(case, err, built=None):
    """The message of the expected failure if (err, built page) is exactly today's signature of `case`, else None."""
    if case in N14_TODAY:
        return f"refused today for another reason: {case}; {err}" if err == N14_TODAY[case] else None
    if err is None and built is not None:
        sig = F.missing_native(built, F.GRIDS["16x5"])
        return f"not refused: {case}; {sig}" if sig is not None else None
    return None


CURVE_CASES = {"series_kind without one of the series", "series_kind with an unknown kind",
               "an unknown median rule for one series", "a weighted median rule for an unweighted series",
               "an empty list of curves"}


REFUSALS = _refusal_cases()


# PHASE_5_3 stage 2: every refusal exists (the profile's options since step 1, the grid's since step 2); no case is an
# expected failure any more
@UNIT
@pytest.mark.parametrize("case", list(REFUSALS))
def test_n14_a_wrong_grid_is_refused_by_name(case):
    """N14 (v0.6 section 4.9): each wrong description is refused in Python, before the page is written, with a
    ValueError that names the wrong key, variable or value. Today: the page builds and the keys are ignored (or, for
    a rule per series, it is refused for another reason)."""
    named = REFUSALS[case][2]
    df = _table(ROWS_SMALL)
    arrays = _n14_arrays(case)
    err = F.build_error(df, arrays)
    today = _n14_today(case, err, F.from_array(df, arrays) if err is None else None)
    known_defect(today is not None, today or "")
    assert err is not None, f"not refused: {case}"
    assert err[0] == "ValueError" and named in err[1], err


@UNIT
def test_n14_the_expected_failure_signatures_are_exact():
    """Review F1, negative controls of the classifier above (runs today and always): an unrelated error is never taken
    for a registered one - neither the reviewer's two injected errors, nor a real signature under another case - and
    each real signature is taken for its own case."""
    unrelated = [("KeyError", "unrelated Column bad not found in data source None", "unrelated.py:bad"),
                 ("ValueError", "unknown quantile_method {'bad': 'bad'}", "unrelated.py:bad"),
                 ("IndexError", "list index out of range", "unrelated.py:bad")]
    for case in REFUSALS:
        for err in unrelated:
            assert _n14_today(case, err) is None, (case, err)
        for other, sig in N14_TODAY.items():
            if other != case:
                assert _n14_today(case, sig) is None, (case, other)
    for case, sig in N14_TODAY.items():
        assert _n14_today(case, sig) is not None, case
    assert _n14_today("an unknown statistics", None, None) is None


# ====================================================================================== N1: the numbers
@_node()
@pytest.mark.parametrize("grid,rows", [("16x5", ROWS), ("4x3x5", ROWS_SMALL), ("4x3x2", ROWS_SMALL),
                                       ("codes", ROWS_SMALL)])
def test_n1_every_bin_and_every_line_equal_the_oracle(node_session, tmp_path, grid, rows):
    """N1: for every X bin x cell x group, dfdraw's statistics (v0.6, section 3.3): entries and count exact; mean,
    std with n - 1, sem = std / sqrt(n), sum_w2 and the median by numpy's "linear" to 1e-9 (C-S1-01, A1); the
    projection's bin_index columns keep the histogram's own axis numbering (C-V4-2); each cell's line of each group
    draws exactly that cell's and group's projection rows, in X order (the naming contract, C-V4-4)."""
    df, g = _table(rows), F.GRIDS[grid]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.dfdraw_profile(df, g)
    _assert_projection(got, ref, grid)
    for j, idx in _expected_bin_index(got, g).items():
        np.testing.assert_array_equal(got[f"bin_index_{j}"], idx, err_msg=f"bin_index_{j}")
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), grid)


@_node()
def test_n2_empty_cells_and_groups(node_session, tmp_path):
    """N2: on the sparse grid (three cells without rows, one cell without group 4): entries 0, mean, std and median
    NaN, no error; the empty cells still have their lines (all NaN), so the grid's legend is the same everywhere."""
    df, g = _table(ROWS_SMALL, sparse=True), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.dfdraw_profile(df, g)
    assert (np.asarray(ref["entries"]) == 0).sum() >= 3 * 5 * 10, "the sparse grid must have empty bins"
    _assert_projection(got, ref, "sparse")
    lines = _lines(node_session)
    for r, c in ((0, 0), (1, 1), (3, 3)):                     # cells 0, 5 and 15 (cell = r * 4 + c)
        for k in range(5):
            assert np.isnan(lines[(r, c, k)]["y"]).all(), (r, c, k)
    assert np.isnan(lines[(2, 1, 4)]["y"]).all()               # cell 9, group 4


@_node()
def test_n3_rows_outside_the_grid_are_counted_nowhere(node_session, tmp_path):
    """N3: rows with a facet value above and below its range, a group value NaN, or the category code's missing
    sentinel 255 are in no bin and raise no error; every bin equals the oracle of the table without them."""
    g = F.GRIDS["2x2x2x2"]
    base = _table(ROWS_SMALL)
    df = F.add_outside_rows(base)
    ref_without, ref_with = F.dfdraw_profile(base, g), F.dfdraw_profile(df, g)
    np.testing.assert_array_equal(ref_with["entries"], ref_without["entries"])     # the oracle agrees: not vacuous
    assert len(df) == len(base) + 32
    F.node_open(node_session, _native(tmp_path, df, g))
    _assert_projection(_read_projection(node_session, g), ref_without, "outside rows")


@_node()
def test_n4_min_entries_hides_exactly_the_bins_below_it(node_session, tmp_path):
    """N4 (decision F2): the existing figure filter, here 'count >= minEntries' (250, about half of the bins), AND-ed
    with each cell's own rows: each line draws exactly its bins with at least 250 rows. No second mechanism."""
    df, g = _table(ROWS), F.GRIDS["16x5"]
    ref = F.dfdraw_profile(df, g)
    below = (np.asarray(ref["count"]) < 250).mean()
    assert 0.2 < below < 0.8, below
    F.node_open(node_session, _native(tmp_path, df, g, min_entries=250))
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g, min_entries=250), "minEntries 250")


@_node()
@pytest.mark.parametrize("compression", F.COMPRESSIONS)
def test_n5_a_selection_changed_and_set_back(node_session, tmp_path, compression):
    """N5: a cut on fCutVar, then a second cut on X: every bin and line equal the oracle on the selected rows. Both
    set back: every bin equals its value at load, exactly. With the data sent both ways (C-S1-08)."""
    df, g = _table(ROWS), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g, compression=compression, widgets=("fCutVar", "fFt0Occ")))
    at_load = _read_projection(node_session, g)
    cuts = {}
    for col, value in (("fCutVar", (0.2, 0.7)), ("fFt0Occ", (30000.0, 150000.0))):
        _set_range(node_session, col, value, _probes())
        cuts[col] = value
        ref = F.dfdraw_profile(df, g, _mask(df, cuts))
        _assert_projection(_read_projection(node_session, g), ref, f"cut {cuts}")
        _assert_lines(_lines(node_session), F.oracle_lines(ref, g), f"cut {cuts}")
    for col in ("fCutVar", "fFt0Occ"):
        _set_range(node_session, col, "full", _probes())
    back = _read_projection(node_session, g)
    for k in STATS:
        np.testing.assert_array_equal(back[k], at_load[k], err_msg=f"set back: {k}")


# ====================================================================================== N6: old way against new way
def _old_profiles(session, grid):
    """Today's way: per cell c the profile h<c>_1 with its weight series w_<c>_<g>; {(c, g): columns by X bin}."""
    out = {}
    for c in range(F.n_cells(grid)):
        got = F.node_eval(session, F.PROJECTION_JS, [f"h{c}_1", ["weights", "entries", "mean", "std", "quantile_0"]])
        names = np.asarray([str(x) for x in got["weights"]])
        for gi in range(F.n_groups(grid)):
            sel = names == f"w_{c}_{gi}"
            assert sel.sum() == F.X_AXIS[1], (c, gi, sel.sum())
            out[(c, gi)] = {k: F.decode_numbers(got[k])[sel] for k in ("entries", "mean", "std", "quantile_0")}
    return out


def _by_cell_group(ref, grid):
    """The oracle's arrays as {(cell, group): columns by X bin}; cell = first facet bin x n2 + second facet bin."""
    nx = F.X_AXIS[1]
    lines = {}
    for stat in ("entries", "mean", "std", "quantile_0"):
        for (r, c, k), (_, y) in F.oracle_lines(ref, grid, stat=stat).items():
            cell = r * (grid["facets"][1][1] if len(grid["facets"]) == 2 else 1) + c
            lines.setdefault((cell, k), {})[stat] = y
    assert all(len(v["entries"]) == nx for v in lines.values())
    return lines


@_node()
def test_n6_old_way_against_new_way(node_session, tmp_path):
    """N6 (C-V4-8): the same rows built both ways, with the same given ranges. First today's way against the group 7
    oracle (entries, mean, std with n; the median is reported, see below); then the new way against dfdraw's
    statistics (std with n - 1); then, as an extra check, the entries of the two ways exactly equal and their means
    equal within the scientific tolerance (assert_close). Until the review of step 2 the means were compared to the
    last bit; the grid's mean is now sum v / n, as dfdraw and numpy (finding C1), and today's grid keeps its running
    mean, so the last bits may differ (the Architect's decision of 2026-12-07). std is not compared between the
    ways: today's uses n, the grid's n - 1 (decision A1)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    old_df = F.add_weights(df, g)
    F.node_open(node_session, F.write_json(F.from_array(old_df, F.old_arrays(g)), tmp_path / "old.json"))
    old = _old_profiles(node_session, g)
    ref = _by_cell_group(F.oracle(df, g), g)
    for key, v in old.items():
        np.testing.assert_array_equal(v["entries"], ref[key]["entries"], err_msg=f"old way {key} entries")
        for k in ("mean", "std"):
            F.assert_close(v[k], ref[key][k], f"old way {key} {k}")
    F.node_open(node_session, _native(tmp_path, df, g))
    new = _read_projection(node_session, g)
    _assert_projection(new, F.dfdraw_profile(df, g), "new way")
    new_by = _by_cell_group(new, g)
    for key in old:
        a, b = old[key]["entries"], new_by[key]["entries"]
        assert np.array_equal(a, b, equal_nan=True), f"old and new way differ in the entries: {key}: {a - b}"
        F.assert_close(new_by[key]["mean"], old[key]["mean"], f"old and new way, the mean of {key}")


@_node()
def test_n6_today_the_old_way_median_against_the_oracle(node_session, tmp_path):
    """N6, today's way only (runs today): its weighted median (0/1 weights) against the group 7 oracle's median of
    the cell's rows. Reported in full; a difference is a registered finding with its method, never a loosened
    tolerance (C-V4-8). The test fails only if the numbers of the comparison are missing."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    old_df = F.add_weights(df, g)
    F.node_open(node_session, F.write_json(F.from_array(old_df, F.old_arrays(g)), tmp_path / "old_median.json"))
    old = _old_profiles(node_session, g)
    ref = _by_cell_group(F.oracle(df, g), g)
    diff = np.concatenate([old[k]["quantile_0"] - ref[k]["quantile_0"] for k in old])
    ok = np.isclose(np.concatenate([old[k]["quantile_0"] for k in old]),
                    np.concatenate([ref[k]["quantile_0"] for k in old]), rtol=1e-9, atol=1e-12, equal_nan=True)
    exact = F.exact_medians(df, g)
    off_old = np.concatenate([old[k]["quantile_0"] - exact[k] for k in old])
    off_ref = np.concatenate([ref[k]["quantile_0"] - exact[k] for k in old])
    print(f"N6 today's weighted median against the oracle (subbin): {ok.sum()} of {ok.size} bins equal; "
          f"largest difference {np.nanmax(np.abs(diff)):.3g}. Against numpy's exact median: today's way mean "
          f"|difference| {np.nanmean(np.abs(off_old)):.3g} (largest {np.nanmax(np.abs(off_old)):.3g}), the oracle's "
          f"rule {np.nanmean(np.abs(off_ref)):.3g} (largest {np.nanmax(np.abs(off_ref)):.3g}); Y bin width "
          f"{(F.Y_RANGE[1] - F.Y_RANGE[0]) / F.Y_AXIS[1]}")
    assert ok.size == 80 * F.X_AXIS[1]


# ====================================================================================== N7: the models and arrays
# PHASE_5_6, the memory work: a grid's histogram keeps the cell of each row (RowCells.ts; a new array at each calculation)
# instead of its own bins, row order and copies; CELLS_JS gives it, or null
CELLS_JS = "(h => { for (const c of (h._row_cells ?? new Map()).values()) return c.cells.cells; return null })"
ARRAYS_JS = r"""() => {
  const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS');
  const cells = """ + CELLS_JS + r""";
  return window.__riH.encode(h.map(m => ({name: m.name,
    cells: cells(m) == null ? null : cells(m).byteLength,
    bins: m._bin_indices == null ? null : m._bin_indices.length,
    sorted: m._sorted_indices == null ? null : m._sorted_indices.length,
    pool: m._sorted_column_pool == null ? null : m._sorted_column_pool.length}))); }"""


@_node()
def test_n7_today_one_histogram_per_cell(node_session, tmp_path):
    """N7, today's way (runs today): the old 16 x 5 grid has 16 histograms and 16 profiles over the same rows, each
    with its own bin array of all rows: the cost the new way removes."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, F.write_json(F.from_array(F.add_weights(df, g), F.old_arrays(g)), tmp_path / "old7.json"))
    _old_profiles(node_session, g)
    counts = F.node_eval(node_session, F.COUNT_JS)
    assert counts.get("HistoNdCDS") == 16 and counts.get("HistoNdProfile") == 16, counts
    arrays = F.node_eval(node_session, ARRAYS_JS)
    assert all(a["bins"] == len(df) for a in arrays), arrays


@_node()
@pytest.mark.parametrize("grid", ["4x5", "4x3x5", "16x5"])
def test_n7_one_histogram_and_one_set_of_arrays(node_session, tmp_path, grid):
    """N7: whatever the number of cells (4, 12, 16): exactly one HistoNdCDS and one HistoNdProfile; one array with the cell of
    each row, 2 bytes per row, and no other array per row (PHASE_5_6, the memory work; before: the bins, the row order and
    a copy of Y). The dense bin count is printed (it does not depend on the rows)."""
    df, g = _table(ROWS_SMALL), F.GRIDS[grid]
    F.node_open(node_session, _native(tmp_path, df, g))
    _read_projection(node_session, g)
    counts = F.node_eval(node_session, F.COUNT_JS)
    assert counts.get("HistoNdCDS") == 1 and counts.get("HistoNdProfile") == 1, counts
    (a,) = F.node_eval(node_session, ARRAYS_JS)
    assert a["cells"] == 2 * len(df) and a["bins"] is None and a["sorted"] is None and not a["pool"], (a, len(df))
    print(f"N7 {grid}: dense bins {int(np.prod([x[1] for x in F.axes(g)]))}")


# ====================================================================================== N9: float16
FLOAT16_JS = r"""() => { const ms = window.__riH.models().filter(m => m.type === 'HistoNdProfile');
  try { const r = {}; for (const k of ['entries', 'mean', 'quantile_0']) r[k] = Array.from(ms[0].get_column(k));
        return window.__riH.encode(r); }
  catch (e) { return window.__riH.encode({error: e.message}); } }"""


@_node()
def test_n9_a_float16_column_decodes(node_session, tmp_path):
    """N9 (C-S1-03): a float16 column (Y) in a compressed page decodes to numpy's values: the profile's entries, mean
    and median equal numpy's on the float16 values computed in float64 (float16 is storage only). Today the page
    cannot read it: 'Unknown dtype: float16' (SerializationUtils.ts)."""
    df = _table(ROWS_SMALL)
    df["qMaxExpR0"] = df["qMaxExpR0"].astype(np.float16)
    arrays = {"figures": [[["bin_center_1"], ["mean"], {"source": "h16_0"}]], "widgets": [["range", ["fCutVar"]]],
              "histograms": [{"name": "h16", "variables": ["qMaxExpR0", "fFt0Occ"], "nbins": [8, 10],
                              "range": [F.Y_RANGE, list(F.X_AXIS[2])], "unbinned_projections": True,
                              "quantiles": [0.5]}],
              "parameters": [], "layout": [[0]], "widgetLayout": [[0]]}
    F.node_open(node_session, F.write_json(F.from_array(df, arrays, "lossless"), tmp_path / "f16.json"))
    got = F.node_eval(node_session, FLOAT16_JS)
    known_defect(got.get("error") == "Unknown dtype: float16", "float16 is not decoded: " + str(got.get("error")))
    ref = io.profile([df["qMaxExpR0"].to_numpy().astype(np.float64), df["fFt0Occ"].to_numpy().astype(np.float64)],
                     [8, 10], np.ones(len(df), bool), 0, [0.5], ranges=[tuple(F.Y_RANGE), F.X_AXIS[2]])
    np.testing.assert_array_equal(F.decode_numbers(got["entries"]), np.asarray(ref["entries"], float))
    for k in ("mean", "quantile_0"):
        F.assert_close(F.decode_numbers(got[k]), ref[k], f"float16 {k}")
    decoded = F.node_eval(node_session, r"""() => { const s = window.__riH.models().filter(m => m.type ===
      'CDSCompress' || m.type === 'ColumnDataSource').find(m => m.get_column('qMaxExpR0') != null);
      return window.__riH.encode(Array.from(s.get_column('qMaxExpR0'))); }""")
    np.testing.assert_array_equal(F.decode_numbers(decoded), df["qMaxExpR0"].to_numpy().astype(np.float64),
                                  err_msg="the decoded float16 values, row by row (review F8)")


# ====================================================================================== N10: a cell by its bin number
@_node()
def test_n10_twelve_cells_chosen_by_their_bin_number(node_session, tmp_path):
    """N10: 12 cells over [0, 1.2] (centres such as 0.15000000000000002): each cell's lines draw exactly the rows of
    its bin number bin_index_2, never chosen by comparing the float centre."""
    df, g = _table(ROWS_SMALL), F.GRIDS["12cells"]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.dfdraw_profile(df, g)
    np.testing.assert_array_equal(got["bin_index_2"], np.tile(np.repeat(np.arange(12), 10), 2))
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), "12 cells")


# ====================================================================================== N11: adds up to the plain profile
def _plain_arrays(name="hp"):
    return {"figures": [[["bin_center_1"], ["mean"], {"source": f"{name}_0"}]], "widgets": [["range", ["fCutVar"]]],
            "histograms": [{"name": name, "variables": ["qMaxExpR0", "fFt0Occ"], "nbins": [8, 10],
                            "range": [F.Y_RANGE, list(F.X_AXIS[2])], "unbinned_projections": True, "quantiles": [0.5],
                            "quantile_method": "subbin"}],
            "parameters": [], "layout": [[0]], "widgetLayout": [[0]]}


def _plain_on_grid_rows(session, tmp_path, df, g):
    cell, group = F.cell_group_codes(df, g)
    inside = df.loc[(cell >= 0) & (group >= 0)].reset_index(drop=True)
    F.node_open(session, F.write_json(F.from_array(inside, _plain_arrays()), tmp_path / "plain11.json"))
    got = F.node_eval(session, F.PROJECTION_JS, ["hp_0", ["entries", "mean"]])
    return F.decode_numbers(got["entries"]), F.decode_numbers(got["mean"])


def _sum_over(by_key, nx):
    n = np.zeros(nx)
    s = np.zeros(nx)
    for v in by_key.values():
        e = v["entries"]
        n += e
        s += np.where(e > 0, v["mean"] * e, 0.0)
    return n, s / np.where(n > 0, n, 1)


@_node()
def test_n11_today_the_old_grid_adds_up_to_the_plain_profile(node_session, tmp_path):
    """N11, today's way (runs today): for each X bin, the old grid's entries summed over cells and groups equal the
    plain profile's entries on the grid's rows, and the entries-weighted mean equals its mean."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    plain_n, plain_mean = _plain_on_grid_rows(node_session, tmp_path, df, g)
    F.node_open(node_session, F.write_json(F.from_array(F.add_weights(df, g), F.old_arrays(g)), tmp_path / "old11.json"))
    n, mean = _sum_over(_old_profiles(node_session, g), F.X_AXIS[1])
    np.testing.assert_array_equal(n, plain_n)
    F.assert_close(mean, plain_mean, "weighted mean")


@_node()
def test_n11_the_new_grid_adds_up_to_the_plain_profile(node_session, tmp_path):
    """N11: the same for the new way's projection."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    plain_n, plain_mean = _plain_on_grid_rows(node_session, tmp_path, df, g)
    F.node_open(node_session, _native(tmp_path, df, g))
    got = _read_projection(node_session, g)
    nx = F.X_AXIS[1]
    blocks = {i: {"entries": got["entries"][i * nx:(i + 1) * nx], "mean": got["mean"][i * nx:(i + 1) * nx]}
              for i in range(len(got["entries"]) // nx)}
    n, mean = _sum_over(blocks, nx)
    np.testing.assert_array_equal(n, plain_n)
    F.assert_close(mean, plain_mean, "weighted mean")


# ====================================================================================== N12: the group control
# the arrays per row: the bins and the row order, or the cells of the rows (a grid)
ROW_ARRAYS_JS = "(h => h._bin_indices != null ? [h._bin_indices, h._sorted_indices] : [" + CELLS_JS + "(h), null])"
SAVE_ARRAYS_JS = r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
  const a = """ + ROW_ARRAYS_JS + r"""(h);
  window.__riArrays = a; window.__riCopies = a.map(x => x == null ? null : Array.from(x));
  return a[0] != null && (a[1] != null || h._bin_indices == null); }"""      # review R1 B: the arrays exist when saved
# review C3: the same arrays (identity) with the same contents (no change in place)
SAME_ARRAYS_JS = r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
  const a = """ + ROW_ARRAYS_JS + r"""(h);
  const same = (x, c) => (x == null && c == null) || (x != null && c != null && x.length === c.length &&
                                                       Array.prototype.every.call(x, (v, i) => v === c[i]));
  return a[0] === window.__riArrays[0] && a[1] === window.__riArrays[1] &&
         same(a[0], window.__riCopies[0]) && same(a[1], window.__riCopies[1]); }"""

GROUP_SET_JS = r"""async ([value]) => {
  const w = window.__riH.models().filter(m => m.type === 'MultiSelect' && m.title === 'groupsShown');
  if (w.length !== 1) throw Error('expected one MultiSelect titled groupsShown, found ' + w.length);
  w[0].value = value;
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
  return true; }"""


@_node()
def test_n12_showing_and_hiding_groups_recomputes_nothing(node_session, tmp_path):
    """N12 (C-V4-1, C-S1-04): the group control's widget gives text values ("0", "2"), turned into group numbers.
    All 80 lines shown at load (review C3). Some, none, all reordered: only the lines' visibility changes. Every line
    keeps its X, Y, colour and dash; the whole profile, the rows the histogram selects and the other widgets' values
    stay the same; the bins, the sorted rows and the profile are not computed again, and at every state the per-row
    arrays are the same arrays with the same contents (review R1). A value that is not a group cannot be built into the page (N14); set from a script at run time, it
    shows nothing and changes nothing else."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    before = _page_state(node_session, g)                  # reads the profile: any lazy computation is done
    _check_visibility(before["lines"], GRID_LINES, lambda key: True)       # review C3: all shown at load
    _full_selection(before["mask"], len(df))
    F.node_eval(node_session, F.PROBE_JS)
    assert F.node_eval(node_session, SAVE_ARRAYS_JS) is True, "no bin or sorted-row array to compare"
    for value, shown in ((["0", "2"], {0, 2}), ([], set()), (["4", "3", "2", "1", "0"], {0, 1, 2, 3, 4}),
                         (["1", "7"], {1})):
        F.node_eval(node_session, GROUP_SET_JS, [value])
        _check_state(_page_state(node_session, g, arrays=True), before, GRID_LINES, lambda key: key[2] in shown,
                     "groupsShown")
    assert F.node_eval(node_session, F.PROBE_READ_JS) == {"compute_bins": 0, "compute_sorted_indices": 0, "profile": 0}
    assert F.node_eval(node_session, SAME_ARRAYS_JS) is True


MUTATE_VIEW_JS = r"""([how]) => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
  if (how === 'drop row 0') { window.__riView = h.view; h.view = Array.from(h.view); h.view[0] = false; }
  if (how === 'restore') h.view = window.__riView;
  return true; }"""

MUTATE_ARRAYS_JS = r"""([how]) => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
  if (how === 'change') h._bin_indices[0] = h._bin_indices[0] + 1;
  if (how === 'restore') h._bin_indices[0] = window.__riCopies[0][0];
  if (how === 'copy') { window.__riKeep = h._bin_indices; h._bin_indices = h._bin_indices.slice(); }
  if (how === 'back') h._bin_indices = window.__riKeep;
  return true; }"""


@_node()
def test_r1_the_row_array_check_finds_a_change_in_place(node_session, tmp_path):
    """Review R1 B, negative control (runs today and always), on today's plain profile: SAVE_ARRAYS_JS finds both
    arrays; SAME_ARRAYS_JS is false after one bin number is changed in place, true again once it is restored, false
    for an equal copy (another array), and true again for the original. N12 and W7 read it at every state, so a
    change that is restored before the end is still seen. MASK_JS (review S1-5-R1C): at load the histogram uses every
    row and its view equals its filter; a view that loses row 0 while the filter and the slider stay the same is
    seen, and the restored view reads as at first."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "r1", compression="none"))
    _plain_check(node_session, df, np.ones(len(df), bool))
    assert F.node_eval(node_session, SAVE_ARRAYS_JS) is True
    assert F.node_eval(node_session, SAME_ARRAYS_JS) is True
    for how, same in (("change", False), ("restore", True), ("copy", False), ("back", True)):
        F.node_eval(node_session, MUTATE_ARRAYS_JS, [how])
        assert F.node_eval(node_session, SAME_ARRAYS_JS) is same, how
    mask = F.node_eval(node_session, MASK_JS)
    _full_selection(mask, len(df))
    # review S1-5-R1C: the histogram's own view loses row 0 while the filter and the slider stay the same: the reader
    # must see it; restored, the reader equals the first reading again
    F.node_eval(node_session, MUTATE_VIEW_JS, ["drop row 0"])
    dropped = F.node_eval(node_session, MASK_JS)
    assert dropped["filter"] == mask["filter"] and dropped["selected"] == len(df) - 1 and dropped != mask, dropped
    F.node_eval(node_session, MUTATE_VIEW_JS, ["restore"])
    assert F.node_eval(node_session, MASK_JS) == mask


# ====================================================================================== N13: keeping the bins
def _plain_page(tmp_path, df, name, y_range=F.Y_RANGE, compression="lossless"):
    arrays = _plain_arrays()
    arrays["histograms"][0]["range"] = [y_range, list(F.X_AXIS[2])]
    return F.write_json(F.from_array(df, arrays, compression=compression), tmp_path / f"{name}.json")


def _plain_ref(df, mask, y_range=F.Y_RANGE):
    y, x = (df[c].to_numpy().astype(np.float64) for c in ("qMaxExpR0", "fFt0Occ"))
    yr = io.axis_range(y, mask, 8) if y_range is None else tuple(y_range)
    return io.profile([y, x], [8, 10], mask, 0, [0.5], ranges=[yr, F.X_AXIS[2]])


def _plain_check(session, df, mask, y_range=F.Y_RANGE):
    got = F.node_eval(session, F.PROJECTION_JS, ["hp_0", ["entries", "mean", "std", "quantile_0"]])
    _assert_projection({k: F.decode_numbers(v) for k, v in got.items()}, _plain_ref(df, mask, y_range), "plain")


KEEP_BINS_JS = r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS');
  window.__riBins = h.map(m => """ + ROW_ARRAYS_JS + r"""(m)[0]); return h.length; }"""
SAME_BINS_JS = r"""() => window.__riH.models().filter(m => m.type === 'HistoNdCDS')
  .every((m, i) => { const a = """ + ROW_ARRAYS_JS + r"""(m)[0]; return a != null && a === window.__riBins[i] })"""


def _bins_recomputed(session):
    return F.node_eval(session, F.PROBE_READ_JS)["compute_bins"]


@_node()
def test_n13_a_selection_change_keeps_the_bins_of_a_plain_profile(node_session, tmp_path):
    """N13 (the Architect's decision; C-V4-3, C-S1-06): an ordinary profile with every range given. A selection change
    and its reset do not compute the rows' bins again, the bin array is the same array, and every bin still equals
    the oracle. Today every selection change computes them again (exact signature: once per change; the array is
    reused, so its identity alone would not show it)."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "plain13"))
    _plain_check(node_session, df, np.ones(len(df), bool))
    F.node_eval(node_session, F.PROBE_JS)
    F.node_eval(node_session, KEEP_BINS_JS)
    probes = [["hp_0", "entries", ["HistoNdProfile"]]]
    _set_range(node_session, "fCutVar", (0.2, 0.7), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.2, 0.7)}))
    first = _bins_recomputed(node_session)
    _set_range(node_session, "fCutVar", "full", probes)
    _plain_check(node_session, df, np.ones(len(df), bool))
    n = _bins_recomputed(node_session)
    known_defect(first == 1 and n == 2, f"the row bins are recomputed on a selection change ({n} times for 2 changes)")
    assert n == 0, f"the row bins were computed {n} times for two selection changes"
    assert F.node_eval(node_session, SAME_BINS_JS) is True, "the bin array is not the same array (C-S1-06)"


@_node()
def test_n13_a_changed_column_of_the_same_length_recomputes_the_bins(node_session, tmp_path):
    """N13 (C-V4-3), runs today and must still pass after stage 2: the source's X column replaced by new values of the
    same length: the bins are computed again and every bin equals the oracle on the new values."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "plain13m", compression="none"))
    F.node_eval(node_session, F.PROBE_JS)
    new_x = np.ascontiguousarray(df["fFt0Occ"].to_numpy()[::-1])
    r = F.node_eval(node_session, r"""async ([x]) => {
      const s = window.__riH.models().filter(m => m.type === 'ColumnDataSource' && m.data && m.data.fFt0Occ !== undefined);
      if (s.length !== 1) throw Error('expected one source with fFt0Occ, found ' + s.length);
      s[0].data = Object.assign({}, s[0].data, {fFt0Occ: Float64Array.from(x)});
      for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
      return true; }""", [new_x.astype(float).tolist()])
    assert r is True
    changed = df.copy()
    changed["fFt0Occ"] = new_x
    _plain_check(node_session, changed, np.ones(len(df), bool))
    assert _bins_recomputed(node_session) >= 1


@_node()
def test_n13_an_automatic_range_keeps_the_bins_only_while_it_is_unchanged(node_session, tmp_path):
    """N13: Y with an automatic range. Two rows at Y = 0.3 and 1.9 with fCutVar = 0.5 fix the range for a cut that
    keeps them: the bins are kept. A cut that drops them changes the range: the bins are computed again, and every bin
    equals the oracle with the new range."""
    df = _table(ROWS_SMALL)
    ends = df.iloc[:2].copy()
    ends["qMaxExpR0"] = np.array([0.3, 1.9], np.float32)
    ends["fCutVar"] = np.array([0.5, 0.5], np.float32)
    df = pd.concat([df, ends], ignore_index=True)
    F.node_open(node_session, _plain_page(tmp_path, df, "plain13a", y_range=None))
    _plain_check(node_session, df, np.ones(len(df), bool), y_range=None)
    F.node_eval(node_session, F.PROBE_JS)
    F.node_eval(node_session, KEEP_BINS_JS)
    probes = [["hp_0", "entries", ["HistoNdProfile"]]]
    _set_range(node_session, "fCutVar", (0.2, 0.7), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.2, 0.7)}), y_range=None)
    kept = _bins_recomputed(node_session)
    same_array = F.node_eval(node_session, SAME_BINS_JS)
    _set_range(node_session, "fCutVar", (0.6, 1.0), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.6, 1.0)}), y_range=None)
    assert _bins_recomputed(node_session) >= kept + 1, "a changed range must compute the bins again"
    # Exact signature: once per change. Part 2 expected 2 because its probe was installed before the first,
    # lazy computation of the page; the forced read before the probe (review F8) removes that count.
    known_defect(kept == 1, f"the row bins are recomputed ({kept} times) on a selection change that keeps the "
                            f"automatic range")
    assert kept == 0, kept
    assert same_array is True, "the bin array is not the same array while the range is unchanged (review F8)"


@_node()
def test_n13_a_selection_change_keeps_the_bins_of_the_grid(node_session, tmp_path):
    """N13 on the native grid: a selection change computes the bins zero times; the lines equal the oracle."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    _read_projection(node_session, g)
    F.node_eval(node_session, F.PROBE_JS)
    F.node_eval(node_session, KEEP_BINS_JS)
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    ref = F.dfdraw_profile(df, g, _mask(df, {"fCutVar": (0.2, 0.7)}))
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), "cut")
    assert _bins_recomputed(node_session) == 0
    assert F.node_eval(node_session, SAME_BINS_JS) is True


# ====================================================================================== N15: the bin numbers
@_node()
def test_n15_bin_numbers_on_the_histogram_and_its_projection(node_session, tmp_path):
    """N15 (C-V4-2, C-S1-07): values on the lower edge, an inner edge and the upper edge (the range maximum in the
    last bin), just outside both ends, and NaN, for a facet and a group variable. The histogram has bin_index_0 ...
    bin_index_3, each value the bin number of its dense bin (first axis fastest), and its projection along Y
    bin_index_1 ... bin_index_3 (the histogram's own numbering), equal to the bin of the centre; the entries equal
    the oracle's (outside values and NaN in no bin)."""
    df = F.edge_table()
    g = {"facets": [("fHadronicRate", 4, [0, 50])], "groups": [("mdEdxExp", 5, [40, 100])]}
    F.node_open(node_session, _native(tmp_path, df, g))
    got = _read_projection(node_session, g)
    for j, idx in _expected_bin_index(got, g).items():
        np.testing.assert_array_equal(got[f"bin_index_{j}"], idx, err_msg=f"bin_index_{j}")
    np.testing.assert_array_equal(got["entries"], np.asarray(F.dfdraw_profile(df, g)["entries"], float))
    hist = F.node_eval(node_session, r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
      const r = {}; for (let j = 0; j < 4; j++) { const v = h.get_column('bin_index_' + j);
      r[j] = v == null ? null : Array.from(v); } return window.__riH.encode(r); }""")
    nbins = [a[1] for a in F.axes(g)]
    dense = np.arange(int(np.prod(nbins)))
    stride = 1
    for j, nb in enumerate(nbins):                       # C-S1-07: the histogram's own values, first axis fastest
        assert hist[str(j)] is not None, f"the histogram has no bin_index_{j}"
        np.testing.assert_array_equal(np.asarray(hist[str(j)]), (dense // stride) % nb, err_msg=f"bin_index_{j}")
        stride *= nb


# ====================================================================================== N16: 7 dimensions
@_node()
def test_n16_a_seven_dimension_histogram(node_session, tmp_path):
    """N16 (S1; C-V4-7), runs today: a histogram of 7 variables, as dfdraw uses them, 4 bins each (4^7 = 16,384
    dense bins), without facet_by: it builds and its profile along Y equals the oracle in every bin. RootInteractive
    has no limit on the number of axes; the 10^6 guard of N14 is on the dense bin count only."""
    df = _table(ROWS_SMALL)
    names = ["qMaxExpR0", "fFt0Occ", "fHadronicRate", "aTgl", "mdEdxExp", "fCutVar", "f12"]
    ranges = [F.Y_RANGE, list(F.X_AXIS[2]), [0, 50], [0, 1], [40, 100], [0, 1], [0, 1.2]]
    arrays = {"figures": [[["bin_center_1"], ["mean"], {"source": "h7_0"}]], "widgets": [["range", ["fCutVar"]]],
              "histograms": [{"name": "h7", "variables": names, "nbins": [4] * 7, "range": ranges,
                              "unbinned_projections": True, "quantiles": [0.5], "quantile_method": "subbin"}],
              "parameters": [], "layout": [[0]], "widgetLayout": [[0]]}
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "h7.json"))
    got = F.node_eval(node_session, F.PROJECTION_JS, ["h7_0", ["entries", "mean", "std", "quantile_0"]])
    ref = io.profile([df[n].to_numpy().astype(np.float64) for n in names], [4] * 7, np.ones(len(df), bool), 0, [0.5],
                     ranges=[tuple(r) for r in ranges])
    _assert_projection({k: F.decode_numbers(v) for k, v in got.items()}, ref, "7 dimensions")
    assert len(got["entries"]) == 4 ** 6


@_node()
def test_n16_a_grid_on_six_axes(node_session, tmp_path):
    """N16, the grid part: Y, X, two facet and two group variables (6 axes, 4 cells x 6 groups) equal the oracle."""
    df, g = _table(ROWS_SMALL), F.GRIDS["2x2x2x2"]
    F.node_open(node_session, _native(tmp_path, df, g))
    ref = F.dfdraw_profile(df, g)
    _assert_projection(_read_projection(node_session, g), ref, "6 axes")
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), "6 axes")


# ====================================================================================== W: weights and curve vectors
def _curve_refs(df, grid, curves, mask=None, medians=None):
    """The oracle of each curve (dfdraw's statistics by the curve's kind), in the order of `curves`."""
    medians = medians or {}
    return {c: F.dfdraw_profile(df, grid, mask, weights=F.curve_weights(df, c), kind=F.CURVES[c]["kind"],
                                median=medians.get(c)) for c in curves}


def _assert_curves(session, df, grid, curves, mask=None, what="", medians=None):
    """Every curve's profile rows and every line (r, c, k, v) equal the curve's oracle."""
    refs = _curve_refs(df, grid, curves, mask, medians)
    for c, ref in refs.items():
        _assert_projection(_read_projection(session, grid, series=c), ref, f"{what} curve {c}",
                           weighted=F.CURVES[c]["kind"] == "weighted")
    _assert_lines(_lines(session), F.curve_lines(refs, grid), what)


@_node()
@pytest.mark.parametrize("rule", ["inverted_cdf", "linear"])
def test_w1_one_weight_column(node_session, tmp_path, rule):
    """W1: one weight column w (about 5 % of the rows have weight 0). entries = sum of w, count = rows of weight > 0,
    the weighted mean, std = sqrt(sum w (y - mean)^2 / W), sum_w2, sem = std / sqrt(n_eff), and the weighted median by
    dfdraw's rule (both rules), against dfdraw's definitions written in numpy (proposal v0.6, section 3.3)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g, weight="w", quantile_method={"w": rule}))
    ref = F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted", median=rule)
    _assert_projection(_read_projection(node_session, g), ref, f"weight w, {rule}", weighted=True)
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), f"weight w, {rule}")


@_node()
def test_w2_a_group_whose_weights_are_all_zero(node_session, tmp_path):
    """W2: rows of weight 0 carry nothing; in cell 9 every row of group 4 has weight 0: there entries 0, count 0,
    mean, std, sem and median NaN, the line exists with NaN values, no error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    cell, group = F.cell_group_codes(df, g)
    df.loc[(cell == 9) & (group == 4), "w"] = np.float32(0)
    F.node_open(node_session, _native(tmp_path, df, g, weight="w"))
    ref = F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted")
    _assert_projection(_read_projection(node_session, g), ref, "all weights 0", weighted=True)
    assert np.isnan(_lines(node_session)[(2, 1, 4)]["y"]).all()


def _signed_table():
    return F.signed_table(_table(ROWS_SMALL), F.GRIDS["16x5"])


SIGNED_KINDS = ("ordinary", "positive sum, negative variance", "sum exactly 0", "negative sum", "one row, negative",
                "one row, positive")


def _signed_kinds(ref):
    """Review C1: the bins of a signed weight curve by kind (non-empty bins only), from its oracle."""
    n, w = ref["count"], ref["entries"]
    return {"ordinary": (n > 1) & (w > 0) & np.isfinite(ref["std"]),
            "positive sum, negative variance": (n > 1) & (w > 0) & np.isnan(ref["std"]),
            "sum exactly 0": (n > 1) & (w == 0), "negative sum": (n > 1) & (w < 0),
            "one row, negative": (n == 1) & (w < 0), "one row, positive": (n == 1) & (w > 0)}


def _check_signed_fixtures(df, g):
    """Review C1, C2: the W3 fixtures hold what the tests need, checked before any page is built.
    - wSigned: every kind of SIGNED_KINDS occurs, and decision F5's rules hold in the oracle: a sum <= 0 gives NaN
      mean, std and sem (also for one row); one row of positive weight gives no std and no sem; a negative variance
      gives NaN, not 0.
    - cWNegSome: in the same curve, bins with a negative weight have a NaN median and all other non-empty bins a
      finite one; both occur.
    - cWNotFinite: NaN, +inf and -inf weights occur, and the curve equals the same curve without those rows."""
    ref = F.dfdraw_profile(df, g, weights=df["wSigned"].to_numpy(), kind="weighted")
    kinds = _signed_kinds(ref)
    assert all(kinds[k].any() for k in SIGNED_KINDS), {k: int(v.sum()) for k, v in kinds.items()}
    assert (ref["count"] > 0).all() and sum(int(v.sum()) for v in kinds.values()) == len(ref["count"])
    bad = kinds["sum exactly 0"] | kinds["negative sum"] | kinds["one row, negative"]
    assert all(np.isnan(ref[k][bad]).all() for k in ("mean", "std", "sem"))
    one = kinds["one row, positive"]
    assert np.isnan(ref["std"][one]).all() and np.isnan(ref["sem"][one]).all()
    neg_var = kinds["positive sum, negative variance"]
    assert np.isfinite(ref["mean"][neg_var]).all() and np.isnan(ref["sem"][neg_var]).all()
    w = F.curve_weights(df, "cWNegSome")
    flat, nbin = F._flat_bins(df, g)
    has_negative = np.bincount(flat[(flat >= 0) & (w < 0)], minlength=nbin) > 0
    q = F.dfdraw_profile(df, g, weights=w, kind="weighted")["quantile_0"]
    assert has_negative.any() and (~has_negative).any(), "not vacuous: both kinds of bin in the same curve"
    assert np.isnan(q[has_negative]).all() and np.isfinite(q[~has_negative]).all()
    w = F.curve_weights(df, "cWNotFinite")
    assert np.isnan(w).any() and (w == np.inf).any() and (w == -np.inf).any(), "not vacuous"
    kept = np.isfinite(w)
    with_drop = F.dfdraw_profile(df, g, weights=w, kind="weighted")
    without = F.dfdraw_profile(df.loc[kept].reset_index(drop=True), g, weights=w[kept], kind="weighted")
    for k in STATS:
        np.testing.assert_array_equal(with_drop[k], without[k], err_msg=k)


@UNIT
def test_w3_the_signed_fixtures_hold_every_kind_of_bin():
    """W3 (review C1, C2), runs today and always: the fixtures of the W3 tests hold every kind of bin those tests
    need (see _check_signed_fixtures), so that no W3 test can pass or fail on an empty case."""
    _check_signed_fixtures(_signed_table(), F.GRIDS["16x5"])


@_node()
def test_w2_min_entries_counts_rows_not_weights(node_session, tmp_path):
    """W2 (decision F2, review F2): min_entries counts rows (`count`), never the sum of weights. Curves w and 10 w,
    minimum 60 rows: both keep exactly the same bins, and some kept bins have a weight sum below 60 (so a filter on the
    sum of weights would differ)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cW", "cW10"]
    refs = _curve_refs(df, g, curves)
    kept = refs["cW"]["count"] >= 60
    assert 0.2 < kept.mean() < 0.8 and (kept & (refs["cW"]["entries"] < 60)).any(), "not vacuous"
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves, min_entries=60))
    lines = _lines(node_session)
    _assert_lines(lines, F.curve_lines(refs, g, min_entries=60), "minimum 60 rows")
    for r, c, k in GRID_LINES:
        np.testing.assert_array_equal(lines[(r, c, k, 0)]["x"], lines[(r, c, k, 1)]["x"], err_msg=str((r, c, k)))


@UNIT
def test_w3_a_negative_weight_column_with_a_weighted_median_is_refused_by_name():
    """W3 (decision F5): a weight column with negative values, when a weighted median is asked for (quantiles
    given), is refused in Python, by name: dfdraw's weighted quantile needs weights >= 0. Today the page builds."""
    df, g = _signed_table(), F.GRIDS["16x5"]
    arrays = F.native_arrays(g, weight="wSigned")
    err = F.build_error(df, arrays)
    if err is None:
        sig = F.missing_native(F.from_array(df, arrays), g)
        known_defect(sig is not None, f"a negative weight is not refused; {sig}")
    assert err is not None and err[0] == "ValueError" and "wSigned" in err[1] and "negative" in err[1], err


@_node()
def test_w3_signed_weights_for_mean_and_std(node_session, tmp_path):
    """W3 (decision F5, review C1, C7): the same signed weight column without a median (quantiles empty) builds: mean,
    std and sem follow dfdraw's signed formulas. Every kind of bin is present (checked before the page is built): a
    sum <= 0 gives NaN (also for one row), one row of positive weight and a negative variance give no std."""
    df, g = _signed_table(), F.GRIDS["16x5"]
    _check_signed_fixtures(df, g)
    ref = F.dfdraw_profile(df, g, weights=df["wSigned"].to_numpy(), kind="weighted")
    del ref["quantile_0"]
    F.node_open(node_session, _native(tmp_path, df, g, weight="wSigned", y_stat="mean", hist_extra={"quantiles": []}))
    got = F.node_eval(node_session, F.PROJECTION_JS, [f"{F.HIST}_0", ["entries", "count", "mean", "std", "sem",
                                                                       "sum_w2"]])
    got = {k: F.decode_numbers(v) for k, v in got.items()}
    _assert_projection(got, ref, "signed weights", weighted=True)
    for kind, bins in _signed_kinds(ref).items():           # each kind on its own, so that a failure names it
        for k in ("mean", "std", "sem"):
            F.assert_close(got[k][bins], ref[k][bins], f"{kind}: {k}")


@_node()
def test_w3_weights_computed_in_the_browser_negative_or_not_finite(node_session, tmp_path):
    """W3 (decision F5, review C2): weights computed in the browser cannot be checked in Python. The curve cWNegSome
    (negative in about 1 % of the rows) with a weighted median: in the same curve, the median is NaN in the bins with
    a negative weight and finite in all the others (both kinds checked before the page is built); mean, std and sem
    by the signed formulas. The curve cWNotFinite (NaN, +inf and -inf weights): those rows are dropped."""
    df, g = _signed_table(), F.GRIDS["16x5"]
    _check_signed_fixtures(df, g)
    curves = ["cWNegSome", "cWNotFinite"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    _assert_curves(node_session, df, g, curves, what="browser weights")


@_node()
def test_w4_a_weights_vector(node_session, tmp_path):
    """W4: dfdraw's weights_vector=[None, "w", "w*w2"]: three curves (cOne unweighted, cW and cWW2 weighted, the
    last an expression), each against its oracle; lines E[r,c]:k:v, v the curve's position."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cOne", "cW", "cWW2"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    _assert_curves(node_session, df, g, curves, what="weights vector")


@_node()
def test_w5_a_selection_vector(node_session, tmp_path):
    """W5: dfdraw's selection_vector=["side == 0", "side == 1"]: two curves of weight 0 or 1, kind "unweighted":
    each equals the unweighted oracle on its rows: std with n - 1, sem = std / sqrt(n), the median by numpy's
    "linear" (proposal v0.6, section 3.3)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cSide0", "cSide1"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    _assert_curves(node_session, df, g, curves, what="selection vector")


@_node()
@pytest.mark.parametrize("compose,curves", [("two curves", ["cSide0", "cSide1W"]),
                                            ("outer", ["cSide0", "cSide0W", "cSide1", "cSide1W"])])
def test_w6_selections_times_weights(node_session, tmp_path, compose, curves):
    """W6 (review F3): curves already resolved by the compiler, from selections ["side == 0", "side == 1"] and weights
    [None, "w"]: a direct two-curve page (side 0 unweighted, side 1 times w) and the four combinations of dfdraw's
    vector_compose="outer". The two-curve page is NOT dfdraw's default "inner" for one Y: dfdraw pairs the vectors
    with the Y list and refuses unequal lengths there; the compiler keeps that refusal (stage 3)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    _assert_curves(node_session, df, g, curves, what=compose)


CURVE_SET_JS = r"""async ([value]) => {
  const w = window.__riH.models().filter(m => m.type === 'MultiSelect' && m.title === 'curvesShown');
  if (w.length !== 1) throw Error('expected one MultiSelect titled curvesShown, found ' + w.length);
  w[0].value = value;
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
  return true; }"""


@_node()
def test_w7_the_curve_control_recomputes_nothing(node_session, tmp_path):
    """W7 (review F4, F6): the curve control `curvesShown`, separate from the fixed list of curves `curves`, shows one
    curve, none, then both reordered. All 160 lines shown at load (review C3). At every state all 160 lines E[r,c]:k:v
    exist (no more, no fewer, no duplicate name) and each one's visibility is right; every line keeps its X, Y, colour
    and dash; the whole profile, the weight series of every profile row in order and their list (the fixed curves),
    the rows the histogram selects and the other widgets' values stay the same; a read of the profile after each
    change computes nothing again (bins, sorted rows, profile); at every state the bin and sorted-row arrays are the
    same arrays with the same contents (review R1)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cSide0", "cSide1"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    before = _page_state(node_session, g, series=True)
    _check_visibility(before["lines"], CURVE_LINES, lambda key: True)      # review C3: all shown at load
    assert before["series"] == sorted(curves), before["series"]
    _full_selection(before["mask"], len(df))
    F.node_eval(node_session, F.PROBE_JS)
    assert F.node_eval(node_session, SAVE_ARRAYS_JS) is True, "no bin or sorted-row array to compare"
    for value, shown in ((["cSide1"], {1}), ([], set()), (["cSide1", "cSide0"], {0, 1})):
        F.node_eval(node_session, CURVE_SET_JS, [value])
        _check_state(_page_state(node_session, g, series=True, arrays=True), before, CURVE_LINES,
                     lambda key: key[3] in shown, "curvesShown")
    assert F.node_eval(node_session, F.PROBE_READ_JS) == {"compute_bins": 0, "compute_sorted_indices": 0, "profile": 0}
    assert F.node_eval(node_session, SAME_ARRAYS_JS) is True


@UNIT
def test_w7_the_visibility_check_finds_missing_lines():
    """Review F4, negative control (runs today and always): the reviewer's stub of 2 lines out of 160, with the right
    visibility, must fail the visibility check; a complete set with one wrong bit must fail too; the complete right
    set passes."""
    stub = {(0, 0, 0, 0): {"visible": False}, (0, 0, 0, 1): {"visible": True}}
    with pytest.raises(AssertionError):
        _check_visibility(stub, CURVE_LINES, lambda key: key[3] == 1)
    full = {key: {"visible": key[3] == 1} for key in CURVE_LINES}
    _check_visibility(full, CURVE_LINES, lambda key: key[3] == 1)
    full[(3, 3, 4, 1)] = {"visible": False}
    with pytest.raises(AssertionError):
        _check_visibility(full, CURVE_LINES, lambda key: key[3] == 1)


def _fake_state():
    lines = {key: {"x": np.arange(3.0), "y": np.array([1.0, np.nan, 2.0]), "visible": True,
                   "color": F.CATEGORY10[key[2]], "dash": "solid" if key[3] == 0 else "dashed"} for key in CURVE_LINES}
    return {"lines": lines, "projection": {"mean": np.array([1.0, np.nan]), "count": np.array([3.0, 0.0])},
            "series_rows": ["cSide0", "cSide1"], "series": ["cSide0", "cSide1"],
            "mask": {"rows": 64, "selected": 50, "hash": "a1b2c3d4-e5f60718", "padding_selected": 0,
                     "view_missing": False, "filter_active": True,
                     "filter": {"selected": 50, "hash": "a1b2c3d4-e5f60718", "padding_selected": 0}},
            "widgets": {("RangeSlider", "fCutVar"): [0.0, 1.0],
                        ("MultiSelect", "curvesShown"): ["cSide0", "cSide1"]}}


@UNIT
@pytest.mark.parametrize("change", ["hidden at load", "X of one line", "Y of one line", "colour of one line",
                                    "dash of one line", "a profile value", "a weight series", "the selection",
                                    "two rows' series swapped", "the selected rows, the slider unchanged",
                                    "the row arrays changed at one state", "no selection to compare",
                                    "the rows the histogram uses, the filter unchanged",
                                    "an active filter without the histogram's view"])
def test_c3_the_state_check_finds_a_changed_page(change):
    """Review C3, R1, negative controls (run today and always): a page state with one wrong thing must fail the
    checks of N12 and W7 (_check_visibility at load, _check_state after a change); the unchanged state passes. R1: the
    same set of series with two rows swapped, other selected rows behind an unchanged slider, the row arrays changed
    at one intermediate state (then restored), and a page without a selection to compare."""
    import copy
    before = _fake_state()
    shown = lambda key: key[3] == 1                                        # noqa: E731
    now = copy.deepcopy(before)
    for key in CURVE_LINES:
        now["lines"][key]["visible"] = shown(key)
    now["widgets"][("MultiSelect", "curvesShown")] = ["cSide1"]
    now["arrays"] = True
    _check_visibility(before["lines"], CURVE_LINES, lambda key: True)
    _check_state(now, before, CURVE_LINES, shown, "curvesShown")
    key = (2, 1, 3, 1)
    if change == "hidden at load":
        before["lines"][key]["visible"] = False
        with pytest.raises(AssertionError):
            _check_visibility(before["lines"], CURVE_LINES, lambda k: True)
        return
    if change in ("X of one line", "Y of one line"):
        now["lines"][key]["x" if change.startswith("X") else "y"] = np.array([0.0, 1.0, 2.5])
    elif change == "colour of one line":
        now["lines"][key]["color"] = F.CATEGORY10[0]
    elif change == "dash of one line":
        now["lines"][key]["dash"] = "solid"
    elif change == "a profile value":
        now["projection"]["mean"] = np.array([1.0, 0.0])
    elif change == "a weight series":
        now["series"] = ["cSide1"]
    elif change == "the selection":
        now["widgets"][("RangeSlider", "fCutVar")] = [0.2, 1.0]
    elif change == "two rows' series swapped":
        now["series_rows"] = ["cSide1", "cSide0"]                          # the same set, other rows
    elif change == "the selected rows, the slider unchanged":
        now["mask"]["filter"] = {"selected": 50, "hash": "0000c3d4-e5f60718", "padding_selected": 0}
        now["mask"]["hash"] = "0000c3d4-e5f60718"
    elif change == "the rows the histogram uses, the filter unchanged":
        now["mask"]["selected"], now["mask"]["hash"] = 49, "0000c3d4-e5f60718"
    elif change == "an active filter without the histogram's view":
        now["mask"].update(selected=None, hash=None, padding_selected=None, view_missing=True)
    elif change == "the row arrays changed at one state":
        now["arrays"] = False
    elif change == "no selection to compare":
        before["mask"] = now["mask"] = None
    with pytest.raises(AssertionError):
        _check_state(now, before, CURVE_LINES, shown, "curvesShown")


@_node()
def test_w8_a_selection_change_with_three_curves(node_session, tmp_path):
    """W8: three curves (cOne, cW, cSide1); a cut on fCutVar and its reset: every curve equals its oracle each time,
    and the rows' bins are not computed again."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cOne", "cW", "cSide1"]
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves))
    _assert_curves(node_session, df, g, curves, what="at load")
    F.node_eval(node_session, F.PROBE_JS)
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    _assert_curves(node_session, df, g, curves, _mask(df, {"fCutVar": (0.2, 0.7)}), "cut")
    _set_range(node_session, "fCutVar", "full", _probes())
    _assert_curves(node_session, df, g, curves, what="reset")
    assert _bins_recomputed(node_session) == 0


@_node()
def test_w10_today_a_0_1_weight_gives_numpy_linear_median(node_session, tmp_path):
    """W10, runs today (proposal v0.6, section 3.3): an ordinary profile with one weight series, the selection
    side == 1 as a weight of 0 or 1 (an alias), quantile_method "linear": its entries are the number of selected rows
    and its median equals numpy's unweighted "linear" over them, as dfdraw computes a selection-only curve."""
    df = _table(ROWS_SMALL)
    arrays = _plain_arrays()
    arrays["histograms"][0].update({"weights": "curves", "quantile_method": "linear"})
    arrays["parameters"] = [{"name": "curves", "value": ["cSide1"], "options": ["cSide1"]}]
    arrays["aliases"] = [{"name": "cSide1", "variables": ["side"], "func": F.CURVES["cSide1"]["func"]}]
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "w10.json"))
    got = F.node_eval(node_session, F.PROJECTION_JS, ["hp_0", ["weights", "entries", "mean", "quantile_0"]])
    keep = np.asarray([str(x) for x in got["weights"]]) == "cSide1"
    ref = F.dfdraw_profile(df, {"facets": [], "groups": []}, weights=F.curve_weights(df, "cSide1"), kind="unweighted")
    np.testing.assert_array_equal(F.decode_numbers(got["entries"])[keep], ref["entries"])
    for k in ("mean", "quantile_0"):
        F.assert_close(F.decode_numbers(got[k])[keep], ref[k], f"0/1 weight {k}")


@_node()
@pytest.mark.parametrize("given", [None, "missing", "zero"])
def test_w11_one_value_in_a_bin(node_session, tmp_path, given):
    """W11 (the Architect, 2027-01-01): a small table where many bins hold one row and some two. One row (or one row of positive
    weight) has no std and no sem, as in dfdraw, or 0 with one_row_std="zero"; two rows: dfdraw's numbers. What is drawn is the
    same. Unweighted and weighted curves."""
    df, g = _table(ROWS_SMALL).iloc[:300].reset_index(drop=True), F.GRIDS["16x5"]
    curves = ["cOne", "cW"]
    refs = {c: F.dfdraw_profile(df, g, weights=F.curve_weights(df, c), kind=F.CURVES[c]["kind"], one_row=0. if given == "zero" else np.nan) for c in curves}
    assert (refs["cOne"]["count"] == 1).sum() > 20 and (refs["cOne"]["count"] == 2).sum() > 5, "not vacuous"
    F.node_open(node_session, _native(tmp_path, df, g, curves=curves, hist_extra={} if given is None else {"one_row_std": given}))
    for c in curves:
        got = _read_projection(node_session, g, series=c)
        _assert_projection(got, refs[c], f"one value, {c}", weighted=F.CURVES[c]["kind"] == "weighted")
        one = refs[c]["count"] == 1
        assert ((got["std"][one] == 0) & (got["sem"][one] == 0) if given == "zero" else np.isnan(got["std"][one]) & np.isnan(got["sem"][one])).all(), c
    _assert_lines(_lines(node_session), F.curve_lines(refs, g), "one value")


@_node()
def test_w11_two_rows_with_very_unequal_weights(node_session, tmp_path):
    """W11 (review F7, C4): two rows in one bin with weights 1 and 1e-18: n_eff is exactly 1.0 in float64, but there
    are two rows, so std and sem follow dfdraw's formulas (small, not 0); only one row of non-zero weight has no spread. Checked before the page is built: count 2, n_eff == 1.0, std > 0, sem > 0."""
    base = _table(ROWS_SMALL).iloc[:2].copy()
    base["qMaxExpR0"] = np.array([1.0, 1.1], np.float32)
    for col in ("fFt0Occ", "fHadronicRate", "aTgl", "mdEdxExp"):
        base[col] = np.full(2, base[col].iloc[0], base[col].dtype)
    base["w"] = np.array([1.0, 1e-18], np.float32)
    df, g = base.reset_index(drop=True), F.GRIDS["16x5"]
    ref = F.dfdraw_profile(df, g, weights=df["w"].to_numpy(), kind="weighted")
    b = int(np.nanargmax(ref["count"]))
    n_eff = ref["entries"][b] ** 2 / ref["sum_w2"][b]
    assert ref["count"][b] == 2 and n_eff == 1.0 and ref["std"][b] > 0 and ref["sem"][b] > 0, (n_eff, "not vacuous")
    F.node_open(node_session, _native(tmp_path, df, g, weight="w"))
    got = _read_projection(node_session, g)
    _assert_projection(got, ref, "two very unequal weights", weighted=True)
    assert got["std"][b] > 0 and got["sem"][b] > 0, "a zero error bar for two rows (review C4)"


@_node()
def test_w12_today_pages_without_statistics_keep_their_numbers(node_session, tmp_path):
    """W12, runs today and must keep passing after stage 2: an ordinary profile without the option "statistics"
    keeps RootInteractive's numbers: std with n (the group 7 oracle), entries, mean and its median rule."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "w12", compression="none"))
    _plain_check(node_session, df, np.ones(len(df), bool))
    arrays = _plain_arrays()                                # review F8: also with the default median rule (omitted)
    del arrays["histograms"][0]["quantile_method"]
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "w12_default.json"))
    _plain_check(node_session, df, np.ones(len(df), bool))


@_node()
def test_w12_pages_without_statistics_get_the_new_columns(node_session, tmp_path):
    """W12 (proposal v0.8, section 4.2): an ordinary profile without "statistics" also has count (rows), sum_w2 and
    sem = std / sqrt(entries), with today's std. Today these columns do not exist."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "w12b", compression="none"))
    got = F.node_eval(node_session, F.PROJECTION_JS, ["hp_0", ["entries", "std", "count", "sum_w2", "sem"]])
    known_defect(got["count"] is None and got["sum_w2"] is None and got["sem"] is None,
                 "the profile has no count, sum_w2 and sem yet (PHASE_5_3 stage 2)")
    e, sd = F.decode_numbers(got["entries"]), F.decode_numbers(got["std"])
    np.testing.assert_array_equal(F.decode_numbers(got["count"]), e)
    np.testing.assert_array_equal(F.decode_numbers(got["sum_w2"]), e)
    F.assert_close(F.decode_numbers(got["sem"]), np.where(e > 0, sd / np.sqrt(np.where(e > 0, e, 1)), np.nan), "sem")


# ====================================================================================== Chromium
DRAWN_JS = r"""([name]) => {
  const out = {}, names = [];
  for (const pv of Bokeh.index.query(v => v.model.type === 'Figure' || v.model.type === 'Plot')) {
    for (const r of pv.computed_renderer_views) {
      const n = r.model.name;
      if (!n || !n.startsWith(name + '[') || !r.glyph || !r.glyph._x) continue;
      const key = n.slice(name.length + 1).replace(']', '');
      names.push(key);
      out[key] = {x: Array.from(r.glyph._x), y: Array.from(r.glyph._y), visible: r.model.visible,
        color: r.model.glyph.line_color.value,
        dash: r.model.glyph.line_dash && r.model.glyph.line_dash.value != null ? String(r.model.glyph.line_dash.value)
                                                                               : null};
    }
  }
  return window.__riH.encode({names: names, lines: out}); }"""

# Bokeh.index.query gives an iterator: Array.from, else filter/map give iterators, which reach Python as {} (stage 2)
LEGENDS_JS = r"""() => Array.from(Bokeh.index.query(v => v.model.type === 'Legend')).filter(v => v.model.visible)
  .map(v => v.model.items.filter(i => i.visible !== false).map(i => i.label.value))"""

# review R2: each visible legend item with the line colour and dash of the renderers that draw its swatch
LEGEND_ITEMS_JS = r"""() => Array.from(Bokeh.index.query(v => v.model.type === 'Legend')).filter(v => v.model.visible)
  .map(v => v.model.items.filter(i => i.visible !== false).map(i => ({label: i.label.value,
    renderers: i.renderers.map(r => ({
      color: r.glyph && r.glyph.line_color && r.glyph.line_color.value != null ? r.glyph.line_color.value : null,
      dash: r.glyph && r.glyph.line_dash && r.glyph.line_dash.value != null ? String(r.glyph.line_dash.value)
                                                                            : null}))})))"""

OLD_DRAWN_JS = r"""() => {
  // today's grid: each weight series is a line through its own small source named "h<c>_1#line w_<c>_<g>"
  const out = {};
  for (const pv of Bokeh.index.query(v => v.model.type === 'Figure' || v.model.type === 'Plot')) {
    for (const r of pv.computed_renderer_views) {
      if (!r.glyph || !r.glyph._x || !r.model.glyph || r.model.glyph.type !== 'Line') continue;
      const m = /#line (w_[0-9]+_[0-9]+)$/.exec(r.model.data_source.name || '');
      if (m) out[m[1]] = {x: Array.from(r.glyph._x), y: Array.from(r.glyph._y)};
    }
  }
  return window.__riH.encode(out); }"""


def _open(headless_session, path):
    from .test_headless_display import _open_browser_page
    return _open_browser_page(headless_session, path)


def _drawn(page, name=F.ENTRY):
    import json
    both = json.loads(page.evaluate(DRAWN_JS, [name]))
    assert len(both["names"]) == len(set(both["names"])), "two drawn lines with the same name (review F8)"
    raw = both["lines"]
    out = {}
    for key, v in raw.items():
        parts = key.split(":")
        r, c = (int(x) for x in parts[0].split(","))
        out[(r, c) + tuple(int(x) for x in parts[1:])] = {
            "x": F.decode_numbers(v["x"]), "y": F.decode_numbers(v["y"]), "visible": v["visible"],
            "color": v["color"], "dash": v.get("dash")}
    return out


def _native_html(tmp_path, df, grid, name="native", compression="none", **kw):
    obj = _build_native(df, grid, compression, kw)
    sig = F.missing_native(obj, grid)
    known_defect(sig is not None, sig or "")
    return F.write_html(obj, tmp_path / f"{name}.html")


def _idle(page):
    page.wait_for_function("() => Bokeh.documents[0].is_idle")
    page.wait_for_timeout(300)


@_browser
@pytest.mark.parametrize("compression", F.COMPRESSIONS)
def test_b1_the_drawn_grid(headless_session, tmp_path, compression):
    """B1 (C-V4-4, C-V4-5, C-S1-08): the 16 x 5 grid in Chromium, the data sent both ways. 16 cells and 80
    identifiable lines; each line's drawn X and Y equal dfdraw's median of its cell and group; group k has Category10
    colour k in every cell; one visible legend for the grid, its labels the group intervals, each swatch of its
    group's colour (review R2); after a selection change no stale line. No page error (B4)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g, compression=compression))
    try:
        _assert_lines(_drawn(page), F.oracle_lines(F.dfdraw_profile(df, g), g), "drawn")
        assert all(v["color"] == F.CATEGORY10[k] for (_, _, k), v in _drawn(page).items())
        legends = page.evaluate(LEGENDS_JS)
        assert legends == [GROUP_LABELS], legends
        _check_legend_swatches(page.evaluate(LEGEND_ITEMS_JS), [])                # review R2
        page.evaluate("v => { window.__riH.slider('fCutVar').value = v; }", [0.2, 0.7])
        _idle(page)
        ref = F.dfdraw_profile(df, g, _mask(df, {"fCutVar": (0.2, 0.7)}))
        _assert_lines(_drawn(page), F.oracle_lines(ref, g), "drawn after the cut")
        (tmp_path / "grid.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@_browser
def test_b2_the_group_control(headless_session, tmp_path):
    """B2 (C-V4-1): the real MultiSelect, by the user's selection: some, none, all reordered. The lines of every cell
    are shown and hidden. All 80 lines shown at load; at every state every line's visibility is right and it keeps its
    drawn X, Y, colour and dash (review C3); the selection slider keeps its value and the selected rows stay the same
    (review R1). No page error. Scope (review R3): B2 checks what the browser draws and the selection; the profile,
    the series of its rows and the row arrays are checked on the same page description in Node by N12 and W7."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g))
    try:
        before = _drawn(page)
        _check_visibility(before, GRID_LINES, lambda key: True)
        cut = page.evaluate("() => Array.from(window.__riH.slider('fCutVar').value)")
        mask = page.evaluate(MASK_JS)
        _full_selection(mask, len(df))
        select = page.locator("select[multiple]")
        for labels, shown in ((["0", "2"], {0, 2}), ([], set()), (["4", "3", "2", "1", "0"], {0, 1, 2, 3, 4})):
            select.select_option(labels)
            _idle(page)
            _check_lines_kept(_drawn(page), before, GRID_LINES, lambda key: key[2] in shown)
            assert page.evaluate("() => Array.from(window.__riH.slider('fCutVar').value)") == cut
            assert page.evaluate(MASK_JS) == mask, "the selected rows changed (review R1)"
        assert not errors, errors
    finally:
        ctx.close()


@_browser
def test_b8_a_live_number_of_x_bins(headless_session, tmp_path):
    """B8: X's number of bins is a parameter (select 5, 10, 20). Changing it to 20 recomputes every cell: each line
    has 20 points equal to the oracle with 20 X bins. No page error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g, x_bins_parameter=True))
    try:
        page.locator("select:not([multiple])").first.select_option("20")
        _idle(page)
        expected = F.oracle_lines(F.dfdraw_profile(df, g, x_bins=20), g, x_bins=20)
        _assert_lines(_drawn(page), expected, "20 X bins")
        assert not errors, errors
    finally:
        ctx.close()


@_browser
@pytest.mark.parametrize("stat", ["mean", "quantile_0"])
def test_b9_the_same_lines_as_today(headless_session, tmp_path, stat):
    """B9 (stage 0 re-review C7; C-V4-4, C-S1-05): today's grid G and the native grid N on the same rows and ranges,
    both drawing `stat` as lines. Today's 80 lines are read first and equal the oracle (this part runs today). Then
    N must have exactly the 80 named lines E[r,c]:k, no more and no fewer, before any is compared: the means equal
    G's drawn values within the scientific tolerance (the last bit until the review of step 2: finding C1 and the
    Architect's decision of 2026-12-07, see N6), the medians equal dfdraw's ("linear"; today's grid draws another
    median, see N6); same colours per group. Compared on the drawn arrays, not on pixels (stage 0: pixels differ between
    paints)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ref = F.oracle(df, g)
    expected = _by_cell_group(ref, g)
    medians = _by_cell_group(F.dfdraw_profile(df, g), g)
    old_html = F.write_html(F.from_array(F.add_weights(df, g), F.old_arrays(g, y_stat=stat)), tmp_path / "old.html")
    ctx, page, errors = _open(headless_session, old_html)
    try:
        import json
        old = json.loads(page.evaluate(OLD_DRAWN_JS))
        assert len(old) == 80, len(old)
        for (cell, k), v in expected.items():
            ys = F.decode_numbers(old[f"w_{cell}_{k}"]["y"])
            F.assert_close(F.decode_numbers(old[f"w_{cell}_{k}"]["x"]), F.oracle_lines(ref, g)[(cell // 4, cell % 4, k)][0],
                           f"today {cell} {k} x", rtol=1e-12)
            if stat == "mean":
                F.assert_close(ys, v["mean"], f"today {cell} {k}")
        assert not errors, errors
    finally:
        ctx.close()
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g, y_stat=stat))
    try:
        new = _drawn(page)
        names = {(r, c, k) for r in range(4) for c in range(4) for k in range(5)}
        assert set(new) == names, ("not exactly the 80 named lines", sorted(set(new) ^ names)[:6])
        legends = page.evaluate(LEGENDS_JS)
        assert legends == [GROUP_LABELS], legends
        for (r, c, k), v in new.items():
            o = F.decode_numbers(old[f"w_{r * 4 + c}_{k}"]["y"])
            np.testing.assert_array_equal(v["x"], F.decode_numbers(old[f"w_{r * 4 + c}_{k}"]["x"]),
                                          err_msg=f"X of {(r, c, k)} (review F8)")
            assert v["color"] == F.CATEGORY10[k], (r, c, k, v["color"])
            if stat == "mean":
                F.assert_close(v["y"], o, f"mean {(r, c, k)} against today's grid")
            else:
                F.assert_close(v["y"], medians[(r * 4 + c, k)]["quantile_0"], f"median {(r, c, k)}")
        assert not errors, errors
    finally:
        ctx.close()


GROUP_LABELS = ["[40, 52)", "[52, 64)", "[64, 76)", "[76, 88)", "[88, 100]"]


def _check_style(drawn, legends, curves):
    """Review C5 (proposal section 4.4): group k has Category10 colour k in every line; each curve has one dash in all
    its lines (the same in every cell and group), and the curves' dashes differ; one visible legend, exactly the 5
    group labels in group order, then the curves' labels (by default the series name) in the order of the fixed
    list."""
    for (r, c, k, v), line in drawn.items():
        assert line["color"] == F.CATEGORY10[k], ("colour", (r, c, k, v), line["color"])
    dashes = [{line["dash"] for key, line in drawn.items() if key[3] == v} for v in range(len(curves))]
    assert all(len(d) == 1 for d in dashes), ("a curve with more than one dash", dashes)
    assert len({next(iter(d)) for d in dashes}) == len(curves), ("two curves with the same dash", dashes)
    assert legends == [GROUP_LABELS + list(curves)], legends


def _check_legend_swatches(items, curve_dashes):
    """Review R2 (proposal section 4.4): one visible legend; the swatch of group item k is drawn by renderers of
    Category10 colour k; the swatch of curve item v by renderers of curve v's dash (curve_dashes[v], as its lines are
    drawn); every item has at least one renderer. A curve item's colour and a group item's dash are not fixed."""
    assert len(items) == 1, ("not one visible legend", len(items))
    groups = items[0][:len(items[0]) - len(curve_dashes)]
    curve_items = items[0][len(groups):]
    for k, item in enumerate(groups):
        assert item["renderers"], ("a legend item without a renderer", item["label"])
        assert all(r["color"] == F.CATEGORY10[k] for r in item["renderers"]), ("group swatch", k, item)
    for v, item in enumerate(curve_items):
        assert item["renderers"], ("a legend item without a renderer", item["label"])
        assert all(r["dash"] == curve_dashes[v] for r in item["renderers"]), ("curve swatch", v, item)


def _items(labels, colors, dashes):
    return [[{"label": lab, "renderers": [{"color": c, "dash": d}]} for lab, c, d in zip(labels, colors, dashes)]]


@UNIT
@pytest.mark.parametrize("change", ["a group swatch of another colour", "a curve swatch of the other dash",
                                    "an item without a renderer", "two legends"])
def test_r2_the_legend_swatch_check_finds_a_wrong_swatch(change):
    """Review R2, negative controls (run today and always): the legend swatch check fails when a group item is drawn
    by a renderer of another group's colour, a curve item by the other curve's dash, an item has no renderer, or
    there are two legends; the right legend passes."""
    labels = GROUP_LABELS + ["cSide0", "cSide1"]
    colors = list(F.CATEGORY10[:5]) + ["#808080", "#808080"]
    dashes = ["solid"] * 6 + ["dashed"]
    _check_legend_swatches(_items(labels, colors, dashes), ["solid", "dashed"])
    items = _items(labels, colors, dashes)
    if change == "a group swatch of another colour":
        items[0][3]["renderers"][0]["color"] = F.CATEGORY10[2]
    elif change == "a curve swatch of the other dash":
        items[0][6]["renderers"][0]["dash"] = "solid"
    elif change == "an item without a renderer":
        items[0][1]["renderers"] = []
    elif change == "two legends":
        items = items + items
    with pytest.raises(AssertionError):
        _check_legend_swatches(items, ["solid", "dashed"])


@UNIT
@pytest.mark.parametrize("change", ["swapped dash in one cell", "one dash for both curves", "a wrong colour",
                                    "curve labels swapped", "group labels reordered", "a label missing",
                                    "two legends"])
def test_c5_the_style_check_finds_a_wrong_style(change):
    """Review C5, negative controls (run today and always): W9's style check fails for a wrong dash, colour or legend;
    the right style passes."""
    curves = ["cSide0", "cSide1"]
    drawn = {key: {"color": F.CATEGORY10[key[2]], "dash": ["solid", "dashed"][key[3]]} for key in CURVE_LINES}
    legends = [GROUP_LABELS + curves]
    _check_style(drawn, legends, curves)
    if change == "swapped dash in one cell":
        drawn[(1, 2, 3, 0)]["dash"], drawn[(1, 2, 3, 1)]["dash"] = "dashed", "solid"
    elif change == "one dash for both curves":
        for key in drawn:
            drawn[key]["dash"] = "solid"
    elif change == "a wrong colour":
        drawn[(0, 3, 4, 1)]["color"] = F.CATEGORY10[3]
    elif change == "curve labels swapped":
        legends = [GROUP_LABELS + curves[::-1]]
    elif change == "group labels reordered":
        legends = [GROUP_LABELS[::-1] + curves]
    elif change == "a label missing":
        legends = [GROUP_LABELS + curves[:1]]
    elif change == "two legends":
        legends = [GROUP_LABELS, curves]
    with pytest.raises(AssertionError):
        _check_style(drawn, legends, curves)


@_browser
def test_w9_two_curves_drawn(headless_session, tmp_path):
    """W9: a selection vector of two curves on the 16 x 5 grid in Chromium: exactly 160 named lines E[r,c]:k:v (no
    duplicate name), each drawn X and Y equal to its oracle; the style policy (proposal section 4.4, review C5):
    colour by group, one dash per curve in every cell and group, different for the two curves (lines alone have no
    marker); one visible legend, exactly the 5 group labels then the 2 curve labels, in order; each item's swatch is
    drawn by renderers of its group's colour or its curve's dash (review R2). No page error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    curves = ["cSide0", "cSide1"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g, curves=curves))
    try:
        drawn = _drawn(page)
        names = {(r, c, k, v) for r in range(4) for c in range(4) for k in range(5) for v in range(2)}
        assert set(drawn) == names, ("not exactly the 160 named lines", sorted(set(drawn) ^ names)[:6])
        _assert_lines(drawn, F.curve_lines(_curve_refs(df, g, curves), g), "two curves")
        _check_style(drawn, page.evaluate(LEGENDS_JS), curves)
        dashes = [drawn[(0, 0, 0, v)]["dash"] for v in range(len(curves))]     # one per curve, by _check_style
        _check_legend_swatches(page.evaluate(LEGEND_ITEMS_JS), dashes)
        assert not errors, errors
    finally:
        ctx.close()
