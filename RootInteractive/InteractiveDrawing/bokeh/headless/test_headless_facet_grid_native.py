"""PHASE_5_3 stage 1: the tests of a facet grid with groups drawn from ONE histogram, written before the code.

In plain words.
- A facet grid shows one profile (the median or the mean of Y in bins of X) in many cells, one line per group in each
  cell. Today the compiler writes one histogram per cell and C x G columns of 0/1 weights ("the old way"). Stage 2
  adds the native way: one histogram over Y, X, the facet and the group variables, and one figure entry with the keys
  facet_by and group_by (proposal v0.4, section 3; approved with comments by GPT33.RI, 2026-12-05).
- Every test of the native way fails today with exactly one named reason: the page builds, the keys facet_by and
  group_by are silently ignored, and the entry gives one figure instead of the cells (KnownDefect, a strict expected
  failure). Since stage 2 they are ordinary tests.
- Test N13 fails today for a second reason, on an ordinary profile too: every selection change cuts all rows into
  bins again (HistoNdCDS.ts: change_selection marks the range stale, update_range marks the bins dirty).
- The parts on today's way already run and pass: they show that the oracles, the readers and the old way agree.
- The numbers are judged against independent oracles (review C-V4-8): the group 7 oracle (invariance_oracle.profile)
  and plain numpy sums. Old way against new way to the last bit is a strict extra check, never the reference.

The tests (v0.4 numbering; the review's comments C-V4-1 to C-V4-9 inside them):
  N1  every bin's numbers equal the oracle; each line draws its cell and group      N2  empty cells and groups
  N3  rows outside the grid are counted nowhere                                       N4  min_entries
  N5  a selection changed and set back                                                N6  old way against new way
  N7  one histogram and one set of per-row arrays                                     N9  float16 decodes
  N10 a cell chosen by its bin number                                                 N11 the grid adds up to the plain profile
  N12 showing and hiding groups recomputes nothing                                    N13 a selection change keeps the bins
  N14 the checks in Python, refused by name                                           N15 the bin numbers
  N16 a 7-dimension histogram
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


def _native(tmp_path, df, grid, name="native", **kw):
    """The native page as JSON for Node; KnownDefect while facet_by / group_by do not exist."""
    obj = F.from_array(df, F.native_arrays(grid, **kw))
    sig = F.missing_native(obj, grid)
    known_defect(sig is not None, sig or "")
    return F.write_json(obj, tmp_path / f"{name}.json")


def _projection_columns(grid):
    n = len(F.axes(grid))
    return (["entries", "mean", "std", "quantile_0"] + [f"bin_center_{j}" for j in range(1, n)]
            + [f"bin_index_{j}" for j in range(1, n)])


def _read_projection(session, grid, hist=F.HIST):
    got = F.node_eval(session, F.PROJECTION_JS, [f"{hist}_0", _projection_columns(grid)])
    missing = [k for k, v in got.items() if v is None]
    assert not missing, f"the projection {hist}_0 has no column {missing}"
    return {k: F.decode_numbers(v) for k, v in got.items()}


def _lines(session, name=F.ENTRY):
    got = F.node_eval(session, F.LINES_JS, [name])
    out = {}
    for key, v in got.items():
        cell, k = key.split(":")
        r, c = (int(x) for x in cell.split(","))
        out[(r, c, int(k))] = {"x": F.decode_numbers(v["x"]), "y": F.decode_numbers(v["y"]), "visible": v["visible"],
                               "color": v["color"]}
    return out


def _assert_projection(got, ref, what):
    np.testing.assert_array_equal(got["entries"], np.asarray(ref["entries"], float), err_msg=what + " entries")
    for k in ("mean", "std", "quantile_0"):
        F.assert_close(got[k], ref[k], f"{what} {k}")


def _assert_lines(lines, expected, what):
    assert sorted(lines) == sorted(expected), (what, sorted(set(lines) ^ set(expected))[:6])
    for key, (x, y) in expected.items():
        F.assert_close(lines[key]["x"], x, f"{what} line {key} x", rtol=1e-12)
        F.assert_close(lines[key]["y"], y, f"{what} line {key} y")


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
    }


REFUSALS = _refusal_cases()


@UNIT
@pytest.mark.parametrize("case", list(REFUSALS))
@pytest.mark.xfail(**STRICT)
def test_n14_a_wrong_grid_is_refused_by_name(case):
    """N14 (v0.4 section 3.4): each wrong description is refused in Python, before the page is written, with a
    ValueError that names the wrong key or variable. Today: the page builds and the keys are ignored."""
    figure_extra, hist_update, named = REFUSALS[case]
    df = _table(ROWS_SMALL)
    arrays = F.native_arrays(F.GRIDS["16x5"], extra=figure_extra)
    if hist_update:
        arrays["histograms"][0].update(hist_update)
    if case == "a parameter as the number of facet bins":
        arrays["parameters"].append({"name": "nbinsF", "value": 4, "options": [2, 4, 8]})
    err = F.build_error(df, arrays)
    known_defect(err is not None and err[0] == "KeyError" and "not found in data source None" in err[1],
                 f"refused, but not by name: {case}; {err}")
    if err is None:
        obj = F.from_array(df, arrays)
        sig = F.missing_native(obj, F.GRIDS["16x5"])
        known_defect(sig is not None, f"not refused: {case}; {sig}")
    assert err is not None, f"not refused: {case}"
    assert err[0] == "ValueError" and named in err[1], err


# ====================================================================================== N1: the numbers
@_node()
@pytest.mark.parametrize("grid,rows", [("16x5", ROWS), ("4x3x5", ROWS_SMALL), ("4x3x2", ROWS_SMALL),
                                       ("codes", ROWS_SMALL)])
@pytest.mark.xfail(**STRICT)
def test_n1_every_bin_and_every_line_equal_the_oracle(node_session, tmp_path, grid, rows):
    """N1: for every X bin x cell x group, entries (exact), mean, std (ddof 0) and median equal the group 7 oracle;
    the projection's bin_index columns keep the histogram's own axis numbering (C-V4-2); each cell's line of each
    group draws exactly that cell's and group's projection rows, in X order (the naming contract, C-V4-4)."""
    df, g = _table(rows), F.GRIDS[grid]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.oracle(df, g)
    _assert_projection(got, ref, grid)
    for j, idx in _expected_bin_index(got, g).items():
        np.testing.assert_array_equal(got[f"bin_index_{j}"], idx, err_msg=f"bin_index_{j}")
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), grid)


@_node()
@pytest.mark.xfail(**STRICT)
def test_n2_empty_cells_and_groups(node_session, tmp_path):
    """N2: on the sparse grid (three cells without rows, one cell without group 4): entries 0, mean, std and median
    NaN, no error; the empty cells still have their lines (all NaN), so the grid's legend is the same everywhere."""
    df, g = _table(ROWS_SMALL, sparse=True), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.oracle(df, g)
    assert (np.asarray(ref["entries"]) == 0).sum() >= 3 * 5 * 10, "the sparse grid must have empty bins"
    _assert_projection(got, ref, "sparse")
    lines = _lines(node_session)
    for r, c in ((0, 0), (1, 1), (3, 3)):                     # cells 0, 5 and 15 (cell = r * 4 + c)
        for k in range(5):
            assert np.isnan(lines[(r, c, k)]["y"]).all(), (r, c, k)
    assert np.isnan(lines[(2, 1, 4)]["y"]).all()               # cell 9, group 4


@_node()
@pytest.mark.xfail(**STRICT)
def test_n3_rows_outside_the_grid_are_counted_nowhere(node_session, tmp_path):
    """N3: rows with a facet value above and below its range, a group value NaN, or the category code's missing
    sentinel 255 are in no bin and raise no error; every bin equals the oracle of the table without them."""
    g = F.GRIDS["2x2x2x2"]
    base = _table(ROWS_SMALL)
    df = F.add_outside_rows(base)
    ref_without, ref_with = F.oracle(base, g), F.oracle(df, g)
    np.testing.assert_array_equal(ref_with["entries"], ref_without["entries"])     # the oracle agrees: not vacuous
    assert len(df) == len(base) + 32
    F.node_open(node_session, _native(tmp_path, df, g))
    _assert_projection(_read_projection(node_session, g), ref_without, "outside rows")


@_node()
@pytest.mark.xfail(**STRICT)
def test_n4_min_entries_hides_exactly_the_bins_below_it(node_session, tmp_path):
    """N4: the existing filter 'entries >= minEntries' (here 250, about half of the bins) AND-ed with each cell's own
    rows: each line draws exactly its rows with at least 250 entries. No second mechanism."""
    df, g = _table(ROWS), F.GRIDS["16x5"]
    ref = F.oracle(df, g)
    below = (np.asarray(ref["entries"]) < 250).mean()
    assert 0.2 < below < 0.8, below
    F.node_open(node_session, _native(tmp_path, df, g, min_entries=250))
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g, min_entries=250), "minEntries 250")


@_node()
@pytest.mark.xfail(**STRICT)
def test_n5_a_selection_changed_and_set_back(node_session, tmp_path):
    """N5: a cut on fCutVar, then a second cut on X: every bin and line equal the oracle on the selected rows. Both
    set back: every bin equals its value at load, exactly."""
    df, g = _table(ROWS), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g, widgets=("fCutVar", "fFt0Occ")))
    at_load = _read_projection(node_session, g)
    cuts = {}
    for col, value in (("fCutVar", (0.2, 0.7)), ("fFt0Occ", (30000.0, 150000.0))):
        _set_range(node_session, col, value, _probes())
        cuts[col] = value
        ref = F.oracle(df, g, _mask(df, cuts))
        _assert_projection(_read_projection(node_session, g), ref, f"cut {cuts}")
        _assert_lines(_lines(node_session), F.oracle_lines(ref, g), f"cut {cuts}")
    for col in ("fCutVar", "fFt0Occ"):
        _set_range(node_session, col, "full", _probes())
    back = _read_projection(node_session, g)
    for k in ("entries", "mean", "std", "quantile_0"):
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
@pytest.mark.xfail(**STRICT)
def test_n6_old_way_against_new_way(node_session, tmp_path):
    """N6 (C-V4-8): the same rows built both ways, with the same given ranges. First today's way against the oracle
    (entries, mean, std; the median is reported, see below); then the new way against the oracle; then, as a strict
    extra check, entries, mean and std of the two ways equal to the last bit: the rows of a bin are visited in the
    same order and today's 0-weights add exactly zero (HistoNdProfile.ts, the running mean)."""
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
    _assert_projection(new, F.oracle(df, g), "new way")
    new_by = _by_cell_group(new, g)
    for key in old:
        for stat in ("entries", "mean", "std"):
            a, b = old[key][stat], new_by[key][stat]
            same = np.array_equal(a.view(np.int64), b.view(np.int64)) or np.array_equal(a, b, equal_nan=True)
            assert same, f"old and new way differ in the last bit: {key} {stat}: {a - b}"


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
ARRAYS_JS = r"""() => {
  const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS');
  return window.__riH.encode(h.map(m => ({name: m.name,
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
@pytest.mark.xfail(**STRICT)
def test_n7_one_histogram_and_one_set_of_arrays(node_session, tmp_path, grid):
    """N7: whatever the number of cells (4, 12, 16): exactly one HistoNdCDS and one HistoNdProfile; one bin array
    of all rows, one list of the selected rows in bin order, at most one pooled copy of Y. The dense bin count is
    printed (it does not depend on the rows)."""
    df, g = _table(ROWS_SMALL), F.GRIDS[grid]
    F.node_open(node_session, _native(tmp_path, df, g))
    _read_projection(node_session, g)
    counts = F.node_eval(node_session, F.COUNT_JS)
    assert counts.get("HistoNdCDS") == 1 and counts.get("HistoNdProfile") == 1, counts
    (a,) = F.node_eval(node_session, ARRAYS_JS)
    inside = int(np.asarray(F.oracle(df, g)["entries"]).sum())
    assert a["bins"] == len(df) and a["sorted"] == inside and (a["pool"] or 0) <= 1, (a, len(df), inside)
    print(f"N7 {grid}: dense bins {int(np.prod([x[1] for x in F.axes(g)]))}")


# ====================================================================================== N9: float16
FLOAT16_JS = r"""() => { const ms = window.__riH.models().filter(m => m.type === 'HistoNdProfile');
  try { return window.__riH.encode({entries: Array.from(ms[0].get_column('entries'))}); }
  catch (e) { return window.__riH.encode({error: e.message}); } }"""


@_node()
@pytest.mark.xfail(**STRICT)
def test_n9_a_float16_column_decodes(node_session, tmp_path):
    """N9: a float16 column (Y) in a compressed page decodes to numpy's values: the profile's entries equal numpy's.
    Today the page cannot read it: 'Unknown dtype: float16' (SerializationUtils.ts)."""
    df = _table(ROWS_SMALL)
    df["qMaxExpR0"] = df["qMaxExpR0"].astype(np.float16)
    arrays = {"figures": [[["bin_center_1"], ["mean"], {"source": "h16_0"}]], "widgets": [["range", ["fCutVar"]]],
              "histograms": [{"name": "h16", "variables": ["qMaxExpR0", "fFt0Occ"], "nbins": [8, 10],
                              "range": [F.Y_RANGE, list(F.X_AXIS[2])], "unbinned_projections": True,
                              "quantiles": [0.5]}],
              "parameters": [], "layout": [[0]], "widgetLayout": [[0]]}
    F.node_open(node_session, F.write_json(F.from_array(df, arrays), tmp_path / "f16.json"))
    got = F.node_eval(node_session, FLOAT16_JS)
    known_defect(got.get("error") == "Unknown dtype: float16", "float16 is not decoded: " + str(got.get("error")))
    ref = io.profile([df["qMaxExpR0"].to_numpy().astype(np.float64), df["fFt0Occ"].to_numpy().astype(np.float64)],
                     [8, 10], np.ones(len(df), bool), 0, [0.5], ranges=[tuple(F.Y_RANGE), F.X_AXIS[2]])
    np.testing.assert_array_equal(F.decode_numbers(got["entries"]), np.asarray(ref["entries"], float))


# ====================================================================================== N10: a cell by its bin number
@_node()
@pytest.mark.xfail(**STRICT)
def test_n10_twelve_cells_chosen_by_their_bin_number(node_session, tmp_path):
    """N10: 12 cells over [0, 1.2] (centres such as 0.15000000000000002): each cell's lines draw exactly the rows of
    its bin number bin_index_2, never chosen by comparing the float centre."""
    df, g = _table(ROWS_SMALL), F.GRIDS["12cells"]
    F.node_open(node_session, _native(tmp_path, df, g))
    got, ref = _read_projection(node_session, g), F.oracle(df, g)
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
@pytest.mark.xfail(**STRICT)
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
GROUP_SET_JS = r"""async ([value]) => {
  const w = window.__riH.models().filter(m => m.type === 'MultiSelect' && m.title === 'groupsShown');
  if (w.length !== 1) throw Error('expected one MultiSelect titled groupsShown, found ' + w.length);
  w[0].value = value;
  for (let i = 0; i < 10; i++) await new Promise(r => setTimeout(r, 0));
  return true; }"""


@_node()
@pytest.mark.xfail(**STRICT)
def test_n12_showing_and_hiding_groups_recomputes_nothing(node_session, tmp_path):
    """N12 (C-V4-1): the group control's widget gives text values ("0", "2"), turned into group numbers. Some, none,
    all reordered, and a value that is not a group: only the lines' visibility changes; the bins, the sorted rows and
    the profile are not computed again, and the per-row arrays are the same arrays."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    _read_projection(node_session, g)
    F.node_eval(node_session, F.PROBE_JS)
    F.node_eval(node_session, "() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];"
                              " window.__riArrays = [h._bin_indices, h._sorted_indices]; return true; }")
    for value, shown in ((["0", "2"], {0, 2}), ([], set()), (["4", "3", "2", "1", "0"], {0, 1, 2, 3, 4}),
                         (["1", "7"], {1})):
        F.node_eval(node_session, GROUP_SET_JS, [value])
        lines = _lines(node_session)
        assert {k for (_, _, k), v in lines.items() if v["visible"]} == shown, (value, shown)
        assert all(v["visible"] == (k in shown) for (_, _, k), v in lines.items()), value
    assert F.node_eval(node_session, F.PROBE_READ_JS) == {"compute_bins": 0, "compute_sorted_indices": 0, "profile": 0}
    assert F.node_eval(node_session, "() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];"
                                     " return h._bin_indices === window.__riArrays[0] &&"
                                     " h._sorted_indices === window.__riArrays[1]; }") is True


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


def _bins_recomputed(session):
    return F.node_eval(session, F.PROBE_READ_JS)["compute_bins"]


@_node()
@pytest.mark.xfail(**STRICT)
def test_n13_a_selection_change_keeps_the_bins_of_a_plain_profile(node_session, tmp_path):
    """N13 (the Architect's decision; C-V4-3): an ordinary profile with every range given. A selection change and its
    reset do not compute the rows' bins again, and every bin still equals the oracle. Today every selection change
    computes them again (exact signature: once per change)."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "plain13"))
    _plain_check(node_session, df, np.ones(len(df), bool))
    F.node_eval(node_session, F.PROBE_JS)
    probes = [["hp_0", "entries", ["HistoNdProfile"]]]
    _set_range(node_session, "fCutVar", (0.2, 0.7), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.2, 0.7)}))
    first = _bins_recomputed(node_session)
    _set_range(node_session, "fCutVar", "full", probes)
    _plain_check(node_session, df, np.ones(len(df), bool))
    n = _bins_recomputed(node_session)
    known_defect(first == 1 and n == 2, f"the row bins are recomputed on a selection change ({n} times for 2 changes)")
    assert n == 0, f"the row bins were computed {n} times for two selection changes"


@_node()
def test_n13_a_changed_column_of_the_same_length_recomputes_the_bins(node_session, tmp_path):
    """N13 (C-V4-3), runs today and must still pass after stage 2: the source's X column replaced by new values of the
    same length: the bins are computed again and every bin equals the oracle on the new values."""
    df = _table(ROWS_SMALL)
    F.node_open(node_session, _plain_page(tmp_path, df, "plain13m", compression=None))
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
@pytest.mark.xfail(**STRICT)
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
    F.node_eval(node_session, F.PROBE_JS)
    probes = [["hp_0", "entries", ["HistoNdProfile"]]]
    _set_range(node_session, "fCutVar", (0.2, 0.7), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.2, 0.7)}), y_range=None)
    kept = _bins_recomputed(node_session)
    _set_range(node_session, "fCutVar", (0.6, 1.0), probes)
    _plain_check(node_session, df, _mask(df, {"fCutVar": (0.6, 1.0)}), y_range=None)
    assert _bins_recomputed(node_session) >= kept + 1, "a changed range must compute the bins again"
    known_defect(kept >= 1, f"the row bins are recomputed ({kept} times) on a selection change that keeps the "
                            f"automatic range")
    assert kept == 0, kept


@_node()
@pytest.mark.xfail(**STRICT)
def test_n13_a_selection_change_keeps_the_bins_of_the_grid(node_session, tmp_path):
    """N13 on the native grid: a selection change computes the bins zero times; the lines equal the oracle."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    F.node_open(node_session, _native(tmp_path, df, g))
    _read_projection(node_session, g)
    F.node_eval(node_session, F.PROBE_JS)
    _set_range(node_session, "fCutVar", (0.2, 0.7), _probes())
    ref = F.oracle(df, g, _mask(df, {"fCutVar": (0.2, 0.7)}))
    _assert_lines(_lines(node_session), F.oracle_lines(ref, g), "cut")
    assert _bins_recomputed(node_session) == 0


# ====================================================================================== N15: the bin numbers
@_node()
@pytest.mark.xfail(**STRICT)
def test_n15_bin_numbers_on_the_histogram_and_its_projection(node_session, tmp_path):
    """N15 (C-V4-2): values on the lower edge, an inner edge and the upper edge (the range maximum in the last bin),
    just outside both ends, and NaN, for a facet and a group variable. The histogram has bin_index_0 ... bin_index_3
    and its projection along Y bin_index_1 ... bin_index_3 (the histogram's own numbering), integers equal to the bin
    of the centre; the entries equal the oracle's (outside values and NaN in no bin)."""
    df = F.edge_table()
    g = {"facets": [("fHadronicRate", 4, [0, 50])], "groups": [("mdEdxExp", 5, [40, 100])]}
    F.node_open(node_session, _native(tmp_path, df, g))
    got = _read_projection(node_session, g)
    for j, idx in _expected_bin_index(got, g).items():
        np.testing.assert_array_equal(got[f"bin_index_{j}"], idx, err_msg=f"bin_index_{j}")
    np.testing.assert_array_equal(got["entries"], np.asarray(F.oracle(df, g)["entries"], float))
    hist = F.node_eval(node_session, r"""() => { const h = window.__riH.models().filter(m => m.type === 'HistoNdCDS')[0];
      const r = {}; for (let j = 0; j < 4; j++) { const v = h.get_column('bin_index_' + j);
      r[j] = v == null ? null : Array.from(v); } return window.__riH.encode(r); }""")
    for j in range(4):
        assert hist[str(j)] is not None, f"the histogram has no bin_index_{j}"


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
@pytest.mark.xfail(**STRICT)
def test_n16_a_grid_on_six_axes(node_session, tmp_path):
    """N16, the grid part: Y, X, two facet and two group variables (6 axes, 4 cells x 6 groups) equal the oracle."""
    df, g = _table(ROWS_SMALL), F.GRIDS["2x2x2x2"]
    F.node_open(node_session, _native(tmp_path, df, g))
    _assert_projection(_read_projection(node_session, g), F.oracle(df, g), "6 axes")
    _assert_lines(_lines(node_session), F.oracle_lines(F.oracle(df, g), g), "6 axes")


# ====================================================================================== Chromium
DRAWN_JS = r"""([name]) => {
  const out = {};
  for (const pv of Bokeh.index.query(v => v.model.type === 'Figure' || v.model.type === 'Plot')) {
    for (const r of pv.computed_renderer_views) {
      const n = r.model.name;
      if (!n || !n.startsWith(name + '[') || !r.glyph || !r.glyph._x) continue;
      out[n.slice(name.length + 1).replace(']', '')] = {x: Array.from(r.glyph._x), y: Array.from(r.glyph._y),
        visible: r.model.visible, color: r.model.glyph.line_color.value};
    }
  }
  return window.__riH.encode(out); }"""

LEGENDS_JS = r"""() => Bokeh.index.query(v => v.model.type === 'Legend').filter(v => v.model.visible)
  .map(v => v.model.items.filter(i => i.visible !== false).map(i => i.label.value))"""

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
    raw = json.loads(page.evaluate(DRAWN_JS, [name]))
    out = {}
    for key, v in raw.items():
        cell, k = key.split(":")
        r, c = (int(x) for x in cell.split(","))
        out[(r, c, int(k))] = {"x": F.decode_numbers(v["x"]), "y": F.decode_numbers(v["y"]), "visible": v["visible"],
                               "color": v["color"]}
    return out


def _native_html(tmp_path, df, grid, name="native", **kw):
    obj = F.from_array(df, F.native_arrays(grid, **kw))
    sig = F.missing_native(obj, grid)
    known_defect(sig is not None, sig or "")
    return F.write_html(obj, tmp_path / f"{name}.html")


def _idle(page):
    page.wait_for_function("() => Bokeh.documents[0].is_idle")
    page.wait_for_timeout(300)


@_browser
@pytest.mark.xfail(**STRICT)
def test_b1_the_drawn_grid(headless_session, tmp_path):
    """B1 (C-V4-4, C-V4-5): the 16 x 5 grid in Chromium. 16 cells and 80 identifiable lines; each line's drawn X and
    Y equal the oracle of its cell and group; group k has Category10 colour k in every cell; one visible legend for
    the grid, its labels the group intervals; after a selection change no stale line. No page error (B4)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g))
    try:
        _assert_lines(_drawn(page), F.oracle_lines(F.oracle(df, g), g), "drawn")
        assert all(v["color"] == F.CATEGORY10[k] for (_, _, k), v in _drawn(page).items())
        legends = page.evaluate(LEGENDS_JS)
        assert len(legends) == 1 and legends[0] == ["[40, 52)", "[52, 64)", "[64, 76)", "[76, 88)", "[88, 100]"], legends
        page.evaluate("v => { window.__riH.slider('fCutVar').value = v; }", [0.2, 0.7])
        _idle(page)
        ref = F.oracle(df, g, _mask(df, {"fCutVar": (0.2, 0.7)}))
        _assert_lines(_drawn(page), F.oracle_lines(ref, g), "drawn after the cut")
        (tmp_path / "grid.png").write_bytes(page.screenshot(full_page=True))
        assert not errors, errors
    finally:
        ctx.close()


@_browser
@pytest.mark.xfail(**STRICT)
def test_b2_the_group_control(headless_session, tmp_path):
    """B2 (C-V4-1): the real MultiSelect, by the user's selection: some, none, all reordered. The lines of every cell
    are shown and hidden; the drawn values of the shown lines do not change; no page error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g))
    try:
        before = _drawn(page)
        select = page.locator("select[multiple]")
        for labels, shown in ((["0", "2"], {0, 2}), ([], set()), (["4", "3", "2", "1", "0"], {0, 1, 2, 3, 4})):
            select.select_option(labels)
            _idle(page)
            now = _drawn(page)
            assert {k for (_, _, k), v in now.items() if v["visible"]} == shown, labels
            for key, v in now.items():
                np.testing.assert_array_equal(v["y"], before[key]["y"])
        assert not errors, errors
    finally:
        ctx.close()


@_browser
@pytest.mark.xfail(**STRICT)
def test_b8_a_live_number_of_x_bins(headless_session, tmp_path):
    """B8: X's number of bins is a parameter (select 5, 10, 20). Changing it to 20 recomputes every cell: each line
    has 20 points equal to the oracle with 20 X bins. No page error."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ctx, page, errors = _open(headless_session, _native_html(tmp_path, df, g, x_bins_parameter=True))
    try:
        page.locator("select:not([multiple])").first.select_option("20")
        _idle(page)
        expected = F.oracle_lines(F.oracle(df, g, x_bins=20), g, x_bins=20)
        _assert_lines(_drawn(page), expected, "20 X bins")
        assert not errors, errors
    finally:
        ctx.close()


@_browser
@pytest.mark.parametrize("stat", ["mean", "quantile_0"])
@pytest.mark.xfail(**STRICT)
def test_b9_the_same_lines_as_today(headless_session, tmp_path, stat):
    """B9 (stage 0 re-review C7; C-V4-4): today's grid G and the native grid N on the same rows and ranges, both
    drawing `stat` as lines. Today's 80 lines are read first and equal the oracle (this part runs today). Then N's 80
    lines: the means equal G's drawn values to the last bit, the medians each equal the oracle; same colours per
    group. Compared on the drawn arrays, not on pixels (stage 0: pixels differ between paints)."""
    df, g = _table(ROWS_SMALL), F.GRIDS["16x5"]
    ref = F.oracle(df, g)
    expected = _by_cell_group(ref, g)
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
        for (r, c, k), v in new.items():
            o = F.decode_numbers(old[f"w_{r * 4 + c}_{k}"]["y"])
            if stat == "mean":
                assert np.array_equal(v["y"], o, equal_nan=True), (r, c, k)
            else:
                F.assert_close(v["y"], expected[(r * 4 + c, k)]["quantile_0"], f"median {(r, c, k)}")
        assert not errors, errors
    finally:
        ctx.close()
