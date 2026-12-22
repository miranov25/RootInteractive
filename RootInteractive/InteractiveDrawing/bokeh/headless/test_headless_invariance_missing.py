"""PHASE_5_4 iteration 2a, dashboard D4: invariance and reference tests of the missing values and the popups on one live
page (Claude10.RI, 2026-12-18; combined implementation proposal v0.1, approved 6/6 on 2026-12-18).

In plain words:
- **The page** (dashboards/invariance_missing.py, which you can run yourself): 20,011 rows, one control of each kind
  (range, slider, spinner pair, select, multiple list, bit mask, text query) on the main table and a range control on a
  second table of the same length; each control has its popup (off; inside or outside; missing values kept or removed;
  only missing). Histograms (counts, nonnegative and signed weights, rows by id, the other table), an unbinned profile
  and a slider of the number of bins.
- **The sweep** (dashboards/invariance_sweep.py): for one control, every other control held in a background state,
  each popup state is chosen as a click does; after each, the page's rows (as row ids), histograms, profile, title
  numbers, table lines and selection table are read and compared:
  - with the reference (dashboards/invariance_missing.py: numpy on the original typed data and the requested settings);
  - with each other: inside without missing + outside without missing + only missing = off, row by row and bin by bin
    (the partition), and the same for the missing algebra; the other table does not change; back to the background,
    every row and bin is as before;
  - in two modes: **isolated** (every other control off) and **combined** (every other control at a real cut). Faults
    can hide behind other cuts (Claude20's and Claude3's experiments), so both are required.
- **Every part of every partition holds witness rows** in both modes (proved first, without the browser).
- **Registered defects** that show on this page are strict expected failures with their exact signature: the select's
  empty text "" (stage 2 item 1) at load; the table lines placed in the first tab (stage 3 item 3). The other register
  items are in test_headless_phase5_4_register.py.
- **Each test ends at the page's state at load** (driver: restore, then every array, line, popup and control compared
  with the load; a page left different is opened again).

Words used: a **state** is one setting of the controls; **background** the states and cuts of the other controls;
a **part** one set of rows of a partition; **witness rows** rows placed so that every part holds rows.

Target: browser_invariance_dashboards (all tests of the page in one pytest-xdist worker).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from .dashboards import invariance_compare as C
from .dashboards import invariance_driver as drv
from .dashboards import invariance_missing as M
from .dashboards import invariance_sweep as SW
from .oracles import statistics as ST

ROWS = int(os.environ.get("RI_INVARIANCE_D4_ROWS", str(M.ROWS)))
HISTS = ["hx", "hxw", "hxs", "hid", "hox"]
PROFS = ["hxy_1"]
HIST_TABLES = {"hox": "other", **{h: "main" for h in HISTS if h != "hox"}}
VALUE_CONTROLS = [("slider", "a"), ("vslider", "s"), ("spinner", "min(d)"), ("spinner", "max(d)"), ("select", "t1"),
                  ("list", "t2"), ("list", "f"), ("slider", "other.a2"), ("vslider", "nb")]
CONTROLS = [("popup", c.name) for c in M.CONTROLS] + VALUE_CONTROLS
PROBES = [["hx", "bin_count", ["HistogramCDS"]], ["hox", "bin_count", ["HistogramCDS"]],
          ["hxy_1", "entries", ["HistoNdProfile"]]]
UNIT = pytest.mark.headless_unit

S2_1 = ("stage 2 review item 1 (P0), on D4 at load: the select t1 starts at the empty text \"\" and keeps only the "
        "missing rows, not the rows whose value is \"\" (it takes \"\" for no selection)")
S2_5_D4 = ("stage 2 review item 5 (P0), Claude20's witness on D4: after the table is emptied (0 rows) and grows "
           "again (33 rows, then 20,011), the selection keeps rows that the controls reject: every control's own rows "
           "are right, the table's intersection is not (its counts per row are not rebuilt); the self-check [1] sees it")
S3_3 = ("stage 3 review item 3 (P1): every table line is placed in the first tab with controls, not in the tab of its "
        "own table's controls (D4: the line of table other is in the tab 'Main table')")


def browser(fn):
    # PHASE_5_4 iteration 4 (final review of iteration 3): the feature marker is written on each test, in the literal
    # form the capability record's reader finds (scripts/generate_capability_matrix.py reads decorators from the source)
    for mark in (pytest.mark.browser_invariance_dashboards, pytest.mark.backend("browser"),
                 pytest.mark.layer("invariance"), pytest.mark.xdist_group("invariance_missing")):
        fn = mark(fn)
    return fn


# ============================================================================================== the page in tests
class D4:
    def __init__(self, page: drv.Page, t: dict, out: Path):
        self.page, self.t, self.out = page, t, out

    @staticmethod
    def cut_changes(c: M.Control, value=None) -> list:
        v = c.cut if value is None else value
        if c.kind == "range":
            return [["slider", c.name, list(v)]]
        if c.kind == "slider":
            return [["vslider", c.name, v]]
        if c.kind == "spinnerRange":
            return [["spinner", f"min({c.name})", v[0]], ["spinner", f"max({c.name})", v[1]]]
        if c.kind == "select":
            return [["select", c.name, v]]
        if c.kind in ("multiSelect", "bitmask"):
            return [["list", c.name, list(v)]]
        return []

    def background(self, mode: str, focus: M.Control) -> dict:
        """Every control at its conditioned cut; the others off (isolated) or in their background state (combined);
        the focus control in its background state. Returns the states."""
        states = M.conditioned_states(mode, focus.name)
        states[focus.name] = focus.background
        changes = []
        for c in M.CONTROLS:
            changes += self.cut_changes(c)
        changes += [["popup", c.name, states.get(c.name, "off")] for c in M.CONTROLS]
        self.page.apply(f"background {mode} {focus.name}", changes)
        return states

    def expect(self, states: dict, values: dict = None, t: dict = None, nbins: int = None) -> dict:
        """The reference for the states: per table the row ids, the histograms, the profile, the statistics."""
        t = self.t if t is None else t
        out = {"ids": {}, "hists": {}, "stats": {}, "keep": {}}
        for table in ("main", "other"):
            keep = M.selection(t, states, values, table=table)
            out["keep"][table] = keep
            out["ids"][table] = t[table]["rid"].to_numpy()[keep]
            out["stats"][table] = M.statistics(t, states, values, table=table)
        for h in HISTS:
            out["hists"][h] = M.histogram(t, h, out["keep"][HIST_TABLES[h]], nbins if h == "hx" else None)
        out["prof"] = {"hxy_1": M.profile(t, out["keep"]["main"])}
        # iteration 2c (2C-04): each control's own rows (its whole rule in its state; every row when off), as row ids
        values = values or {}
        out["own"] = {}
        for c in M.CONTROLS:
            st = states.get(c.name, "off")
            rid = t[c.table]["rid"].to_numpy()
            out["own"][c.name] = rid if st == "off" else rid[M.kept(t, c, st, values.get(c.name))]
        return out


def stats_problems(snap: SW.Snap, exp: dict, states: dict, where: str) -> list:
    """The title numbers, the table lines and the selection table against the reference (oracles/statistics.py),
    computed independently of the page's own formatting code. Iteration 2c (review item 2C-06): the selection table
    exactly - one row per control (a name twice is a problem, not the last one kept), no row of a control the reference
    does not know, every column as long as the others, and one "all controls" row per table (found by its type and its
    table, not by the blank control name), with exactly the table's selected and rejected rows. Iteration 3 (2C-06): a
    control's row also names its table (cdsName: blank for the main table), and an "all controls" row fills no field
    of a control."""
    bad = []
    rows_of = {}
    tab = snap.seltab
    if tab is not None:
        data = tab["data"]
        lengths = {f: len(v) for f, v in data.items()}
        if len(set(lengths.values())) != 1:
            bad.append(f"{where}: the selection table's columns have different lengths: {lengths}")
        names = data.get("control", [])
        types = data.get("type", [""] * len(names))
        for k, n in enumerate(names):
            if n in (None, "") or types[k] == "all controls":
                continue
            if n in rows_of:
                bad.append(f"{where}: the selection table has two rows of control {n}")
            rows_of[n] = k
        known = {name for st in exp["stats"].values() for name in st["names"]}
        bad += [f"{where}: the selection table has a row of control {n}, which the reference does not know"
                for n in rows_of if n not in known]
        for table, st in exp["stats"].items():
            ident = "" if table == "main" else table
            agg = [k for k, ty in enumerate(types) if ty == "all controls" and (data.get("cdsName") or [""] * len(types))[k] == ident]
            if len(agg) != 1:
                bad.append(f"{where}: {len(agg)} rows 'all controls' of table {table} in the selection table, one expected")
                continue
            k = agg[0]
            got_agg = (data.get("selected", [None] * (k + 1))[k], data.get("rejected", [None] * (k + 1))[k])
            want_agg = (str(st["selected"]), str(st["all"] - st["selected"]))
            if got_agg != want_agg:
                bad.append(f"{where}: the row 'all controls' of table {table} says selected, rejected {got_agg}, the "
                           f"reference {want_agg}")
            # iteration 3 (2C-06): every other field of the row is blank (it belongs to no control)
            filled = {f: v[k] for f, v in data.items() if f not in ("type", "cdsName", "selected", "rejected")
                      and v[k] not in (None, "")}
            if filled:
                bad.append(f"{where}: the row 'all controls' of table {table} fills fields of a control: {filled}")
        n_agg = sum(ty == "all controls" for ty in types)
        if n_agg != len(exp["stats"]):
            bad.append(f"{where}: {n_agg} rows 'all controls', {len(exp['stats'])} tables")
    for table, st in exp["stats"].items():
        line = ST.parse_line(snap.tables[table]["line"] or "")
        if line != (table, st["selected"], st["all"]):
            bad.append(f"{where}: the line of {table} is {snap.tables[table]['line']!r}, the reference "
                       f"{table}: {st['selected']} / {st['all']} selected")
        for name, c in zip(st["names"], st["controls"]):
            off = states.get(name, "off") == "off"
            want = ST.title_text(c["selected"], c["missing"], off)
            got = snap.controls.get(name, {}).get("text")
            if got != want:
                bad.append(f"{where}: control {name} shows {got!r}, the reference {want!r}")
            if tab is None or name not in rows_of:
                bad.append(f"{where}: no row of control {name} in the selection table")
                continue
            k = rows_of[name]
            want_row = {"selected": str(c["selected"]), "rejected": str(c["rejected"]),
                        "missing": "n/a" if c["missing"] is None else str(c["missing"]),
                        "only_here": str(c["only_here"]), "state": states.get(name, "off"),
                        "cdsName": "" if table == "main" else table}   # iteration 3 (2C-06): the row's table
            got_row = {f: tab["data"].get(f, [None] * (k + 1))[k] for f in want_row}
            if got_row != want_row:
                bad.append(f"{where}: the selection table's row of {name} is {got_row}, the reference {want_row}")
    return bad


def _build(out: Path) -> dict:
    cmd = [sys.executable, "-m", "RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.invariance_dashboards",
           "missing", "--rows", str(ROWS), "--output", str(out / "page.html")]
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[4])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.perf_counter()
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env, cwd=str(out))
    if done.returncode != 0:
        pytest.fail(f"the page could not be built ({done.returncode}):\n{done.stderr[-3000:]}", pytrace=False)
    manifest = json.loads((out / "page.html.manifest.json").read_text())
    manifest["build_process_s"] = round(time.perf_counter() - t0, 2)
    return manifest


@pytest.fixture(scope="module")
def d4(headless_session, headless_out):
    out = headless_out / "invariance" / "missing"
    out.mkdir(parents=True, exist_ok=True)
    manifest = _build(out)
    t = M.tables(ROWS)
    assert manifest["table_sha256"] == M.table_sha256(t), "the page was built from other tables"
    spec = {"ri": True, "hist1": [[h, []] for h in HISTS], "prof": [["hxy_1", ["entries", "mean", "std"]]]}
    page = drv.Page(headless_session, out / "page.html", {}, CONTROLS, fingerprint_spec=spec, probes=PROBES,
                    out_dir=out)
    page.pg.screenshot(path=str(out / "at_load.png"))
    d = D4(page, t, out)
    d.manifest = manifest
    yield d
    summary = page.write_timings(out / "timings.json")
    print("\nD4 timing:", json.dumps({k: summary[k] for k in ("load_s", "states", "page_ms_median", "page_ms_p90",
                                                               "read_s_total", "tests_s_total")}))
    page.close()


# ============================================================================================== without a browser
@UNIT
def test_d4_every_part_of_every_partition_holds_witness_rows():
    """Approval 3.1 item 1: before any browser test, the reference shows that for every control, in the isolated and
    in the combined mode, inside without missing, outside without missing and only missing (on and ¬ for the bit mask
    and the query) each hold rows, and that the correlated same-column case does not arise (each list control has its
    own column; the same-column sharing is register test S2-3)."""
    t = M.tables(ROWS)
    bad = []
    for mode in ("isolated", "combined"):
        for name, parts in M.witness_parts(t, mode).items():
            empty = [p for p, n in parts.items() if n == 0]
            if empty:
                bad.append(f"{mode}: control {name}: empty parts {empty}")
    assert not bad, "; ".join(bad)
    columns = [(c.table, c.column) for c in M.CONTROLS]
    assert len(set(columns)) == len(columns), f"two controls on one column: {columns}"
    assert ROWS % 32 != 0, "the table must end in a partial word of 32 rows"


@UNIT
def test_d4_the_reference_rules_on_hand_checked_witness_rows():
    """The reference on witness rows checked by hand: the range is inclusive at both ends (3.0 and 9.0 kept by −∅,
    2.875 and 9.125 not); the slider keeps 4.0 +- 0.25 (3.75 and 4.25 kept, 3.625 not); NaN, +inf and -inf are
    missing; the select's \"\" and \"nan\" are values, None is missing; the bit mask -1 has bit a; the query 5.0 > 5 is
    false, NaN > 5 is false."""
    t = M.tables(ROWS)
    m = t["main"]

    def row(**kv):
        sel = np.ones(len(m), bool)
        for k, v in kv.items():
            col = m[k].to_numpy()
            sel &= np.array([(x is None and v is None) or (x is not None and v is not None and
                                                            (x == v or (x != x and v != v))) for x in col.tolist()])
        return int(np.flatnonzero(sel)[0])

    a, s, t1, f, q = (M.BY_NAME[n] for n in ("a", "s", "t1", "f", "q"))
    k = lambda c, state, r: bool(M.kept(t, c, state)[r])
    assert k(a, "−∅", row(a=3.0)) and k(a, "−∅", row(a=9.0)) and not k(a, "−∅", row(a=2.875))
    assert not k(a, "−∅", row(a=9.125)) and k(a, "¬−∅", row(a=9.125)) and k(a, "∅", row(a=np.inf))
    assert k(s, "−∅", row(s=3.75)) and k(s, "−∅", row(s=4.25)) and not k(s, "−∅", row(s=3.625))
    assert k(t1, "¬−∅", row(t1="")) and k(t1, "¬−∅", row(t1="nan")) and k(t1, "∅", row(t1=None))
    assert k(f, "on", row(f=-1)) and not k(f, "on", row(f=0))
    assert not k(q, "on", row(qv=5.0)) and not k(q, "on", row(qv=np.nan)) and k(q, "¬", row(qv=np.nan))
    M.exact_sums(t)


@UNIT
def test_d4_the_comparisons_reject_malformed_and_wrong_answers():
    """Approval 3.1 item 2 and 3.3: the strict comparisons fail on an extra bin of 999, an absent histogram, a
    histogram broadcast from one value, different edges, a part that must hold rows but is empty, overlapping parts,
    repeated or unknown row ids, a mask value 2, a selected padding row, an action that changed nothing, a growing bin;
    and swapping the inside and outside states passes the partition but not the reference (why both are needed)."""
    e16 = np.linspace(0, 32, 17)
    good = {"nbins": [16], "edges": [e16], "count": np.arange(16, dtype=float)}
    extra = {"nbins": [17], "edges": [np.linspace(0, 32, 18)], "count": np.append(np.arange(16.0), 999.0)}
    cases = {
        "extra bin of 999": lambda: C.same_histogram(extra, good, "x"),
        "absent histogram": lambda: C.same_histogram(None, good, "x"),
        "broadcast [1] against [1, 1]": lambda: C.exact_values([1.0], [1.0, 1.0], "x"),
        "other edges": lambda: C.same_geometry({**good, "edges": [np.linspace(0, 31, 17)]}, good, "x"),
        "empty required part": lambda: C.partition([C.Part("in", []), C.Part("out", [1, 2])], [1, 2], "x"),
        "overlapping parts": lambda: C.partition([C.Part("in", [1, 2]), C.Part("out", [2])], [1, 2], "x"),
        "repeated id": lambda: C.same_rows([1, 1, 2], [1, 2], "x"),
        "unknown id": lambda: C.same_rows([1, 7], [1, 7], "x", universe=np.array([1, 2, 3])),
        "mask value 2": lambda: C.selected_ids([0, 2, 1], [10, 11, 12], "x"),
        "selected padding": lambda: C.selected_ids([0, 1], [10, 11], "x", padding_selected=1),
        "nothing changed": lambda: C.changed([3.0, 9.0], [3.0, 9.0], "x"),
        "a bin grows": lambda: C.no_bin_grows({**good, "count": good["count"] + 1}, good, "x"),
        "sum of parts differs": lambda: C.additive([good, good], good, "x"),
    }
    accepted = []
    for name, fn in cases.items():
        try:
            fn()
            accepted.append(name)
        except C.ComparisonError:
            pass
    assert not accepted, f"accepted although wrong: {accepted}"
    # swapped states: the partition alone cannot see it, the reference can
    inside, outside, whole = np.array([1, 2]), np.array([3, 4, 5]), np.arange(1, 6)
    assert C.partition([C.Part("in", outside), C.Part("out", inside)], whole, "swapped") == C.PASS
    with pytest.raises(C.ComparisonError):
        C.same_rows(outside, inside, "swapped against the reference")
    # a required check that did not run fails the ledger; an empty part allowed by name is TRIVIAL, not PASS
    L = C.Ledger(required=["partition"])
    with pytest.raises(C.ComparisonError, match="not run"):
        L.check("ledger")
    assert C.partition([C.Part("in", [1]), C.Part("out", [2], True)], [1, 2], "x") == C.PASS
    assert C.partition([C.Part("in", [], True), C.Part("out", [1])], [1], "x") == C.TRIVIAL


# ============================================================================================== the sweeps
def _sweep(d4: D4, name: str, mode: str) -> None:
    c = M.BY_NAME[name]
    where = f"{name} ({mode})"
    with d4.page.case(f"sweep {where}"):
        states = d4.background(mode, c)

        def reference(state):
            st = dict(states, **{c.name: state})
            e = d4.expect(st)
            return {"ids": e["ids"][c.table], "hists": e["hists"], "prof": e["prof"] if c.table == "main" else {},
                    "own": e["own"]}

        res = SW.sweep(d4.page, c.name, c.table, c.states, mode, HISTS, PROFS, reference=reference,
                       hist_tables=HIST_TABLES, prof_tables={"hxy_1": "main"}, back_state=c.background)
        L = res.ledger
        # the statistics in every state, against the reference
        for s in c.states:
            st = dict(states, **{c.name: s})
            for p in stats_problems(res.snaps[s], d4.expect(st), st, f"{where}, {s}"):
                L.add(f"{where}: state {s}: statistics", C.FAIL, p)
            L.add(f"{where}: state {s}: statistics checked", C.PASS)
        L.required = ([f"{where}: {n}: rows" for n, _p, _w in SW.parts(c.states)]
                      + [f"{where}: state {s}: rows = reference" for s in c.states]
                      + [f"{where}: state {s}: statistics checked" for s in c.states])
        sizes = res.sizes(c.table)
        d4.page.timings[-1]["parts"] = sizes
        L.check(f"{where} (parts {sizes})")


@pytest.mark.feature("FILTER.invariance_missing")
@browser
@pytest.mark.parametrize("name", [c.name for c in M.CONTROLS])
def test_d4_sweep_isolated(d4, name):
    """Every popup state of one control, every other control off: rows, histograms, profile, title numbers, table
    lines and selection table equal the reference; the partition and the missing algebra hold row by row and bin by
    bin; the other table does not change; back to the background, everything is as before."""
    _sweep(d4, name, "isolated")


@pytest.mark.feature("FILTER.invariance_missing")
@browser
@pytest.mark.parametrize("name", [c.name for c in M.CONTROLS])
def test_d4_sweep_combined(d4, name):
    """The same with every other control at a real cut in its background state (the background can hide a fault:
    Claude20's and Claude3's experiments); the witness rows keep every part non-empty."""
    _sweep(d4, name, "combined")


# ============================================================================================== binning, subsets
@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_the_number_of_bins_changes_the_bins_not_the_total(d4):
    """The slider nb (a parameter, not a row filter): 16 -> 32, 7, 4, 64 bins over the same range [0, 32): the number
    of bins and the edges really change, every bin equals the reference, the total stays the same (every finite x is
    inside the range); the rows do not change; back to 16, as at load."""
    with d4.page.case("bins") as page:
        states = d4.background("combined", M.BY_NAME["a"])
        base = SW.snapshot(page, "nb 16", ["hx"])
        totals = []
        for nb in (32, 7, 4, 64):
            page.apply(f"nb {nb}", [["vslider", "nb", nb]])
            snap = SW.snapshot(page, f"nb {nb}", ["hx"])
            h = snap.hists["hx"]
            C.changed(list(base.hists["hx"]["nbins"]), list(h["nbins"]), f"nb {nb}: the number of bins")
            C.same_histogram(h, d4.expect(states, nbins=nb)["hists"]["hx"], f"nb {nb}, histogram hx")
            C.same_rows(snap.tables["main"]["ids"], base.tables["main"]["ids"], f"nb {nb}: the rows")
            totals.append(float(np.sum(h["count"])))
        assert totals == [float(np.sum(base.hists["hx"]["count"]))] * 4, totals
        page.apply("nb back", [["vslider", "nb", M.NBINS]])
        C.same_histogram(SW.snapshot(page, "nb back", ["hx"]).hists["hx"], base.hists["hx"], "back to 16 bins")


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_a_narrower_cut_keeps_a_subset_and_signed_weights_break_monotony(d4):
    """The range a from [3, 9] to a narrower [3, 9 - k/8] (−∅), k chosen from the reference so that the signed-weight
    witness exists: the rows are a true subset (row ids); no bin of the counts or of the nonnegative weights grows.
    With the signed weights ws the monotony does not hold, and the page shows it: a bin of hxs grows (removing rows of
    weight -1 raises it), equal to the reference; the rule is reported NOT APPLICABLE there, never PASS."""
    a = M.BY_NAME["a"]
    states = dict(M.conditioned_states("isolated", "a"), a="−∅")
    # the narrower cut is chosen from the reference before the browser: the first [3, 9 - k/8] where a bin of the
    # signed-weight histogram grows (a witness that the rule does not hold there)
    wide_ref = d4.expect(states)["hists"]["hxs"]["count"]
    for k in range(1, 25):
        cut = (3.0, 9.0 - k / 8)
        if (d4.expect(states, {"a": cut})["hists"]["hxs"]["count"] > wide_ref).any():
            break
    else:
        pytest.fail("no narrower cut of a makes a signed-weight bin grow: the witness is missing")
    with d4.page.case("narrower") as page:
        d4.background("isolated", a)
        page.apply("a −∅", [["popup", "a", "−∅"]])
        wide = SW.snapshot(page, "a [3, 9]", HISTS)
        page.apply(f"a {list(cut)}", [["slider", "a", list(cut)]])
        narrow = SW.snapshot(page, f"a {list(cut)}", HISTS)
        w, n = wide.tables["main"]["ids"], narrow.tables["main"]["ids"]
        assert np.isin(n, w).all() and n.size < w.size, f"{n.size} rows, not a true subset of {w.size}"
        e = d4.expect(states, {"a": cut})
        C.same_rows(n, e["ids"]["main"], f"a {list(cut)} against the reference")
        C.same_histogram(narrow.hists["hxs"], e["hists"]["hxs"], "hxs against the reference")
        for h in ("hx", "hxw", "hid"):
            C.no_bin_grows(narrow.hists[h], wide.hists[h], f"histogram {h}")
        grows = np.flatnonzero(narrow.hists["hxs"]["count"] > wide.hists["hxs"]["count"])
        assert grows.size > 0, "with signed weights no bin grew on the page: the counterexample is missing"
        L = C.Ledger()
        L.add("monotony of hxs", C.NOT_APPLICABLE, f"signed weights: {grows.size} bins grow, as expected")
        assert L.counts()[C.NOT_APPLICABLE] == 1


# ============================================================================================== real input
@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_real_clicks_on_a_popup_and_keys_on_a_slider(d4):
    """A real mouse click on the popup button of t2 and on its menu item ¬−∅, and the arrow key pressed 8 times on the
    lower handle of the range a (8 steps of 0.125: from 3.0 to 4.0): the page then equals the reference, as when the
    states are set through the models."""
    t2 = M.BY_NAME["t2"]
    with d4.page.case("real input") as page:
        states = d4.background("combined", t2)
        page.choose("popup", "t2", "¬−∅")
        page.waited("click t2 ¬−∅")
        snap = SW.snapshot(page, "after the click", [])
        assert snap.controls["t2"]["label"] == "¬−∅", snap.controls["t2"]
        st = dict(states, t2="¬−∅")
        C.same_rows(snap.tables["main"]["ids"], d4.expect(st)["ids"]["main"], "after the click on ¬−∅")
        page.keys("slider", "a", "lower", "ArrowRight", 8)
        page.waited("8 x ArrowRight on a")
        snap = SW.snapshot(page, "after the keys", [])
        assert page.values()[("slider", "a")] == [4.0, 9.0], page.values()[("slider", "a")]
        C.same_rows(snap.tables["main"]["ids"], d4.expect(st, {"a": (4.0, 9.0)})["ids"]["main"], "after the keys")


# ============================================================================================== restore
@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_restore_after_an_exception_and_the_conditioned_state(d4):
    """Approval 3.3: two snapshots, compared separately: the conditioned state (every cut, combined) is taken, popups
    are changed, the conditioned state is set again and must equal its snapshot exactly; then an exception inside a
    test: the driver's cleanup still restores the page to its state at load (every array, line, popup and control)."""
    page = d4.page
    with page.case("conditioned") as p:
        d4.background("combined", M.BY_NAME["a"])
        conditioned = p.fingerprint()
        p.apply("change", [["popup", "a", "∅"], ["popup", "q", "¬"], ["popup", "other.a2", "off"]])
        assert p.fingerprint() != conditioned
        d4.background("combined", M.BY_NAME["a"])
        again = p.fingerprint()
        assert again == conditioned, [k for k in conditioned if again.get(k) != conditioned[k]]
    with pytest.raises(RuntimeError, match="on purpose"):
        with page.case("exception") as p:
            p.apply("change", [["popup", "t1", "∅"], ["slider", "a", [5.0, 6.0]]])
            raise RuntimeError("an exception on purpose, in the middle of a test")
    assert page.fingerprint() == page.fingerprint_at_load
    assert page.values() == page.at_load


# ============================================================================================== data replacement
REPLACE_JS = r"""([cols, n]) => {
  const src = window.__g7.one(m => m.type === 'ColumnDataSource' && m.name === 'cdsOrig', 'the table cdsOrig');
  const data = {};
  for (const [k, v] of Object.entries(cols)) {
    if (v.f64 !== undefined) {
      const s = atob(v.f64), u = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      data[k] = Array.from(new Float64Array(u.buffer));
    } else data[k] = v.list }
  src.data = data;
  return src.get_length() }"""
CODES_JS = r"""() => {
  const src = window.__g7.one(m => m.type === 'ColumnDataSource' && m.name === 'cdsOrig', 'the table cdsOrig');
  return Object.fromEntries(Object.keys(src.data).map(k => [k, Array.from(src.data[k]).slice(0, 4000)])) }"""


def _encode(page, frame, codes_at_load) -> dict:
    """The new data of the table cdsOrig: every column the page holds, the derived list codes (t1.factor(), ...)
    encoded with the page's own code of each value, read from the page at load (a value of a new table must be one
    the page knows)."""
    import base64
    base = M.tables(ROWS)["main"]
    out = {}
    for col in codes_at_load:
        if col.endswith(".factor()"):
            src = col[:-len(".factor()")]
            mapping = {}
            for v, code in zip(base[src].tolist()[:4000], codes_at_load[col]):
                mapping.setdefault(v if v is not None else None, code)
            vals = [mapping[v] for v in frame[src].tolist()]
            out[col] = {"f64": base64.b64encode(np.asarray(vals, "<f8").tobytes()).decode()}
        elif frame[col].dtype.kind in "fiub":
            out[col] = {"f64": base64.b64encode(np.ascontiguousarray(frame[col].to_numpy(np.float64), "<f8").tobytes()).decode()}
        else:
            out[col] = {"list": [None if v is None else str(v) for v in frame[col].tolist()]}
    return out


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_a_replaced_table_is_followed(d4):
    """Approval 3.2 and register stage 2 item 5: the main table replaced through its data, in the sequence N, N' (the
    same length, other values), 33 rows, 0 rows, 33 rows again (Claude20's case, reconstructed from his description:
    a table emptied and grown again to 33 rows; his original reproducer was not available), N; cuts on a, t2 and the
    query active (combined background of the control d). After each step: the rows (ids), the table line and the
    statistics, and the histogram hx equal the reference on the new table. A legitimate empty table is not taken for
    stale data. Today: right until the table is emptied; after it grows again the table keeps extra rows (registered).
    Every step is checked and recorded; the test does not stop at the first wrong step."""
    page = d4.page
    codes = page.pg.evaluate(CODES_JS)
    base = M.tables(ROWS)
    # only the main table is replaced on the page; the other table stays (iteration 2c: its line and "all controls"
    # row are checked too now, so the reference keeps it as it is)
    steps = [("N'", {"main": M.tables(ROWS, "changed")["main"], "other": base["other"]}),
             ("33", {"main": base["main"].iloc[:33].reset_index(drop=True),
                                                      "other": base["other"]}),
             ("0", {"main": base["main"].iloc[:0], "other": base["other"]}),
             ("33 again (Claude20, reconstructed)", {"main": base["main"].iloc[:33].reset_index(drop=True),
                                                     "other": base["other"]}),
             ("N", base)]
    bad, extra_after_empty = {}, {}
    with page.case("replacement") as p:
        states = d4.background("combined", M.BY_NAME["d"])
        emptied = False
        for label, t in steps:
            problems = []
            n = p.pg.evaluate(REPLACE_JS, [_encode(p, t["main"], codes), len(t["main"])])
            try:
                p.waited(f"replaced: {label}")
            except Exception as exc:                            # noqa: BLE001 - the harness's invariant 3 (self-check)
                problems.append("the page's self-check: " + str(exc).split("\n")[0][:300])
            snap = SW.snapshot(p, label, ["hx"])
            e = d4.expect(states, t=t)
            got, want = snap.tables["main"]["ids"], e["ids"]["main"]
            for check in (lambda: C.same_rows(got, want, f"{label}: rows"),
                          lambda: C.same_histogram(snap.hists["hx"], e["hists"]["hx"], f"{label}: histogram hx")):
                try:
                    check()
                except C.ComparisonError as exc:
                    problems.append(str(exc))
            problems += stats_problems(snap, e, states, label)
            if n != len(t["main"]):
                problems.append(f"{label}: the table has {n} rows, {len(t['main'])} expected")
            if problems:
                bad[label] = problems
                if emptied and np.setdiff1d(want, got).size == 0 and np.setdiff1d(got, want).size:
                    extra_after_empty[label] = int(np.setdiff1d(got, want).size)
            emptied = emptied or len(t["main"]) == 0
        drv.regression(bool(extra_after_empty), S2_5_D4 + f"; here extra rows after the emptied table grew again: "
                       f"{extra_after_empty}")
        assert not bad, f"problems in {len(bad)} steps: " + "; ".join(f"{k}: {v[:2]}" for k, v in bad.items())


# ============================================================================================== registered defects
@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_the_page_at_load_equals_the_reference(d4):
    """The page as it opens: every control in its default state (+∅; on for the bit mask and the query) at its value at
    load; the rows of both tables, the histograms and the statistics equal the reference. Today the select t1 starts
    at "" and keeps only its missing rows (registered, stage 2 item 1)."""
    page = d4.page
    with page.case("at load") as p:
        v = p.at_load
        values = {"a": tuple(v[("slider", "a")]), "s": v[("vslider", "s")],
                  "d": (v[("spinner", "min(d)")], v[("spinner", "max(d)")]), "t1": v[("select", "t1")],
                  "t2": v[("list", "t2")], "f": v[("list", "f")], "other.a2": tuple(v[("slider", "other.a2")])}
        states = {c.name: v[("popup", c.name)] for c in M.CONTROLS}
        snap = SW.snapshot(p, "at load", HISTS)
        e = d4.expect(states, values)
        got, want = snap.tables["main"]["ids"], e["ids"]["main"]
        t1 = d4.t["main"]["t1"].to_numpy()
        empty_rows = d4.t["main"]["rid"].to_numpy()[np.array([x == "" for x in t1.tolist()])]
        lost = np.setdiff1d(want, got)
        drv.regression(values["t1"] == "" and lost.size and np.isin(lost, empty_rows).all()
                         and np.setdiff1d(got, want).size == 0,
                         S2_1 + f"; here {lost.size} rows lost, all with t1 = \"\"")
        C.same_rows(got, want, "at load, main")
        for h in HISTS:
            C.same_histogram(snap.hists[h], e["hists"][h], f"at load, histogram {h}")
        assert not stats_problems(snap, e, states, "at load")


TABS_JS = r"""() => {
  const all = window.__riH.models();
  const kids = m => { const out = []; for (const k of ['child', 'children', 'tabs']) { const v = m[k]; if (v == null) continue;
    if (Array.isArray(v)) { for (const x of v) { if (Array.isArray(x)) { for (const y of x) if (y && y.id) out.push(y) } else if (x && x.id) out.push(x) } }
    else if (v.id) out.push(v) } return out };
  const inside = (m, target, seen = new Set()) => m === target || (!seen.has(m.id) && (seen.add(m.id), kids(m).some(k => inside(k, target, seen))));
  const panels = all.filter(m => m.type === 'TabPanel');
  const where = m => panels.filter(p => inside(p, m)).map(p => p.title);
  const named = n => all.find(m => m.name === n);
  return {line_main: where(named('ri_table_line:main')), line_other: where(named('ri_table_line:other')),
          popup_a: where(named('popup:a')), popup_other: where(named('popup:other.a2'))} }"""


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_each_table_line_is_in_the_tab_of_its_own_controls(d4):
    """Stage 3 item 3: the line of a table is shown in the tab that holds its controls: main in 'Main table', other in
    'Other table' (D4's widget layout)."""
    with d4.page.case("lines in tabs") as p:
        got = p.pg.evaluate(TABS_JS)
        drv.regression(got["line_other"] == ["Main table"] and got["popup_other"] == ["Other table"],
                         S3_3 + f"; here {got}")
        assert got["line_main"] == got["popup_a"] and got["line_other"] == got["popup_other"], got


# ============================================================================================== faults put into the page
# Approval 3.3: before the tests are accepted, faults put on purpose into the open page must be caught (the expected
# answer is never changed). Each fault replaces one model's method in the running page; the page is opened again
# afterwards. The same seven classes are taken back in the code (take-back log) with the fixes in 2b.
FAULTS = {
    # 1. Claude20: an inverted (outside) range loses the first row that should pass
    "outside range loses a row": ("a", r"""const f = g.one(m => m.type === 'RangeFilter' && m.name === 'a', 'a');
        const orig = f.v_compute.bind(f); f.as_bits = () => null;
        f.v_compute = () => { const v = Array.from(orig(), x => !!x); if (f.outside) { const i = v.indexOf(true); if (i >= 0) v[i] = false } return v };
        f.change.emit()"""),
    # 2. Claude20: "remove missing" keeps one missing row
    "remove missing keeps a missing row": ("a", r"""const f = g.one(m => m.type === 'RangeFilter' && m.name === 'a', 'a');
        const orig = f.v_compute.bind(f); f.as_bits = () => null;
        f.v_compute = () => { const v = Array.from(orig(), x => !!x); const col = f.source.get_column('a');
          if (f.missing === 'reject' && !f.outside) { for (let i = 0; i < col.length; i++) if (!Number.isFinite(col[i])) { v[i] = true; break } } return v };
        f.change.emit()"""),
    # 3. a negated list drops a row
    "negated list drops a row": ("t2", r"""const f = g.one(m => m.type === 'MultiSelectFilter' && m.name === 't2', 't2');
        const orig = f.v_compute.bind(f); f.as_bits = () => null;
        f.v_compute = () => { const v = Array.from(orig(), x => !!x); if (f.outside) { const i = v.indexOf(true); if (i >= 0) v[i] = false } return v };
        f.change.emit()"""),
    # 4. a histogram loses one entry
    "a histogram loses an entry": ("a", r"""const h = g.one(m => m.type === 'HistogramCDS' && m.name === 'hx', 'hx');
        const orig = h.get_column.bind(h);
        h.get_column = (c) => { const v = orig(c); if (c !== 'bin_count' || v == null) return v;
          const w = Array.from(v); const i = w.findIndex(x => x > 0); if (i >= 0) w[i] -= 1; return w }"""),
    # 5. a histogram with a wrong edge
    "a histogram with a wrong edge": ("a", r"""const h = g.one(m => m.type === 'HistogramCDS' && m.name === 'hx', 'hx');
        const orig = h.get_column.bind(h);
        h.get_column = (c) => { const v = orig(c); if (c !== 'bin_bottom' || v == null) return v;
          const w = Array.from(v); w[1] += 1e-9; return w }"""),
    # 6. the statistics of one table shown on the other table's line
    "lines of the wrong tables": ("other.a2", r"""const st = g.one(m => m.type === 'RIStatistics', 'statistics');
        st.table_lines = st.table_lines.slice().reverse(); st._ri_m = null; st.schedule()"""),
    # 7. a slider of the number of bins that is not connected
    "a bin slider not connected": (None, r"""const h = g.one(m => m.type === 'HistogramCDS' && m.name === 'hx', 'hx');
        const setv = h.setv.bind(h);
        h.setv = (attrs, opts) => { if (attrs && 'nbins' in attrs) { attrs = {...attrs}; delete attrs.nbins } return setv(attrs, opts) }"""),
    # 8. iteration 2c (2C-05): an interior upper edge of a histogram moved (the next bin's lower edge is right)
    "a histogram with a wrong interior upper edge": ("a", r"""const h = g.one(m => m.type === 'HistogramCDS' && m.name === 'hx', 'hx');
        const orig = h.get_column.bind(h);
        h.get_column = (c) => { const v = orig(c); if (c !== 'bin_top' || v == null) return v;
          const w = Array.from(v); w[1] += 1e-9; return w }"""),
    # 9. iteration 2c (2C-05): the same in the profile
    "a profile with a wrong interior upper edge": ("a", r"""const h = g.one(m => m.type === 'HistoNdProfile' && m.name === 'hxy_1', 'hxy_1');
        const orig = h.get_column.bind(h);
        h.get_column = (c) => { const v = orig(c); if (c !== 'bin_top_0' || v == null) return v;
          const w = Array.from(v); w[1] += 1e-9; return w }"""),
}
# iteration 2c (2C-05): the faults the comparisons missed before 2c-b (now caught; their miss is a regression)
W05_EDGES = ("2C-05 (P0): an interior upper bin edge that does not meet the next lower edge passes: the page's edges are "
             "rebuilt from the lower edges and the last upper edge only (histogram and profile)")
MISSED_TODAY = {"a histogram with a wrong interior upper edge", "a profile with a wrong interior upper edge"}

# iteration 2c (2C-08): the reason for which each fault must be caught (a regular expression on the failure message);
# a failure for another reason (a page error, a page that did not settle, a missing model) is not the fault caught.
FAULT_REASONS = {
    "outside range loses a row": r"rows = reference|rows of main|partition",
    "remove missing keeps a missing row": r"rows = reference|rows of main|partition",
    "negated list drops a row": r"rows = reference|rows of main|partition",
    "a histogram loses an entry": r"histogram hx",
    "a histogram with a wrong edge": r"histogram hx.*edge|strictly increasing",
    "lines of the wrong tables": r"association: table (main|other)|the line of (main|other)",
    "a bin slider not connected": r"the number of bins|changed nothing",
    "a histogram with a wrong interior upper edge": r"histogram hx.*upper edge",
    "a profile with a wrong interior upper edge": r"profile hxy_1.*upper edge",
}
# a failure message each fault really produced (iteration 2a/2b runs), for the test of `_was_caught`
FAULT_SAMPLES = {
    "outside range loses a row": "a (combined) (parts {...}): 48 problems: a (combined): state ¬+∅: rows = reference: a "
                                 "(combined), ¬+∅, rows of main: the page selects 41 rows, the reference 42",
    "a histogram loses an entry": "a (isolated) (parts {...}): 9 problems: a (isolated): state off: histogram hx = "
                                  "reference: a (isolated), off, histogram hx, count: 1 of 16 values differ",
    "a histogram with a wrong edge": "a (isolated) (parts {...}): 6 problems: a (isolated): state off: histogram hx = "
                                     "reference: a (isolated), off, histogram hx, the edges of axis 0: 1 of 17 values differ",
    "lines of the wrong tables": "other.a2 (isolated) (parts {...}): 18 problems: other.a2 (isolated): state off: no "
                                 "self-check problem: association: table main: its line is model p1732",
    "a bin slider not connected": "nb 32: the number of bins: the action changed nothing (still [16])",
}


def _was_caught(fault: str, message) -> bool:
    """Iteration 2c (2C-08): is `message` the failure the fault should cause (FAULT_REASONS)? A failure for another
    reason (a page error, a page that did not settle) is not the fault caught; before 2c-b, any failure counted."""
    return message is not None and re.search(FAULT_REASONS[fault], message) is not None


@pytest.mark.feature("FILTER.invariance_missing")
@browser
@pytest.mark.parametrize("fault", list(FAULTS))
def test_d4_a_fault_put_into_the_page_is_caught(d4, fault):
    """Each fault, put into the open page, makes the checks fail, in the isolated and in the combined mode where the
    fault is in a control's states (the background must not hide it), else in the bins test; the page is opened again
    afterwards (the fault is never left in it)."""
    control, js = FAULTS[fault]
    page = d4.page
    caught = {}
    inject = lambda: page.pg.evaluate("() => { const g = window.__g7; " + js + " }")
    try:
        inject()
        if control is None:
            try:
                test_d4_the_number_of_bins_changes_the_bins_not_the_total.__wrapped__(d4) \
                    if hasattr(test_d4_the_number_of_bins_changes_the_bins_not_the_total, "__wrapped__") \
                    else test_d4_the_number_of_bins_changes_the_bins_not_the_total(d4)
                caught["bins"] = None
            except (AssertionError, C.ComparisonError) as exc:
                caught["bins"] = str(exc)
        else:
            for mode in ("isolated", "combined"):
                if mode == "combined":                  # the page may have been opened again after the first mode
                    page.reopen()
                    inject()
                try:
                    _sweep(d4, control, mode)
                    caught[mode] = None
                except (AssertionError, C.ComparisonError) as exc:
                    caught[mode] = str(exc)
    finally:
        page.reopen()
        page.notes.clear()
    missed = [m for m, v in caught.items() if not _was_caught(fault, v)]
    shown = {m: (v or "")[:200] for m, v in caught.items()}
    drv.regression(fault in MISSED_TODAY and bool(missed), W05_EDGES + f"; here '{fault}' missed in {missed}")
    assert not missed, f"the fault '{fault}' was not caught (for its own reason) in: {missed} (caught: {shown})"


# ============================================================================================== the command for real pages
@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_the_command_for_real_pages_reports_coverage_and_fails_on_a_fault(d4, headless_session):
    """Decision D-1 a: ri_invariance_check (the command the RIT team runs on their pages) on D4, controls a and f:
    every check passes, the empty parts are reported as trivial (never as passed), the page comes back; with fault 1
    put into the page the same command reports failures (its exit status would be 1)."""
    from .dashboards import ri_invariance_check as R
    html = d4.out / "page.html"
    ok = R.check_page(headless_session, html, only=["a", "f"])
    assert ok["status"] == "passed" and ok["failed"] == 0 and ok["restored"], ok
    assert ok["passed"] > 0 and ok["trivial"] > 0, f"no trivial part reported: {ok['trivial']}"
    assert set(ok["controls"]) == {"a (isolated)", "a (as opened)", "f (isolated)", "f (as opened)"}, list(ok["controls"])
    _control, js = FAULTS["outside range loses a row"]
    bad = R.check_page(headless_session, html, only=["a"], before_js="() => { const g = window.__g7; " + js + " }")
    assert bad["status"] == "failed" and bad["failed"] > 0, bad


# ============================================================================================== iteration 2c-a
# The browser witnesses of the iteration 2 consolidated review (GPT42.RI, 2026-12-19, closing items 2C-01, 2C-03,
# 2C-04, 2C-13); the others are in test_headless_phase5_4_closure.py. Strict expected failures in 2c-a, fixed in 2c-b:
# each signature is now a regression check.

W03_TRANSPORT = ("2C-03 (P0): the page's read turns a selection vector of 0.5 values, or one shorter than the table, "
                 "into 0/1 rows before any check: the snapshot accepts it")
MALFORMED_JS = r"""(kind) => {
  const st = window.__g7.one(m => m.type === 'RIStatistics', 'statistics');
  const x = window.__g7.all().find(m => m.id === st.intersections[0]);
  const n = x.row_count(), orig = x.v_compute.bind(x);
  if (kind === 'half') { x.v_compute = () => orig().map(b => b ? 0.5 : 0); return {n, ok: true} }
  const v = orig(); let last = n - 1; while (last >= 0 && !v[last]) last--;
  if (last + 1 >= n) return {n, ok: false};
  x.v_compute = () => orig().slice(0, last + 1);
  return {n, ok: true, length: last + 1} }"""


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_a_malformed_selection_is_refused_by_the_read(d4):
    """2C-03 (all five reviewers, through the actual browser transport): the main table's selection vector made of 0.5
    and 0 (truthy, so the page itself still works), and cut after its last selected row (shorter than the table): the
    snapshot of the invariance tests refuses both, before turning them into rows."""
    page = d4.page
    accepted = {}
    try:
        for kind in ("half", "short"):
            info = page.pg.evaluate(MALFORMED_JS, kind)
            if not info["ok"]:
                pytest.fail(f"the witness of {kind} could not be made: {info}")
            try:
                SW.snapshot(page, f"malformed {kind}")
                accepted[kind] = info
            except C.ComparisonError:
                pass
            page.reopen()
    finally:
        page.reopen()
        page.notes.clear()
    drv.regression(bool(accepted), W03_TRANSPORT + f"; here accepted: {accepted}")


W04_OWN = ("2C-04 (P0): the combined sweep compares the table's rows, not each control's own rows: two rows already "
           "rejected by the other cuts, exchanged in control a's own pass, leave every compared number unchanged")
SWAP_JS = r"""([i, j]) => {
  const f = window.__g7.one(m => m.type === 'RangeFilter' && m.name === 'a', 'a');
  const orig = f.as_bits.bind(f);
  window.__c04 = orig;
  f.as_bits = (o) => { const b = orig(o); if (b == null) return b; const c = Int32Array.from(b);
    const bi = (c[i >> 5] >>> (i & 31)) & 1, bj = (c[j >> 5] >>> (j & 31)) & 1;
    if (bi !== bj) { c[i >> 5] ^= 1 << (i & 31); c[j >> 5] ^= 1 << (j & 31) } return c };
  f.change.emit() }"""
UNSWAP_JS = r"""() => { const f = window.__g7.one(m => m.type === 'RangeFilter' && m.name === 'a', 'a');
  f.as_bits = window.__c04; f.change.emit() }"""


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_each_controls_own_rows_are_compared_in_the_combined_mode(d4):
    """2C-04 (GPT46's INV54-01): in the combined background of control a, two rows that at least two other controls
    reject (one inside a's cut [3, 9], one outside, both finite) are exchanged in a's own pass. a's count, the table's
    rows, the histograms, the profile and the statistics stay the same; the sweep must still fail, naming a's own rows."""
    a = M.BY_NAME["a"]
    t = d4.t
    states = M.conditioned_states("combined", "a")
    others = [c for c in M.CONTROLS if c.table == "main" and c.name != "a"]
    rejected_by = np.sum([~M.kept(t, c, states[c.name]) for c in others], axis=0)
    v = t["main"]["a"].to_numpy(np.float64)
    finite = np.isfinite(v)
    inside = finite & (v >= a.cut[0]) & (v <= a.cut[1])
    cand_i = np.flatnonzero((rejected_by >= 2) & inside)
    cand_j = np.flatnonzero((rejected_by >= 2) & finite & ~inside)
    if not (cand_i.size and cand_j.size):
        pytest.fail("no two rows rejected by at least two other controls: the witness cannot be made")
    i, j = int(cand_i[0]), int(cand_j[0])
    with d4.page.case("own rows, masked swap") as p:
        d4.background("combined", a)
        p.pg.evaluate(SWAP_JS, [i, j])
        p.waited("a: rows %d and %d exchanged in its own pass" % (i, j))
        try:
            def reference(state):
                st = dict(states, a=state)
                e = d4.expect(st)
                return {"ids": e["ids"]["main"], "hists": e["hists"], "prof": e["prof"], "own": e["own"]}
            res = SW.sweep(p, "a", "main", a.states, "combined", HISTS, PROFS, reference=reference,
                           hist_tables=HIST_TABLES, prof_tables={"hxy_1": "main"}, back_state=a.background)
            found = res.ledger.problems()
        finally:
            p.pg.evaluate(UNSWAP_JS)
            p.waited("a: own pass repaired")
        drv.regression(found == [], W04_OWN + f"; here rows {i} and {j} (ids {t['main']['rid'].iloc[i]}, "
                                               f"{t['main']['rid'].iloc[j]}): no problem")
        assert any("own rows" in q for q in found), f"the sweep failed, but not for a's own rows: {found[:3]}"


W13_COMMAND = ("2C-13 (P1): the command for real pages reports success for work it did not do: no mode, an unknown mode "
               "(taken as 'as opened'), an unknown control (left out silently); and its report does not say what it "
               "covered")


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_the_command_refuses_work_it_cannot_do_and_reports_its_scope(d4, headless_session):
    """2C-13 (GPT42, GPT43, GPT46, GPT48): ri_invariance_check on D4 with no mode, with the unknown mode 'isolatd', and
    with the unknown control 'no_such_control' is refused (a ValueError naming it, or a report that is not 'passed');
    the command line with --modes "" exits with a status other than 0. A correct request reports its scope: the
    controls and modes requested and swept, the arrays restored and checked, and what it does not cover (profiles,
    N-dimensional histograms, relations between tables)."""
    from .dashboards import ri_invariance_check as R
    html = d4.out / "page.html"
    wrong = {}
    for label, kw in {"no mode": {"only": ["a"], "modes": ()}, "unknown mode": {"only": ["a"], "modes": ("isolatd",)},
                      "unknown control": {"only": ["a", "no_such_control"], "modes": ("isolated",)}}.items():
        try:
            r = R.check_page(headless_session, html, **kw)
        except ValueError as exc:
            what = {"no mode": "mode", "unknown mode": "isolatd", "unknown control": "no_such_control"}[label]
            assert what in str(exc), f"{label}: a refusal that does not name {what!r}: {exc}"
            continue
        if r["status"] == "passed":
            wrong[label] = f"passed ({r['passed']} checks passed)"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[4]) + os.pathsep + env.get("PYTHONPATH", "")
    status = subprocess.run([sys.executable, "-m", "RootInteractive.InteractiveDrawing.bokeh.headless.dashboards."
                             "ri_invariance_check", str(html), "--modes", "", "--controls", "a"],
                            capture_output=True, text=True, timeout=300, env=env).returncode
    if status == 0:
        wrong["--modes ''"] = "exit status 0"
    ok = R.check_page(headless_session, html, only=["a"], modes=("isolated",))
    scope = ok.get("scope")
    if not scope:
        wrong["scope"] = "the report has no scope"
    drv.regression(bool(wrong), W13_COMMAND + f"; here {wrong}")
    assert ok["status"] == "passed", ok
    for key in ("requested", "swept", "restored", "not_covered"):
        assert key in scope, f"the scope does not say {key}: {scope}"
    assert scope["swept"] == ["a (isolated)"] and scope["not_covered"], scope


@pytest.mark.feature("FILTER.invariance_missing")
@browser
def test_d4_replacements_of_equal_word_count_and_with_every_control_off(d4):
    """2C-01 (acceptance: "same-word-size/equal-length changes, 0 -> 33 and all-off"): the main table replaced in the
    sequence 31 rows, 32 rows (the same single 32-row word), 32 other rows (the same length, other row ids), 0 rows,
    33 rows, N; once with cuts (combined background of the control d) and once with every control off. After each
    step the rows (ids), the histogram hx and the main table's line equal the reference on the new table."""
    page = d4.page
    codes = page.pg.evaluate(CODES_JS)
    base = M.tables(ROWS)
    main = base["main"]
    steps = [("31", main.iloc[:31]), ("32", main.iloc[:32]), ("32 other rows", main.iloc[1000:1032]),
             ("0", main.iloc[:0]), ("33", main.iloc[:33]), ("N", main)]
    bad = {}
    for background in ("combined", "all off"):
        with page.case(f"replacement, {background}") as p:
            if background == "combined":
                states = d4.background("combined", M.BY_NAME["d"])
            else:
                states = {c.name: "off" for c in M.CONTROLS}
                p.apply("every control off", [["popup", c.name, "off"] for c in M.CONTROLS])
            for label, frame in steps:
                frame = frame.reset_index(drop=True)
                t = {"main": frame, "other": base["other"]}
                p.pg.evaluate(REPLACE_JS, [_encode(p, frame, codes), len(frame)])
                p.waited(f"replaced: {label} ({background})")
                snap = SW.snapshot(p, label, ["hx"])
                e = d4.expect(states, t=t)
                problems = []
                for check in (lambda: C.same_rows(snap.tables["main"]["ids"], e["ids"]["main"], f"{label}: rows"),
                              lambda: C.same_histogram(snap.hists["hx"], e["hists"]["hx"], f"{label}: histogram hx")):
                    try:
                        check()
                    except C.ComparisonError as exc:
                        problems.append(str(exc)[:200])
                st = e["stats"]["main"]
                if ST.parse_line(snap.tables["main"]["line"] or "") != ("main", st["selected"], st["all"]):
                    problems.append(f"{label}: the line {snap.tables['main']['line']!r}, the reference "
                                    f"{st['selected']} / {st['all']}")
                if problems:
                    bad[f"{background}, {label}"] = problems
    assert not bad, f"problems in {len(bad)} steps: " + "; ".join(f"{k}: {v[:2]}" for k, v in bad.items())
