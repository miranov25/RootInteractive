"""PHASE_5_4 stage 1a, part 3: what the figures receive, on whole pages (Claude10.RI, 2026-12-13).

In plain words: PHASE_5_4 changes what a range control keeps by default: "inside the range, keep missing values" (+∅).
A row whose value is missing (NaN, +inf, -inf) then stays in the table's selection. Section 6.8 of the proposal says
what this means for the figures: the selection is not what a figure counts. Each histogram and profile counts only
the rows it can place (its eligible rows), by its existing rules; no statistic changes its rules. A scatter that
draws the control's own column gives such a row a place among its sampled points, but draws no point there.

These tests open whole pages in the Node harness and compare with numpy:
- the known-answer page of headless/dashboards/phase5_4_known_answer.py (no random numbers; its numbers are in its
  Explanation tab), sent plain, losslessly compressed, and lossily compressed;
- the facet-grid page of PHASE_5_3 (dfdraw's statistics) with a range control on the profiled column itself.

    test (proposal 14)  what                                                          today
    ------------------  ------------------------------------------------------------  ---------------------------------
    T1                  at load (every range control +∅, open ranges), the selection  fails: today a missing value is
                        holds all N rows; each 1-D histogram counts its eligible     never inside a range, so the
                        rows; the profile's entries and means are numpy's             selection holds 5866 of 10 000
    T11                 a compressed page: NaN, +inf and -inf are still missing       the decoding passes today; the
                        after decoding (lossless and lossy); -∅ on b then keeps       states fail: no `missing` yet
                        exactly the rows with a finite b
    T14                 a figure of the control's own column: the histogram and the   fails: no `missing` yet (the
                        weighted profile of b are the same in +∅ and in −∅, and       comparison needs both states)
                        numpy's; the facet grid's dfdraw profile of its Y column
                        with a control on that column equals dfdraw's oracle in +∅
                        and in −∅; a scatter of b samples the rows with NaN in b and
                        draws no point there
    KA                  the known-answer page builds; its known answers are those of  passes today
                        its table (non-vacuity of the page's Explanation)

Today (before stage 1b) the tests that need the new states or the new default fail, each with a message that says
what is missing; the tests of the decoding and of the page's own numbers pass and must stay so.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from RootInteractive.InteractiveDrawing.bokeh.headless.engine.report import ScenarioResult
from .dashboards import phase5_4_known_answer as K
from .dashboards import facet_grid_native as F

UNIT = pytest.mark.headless_unit
ROWS = 2000
NO_PROPERTY = "RangeFilter has no property 'missing' or 'outside' yet (stage 1b adds them, proposal 6.4)"
LOSSLESS = [(".*", [("code", 0), "zip"])]
LOSSY = [("^(b|c|d)$", [("relative", 8), "code", "zip"]), (".*", [("code", 0), "zip"])]
COMPRESSIONS = {"plain": None, "lossless": LOSSLESS, "lossy_b_c_d": LOSSY}


# ================================================================== pages
def _ka_page(node_session, tmp_path, tag, compression=None, rows=ROWS, df=None):
    """The known-answer page (rows rows, or the table df), built by the public builder, opened in the Node harness."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from bokeh.document import Document
    df = K.table(rows) if df is None else df
    kwargs, widgets, figures, answers = K.page_arrays(df)
    if compression is not None:
        kwargs["arrayCompression"] = compression
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show
    doc = Document()
    doc.add_root(page.pAll)
    out = tmp_path / f"p54_figures_{tag}.json"
    out.write_text(json.dumps(doc.to_json(deferred=False)), encoding="utf-8")
    report = ScenarioResult(id=f"phase5_4/figures/{tag} [node]", outdir=str(tmp_path))
    p = node_session.new_page(report)
    p.goto(out)
    p.wait_for_function(p.load_condition)
    return p, report, df, answers


def _eval(p, report, js, arg=None):
    got = p.evaluate(js, arg)
    assert not report.page_errors, report.page_errors
    if isinstance(got, dict) and "error" in got:
        e = got["error"]
        raise AssertionError(NO_PROPERTY + ": " + e if "no property" in e else e)
    return got


HELPERS = r"""
  const models = window.__riH.models();
  const str = x => x === Infinity ? 'inf' : x === -Infinity ? '-inf' : (x !== x ? 'nan' : x);
  const one = (f, what) => { const s = models.filter(f); if (s.length !== 1) throw Error(s.length + ' ' + what); return s[0] };
  const hist = n => one(m => m.name === n && (m.type === 'HistogramCDS' || m.type === 'HistoNdCDS'), 'histogram ' + n);
  const counts = n => Array.from(hist(n).get_column('bin_count'));
  // review E03: also the classic errors, the profile's std and the error the figure draws (std/sqrt(entries), a
  // column of the profile's alias table, as the page's errY asks)
  const profile = n => { const p = one(m => m.name === n && m.type === 'HistoNdProfile', 'profile ' + n);
                         const o = {}; for (const k of ['entries', 'mean', 'std', 'bin_center_0']) o[k] = Array.from(p.get_column(k)).map(str);
                         const a = one(m => m.type === 'CDSAlias' && m.source === p, 'alias table of profile ' + n);
                         o.err = Array.from(a.get_column('std/sqrt(entries)')).map(str); return o };
  const inter = () => one(m => m.type === 'LazyIntersectionFilter', 'intersection');
  // the control's filter on a column: on the page b has two controls, the range slider and the single slider that
  // starts off; the one that is on at load is the range slider's
  const filterOf = field => one(m => m.type === 'RangeFilter' && m.field === field && m.active, 'active range filter on ' + field);
  const state = (f, missing, outside) => {
    const lacking = ['missing', 'outside'].filter(k => !(k in f.properties));
    if (lacking.length) throw new Error('no property ' + lacking.join(', ') + ' in RangeFilter');
    f.setv({missing, outside});
  };
  const main = () => one(m => (m.type === 'CDSCompress' || m.type === 'ColumnDataSource') && m.name === 'cdsOrig', 'main table');
  // the scatter's sample: the downsampled table on the main table (through its alias table)
  const scatter = () => one(m => m.type === 'DownsamplerCDS' && m.source && m.source.source === main(), 'downsampled main table');
  const settle = () => new Promise(r => setTimeout(r, 0));
  // the decoded values the page works on, and the range of the spinner pair on d
  const decoded = () => { const o = {};
    for (const k of ['x', 'b', 'd', 'w']) o[k] = Array.from(main().get_column(k)).map(str);
    o.al = Array.from(scatter().source.get_column('al')).map(str);
    o.d_range = Array.from(filterOf('d').range).map(str);
    return o };
  const look = () => {
    // the scatter is in a tab that is not shown: its sample is computed when the tab is shown (watched)
    const sc = scatter();
    if (!sc.watched) sc.watched = true;
    const sb = Array.from(sc.get_column('b'));
    // review E03: the sampled rows themselves (their i, the row number of the table), not only how many
    const si = sc.get_column('i');
    return {selected: inter().get_indices().length, hx: counts('hx'), hb: counts('hb'), hal: counts('hal'),
            profile: profile('hbx_1'), sampled: sb.length, sampled_b_missing: sb.filter(v => (v - v) !== 0).length,
            sampled_rows: si == null ? null : Array.from(si), decoded: decoded()} };
"""


def _js(body: str) -> str:
    return "async (arg) => {" + HELPERS + "\ntry {\n" + body + "\n} catch (e) { return {error: String(e && e.message || e)} }\n}"


LOAD_JS = _js("await settle(); return look()")


def _bins(v, n):
    """The bin of each value among n bins on [0, 1] (numpy.linspace edges, the maximum in the last bin)."""
    edges = np.linspace(0, 1, n + 1)
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n - 1), (edges[:-1] + edges[1:]) / 2


def _numpy_profile(v, selected) -> dict:
    """The classic weighted profile of b in 10 bins of x on [0, 1] (the default statistics, a binned 10 x 10
    histogram of x and b with the weight w), by numpy: entries is the sum of the weights of the rows the profile can
    place (finite b in [0, 1], selected); the mean is the weighted mean of the centres of b's bins (the classic profile
    works on the histogram, not on the rows; MEASURED: equal to the page to 1e-12). Review E03, the classic errors as
    the classic profile computes them (no new estimator): std = sqrt(sum c (centre - mean)^2 / entries) over the 10
    cells of b, c the cell's sum of weights; err = std / sqrt(entries), the error the figure draws. A weight is added as
    it is: 0 adds nothing, a negative weight subtracts, a NaN weight makes its cells NaN (the classic rule, unchanged by
    PHASE_5_4); where entries is not > 0 the mean and std are NaN."""
    x, b, w = v["x"], v["b"], v["w"]
    ok = selected & np.isfinite(b) & (b >= 0) & (b <= 1)
    k, _ = _bins(x, 10)
    kb, centres = _bins(np.where(ok, b, 0.0), 10)
    cells = np.zeros((10, 10))
    np.add.at(cells, (k[ok], kb[ok]), w[ok])
    entries = cells.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cells * centres).sum(axis=1) / entries
        std = np.sqrt((cells * (centres[None, :] - mean[:, None]) ** 2).sum(axis=1) / entries)
        err = std / np.sqrt(entries)
    empty = ~(entries > 0)
    mean[empty], std[empty] = np.nan, np.nan
    err = np.where(empty, np.nan, err)
    return {"entries": entries, "mean": mean, "std": std, "err": err}


def _num(v) -> np.ndarray:
    return np.array([np.nan if s == "nan" else np.inf if s == "inf" else -np.inf if s == "-inf" else float(s)
                     for s in v])


def _decoded(got) -> dict:
    return {k: _num(v) for k, v in got["decoded"].items()}


def _check_load(got, selected, what) -> list:
    """The page's numbers against numpy for the selected rows, on the values the page decoded (a lossy page rounds
    them)."""
    bad = []
    v = _decoded(got)
    al = v["al"]
    want = {"selected": int(selected.sum()),
            "hx": np.histogram(v["x"][selected], bins=20, range=(0, 1))[0].tolist(),
            "hb": np.histogram(v["b"][selected & np.isfinite(v["b"])], bins=20, range=(0, 1))[0].tolist(),
            "hal": np.histogram(al[selected & np.isfinite(al)], bins=2, range=(5, 25))[0].tolist()}
    for k, w in want.items():
        g = got[k]
        if g != w:
            bad.append(f"{k}: page {sum(g) if isinstance(g, list) else g}, numpy {sum(w) if isinstance(w, list) else w}"
                       + (f" (per bin: page {g[:4]}..., numpy {w[:4]}...)" if isinstance(g, list) else ""))
    prof = _numpy_profile(v, selected)
    pe, pm = _num(got["profile"]["entries"]), _num(got["profile"]["mean"])
    pc = _num(got["profile"]["bin_center_0"])
    _, centres = _bins(np.zeros(1), 10)
    if pe.shape != (10,) or pm.shape != (10,) or pc.shape != (10,):        # review C11: no broadcasting of one value
        return [f"{what}: the profile has {pe.shape[0]} entries, {pm.shape[0]} means and {pc.shape[0]} centres, "
                f"10 bins of x expected"]
    if not np.allclose(pc, centres, rtol=1e-12, atol=0):
        bad.append(f"profile centres: page {np.round(pc, 4).tolist()}, expected {np.round(centres, 4).tolist()}")
    if not np.allclose(pe, prof["entries"], rtol=1e-12, atol=0, equal_nan=True):     # NaN: a NaN weight (review E03)
        bad.append(f"profile entries: page {np.round(pe, 2).tolist()}, numpy {np.round(prof['entries'], 2).tolist()}")
    if not np.allclose(pm, prof["mean"], rtol=1e-12, atol=1e-15, equal_nan=True):
        bad.append(f"profile mean: page {np.round(pm, 6).tolist()}, numpy {np.round(prof['mean'], 6).tolist()}")
    for k, label in (("std", "profile std"), ("err", "profile error drawn (std/sqrt(entries))")):   # review E03
        g = _num(got["profile"].get(k, []))
        if g.shape != (10,):
            bad.append(f"{label}: {g.shape[0]} values, 10 bins of x expected")
        elif not np.allclose(g, prof[k], rtol=1e-10, atol=1e-15, equal_nan=True):
            bad.append(f"{label}: page {np.round(g, 6).tolist()}, numpy {np.round(prof[k], 6).tolist()}")
    return [f"{what}: {b}" for b in bad]


def _d_limits(rows=ROWS) -> tuple:
    """d's finite minimum and maximum in the original table: where the spinner pair on d starts (6.7, the Architect's
    decision 1 of 2026-12-13), computed here, not read back from the page (review C06)."""
    d = K.table(rows)["d"].to_numpy()
    d = d[np.isfinite(d)]
    return float(d.min()), float(d.max())


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t1_the_load_check_refuses_a_profile_of_one_value():
    """Review C11, negative control: a profile column of one value must not pass as ten equal bins (no broadcasting).
    Passes today (it checks the check)."""
    n = 20
    v = {"x": [(i + 0.5) / n for i in range(n)], "b": [0.5] * n, "d": [0.5] * n, "w": [1.0] * n, "al": [10.0] * n,
         "d_range": [0.5, 0.5]}
    sel = np.ones(n, bool)
    prof = _numpy_profile({k: np.asarray(x, float) for k, x in v.items()}, sel)
    got = {"decoded": v, "selected": n, "hx": np.histogram(v["x"], bins=20, range=(0, 1))[0].tolist(),
           "hb": np.histogram(v["b"], bins=20, range=(0, 1))[0].tolist(),
           "hal": np.histogram(v["al"], bins=2, range=(5, 25))[0].tolist(),
           "profile": {"entries": [2.0], "mean": [0.55], "bin_center_0": [0.05], "std": [0.0], "err": [0.0]}}
    assert prof["entries"].tolist() == [2.0] * 10
    assert _check_load(got, sel, "one value"), "a profile of one value passed as ten bins"


def _perfect_load(df, selected) -> dict:
    """A load result that equals numpy's numbers exactly, for the negative controls of _check_load."""
    s = lambda a: ["nan" if t != t else "inf" if t == np.inf else "-inf" if t == -np.inf else float(t) for t in a]
    v = {k: df[k].to_numpy(dtype=float) for k in ("x", "b", "d", "w")}
    v["al"] = np.asarray(K.alias_values(df), dtype=float)
    prof = _numpy_profile(v, selected)
    return {"decoded": {**{k: s(a) for k, a in v.items()}, "d_range": [0.0, 1.0]}, "selected": int(selected.sum()),
            "hx": np.histogram(v["x"][selected], bins=20, range=(0, 1))[0].tolist(),
            "hb": np.histogram(v["b"][selected & np.isfinite(v["b"])], bins=20, range=(0, 1))[0].tolist(),
            "hal": np.histogram(v["al"][selected & np.isfinite(v["al"])], bins=2, range=(5, 25))[0].tolist(),
            "profile": {"entries": s(prof["entries"]), "mean": s(prof["mean"]), "std": s(prof["std"]),
                        "err": s(prof["err"]), "bin_center_0": s(_bins(np.zeros(1), 10)[1])}}


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("spoil", ["none", "std 999", "errors 0", "err of the unweighted rows", "std one bin off"])
def test_e03_the_load_check_refuses_wrong_classic_errors(spoil):
    """Review E03, negative controls: with right entries, means and centres, the load check refuses a profile whose
    std is 999 in every bin (the witness of the review), whose drawn errors are all 0, whose drawn error is
    std/sqrt(rows) instead of std/sqrt(entries) (entries is the sum of the weights), or whose std is off in one bin;
    numpy's own numbers pass. Passes before and after stage 1b (it checks the check)."""
    df = K.table(ROWS)
    sel = np.ones(len(df), bool)
    got = _perfect_load(df, sel)
    p = got["profile"]
    if spoil == "std 999":
        p["std"] = [999.0] * 10
        p["err"] = [999.0] * 10
    elif spoil == "errors 0":
        p["err"] = [0.0] * 10
    elif spoil == "err of the unweighted rows":
        b = df["b"].to_numpy()
        rows = np.bincount(_bins(df["x"].to_numpy(), 10)[0][np.isfinite(b)], minlength=10)
        p["err"] = (np.array(p["std"], float) / np.sqrt(rows)).tolist()
    elif spoil == "std one bin off":
        p["std"][4] = p["std"][4] * (1 + 1e-6)
    bad = _check_load(got, sel, spoil)
    assert (bad == []) == (spoil == "none"), f"{spoil}: {bad}"


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("spoil", ["profile of one value", "histogram of x of one value", "al of three bins",
                                   "nothing read", "one bin off"])
def test_ka_the_standalone_check_compares_every_bin_without_broadcasting(spoil):
    """Review D10, negative controls of the standalone check (phase5_4_known_answer.bin_problems, used by --check): the
    known answers pass; a profile of one value [1225.0] for ten bins of 1225, a histogram of one value, al with three
    bins, a column not read and one bin off by one are refused. Passes today (it checks the check)."""
    want = K.known_answers(K.table(K.ROWS))["stage_1b"]["at_load"]
    sums = {"bins": {k: list(v) for k, v in want["bins"].items()}, "histogram_al": list(want["histogram_al"])}
    assert K.bin_problems(sums, want) == []
    if spoil == "profile of one value":
        sums["bins"]["profile_entries"] = sums["bins"]["profile_entries"][:1]
    elif spoil == "histogram of x of one value":
        sums["bins"]["histogram_x"] = sums["bins"]["histogram_x"][:1]
    elif spoil == "al of three bins":
        sums["histogram_al"] = sums["histogram_al"] + [0]
    elif spoil == "nothing read":
        sums["bins"]["profile_entries"] = None
    else:
        sums["bins"]["histogram_b"][7] += 1
    if spoil == "profile of one value":                   # what v0.2's numpy.allclose accepted (it broadcasts)
        assert np.allclose(sums["bins"]["profile_entries"], want["bins"]["profile_entries"], rtol=1e-12, atol=0)
    assert K.bin_problems(sums, want), spoil


def _spinner_d_keeps(got) -> np.ndarray:
    """The rows the spinner pair on d keeps with +∅: the decoded d inside d's original finite limits, or missing. On a
    plain or lossless page that is every row; on the lossy page a decoded value can lie just outside those limits
    (decision 2 of 2026-12-13: accepted, a known limit of lossy pages). The spinners' range on the page must be those
    limits (checked here); the decoded values are checked against the original ones in T11."""
    v = _decoded(got)
    lo, hi = _d_limits()
    if tuple(v["d_range"]) != (lo, hi):
        raise AssertionError(f"the spinner pair on d cuts [{v['d_range'][0]!r}, {v['d_range'][1]!r}], d's original "
                             f"finite limits are [{lo!r}, {hi!r}] (6.7, decision 1)")
    d = v["d"]
    return ~np.isfinite(d) | ((d >= lo) & (d <= hi))


# ================================================================== KA: the page and its known answers
@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("rows", [ROWS, K.ROWS])
def test_ka_the_known_answers_are_those_of_the_table(rows):
    """KA (non-vacuity of the page's Explanation): the known answers follow from the table: N rows; missing rows in
    b 10%, c 5%, d 5% (3% -inf, 2% NaN), al one third; at load with +∅ every row is selected and the histogram of b
    counts its finite rows; today's rule selects only the rows with finite b, finite al and d not NaN."""
    df = K.table(rows)
    a = K.known_answers(df)
    assert a["missing"] == {"x": 0, "b": rows // 10, "c": rows // 20, "d": rows // 20,
                            "al": rows // 3}, a["missing"]
    assert a["stage_1b"]["at_load"]["selected"] == rows
    assert a["stage_1b"]["at_load"]["histogram_b"] == rows - rows // 10
    b, d, al = df["b"].to_numpy(), df["d"].to_numpy(), K.alias_values(df)
    today = np.isfinite(b) & np.isfinite(al) & ~np.isnan(d)
    assert a["today"]["at_load"]["selected"] == int(today.sum())
    if rows == K.ROWS:
        assert a["today"]["at_load"]["selected"] == 5866, a["today"]["at_load"]
    # review C11: the profile of b places the rows with a finite b (9 of 10) and its entries are the sum of their
    # weights w = 1 + (i % 4) / 4, computed here from i alone: 1.225 per placed row on average
    i = np.arange(rows)
    placed = i % 10 != 3
    assert a["stage_1b"]["at_load"]["profile_rows"] == int(placed.sum()) == rows - rows // 10
    assert a["stage_1b"]["at_load"]["profile_entries"] == float(np.sum(1 + (i[placed] % 4) / 4))
    assert {ROWS: 2450.0, K.ROWS: 12250.0}[rows] == a["stage_1b"]["at_load"]["profile_entries"]


@UNIT
@pytest.mark.feature("FILTER.range")
def test_ka_the_page_builds_with_its_controls_figures_and_explanation():
    """KA: the page builds with the public builder (holds today): six controls, five figures, the Explanation with
    the table of known answers."""
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    df = K.table(ROWS)
    kwargs, widgets, figures, answers = K.page_arrays(df)
    show, sa.show = sa.show, (lambda *a, **k: None)
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show
    for name in ("explanation", "fig_hx", "fig_hb", "fig_hal", "fig_profile", "fig_scatter", "selection",
                 "ctl_x", "ctl_b", "ctl_c", "ctl_d", "ctl_al", "ctl_b_slider"):
        assert name in page.plotDict, f"the page has no {name}"
    text = page.plotDict["explanation"].text
    for rule in ("stage_1b", "today"):
        assert f"<td>{answers[rule]['at_load']['selected']}</td>" in text, f"the Explanation lacks the numbers of {rule}"
    load = answers["stage_1b"]["at_load"]
    assert f"<td>{load['profile_rows']}</td><td>{load['profile_entries']:g}</td>" in text, \
        "the Explanation does not show the profile's rows and its weighted entries apart (review C11)"


# ================================================================== T1: at load
@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("compression", list(COMPRESSIONS))
def test_t1_at_load_every_row_is_selected_and_each_figure_counts_its_eligible_rows(node_session, tmp_path, compression):
    """T1, 6.8: at load every range control is at its full open automatic range with +∅ (the spinner pair on d at
    d's finite limits, the single slider on b off): the table's selection holds all N rows; the histogram of x counts
    N, of b its finite rows, of the alias al its finite rows; the profile of b in bins of x has numpy's entries (the
    sum of the weights) and means over the rows with a finite b. Today a missing value is never inside a range, so
    the selection drops the rows with NaN in b, in al and in d."""
    p, report, df, answers = _ka_page(node_session, tmp_path, f"t1_{compression}", COMPRESSIONS[compression])
    got = _eval(p, report, LOAD_JS)
    bad = _check_load(got, _spinner_d_keeps(got), f"{compression}, at load")
    keeps = _spinner_d_keeps(got)
    if compression != "lossy_b_c_d" and not keeps.all():
        bad.append(f"{compression}: the spinner pair on d at its automatic limits does not keep every row")
    if compression == "lossy_b_c_d":
        d0, d1 = df["d"].to_numpy(), _decoded(got)["d"]
        fin = np.isfinite(d0)
        err = np.abs(d1[fin] - d0[fin]) / np.abs(d0[fin])
        if not np.all(err <= 2.0 ** -8):
            bad.append(f"lossy: a decoded d differs from the original by more than 2^-8 relative ({err.max():.3g})")
        if keeps.all():
            bad.append("lossy: no decoded d outside d's original limits; the fixture no longer shows decision 2")
    assert not bad, "; ".join(bad)


# ================================================================== T11: compressed pages
DECODE_JS = _js(r"""
  const out = {};
  for (const k of arg.columns) out[k] = Array.from(main().get_column(k)).map((v, i) => [i, str(v)]).filter(t => typeof t[1] === 'string').map(t => t[0] + ':' + t[1]);
  return out""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("compression", ["lossless", "lossy_b_c_d"])
def test_t11_missing_values_stay_missing_after_decoding(node_session, tmp_path, compression):
    """T11, 13 (PHASE_5_5): the missing test runs on the decoded values. On a compressed page each NaN, +inf and -inf
    of b, c and d is decoded as the same kind of missing value, in the same row, and no finite value becomes missing
    (holds today, also with the lossy coding of 8 bits)."""
    p, report, df, _ = _ka_page(node_session, tmp_path, f"t11_decode_{compression}", COMPRESSIONS[compression])
    got = _eval(p, report, DECODE_JS, {"columns": ["b", "c", "d"]})
    bad = []
    for k in ("b", "c", "d"):
        v = df[k].to_numpy()
        want = [f"{i}:{'nan' if np.isnan(x) else 'inf' if x > 0 else '-inf'}" for i, x in enumerate(v) if not np.isfinite(x)]
        if got[k] != want:
            bad.append(f"{k}: {len(got[k])} missing after decoding, {len(want)} in the table; first differences "
                       f"{[t for t in got[k] if t not in want][:3]} / {[t for t in want if t not in got[k]][:3]}")
    assert not bad, f"{compression}: " + "; ".join(bad)


STATES_JS = _js(r"""
  await settle();
  const out = {};
  for (const s of arg.steps) {
    state(filterOf(s.field), s.missing, s.outside);
    await settle();
    out[s.name] = look();
  }
  return out""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("compression", list(COMPRESSIONS))
def test_t11_t14_the_states_of_b_on_plain_and_compressed_pages(node_session, tmp_path, compression):
    """T11, T14, 6.8: on the known-answer page, plain and compressed, the control on b set from code:
    - −∅ keeps exactly the rows with a finite b: the selection, the histogram of x and of al follow numpy;
    - ∅ keeps only the rows with a missing b: the histogram of b counts nothing, the profile has no entries;
    - back to +∅: every row again.
    The histogram of b and the profile of b are the same in +∅ and in −∅ (their eligible rows do not change)."""
    p, report, df, _ = _ka_page(node_session, tmp_path, f"t11_states_{compression}", COMPRESSIONS[compression])
    steps = [{"name": "remove missing", "field": "b", "missing": "reject", "outside": False},
             {"name": "only missing", "field": "b", "missing": "only", "outside": False},
             {"name": "keep missing", "field": "b", "missing": "include", "outside": False}]
    load = _eval(p, report, LOAD_JS)
    got = _eval(p, report, STATES_JS, {"steps": steps})
    base = _spinner_d_keeps(load)
    b = _decoded(load)["b"]
    want = {"remove missing": base & np.isfinite(b), "only missing": base & ~np.isfinite(b), "keep missing": base}
    bad = []
    for name, sel in want.items():
        bad += _check_load(got[name], sel, f"{compression}, b {name}")
    for k in ("hb", "profile"):
        if got["remove missing"][k] != load[k]:
            bad.append(f"{compression}: the {'histogram' if k == 'hb' else 'profile'} of b changed between +∅ and −∅ "
                       f"(6.8: its eligible rows are the same)")
    assert not bad, "; ".join(bad)


# ================================================================== T14: the scatter of the control's own column
@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t14_the_scatter_samples_the_rows_with_a_missing_b_and_draws_no_point_there(node_session, tmp_path):
    """T14, 6.8 (recorded, not changed): the scatter of b against x samples the selected rows (here all, fewer than
    its 10 000 points); a row kept by +∅ with NaN in b takes a place among the sampled points and draws no point (its
    b is NaN). With −∅ on b those rows leave the sample. Today they are never sampled (the control drops them)."""
    p, report, df, _ = _ka_page(node_session, tmp_path, "t14_scatter")
    load = _eval(p, report, LOAD_JS)
    keep = _spinner_d_keeps(load)
    n_nan = int(np.sum(~np.isfinite(_decoded(load)["b"]) & keep))
    bad = []
    if (load["sampled"], load["sampled_b_missing"]) != (int(keep.sum()), n_nan):
        bad.append(f"at load (+∅): {load['sampled']} rows sampled, {load['sampled_b_missing']} of them with NaN in b; "
                   f"expected {int(keep.sum())} and {n_nan}")
    got = _eval(p, report, STATES_JS, {"steps": [{"name": "remove missing", "field": "b", "missing": "reject",
                                                    "outside": False}]})
    g = got["remove missing"]
    want = int(np.sum(np.isfinite(_decoded(load)["b"]) & keep))
    if (g["sampled"], g["sampled_b_missing"]) != (want, 0):
        bad.append(f"with −∅ on b: {g['sampled']} rows sampled, {g['sampled_b_missing']} with NaN in b; expected "
                   f"{want} and 0 (review C14: an empty sample must not pass)")
    # review E03: the sampled rows themselves, by their row number i (here every selected row is sampled)
    i = df["i"].to_numpy()
    b = _decoded(load)["b"]
    for label, res, rows in (("at load (+∅)", load, i[keep]), ("with −∅ on b", g, i[keep & np.isfinite(b)])):
        got_rows = res["sampled_rows"]
        if got_rows is None or sorted(got_rows) != rows.tolist():
            extra = sorted(set(got_rows or []) - set(rows.tolist()))[:3]
            lost = sorted(set(rows.tolist()) - set(got_rows or []))[:3]
            bad.append(f"{label}: the sampled rows are not the selected ones (first extra {extra}, first lost {lost})")
    assert not bad, "; ".join(bad)


# ================================================================== E03: classic errors with other weights
def _weights_table(case, rows=ROWS):
    """The known-answer table with other weights w of the profile (review E03): some 0, some negative, or a NaN in
    few rows of one bin of x."""
    df = K.table(rows)
    i = df["i"].to_numpy()
    w = df["w"].to_numpy().copy()
    if case == "zero_weights":
        w[i % 5 == 0] = 0.0
    elif case == "signed_weights":
        w[i % 7 == 0] = -w[i % 7 == 0]
    elif case == "nan_weight_in_one_bin":
        w[(df["x"].to_numpy() >= 0.4) & (df["x"].to_numpy() < 0.5) & (i % 50 == 1)] = np.nan
    df["w"] = w
    return df


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("case", ["zero_weights", "signed_weights", "nan_weight_in_one_bin"])
def test_e03_classic_profile_errors_with_other_weights_in_each_state_of_b(node_session, tmp_path, case):
    """Review E03, T14, 6.8: the known-answer page with other weights of its classic profile of b (some 0, about
    one in seven negative, a NaN weight in a few rows of one bin of x): at load (+∅), with −∅, ∅ and +∅ again on b, the
    profile's entries, mean, std and the drawn error std/sqrt(entries) are numpy's classic numbers on the decoded
    eligible rows (_numpy_profile: the classic rule, no new estimator; a NaN weight makes its bin NaN, as before
    PHASE_5_4); the profile is the same in +∅ and −∅."""
    df = _weights_table(case)
    p, report, _, _ = _ka_page(node_session, tmp_path, f"e03_{case}", df=df)
    steps = [{"name": "remove missing", "field": "b", "missing": "reject", "outside": False},
             {"name": "only missing", "field": "b", "missing": "only", "outside": False},
             {"name": "keep missing", "field": "b", "missing": "include", "outside": False}]
    load = _eval(p, report, LOAD_JS)
    got = _eval(p, report, STATES_JS, {"steps": steps})
    base = _spinner_d_keeps(load)
    b = _decoded(load)["b"]
    bad = _check_load(load, base, f"{case}, at load")
    for name, sel in {"remove missing": base & np.isfinite(b), "only missing": base & ~np.isfinite(b),
                      "keep missing": base}.items():
        bad += _check_load(got[name], sel, f"{case}, b {name}")
    if got["remove missing"]["profile"] != load["profile"]:
        bad.append(f"{case}: the profile of b changed between +∅ and −∅ (6.8: its eligible rows are the same)")
    prof = _numpy_profile(_decoded(load), base)
    if case == "nan_weight_in_one_bin" and not (np.isnan(prof["std"][4]) and np.isfinite(prof["std"]).sum() == 9):
        bad.append(f"{case}: the fixture no longer makes exactly bin 4 NaN: {prof['std'].tolist()}")
    if case == "signed_weights" and not (prof["entries"] > 0).all():
        bad.append(f"{case}: a bin of x without positive entries; the fixture no longer checks the errors everywhere")
    assert not bad, "; ".join(bad)


# ================================================================== T14: the facet grid of the control's own column
GRID = "4x5"


def _grid_table(rows=4000):
    """The facet-grid table of PHASE_5_3 with 668 of its 4000 rows (16.7 %, COMPUTED; review D14: not 10 %) missing in
    the profiled Y column qMaxExpR0: NaN in 10 % of the rows, +inf and -inf in 3.3 % each."""
    df = F.table(rows, sparse=False)
    y = df["qMaxExpR0"].to_numpy().copy()
    k = np.arange(len(df))
    y[k % 10 == 1] = np.nan
    y[k % 30 == 4] = np.inf
    y[k % 30 == 7] = -np.inf
    df["qMaxExpR0"] = y
    return df


PROFILE_JS = _js(r"""
  await settle();
  const read = () => { const out = {};
    const p = one(m => m.name === arg.name && m.type === 'HistoNdProfile', 'profile ' + arg.name);
    for (const k of arg.columns) { const c = p.get_column(k); out[k] = c == null ? null : Array.from(c).map(str) }
    return out };
  const out = {load: read()};
  state(filterOf(arg.field), 'reject', false);
  await settle();
  out.reject = read();
  return out""")


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_t14_the_facet_grid_profile_of_the_controls_own_column_follows_dfdraw(node_session, tmp_path, weighted):
    """T14, 6.8: the facet grid of PHASE_5_3 (one shared histogram, dfdraw's statistics) profiles qMaxExpR0, which
    has 16.7 % missing values, and a range control sits on qMaxExpR0 itself at its open range. The profile's entries,
    count, mean, std, sem and median per bin equal dfdraw's oracle (facet_grid_native.dfdraw_profile) on every row,
    in +∅ (the rows with a missing value stay selected but are no profile's rows) and in −∅."""
    g = F.GRIDS[GRID]
    df = _grid_table()
    kw = {"weight": "w"} if weighted else {}
    arrays = F.native_arrays(g, widgets=("qMaxExpR0",), **kw)
    obj = F.from_array(df, arrays)
    path = F.write_json(obj, tmp_path / f"t14_grid_{'w' if weighted else 'u'}.json")
    report = ScenarioResult(id="phase5_4/figures/t14_grid [node]", outdir=str(tmp_path))
    p = node_session.new_page(report)
    p.goto(path)
    p.wait_for_function(p.load_condition)
    columns = ["entries", "count", "mean", "std", "sem", "quantile_0"]
    got = _eval(p, report, PROFILE_JS, {"name": f"{F.HIST}_0", "columns": columns, "field": "qMaxExpR0"})
    ref = F.dfdraw_profile(df, g, weights=df["w"].to_numpy() if weighted else None,
                           kind="weighted" if weighted else "unweighted")
    bad = []
    for state, g_ in (("+∅ at load", got["load"]), ("−∅", got["reject"])):
        for k in columns:
            if g_[k] is None:
                bad.append(f"{state}: no column {k}")
                continue
            a, r = _num(g_[k]), np.asarray(ref[k], float)
            if a.shape != r.shape or not np.allclose(a, r, rtol=1e-9, atol=1e-12, equal_nan=True):
                diff = np.flatnonzero(~np.isclose(a, r, rtol=1e-9, atol=1e-12, equal_nan=True)) if a.shape == r.shape else []
                bad.append(f"{state}: {k} differs from dfdraw's oracle in {len(diff)} bins")
    assert not bad, f"facet grid {GRID}, {'weighted' if weighted else 'unweighted'}: " + "; ".join(bad)


SET_STATE_JS = r"""([field, missing]) => {
  const fs = window.__riH.models().filter(m => m.type === 'RangeFilter' && m.field === field && m.active);
  if (fs.length !== 1) throw Error(fs.length + ' active range filters on ' + field);
  if (!('missing' in fs[0].properties)) return 'no property missing in RangeFilter';
  fs[0].setv({missing}); return 'ok' }"""


SIGNED = ["cWNegSome", "cWNotFinite"]
MIN_ROWS = 10           # review D09: keeps and hides points in both curves of the 4000-row table (asserted below)
GRID_STATS = ("entries", "count", "mean", "std", "sem", "quantile_0")


def _signed_refs(df):
    g = F.GRIDS[GRID]
    return {c: F.dfdraw_profile(df, g, weights=F.curve_weights(df, c), kind=F.CURVES[c]["kind"]) for c in SIGNED}


def _signed_problems(lines: dict, projections: dict, refs: dict) -> list:
    """The lines and the profile of each curve against dfdraw's oracle (review D09): exactly the expected lines, each
    with exactly the oracle's points (no broadcasting, an empty line is not a line), and per curve the projection's
    entries (sum of the signed weights), count (rows), mean, std, sem and median, NaN only where NaN."""
    g = F.GRIDS[GRID]
    want = F.curve_lines(refs, g, min_entries=MIN_ROWS)
    bad = []
    if sorted(lines) != sorted(want):
        return [f"{len(set(lines) ^ set(want))} lines differ from the expected set"]
    for key, (x, y) in want.items():
        gx, gy = (np.asarray(v, float) for v in lines[key])
        if gx.shape != np.shape(x) or gy.shape != np.shape(y) or not np.allclose(gx, x, rtol=1e-12, atol=0) \
                or not np.allclose(gy, y, rtol=1e-9, atol=1e-12, equal_nan=True):
            bad.append(f"line {key} differs from dfdraw's oracle ({gx.shape[0]} points, {np.shape(x)[0]} expected)")
    for c, ref in refs.items():
        got = projections.get(c) or {}
        for k in GRID_STATS:
            a, r = np.asarray(got.get(k, []), float), np.asarray(ref[k], float)
            if a.shape != r.shape or not np.allclose(a, r, rtol=1e-9, atol=1e-12, equal_nan=True):
                bad.append(f"{c}: {k} differs from dfdraw's oracle")
    return bad


@UNIT
@pytest.mark.feature("FILTER.range")
def test_t14_the_signed_weight_fixture_keeps_and_hides_points_in_each_curve():
    """Review D09: the fixture is not vacuous - with at least MIN_ROWS rows per point, each curve has drawn points and
    hidden non-empty bins; cWNegSome has drawn points with a finite median and with a NaN median (a negative weight
    in the bin: dfdraw's signed formula). v0.2 asked for 60 rows: at most 29 and 15 rows per bin, no point at all."""
    refs = _signed_refs(_grid_table())
    for c, ref in refs.items():
        cnt, q = np.asarray(ref["count"]), np.asarray(ref["quantile_0"], float)
        kept, hidden = cnt >= MIN_ROWS, (cnt > 0) & (cnt < MIN_ROWS)
        assert kept.sum() >= 5 and hidden.sum() >= 5, (c, int(kept.sum()), int(hidden.sum()))
        if c == "cWNegSome":
            assert np.isfinite(q[kept]).sum() >= 5 and np.isnan(q[kept]).sum() >= 5, c
    lines = F.curve_lines(refs, F.GRIDS[GRID], min_entries=MIN_ROWS)
    assert sum(len(x) for x, _ in lines.values()) == sum(int((np.asarray(r["count"]) >= MIN_ROWS).sum())
                                                          for r in refs.values())


@UNIT
@pytest.mark.feature("FILTER.range")
@pytest.mark.parametrize("spoil", ["empty lines", "one point per line", "a wrong weighted mean", "a wrong count",
                                   "a missing curve"])
def test_t14_the_signed_weight_check_refuses_empty_curves_and_wrong_statistics(spoil):
    """Review D09, negative controls of the actual helper: lines without points, a line of one value, a wrong weighted
    mean, a count of weights instead of rows and a missing curve are refused; the oracle's own numbers pass."""
    refs = _signed_refs(_grid_table())
    want = F.curve_lines(refs, F.GRIDS[GRID], min_entries=MIN_ROWS)
    lines = {k: (x, y) for k, (x, y) in want.items()}
    proj = {c: {k: np.asarray(r[k], float).copy() for k in GRID_STATS} for c, r in refs.items()}
    assert _signed_problems(lines, proj, refs) == []
    if spoil == "empty lines":
        lines = {k: ([], []) for k in lines}
    elif spoil == "one point per line":
        lines = {k: (x[:1], y[:1]) for k, (x, y) in lines.items()}
    elif spoil == "a wrong weighted mean":
        k = int(np.flatnonzero(np.isfinite(proj["cWNegSome"]["mean"]))[0])
        proj["cWNegSome"]["mean"][k] *= 1 + 1e-6
    elif spoil == "a wrong count":
        proj["cWNotFinite"]["count"] = proj["cWNotFinite"]["entries"]
    else:
        proj.pop("cWNotFinite")
    assert _signed_problems(lines, proj, refs), spoil


@pytest.mark.node_widgets
@pytest.mark.backend("node")
@pytest.mark.layer("integration")
@pytest.mark.feature("FILTER.range")
def test_t14_signed_and_not_finite_weights_with_a_minimum_of_rows_draw_dfdraws_lines(node_session, tmp_path):
    """T14, 6.8 (reviews C14, D09): the facet grid with two curves whose weights are computed in the browser -
    cWNegSome (negative in about 1 % of the rows) and cWNotFinite (NaN, +inf, -inf weights) - a minimum of MIN_ROWS
    rows per point (so that each curve has drawn points and hidden bins: asserted by the fixture test), and a range
    control on its Y column qMaxExpR0 (16.7 % missing). The visible lines and each curve's profile (entries, count,
    mean, std, sem, median) equal dfdraw's oracle (rows of non-finite y or weight dropped, signed weights by dfdraw's
    formulas) with the control in +∅ at load and in −∅: the rows with a missing y stay selected in +∅ but are no
    curve's rows."""
    g = F.GRIDS[GRID]
    df = _grid_table()
    obj = F.from_array(df, F.native_arrays(g, widgets=("qMaxExpR0",), curves=SIGNED, min_entries=MIN_ROWS))
    path = F.write_json(obj, tmp_path / "t14_grid_signed.json")
    F.node_open(node_session, path)
    refs = _signed_refs(df)
    columns = list(GRID_STATS) + ["weights"]
    bad = []
    for state in ("include", "reject"):
        if state == "reject":
            r = F.node_eval(node_session, SET_STATE_JS, ["qMaxExpR0", "reject"])
            if r != "ok":
                raise AssertionError(NO_PROPERTY + ": " + str(r))
        raw = F.node_eval(node_session, F.LINES_JS, [F.ENTRY])
        lines = {}
        for key, v in raw["lines"].items():
            parts = key.split(":")
            r_, c_ = (int(x) for x in parts[0].split(","))
            lines[(r_, c_) + tuple(int(x) for x in parts[1:])] = (F.decode_numbers(v["x"]), F.decode_numbers(v["y"]))
        got = F.node_eval(node_session, F.PROJECTION_JS, [f"{F.HIST}_0", columns])
        series = np.asarray([str(x) for x in got["weights"]])
        proj = {c: {k: F.decode_numbers(got[k])[series == c] for k in GRID_STATS if got.get(k) is not None}
                for c in SIGNED}
        bad += [f"{state}: {b}" for b in _signed_problems(lines, proj, refs)]
    assert not bad, "; ".join(bad[:8])
