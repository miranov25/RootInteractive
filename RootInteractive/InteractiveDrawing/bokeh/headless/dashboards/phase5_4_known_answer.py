"""PHASE_5_4 stage 1: the known-answer test page for the Architect (Claude10.RI, 2026-12-13).

In plain words: one RootInteractive page whose numbers are known in advance, so that a person who opens it can check
by eye what the range controls do with rows that have a missing value (NaN, +inf, -inf; proposal v0.4, section 14,
"Test page for the Architect"). The table has no random numbers: every count below follows from the row number i.

The table (N rows, default 10 000; i = 0 .. N-1):
- x = (i + 0.5) / N: no missing value;
- b = ((7919 i) mod N + 0.5) / N, NaN where i mod 10 = 3 (10%);
- c = ((104729 i) mod N + 0.5) / N, +inf where i mod 20 = 7 (5%);
- d = ((7 i) mod N + 0.5) / N, -inf where i mod 100 is 11, 44 or 77 (3%), NaN where i mod 50 = 25 (2%);
- w = 1 + (i mod 4) / 4, the weight of the profile;
- al = 10 (1 + i mod 3), NaN where i mod 3 = 2: an alias computed in the browser, so its values are known only there
  (the values 10, 20, NaN of the proposal's T12).

The page:
- the tab "Explanation": what each control does, and the numbers to expect, at load and after a few popup choices;
- the tabs "Histograms" (x and b, 20 bins on [0, 1]; al, 2 bins on [5, 25]), "Profile" (the weighted mean of b in 10
  bins of x), "Scatter" (b against x) and "Selection" (the selection table);
- the controls: range sliders on x, b, c and al, a spinner pair on d, and a single slider on b that starts off
  (toggleable).

The known answers are computed here with numpy, for two rules: the rule of stage 1b (the default "inside the range,
keep missing values", +∅) and today's rule (a missing value is never inside a range). The page shows both, so it can be
opened at the start commit and after stage 1b.

Build the page yourself (the test test_headless_phase5_4_figures.py builds it the same way):

    python -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.phase5_4_known_answer \\
        --rows 10000 --output /tmp/phase5_4_known_answer.html --check

--check opens the page in headless Chromium (Playwright) and prints the console errors, the number of sliders and
spinner fields drawn, and the histogram sums, against the known answers. At the start commit no control is drawn:
the range slider on c (+inf) gets an infinite step and the slider library stops with "noUiSlider: 'step' is not
numeric" (MEASURED 2026-12-13 on alma2, STEP2625).

It writes the page and, next to it, <page>.manifest.json: the table's checksum, the known answers, the page's checksum,
the commit and the versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 10_000
ALIAS = {"name": "al", "variables": ["i"], "func": "return (i % 3 == 2) ? NaN : 10 * (1 + i % 3)"}
HISTOGRAMS = [
    {"name": "hx", "variables": ["x"], "nbins": 20, "range": [0, 1]},
    {"name": "hb", "variables": ["b"], "nbins": 20, "range": [0, 1]},
    {"name": "hal", "variables": ["al"], "nbins": 2, "range": [5, 25]},
    {"name": "hbx", "variables": ["x", "b"], "nbins": [10, 10], "range": [[0, 1], [0, 1]], "weights": "w",
     "axis": [1]},
]
CONTROLS = [
    ["range", ["x"], {"name": "ctl_x"}],
    ["range", ["b"], {"name": "ctl_b"}],
    ["range", ["c"], {"name": "ctl_c"}],
    ["spinnerRange", ["d"], {"name": "ctl_d"}],
    ["range", ["al"], {"name": "ctl_al"}],
    ["slider", ["b"], {"name": "ctl_b_slider", "toggleable": True}],
]


def table(rows: int = ROWS) -> pd.DataFrame:
    i = np.arange(rows, dtype=np.int64)
    n = float(rows)
    b = ((7919 * i) % rows + 0.5) / n
    b[i % 10 == 3] = np.nan
    c = ((104729 * i) % rows + 0.5) / n
    c[i % 20 == 7] = np.inf
    d = ((7 * i) % rows + 0.5) / n
    d[np.isin(i % 100, (11, 44, 77))] = -np.inf
    d[i % 50 == 25] = np.nan
    return pd.DataFrame({"i": i, "x": (i + 0.5) / n, "b": b, "c": c, "d": d, "w": 1 + (i % 4) / 4})


def alias_values(df: pd.DataFrame) -> np.ndarray:
    i = df["i"].to_numpy()
    return np.where(i % 3 == 2, np.nan, 10.0 * (1 + i % 3))


def table_sha256(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for name in df.columns:
        h.update(name.encode())
        h.update(np.ascontiguousarray(df[name].to_numpy()).tobytes())
    return h.hexdigest()


def known_answers(df: pd.DataFrame) -> dict:
    """The numbers the page must show, by numpy: at load and after the popup choices of the Explanation, for the rule
    of stage 1b (+∅ by default) and for today's rule (a missing value is never inside a range)."""
    v = {k: df[k].to_numpy() for k in ("x", "b", "c", "d")}
    v["al"] = alias_values(df)
    missing = {k: ~np.isfinite(a) for k, a in v.items()}
    fin = lambda a: a[np.isfinite(a)]
    d_lo, d_hi = float(fin(v["d"]).min()), float(fin(v["d"]).max())     # the spinner pair on d: its finite limits

    w = df["w"].to_numpy()

    def counts(selected):
        sel = np.asarray(selected)
        hx = np.histogram(v["x"][sel], bins=20, range=(0, 1))[0]
        hb = np.histogram(v["b"][sel & np.isfinite(v["b"])], bins=20, range=(0, 1))[0]
        hal = np.histogram(v["al"][sel & np.isfinite(v["al"])], bins=2, range=(5, 25))[0]
        placed = sel & np.isfinite(v["b"]) & (v["b"] >= 0) & (v["b"] <= 1)
        kx = np.clip(np.searchsorted(np.linspace(0, 1, 11), v["x"], side="right") - 1, 0, 9)
        # the profile of b in 10 bins of x: the rows it places (a physical count) and its entries, the sum of their
        # weights w (review C11: two different numbers, both shown)
        return {"selected": int(sel.sum()), "histogram_x": int(hx.sum()), "histogram_b": int(hb.sum()),
                "histogram_al": [int(t) for t in hal], "profile_rows": int(placed.sum()),
                "profile_entries": float(w[placed].sum()),
                "bins": {"histogram_x": [int(t) for t in hx], "histogram_b": [int(t) for t in hb],
                         "profile_entries": [float(t) for t in np.bincount(kx[placed], weights=w[placed], minlength=10)]}}

    inside = lambda a, lo, hi: (a >= lo) & (a <= hi)
    every = np.ones(len(df), dtype=bool)
    # stage 1b: open ranges keep every row with +∅; the spinner pair on d keeps its finite range and its missing rows
    new_load = every & (inside(v["d"], d_lo, d_hi) | missing["d"])
    # today: a missing value is never inside; the open ranges keep +-inf (x >= -inf is true) but not NaN; the spinner
    # pair on d starts at numpy's nanmin, -inf, so it keeps -inf and removes NaN
    today_load = (inside(v["b"], -np.inf, np.inf) & inside(v["c"], -np.inf, np.inf) & inside(v["al"], -np.inf, np.inf)
                  & inside(v["d"], -np.inf, d_hi))
    b_reject = new_load & ~missing["b"]
    b_only = new_load & missing["b"]
    c_cut_outside = new_load & ((~inside(v["c"], 0.2, 0.6) & ~missing["c"]) | missing["c"])
    return {
        "rows": len(df),
        "missing": {k: int(m.sum()) for k, m in missing.items()},
        "spinner_d": [d_lo, d_hi],
        "stage_1b": {"at_load": counts(new_load), "b_remove_missing": counts(b_reject),
                     "b_only_missing": counts(b_only), "c_0.2_0.6_outside_keep_missing": counts(c_cut_outside)},
        "today": {"at_load": counts(today_load)},
    }


def explanation(ans: dict) -> str:
    n, m = ans["rows"], ans["missing"]
    new, old = ans["stage_1b"], ans["today"]["at_load"]
    load = new["at_load"]
    row = lambda label, c: (f"<tr><td>{label}</td><td>{c['selected']}</td><td>{c['histogram_x']}</td>"
                            f"<td>{c['histogram_b']}</td><td>{c['histogram_al']}</td><td>{c['profile_rows']}</td>"
                            f"<td>{c['profile_entries']:g}</td></tr>")
    return f"""
<h3>PHASE_5_4 known-answer page: missing values in range controls</h3>
<p>The table has {n} rows and no random numbers. A <b>missing value</b> (∅) is NaN, +inf or −inf. Missing rows:
b {m['b']} (NaN), c {m['c']} (+inf), d {m['d']} (−inf and NaN), al {m['al']} (NaN; al is computed in the browser),
x none.</p>
<p><b>The controls</b> (tab of controls): range sliders on x, b, c and al; a spinner pair on d (it starts at the finite
limits {ans['spinner_d'][0]:.6g} to {ans['spinner_d'][1]:.6g}); a single slider on b that starts off. After stage 1b
each control has a small popup button: off; +∅ inside the range, keep missing values (the default); −∅ inside, remove
missing; ¬+∅ outside, keep missing; ¬−∅ outside, remove missing; ∅ only the missing rows. On x, which has no missing
value, the popup has only off, on and ¬.</p>
<p><b>What to check.</b> The histogram counts are the sums over the bins (hover a bar for one bin). A histogram counts
only the rows whose value it can place: the histogram of b never counts its NaN rows, whatever the control does. The
profile of b is weighted by w (1, 1.25, 1.5, 1.75): its entries are the sum of the weights of the rows it places,
not their number.</p>
<table border="1" cellpadding="3">
<tr><th>state</th><th>selected rows</th><th>histogram x</th><th>histogram b</th><th>histogram al (2 bins)</th>
<th>profile b(x): rows it places</th><th>profile b(x): entries (sum of the weights w)</th></tr>
{row("at load, after stage 1b (x on; b, c, al +∅ at open ranges; d +∅ at its finite limits; the slider on b off)", load)}
{row("b: choose −∅", new['b_remove_missing'])}
{row("b: choose ∅ (only missing)", new['b_only_missing'])}
{row("c: range 0.2 to 0.6, choose ¬+∅", new['c_0.2_0.6_outside_keep_missing'])}
{row("at load, TODAY (start commit): a missing value is never inside", old)}
</table>
<p>Today's page drops the rows with NaN in b and in al and the NaN rows of d at load, while it keeps the ±inf rows of
c and the −inf rows of d: the histogram of x then counts {old['histogram_x']} instead of {load['histogram_x']}.</p>
"""


def page_arrays(df: pd.DataFrame):
    ans = known_answers(df)
    figures = [
        ["div", explanation(ans), {"name": "explanation", "sizing_mode": "stretch_width"}],
        [["bin_center"], ["bin_count"], {"source": "hx", "name": "fig_hx", "yAxisTitle": "x: count"}],
        [["bin_center"], ["bin_count"], {"source": "hb", "name": "fig_hb", "yAxisTitle": "b: count"}],
        [["bin_center"], ["bin_count"], {"source": "hal", "name": "fig_hal", "yAxisTitle": "al: count"}],
        [["bin_center_0"], ["mean"], {"source": "hbx_1", "name": "fig_profile", "errY": "std/sqrt(entries)",
                                      "yAxisTitle": "weighted mean of b"}],
        [["x"], ["b"], {"name": "fig_scatter", "size": 2}],
        ["selectionTable", {"name": "selection"}],
        {"size": 3},
    ]
    layout = {"Explanation": [["explanation"]],
              "Histograms": [["fig_hx", "fig_hb", "fig_hal"], {"plot_height": 300}],
              "Profile": [["fig_profile"], {"plot_height": 350}],
              "Scatter": [["fig_scatter"], {"plot_height": 350}],
              "Selection": [["selection"]]}
    widget_layout = [["ctl_x", "ctl_b", "ctl_c"], ["ctl_d", "ctl_al", "ctl_b_slider"]]
    return {"aliasArray": [dict(ALIAS)], "histogramArray": [dict(h) for h in HISTOGRAMS], "layout": layout,
            "widgetLayout": widget_layout}, [list(c) for c in CONTROLS], figures, ans


# the popup labels at load after stage 1b (6.1, 6.4): x has no missing value (three states, "on"); the single slider on
# b is toggleable, so it starts off
POPUP_LABELS = {"popup:ctl_x": "on", "popup:ctl_b": "+∅", "popup:ctl_c": "+∅", "popup:ctl_d": "+∅", "popup:ctl_al": "+∅",
                "popup:ctl_b_slider": "off"}


def _commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        return subprocess.run(["git", "-C", str(here), "log", "-1", "--format=%h %s"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:                                            # noqa: BLE001 - the commit is information only
        return ""


def build_page(output: Path, rows: int = ROWS) -> dict:
    """Build the page into `output` (Bokeh inline resources) and write <output>.manifest.json."""
    import bokeh
    from bokeh.plotting import output_file
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    from RootInteractive.InteractiveDrawing.bokeh.headless.engine import compile_cache
    compile_cache.install()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    df = table(rows)
    kwargs, widgets, figures, ans = page_arrays(df)
    output_file(str(output), mode="inline", title="PHASE_5_4 known-answer page: missing values in range controls")
    show, sa.show = sa.show, lambda *a, **k: None
    try:
        page = sa.bokehDrawSA.fromArray(df, None, figures, widgets, **kwargs)
    finally:
        sa.show = show
    # the selection table's default height (about 600 px) made every tab 900 px tall and pushed the controls below
    # the first screen; a smaller table keeps them in view
    page.plotDict["selection"].height = 250
    from bokeh.io import save
    save(page.pAll)
    manifest = {"dashboard": "PHASE_5_4 known-answer page", "rows": rows, "table_sha256": table_sha256(df),
                "known_answers": ans, "page": output.name,
                "page_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "page_bytes": output.stat().st_size,
                "commit": _commit(), "seconds": round(time.perf_counter() - t0, 2),
                "versions": {"python": sys.version.split()[0], "bokeh": bokeh.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__}}
    Path(str(output) + ".manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# what a page of stage 1b draws: the range sliders on x, b, c, al and the single slider on b (noUiSlider tracks), and
# the two fields of the spinner pair on d (review D10: exactly, not "at least")
DRAWN_STAGE_1B = {"sliders": 5, "spinner_fields": 2}


def exact(got, want, rtol=0.0) -> str:
    """'' when `got` has exactly the shape of `want` and equal values (within rtol), else why not. Never broadcasts:
    one value never stands for ten bins (review D10)."""
    if got is None:
        return "nothing read"
    g, w = np.asarray(got, float), np.asarray(want, float)
    if g.shape != w.shape:
        return f"shape {g.shape}, expected {w.shape}"
    if not np.allclose(g, w, rtol=rtol, atol=0.0):
        k = int(np.flatnonzero(~np.isclose(g, w, rtol=rtol, atol=0.0))[0])
        return f"bin {k}: {g[k]!r}, expected {w[k]!r}"
    return ""


def bin_problems(sums: dict, want: dict) -> list:
    """Every bin of the histograms of x and b, al's two bins, and the profile's entries per bin (the sum of the weights
    of the rows it places) against the known answers; [] when all are equal."""
    b = sums["bins"]
    out = []
    for name, got, expected, rtol in (("histogram x", b["histogram_x"], want["bins"]["histogram_x"], 0.0),
                                      ("histogram b", b["histogram_b"], want["bins"]["histogram_b"], 0.0),
                                      ("histogram al", sums["histogram_al"], want["histogram_al"], 0.0),
                                      ("profile entries", b["profile_entries"], want["bins"]["profile_entries"], 1e-12)):
        why = exact(got, expected, rtol)
        if why:
            out.append(f"{name}: {why}")
    return out


def check_page(output: Path, answers: dict) -> dict:
    """Open the page in headless Chromium: console errors, controls drawn, histogram sums."""
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1300, "height": 950})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(Path(output).resolve().as_uri())
        page.wait_for_function("() => window.Bokeh && Bokeh.documents.length > 0 && Bokeh.documents[0].roots().length > 0",
                               timeout=60000)
        page.wait_for_timeout(3000)
        sums = page.evaluate("""() => {
          const ms = [...Bokeh.documents[0]._all_models.values()];
          const col = n => { const h = ms.find(m => m.name === n); return h ? Array.from(h.get_column('bin_count')) : null };
          const hx = col('hx'), hb = col('hb');
          const pr = ms.find(m => m.name === 'hbx_1');
          return {histogram_x: hx && hx.reduce((a, c) => a + c, 0), histogram_b: hb && hb.reduce((a, c) => a + c, 0),
                  histogram_al: col('hal'), bins: {histogram_x: hx, histogram_b: hb,
                  profile_entries: pr ? Array.from(pr.get_column('entries')) : null},
                  popups: Object.fromEntries(ms.filter(m => m.name && m.name.startsWith('popup:')).map(d => [d.name, d.label]))} }""")
        drawn = {"sliders": page.locator(".noUi-target").count(), "spinner_fields": page.locator("input.bk-input").count()}
        browser.close()
    want_new, want_old = answers["stage_1b"]["at_load"], answers["today"]["at_load"]
    new, old = bin_problems(sums, want_new), bin_problems(sums, want_old)
    rule = "stage 1b" if not new else "today's" if not old else "NEITHER"
    problems = [f"popup {k}: {sums['popups'].get(k)!r}, expected {v!r}" for k, v in POPUP_LABELS.items()
                if sums["popups"].get(k) != v]
    # a resource the page could not fetch (a blocked network) is reported apart from the page's own errors
    network = [e for e in errors if e.startswith("Failed to load resource")]
    return {"console_errors": [e for e in errors if e not in network], "network_errors": network, "drawn": drawn,
            "sums": {k: sums[k] for k in sums if k != "bins"}, "matches_the_rule_of": rule, "popup_problems": problems,
            "bin_problems": new}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the PHASE_5_4 known-answer page.")
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="open the page in headless Chromium and report")
    ap.add_argument("--expect", choices=("stage1b", "today"), default="stage1b",
                    help="what --check accepts: the page of stage 1b (every bin, the popups, no console error), or "
                         "today's start commit (the blank page of the +inf slider defect: a demonstration, not a pass "
                         "of the change)")
    a = ap.parse_args(argv)
    m = build_page(a.output, a.rows)
    print("page:", json.dumps({k: m[k] for k in ("page", "page_bytes", "page_sha256", "commit", "seconds")}))
    print("known answers at load, stage 1b:", json.dumps(m["known_answers"]["stage_1b"]["at_load"]))
    print("known answers at load, today:   ", json.dumps(m["known_answers"]["today"]["at_load"]))
    if a.check:
        c = check_page(a.output, m["known_answers"])
        print("check: controls drawn", json.dumps(c["drawn"]), "| sums", json.dumps(c["sums"]))
        print("check: the page follows", c["matches_the_rule_of"], "rule | console errors:", len(c["console_errors"]),
              "| resources not loaded:", len(c["network_errors"]))
        for e in c["console_errors"][:5]:
            print("  console error:", e[:300])
        for e in c["popup_problems"]:
            print("  popup:", e)
        for e in c["bin_problems"][:5]:
            print("  against stage 1b:", e)
        if a.expect == "today":
            ok = c["drawn"]["sliders"] == 0 and any("noUiSlider" in e for e in c["console_errors"])
            print("check: today's start commit:", "the blank page of the +inf defect, as known" if ok else
                  "NOT the known blank page")
            return 0 if ok else 1
        ok = (c["drawn"] == DRAWN_STAGE_1B and c["matches_the_rule_of"] == "stage 1b" and not c["console_errors"]
              and not c["popup_problems"])
        if c["drawn"] != DRAWN_STAGE_1B:
            print("check: controls drawn", c["drawn"], "expected exactly", DRAWN_STAGE_1B)
        print("check: stage 1b page", "OK" if ok else "FAILED")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
