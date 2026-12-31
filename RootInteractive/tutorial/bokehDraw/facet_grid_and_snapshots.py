"""Tutorial dashboard: a facet and group grid that draws like dfdraw, and a page that saves its state and replays what you did.

    python -m RootInteractive.tutorial.bokehDraw.facet_grid_and_snapshots my_dashboard.html      # then open the file in a browser

Five figure tabs, each with its query; fourteen controls; the tabs "Statistics", "Style", "Labels" and "Snapshots", with two states given in the code. Emulated data.
To read: READMEfacetGrid.md and
READMEsnapshots.md in RootInteractive/InteractiveDrawing/bokeh/doc."""
import html
import sys
import textwrap

import numpy as np
import pandas as pd


def table(n=40000, seed=3):
    """Emulated tracks: dE/dx (two estimators) with a dependence on tgl, rate, q/pT and the particle; 10 % of mult is missing."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"tgl": r.uniform(-1, 1, n), "rate": r.uniform(0, 40, n), "qPt": r.uniform(-3, 3, n), "side": r.integers(0, 2, n),
                       "nCl": r.integers(60, 160, n), "mult": r.exponential(1, n), "w": r.exponential(1, n) + .1})
    df["part"] = r.choice(["K", "p", "pi"], n, p=[.2, .2, .6])
    df["dEdxTot"] = 50 + 8 * df.tgl ** 2 + .1 * df.rate + 1.5 * df.qPt + df.part.map({"pi": 0, "K": 6, "p": 12}) - df.mult + r.normal(0, 4, n)
    df["dEdxMax"] = df.dEdxTot - 6 - 4 * df.tgl + r.normal(0, 2, n)
    df.loc[r.random(n) < .1, "mult"] = np.nan
    return df


# One histogram for a whole grid: Y, X, the facet and the group variable are its axes. nBins is a parameter of the page
PROFILE = {"axis": [0], "unbinned_projections": True, "statistics": "dfdraw", "quantiles": [.5]}
AXES = {"variables": ["tgl", "rate", "qPt"], "nbins": ["nBins", 4, 3], "range": [[-1, 1], [0, 40], [-3, 3]]}
HISTOGRAMS = [
    *({"name": y, "variables": [y, *AXES["variables"]], "nbins": [8, *AXES["nbins"]], "range": [[10, 110], *AXES["range"]], **PROFILE} for y in ("dEdxTot", "dEdxMax")),
    {"name": "counts", "variables": ["dEdxTot", "rate", "side"], "nbins": [40, 4, 2], "range": [[30, 90], [0, 40], [-.5, 1.5]]}]
GRID = {"facet_by": "rate", "ncols": 2, "group_by": "qPt", "visualization_type": "scatter+line", "min_entries": "minEntries"}
# tab: (the same drawing in dfdraw, the figure entry of RootInteractive)
FIGURES = {
    "1. Mean": (
        'adf.draw("dEdxTot:tgl", type="profile", bins=12, group_by="qPt", group_by_bins=3, facet_by="rate", facet_by_bins=4, ncols=2)',
        [["bin_center_1"], ["mean"], {**GRID, "source": "dEdxTot_0", "error": "sem"}]),
    "2. Median, two Y": (
        'adf.draw("[dEdxTot, dEdxMax]:tgl", type="profile", central="median", bins=12, group_by="qPt", group_by_bins=3, facet_by="rate", facet_by_bins=4, ncols=2)',
        [["bin_center_1"], ["quantile_0"], {**GRID, "source": ["dEdxTot_0", "dEdxMax_0"], "ylabel": "median of dE/dx"}]),
    "3. Selections and weights": (
        'adf.draw("dEdxTot:tgl", type="profile", bins=12, group_by="qPt", group_by_bins=3, facet_by="rate", facet_by_bins=4, ncols=2,\n'
        '         selection_vector=["nCl > 120", None], weights_vector=[None, "w"])',
        [["bin_center_1"], ["mean"], {**GRID, "source": "dEdxTot_0", "error": "sem", "selection_vector": ["nCl > nClMin", None], "weights_vector": [None, "w"],
                                      "curve_labels": ["many clusters", "all, weight w"]}]),
    "4. Histogram": (
        'adf.draw("dEdxTot", type="hist", bins=40, range=(30, 90), histtype="step", group_by="side", facet_by="rate", facet_by_bins=4, ncols=2)',
        [["bin_center_0"], ["bin_count"], {"source": "counts", "histtype": "step", "facet_by": "rate", "ncols": 2, "group_by": "side",
                                           "group_labels": ["A side", "C side"]}]),
    "5. Points": (
        'adf.draw("dEdxMax:dEdxTot", type="scatter")          # here at most nPoints points, the colour is tgl',
        [["dEdxTot"], ["dEdxMax"], {"visualization_type": "scatter", "colorZvar": "tgl"}])}
STATES = {"central pions": {"tgl": [-.5, .5], "part": ["pi"], "mult": {"value": ["min", 2], "state": "−∅"}},
          "high rate, 24 bins": {"rate": [20, "max"], "nBins": 24}}
EXPLANATION = """<h3 style="margin:4px 0">What to try</h3>
<b>Restore.</b> Control tab <b>Snapshots</b>: click <b>central pions</b>, then <b>start</b>. The two states are given in the code of this page.<br>
<b>Save.</b> Tab <b>Ranges</b>: set tgl to 0 ... 0.5; tab <b>Parameters</b>: set nBins to 20. Then tab <b>Snapshots</b>: write a name, press <b>Save</b>.
Change more, click your name: the page is as you saved it.<br>
<b>Continue tomorrow.</b> Choose your state, press <b>Make default</b>, then <b>Save page</b>: the new HTML file opens in your state.
<b>Save to file</b> and <b>Load from file</b> carry the states to another page.<br>
<b>Time and memory.</b> At the right end of the bar with the control tabs: the time of your last change and the memory of the data. <b>Measure</b> plays every state.<br>
<b>Replay.</b> The page writes down what you do. <b>Replay</b> does it again and compares rows and numbers. <b>Save log</b> makes a file of it.<br>
<b>The numbers.</b> Control tab <b>Statistics</b>: mean or median, error of the mean or spread, quantiles (type 0.16, 0.84), and a box with N, mean and
spread of the rows in each plot.<br>
<b>The look.</b> Control tab <b>Style</b>: marker size, colours, fonts, legend. Each tab has its own style; <b>Reset</b> brings the first one back,
<b>Apply to all tabs</b> copies it. Control tab <b>Labels</b>: titles, plot headings and names of the legend. Save both under a name as any
other change.<br>
<h3 style="margin:4px 0">The controls</h3>
<b>Ranges:</b> tgl (X), rate (the four plots), qPt (the three colours), dEdxTot and dEdxMax (Y), nCl, mult, w; part: the particles that are kept.
The small button of a control: off, inside, outside, with or without the missing values.<br>
<b>Parameters:</b> nBins: bins of tgl in tabs 1 to 3. minEntries: points with fewer rows are not drawn. nClMin: the selection of tab 3.
nPoints: the points of tab 5. query: a condition as text, for example <code>return dEdxTot &gt; 60 &amp;&amp; nCl &gt; 100</code>."""


def dashboard(df, page_layout="window", snapshots=None):
    """The bokehDrawSA object of the page. This is the whole declaration: figures, controls, layout, histograms, parameters."""
    from RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA import bokehDrawSA
    figures, layout = [], {}
    for i, (tab, (query, (x, y, options))) in enumerate(FIGURES.items(), 1):
        text = f"dfdraw:\n{query}\nRootInteractive:\n" + textwrap.fill(repr([x, y, options]), 170, subsequent_indent=" ", break_long_words=False)
        figures += [["div", {"text": f"<pre style='font-size:11px;margin:2px'>{html.escape(text)}</pre>", "name": f"query{i}"}], [x, y, {**options, "name": f"figure{i}"}]]
        layout[tab] = [[f"query{i}"], [f"figure{i}"]]
    figures.append(["div", {"text": EXPLANATION, "name": "explanation"}])
    layout["Explanation"] = [["explanation"]]
    widgets = [["range", [v]] for v in ("tgl", "rate", "qPt", "dEdxTot", "dEdxMax", "nCl", "mult", "w")] + [
        ["multiSelect", ["part"], {"name": "part"}], ["spinner", ["nBins"], {"name": "nBins"}], ["slider", ["minEntries"], {"name": "minEntries"}],
        ["slider", ["nClMin"], {"name": "nClMin"}], ["spinner", ["nPoints"], {"name": "nPoints"}], ["textQuery", {"name": "query"}]]
    parameters = [{"name": "nBins", "value": 12, "range": [2, 60]}, {"name": "minEntries", "value": 3, "range": [0, 200], "step": 1},
                  {"name": "nClMin", "value": 120, "range": [60, 160]}, {"name": "nPoints", "value": 3000}]
    return bokehDrawSA.fromArray(
        df, None, figures, widgets, layout=layout, widgetLayout={"Ranges": [[0, 1, 2, 3, 4], [5, 6, 7, 8]], "Parameters": [[9, 10, 11, 12], [13]]},
        histogramArray=HISTOGRAMS, parameterArray=parameters, nPointRender="nPoints", page_layout=page_layout,
        snapshots=snapshots or {"states": STATES, "queries": [q for q, _ in FIGURES.values()]},
        style_controls=page_layout is not None)


def write(path, df=None):
    """The page as one HTML file that needs no server."""
    from bokeh.io import save
    from bokeh.resources import INLINE
    import RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA as sa
    show, sa.show = sa.show, lambda *a, **k: None                      # write the file, do not open a browser
    try:
        page = dashboard(table() if df is None else df)
    finally:
        sa.show = show
    save(page.pAll, filename=str(path), resources=INLINE, title="Facet grid and snapshots")
    return path


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else "facet_grid_and_snapshots.html"))
