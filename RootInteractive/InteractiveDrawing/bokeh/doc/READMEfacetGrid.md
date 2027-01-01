# Facet and group grid: one plot for each bin of a variable, drawn as dfdraw

One figure entry draws a grid of plots: one plot for each bin of the **facet** variable, one colour for each bin of the **group** variable. All of it comes
from one N-dimensional histogram that is filled in the browser, so the grid follows every cut. Names, statistics and look are those of dfdraw.

**Try it first.** This command writes one HTML file with emulated data; each tab shows its dfdraw call and its RootInteractive entry:

```bash
python3 -m RootInteractive.tutorial.bokehDraw.facet_grid_and_snapshots my_dashboard.html
```

## 1. The shortest example

In dfdraw: `adf.draw("dEdx:tgl", type="profile", bins=12, group_by="qPt", group_by_bins=3, facet_by="rate", facet_by_bins=4, ncols=2)`.
In RootInteractive the bins belong to the histogram, the drawing to the figure entry:

```python
import numpy as np, pandas as pd
from RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA import bokehDrawSA

r, n = np.random.default_rng(1), 20000
df = pd.DataFrame({"tgl": r.uniform(-1, 1, n), "rate": r.uniform(0, 40, n), "qPt": r.uniform(-3, 3, n)})
df["dEdx"] = 50 + 8 * df.tgl ** 2 + .1 * df.rate + 1.5 * df.qPt + r.normal(0, 4, n)

histograms = [{"name": "h", "variables": ["dEdx", "tgl", "rate", "qPt"],              # Y, X, facet, group
               "nbins": [8, 12, 4, 3], "range": [[10, 110], [-1, 1], [0, 40], [-3, 3]],
               "axis": [0],                                                           # statistics along Y
               "unbinned_projections": True, "statistics": "dfdraw",                  # from the values, not from the bins of Y
               "quantiles": [.5]}]
figures = [[["bin_center_1"], ["mean"], {"source": "h_0", "facet_by": "rate", "group_by": "qPt", "ncols": 2,
                                         "visualization_type": "scatter+line", "error": "sem"}]]
page = bokehDrawSA.fromArray(df, None, figures, [["range", ["tgl"]], ["range", ["dEdx"]]], layout=[[0]],
                             widgetLayout=[[0, 1]], histogramArray=histograms, page_layout="window")
```

`h_0` is the profile of the histogram `h` along its axis 0. `bin_center_1` is the X, axis 1. `page_layout="window"` fits plots and controls into the window.

## 2. What do I write for ...

| I want to draw | dfdraw | Entry in RootInteractive |
|---|---|---|
| the mean with its error | `type="profile"` | Y column `"mean"`, `"error": "sem"` (or `"std"`) |
| the median | `central="median"` | Y column `"quantile_0"`, with `"quantiles": [.5]` in the histogram |
| counts | `type="hist"` | a histogram without `axis`; X `"bin_center_0"`, Y `"bin_count"`, `"histtype": "step"` |
| two Y in one plot | `"[Y1, Y2]:X"` | `"source": ["h1_0", "h2_0"]`, one histogram for each Y |
| several selections | `selection_vector=[...]` | the same name and texts; a text can use a parameter: `"nCl > nClMin"` |
| several weights | `weights_vector=[...]` | the same name; `None` is without a weight |
| all combinations of them | `vector_compose="outer"` | the same; the default `"inner"` takes them pair by pair |
| two group variables | `group_by=["a", "b"]` | the same; the histogram has one more axis |
| only plots, or only groups | leave out `group_by` or `facet_by` | the same |
| no points with few entries | `min_entries=10` | the same; can be a parameter with a slider |

The first group variable is the colour, several Y are the line style, several selections or weights are the marker. A grid has at most 100 plots.

## 3. Options of the grid entry

| Subject | Options |
|---|---|
| Drawing | `visualization_type` ("line", "scatter", "scatter+line"), `error`, `min_entries`, `histtype` ("step", "stepfilled", "bar"), `hist_errors` |
| Groups and curves | `group_labels`, `group_colors`, `group_shown`, `curve_shown`, `curve_labels`, `selection_labels`, `weights_labels`, `vector_style` |
| Arrangement | `ncols`, `sharex`, `sharey`, `subplot_spacing`, `figure_margins` |
| Texts | `title`, `xlabel`, `ylabel`, `facet_label_format`, `legend` |
| Look | `style`: a dictionary with the names of dfdraw, a style file or a ready style of dfdraw; also for the whole page. All names: [style settings](RootInteractive_STYLE_SETTINGS.md) |

`group_shown` and `curve_shown` take the name of a parameter; a multiSelect on it chooses what is drawn. An unknown option is refused by name.

The median is exact by default. With `"quantile_algorithm": "counted"` in the histogram it needs less memory; it is then less than one step away from
the exact one (`"quantile_steps"`, 1000 steps of the range of Y).

A cell with one row has no standard deviation and no error of the mean: the columns `std` and `sem` hold a missing value, as in dfdraw. With
`"one_row_std": "zero"` in the histogram they are 0. Formulas, joins and tooltips read these columns; the drawing is the same, without an error bar.

## 4. Change the look on the page: the control tab Style

```python
bokehDrawSA.fromArray(df, None, figures, widgets, layout=layout, widgetLayout=widgetLayout, histogramArray=histograms,
                      page_layout="window", style_controls=True, snapshots=True)
```

`style_controls=True` (with `page_layout="window"`) adds the tab **Style** to the controls, with the subtabs Main, Title, Legend, Axes, Grid lines,
Curves, Histogram, Statistics box and Layout. Nothing is calculated again.

- **Each figure has its own style.** It begins with the one from Python (`style`); a control changes the figures of the open tab. A setting that they do
  not use is grey.
- **Different sizes in one tab,** for example markers of 5 and 10 points: the control shows a factor; 1.5 gives 7.5 and 15.
- **Reset** gives the open tab the style of Python. **Apply to all tabs** gives the look of the open tab, with its colours and markers, to the figures of
  all tabs, each setting only where it is used.
- **It is saved in the snapshots** as the control `styles`, with all settings of all figures: the saved picture comes back, also when the style in
  Python is another one meanwhile. A setting that does not fit this page is as in Python, and the tab **Snapshots** says which one.
- **Every figure needs its own name** (option `name`), because a saved style belongs to a name. Two figures with one name are refused.
- A state can be written in Python, too; what is not written is as in Python:
  `snapshots={"states": {"for a talk": {"styles": json.dumps({"my_figure": {"profile.markersize": 12, "font.size": 16}})}}}`
- **The same in Python:** the names of the settings are those of the option `style`; the mouse over a control shows the name. One difference: without a
  size of its own the title has in Python the size of `axes.titlesize`, and the heading of the legend that of its names; on the page each has its control.

## 5. Change the texts on the page: the control tab Labels

It comes with `style_controls=True` (without it: `label_controls=False`). Choose the figure, if the open tab has several, and write the new texts:
title, second line, X and Y title, the heading of a plot, a name in the legend.

- An empty text hides the text; the key Enter begins a new line (shown as ↵); **Reset** gives the texts of Python for the open tab.
- A figure without a title can get one here.
- The texts are saved in the snapshots as the control `labels`. **Apply to all tabs** of the tab Style never copies them.
- Headings and names of the legend are saved with their bin or curve:
  `{"my_figure": {"title": "New title", "headings": {"rate [0, 10)": "low rate"}, "legend": {"qPt [-3, -1)": "negative"}}}`. If the page is made
  again with other bins, a saved text is not written to another bin; the page says which texts it did not use.
- **The same in Python:** the options `title`, `selection`, `xlabel`, `ylabel`, `group_labels`, `curve_labels`, `legend={"title": ...}` and
  `facetGrid={"columnHeadings": [...]}` of the figure.

## 6. Mean or median, and the statistics box: the control tab Statistics

It comes with `style_controls=True`. It acts on the figures of the open tab, with **Reset** and **Apply to all tabs** as in the tab Style.

- **points at:** mean or median. **error bars show:** the error of the mean, or the spread. Both need a profile with `"statistics": "dfdraw"`; in other
  figures they are grey. No histogram is calculated again. The median need not be asked for in Python.
- **quantiles:** the levels, typed or chosen from examples: `0.16, 0.5, 0.84`; empty: none. **quantiles as** lines (one dash pattern for each level), areas
  between levels that belong together (several pairs lie in each other), error bars (without groups), or automatic: dfdraw's choice from the levels. A form
  that does not fit the levels is drawn as "automatic", and the tab says it. Of more than three pairs only the three outer areas are drawn, as in dfdraw, and
  the tab names the others; lines show all levels. The levels have a legend above the plots. The range of Y contains them.
- **minimum of entries:** a point with fewer rows is not drawn, nor its quantiles. Where a parameter of the page gives this number, the field names it.
- **calculated** (subtab Quantiles): exact, or counted in steps, which needs less memory with many rows; the first plot then says how exact it is. Figures
  that read the same histogram change together, also when they are connected through a third figure.
- **error bars, statistics box:** shown or hidden. These controls and the form of the quantiles are in the tab Style too; opacity, and place and font of the
  box only there.
- **box: numbers:** N, mean and spread; N, median and MAD (the median of the distances to the median); minimum and maximum; X and Y with their correlation.

**What the numbers of the box are** (the rules of dfdraw):

- They come from the rows, not from the bins: the rows after the cuts, in the bin of the plot and in the groups that are shown, with a valid X and Y. Rows
  outside the drawn range count too. The spread is divided by N.
- Weights are not used, and the box says "without weights". A row with weight 0 does not count. The minimum of entries has no effect.
- Several Y, selections or weights: each has its own numbers under its own name. A row in two selections counts in both.
- In a profile, `mean`, `std`, `median`, `mad`, `min` and `max` are those of Y, written `mean_y` and so on.
- In low plots the font becomes smaller, as that of the axes; what does not fit is replaced by "...". A legend in the same corner keeps its place.

The settings are saved in the snapshots with the style (control `styles`). **The same in Python**, without the control tab too:

```python
[["bin_center_1"], ["mean"], {"source": "h_0", "facet_by": "rate", "group_by": "qPt", "visualization_type": "scatter+line",
                              "error": "sem",                                       # or "std"
                              "quantiles": [0.16, 0.5, 0.84], "quantile_mode": "band",   # or "discrete", "error_bars", "auto"
                              "min_entries": 5,
                              "style": {"stats.show": True, "stats.fields": ["n", "median", "mad"]}}]
```

`"quantile_0"` in place of `"mean"` puts the points at the first level of the histogram's option `quantiles`; `"quantile_algorithm": "counted"` is an option of
the histogram.

## 7. Save the state of such a page

See [READMEsnapshots](READMEsnapshots.md).
