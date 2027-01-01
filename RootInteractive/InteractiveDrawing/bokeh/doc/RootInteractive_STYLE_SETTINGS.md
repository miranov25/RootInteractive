# The style of a page: all settings

This document is written from the table in `styleSettings.py`; do not change it by hand:

```bash
python3 -m RootInteractive.InteractiveDrawing.bokeh.styleSettings
```

## 1. How to give a style

The names and defaults are those of dfdraw. A style is given for a figure, for the page, or for both:

```python
figures = [[["bin_center_1"], ["mean"], {"source": "h_0", "facet_by": "rate", "group_by": "qPt", "visualization_type": "scatter+line",
                                         "error": "sem", "style": {"profile.markersize": 8}}]]          # this figure
bokehDrawSA.fromArray(df, None, figures, widgets, layout=layout, histogramArray=histograms, style="my_style.json")   # the page
```

| A style is | Example |
|---|---|
| a dictionary | `{"profile.markersize": 8, "colors.palette": "Dark2"}` |
| a file of dfdraw's `save_style` | `"my_style.json"` |
| a ready style of dfdraw | `"default"`, `"publication"`, `"presentation"`, `"minimal"` |

- **The order,** a later one wins: the defaults, the style of the page, the style of the figure, the parameters of the figure (`histtype`, `legend`, ...).
- **A complete style file of dfdraw is accepted.** A name that does not exist and a wrong value are refused, for every kind of figure.
- **The names `nd.`...** of dfdraw belong to the calculation of its ND table. They are accepted and left out, because they change no plot.
- **A name without an effect** on this page is told in one line, if its value was changed. Today only the grids of facets and groups use a style.
- The style changes the look only, never the rows, the bins or the numbers.
- **On the page:** the page option `style_controls=True` adds the control tab **Style**, see [the facet grid](READMEfacetGrid.md), chapter 4.

## 2. The settings

**Of:** a setting of a *figure* can be given for one figure; in the style of the page it is for all figures. A setting of the *page* is given in the style of
the page only. On the page, the tab **Style** changes the largest plot height for each tab of figures.

### Used: changes the grid of facets and groups (80)

| Name | Of | Default | Allowed values | Meaning |
|---|---|---|---|---|
| `figure.facecolor` | figure | `'white'` | a colour | background |
| `font.size` | figure | `12` | a number > 0 | font of texts without an own setting; the common names of the axes have 1.2 of it, as in dfdraw |
| `axes.titlesize` | figure | `14` | a number > 0 (points) or a size name such as 'large' | font of the titles and of the headings of the plots |
| `axes.labelsize` | figure | `12` | a number > 0 (points) or a size name such as 'large' | font of the names of the axes of a single plot |
| `xtick.labelsize` | figure | `10` | a number > 0 (points) or a size name such as 'large' | font of the numbers at the X axis |
| `ytick.labelsize` | figure | `10` | a number > 0 (points) or a size name such as 'large' | font of the numbers at the Y axis |
| `legend.fontsize` | figure | `10` | a number > 0 (points) or a size name such as 'large' | legend: normal font in a single plot |
| `axes.grid` | figure | `True` | True or False | grid lines |
| `grid.alpha` | figure | `0.3` | a number from 0 to 1 | grid lines: opacity (0 is not visible) |
| `grid.linestyle` | figure | `'--'` | one of '-', '--', '-.', ':', 'solid', 'dashed', 'dashdot', 'dotted', 'none', 'None', '', ' ' | grid lines: line style |
| `hist.alpha` | figure | `0.7` | a number from 0 to 1 | histogram: opacity (0 is not visible) |
| `hist.histtype` | figure | `'stepfilled'` | one of 'stepfilled', 'step', 'bar' | histogram: kind |
| `hist.edgecolor` | figure | `'black'` | a colour | histogram: colour of the edges |
| `hist.linewidth` | figure | `1.0` | a number >= 0 | histogram: width of the edges |
| `hist.error_capsize` | figure | `2` | a number >= 0 | histogram: caps of the error bars |
| `hist.error_elinewidth` | figure | `1.0` | a number >= 0 | histogram: width of the error bars |
| `profile.marker` | figure | `'o'` | a marker code (o s ^ v < > D h P X p) or a marker name of Bokeh | profile without groups: marker |
| `profile.markersize` | figure | `6` | a number >= 0 | profile: size of the markers |
| `profile.capsize` | figure | `3` | a number >= 0 | profile: caps of the error bars |
| `quantile.band.alpha` | figure | `0.25` | a number from 0 to 1 | band of quantiles: opacity (0 is not visible) |
| `quantile.band.alpha_grouped` | figure | `0.15` | a number from 0 to 1 | band of quantiles with groups: opacity (0 is not visible) |
| `quantile.error_bars.capsize` | figure | `3.0` | a number >= 0 | quantiles as error bars: caps |
| `auto_title.fontsize` | figure | `10` | a number >= 1 (points) | title: normal font in a single plot |
| `auto_title.min_fontsize` | figure | `6` | a number >= 1 (points) | title: smallest font |
| `auto_title.max_rows` | figure | `2` | a whole number >= 1 or None | title: largest number of lines |
| `auto_title.max_chars` | figure | `300` | a whole number >= 20 or None | title: longest text |
| `auto_title.sel_fontsize` | figure | `8` | a number >= 1 (points) | selection: normal font in a single plot |
| `auto_title.sel_min_fontsize` | figure | `6` | a number >= 1 (points) | selection: smallest font |
| `auto_title.sel_max_rows` | figure | `2` | a whole number >= 1 or None | selection: largest number of lines |
| `auto_title.sel_max_chars` | figure | `300` | a whole number >= 20 or None | selection: longest text |
| `auto_title.facet_fontsize` | figure | `None` | a number >= 1 (points) or None | title and selection over facets: normal font; None: as axes.titlesize |
| `facet.label_format` | figure | `'auto'` | 'auto', None or a format such as '.1f' | numbers in the headings of the plots |
| `facet.names` | figure | `'axis'` | one of 'axis', 'heading' | place of the names of two facet variables |
| `facet.row_position` | figure | `'right'` | one of 'right', 'left' | place of the names of the rows |
| `facet.row_orientation` | figure | `'vertical'` | one of 'vertical', 'horizontal' | direction of the names of the rows |
| `facet.sharex` | figure | `True` | one of True, False, 'all', 'none', 'row', 'col' | common X range of the plots |
| `facet.sharey` | figure | `True` | one of True, False, 'all', 'none', 'row', 'col' | common Y range of the plots |
| `facet.shared_xlabel` | figure | `True` | True, False or a text | one name of the X axis for the grid |
| `facet.shared_ylabel` | figure | `True` | True, False or a text | one name of the Y axis for the grid |
| `text_fit.min_fontsize` | figure | `7.0` | a number > 0 | headings and names of the axes that are too long: smallest font |
| `colors.palette` | figure | `'tab10'` | the name of a palette, such as 'tab10' or 'Dark2', or a list of colours | colours of the curves |
| `colors.shades` | figure | `True` | True or False | shades of the group's colour for several selections or weights |
| `colors.shades_max` | figure | `4` | a whole number >= 2 | shades: with more curves there are none |
| `colors.shades_lightest` | figure | `0.5` | a number from 0 to 0.8 | shades: part of white in the lightest one |
| `markers.cycle` | figure | `['o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', 'h']` | a non-empty list of marker codes | markers of the groups |
| `stats.show` | figure | `False` | True or False | statistics box |
| `stats.position` | figure | `'upper right'` | one of 'upper right', 'upper left', 'lower right', 'lower left' | statistics box: place |
| `stats.fields` | figure | `['n', 'mean', 'std']` | a non-empty list of names of n, mean, std, median, mad, min, max, mean_x, mean_y, std_x, std_y, corr, median_y, mad_y | statistics box: numbers; of a profile, mean, std, median, mad, min and max are those of Y |
| `stats.fontsize` | figure | `10` | a number > 0 | statistics box: font |
| `stats.alpha` | figure | `0.8` | a number from 0 to 1 | statistics box: opacity (0 is not visible) |
| `legend.loc` | figure | `'best'` | a place such as 'upper right', a number from 0 to 10, or a pair of numbers | legend inside a plot: place |
| `legend.ncol` | figure | `1` | a whole number >= 1 | legend inside a plot: smallest number of columns |
| `legend.frameon` | figure | `True` | True or False | legend inside a plot: frame |
| `legend.figure_title_gap_pt` | figure | `6.0` | a number >= 0 | gap between title and legend |
| `legend.position` | figure | `'above'` | one of 'above', 'inside' | legend: above the plots or inside them; the option legend of the figure wins |
| `legend.facet_fontsize` | figure | `9` | a number >= 1 (points) | legend: normal font with facets |
| `legend.title_fontsize` | figure | `None` | a number >= 1 (points) or None | legend: font of the heading; None: as the entries |
| `legend.min_fontsize` | figure | `6` | a number >= 1 (points) | legend: smallest font |
| `legend.max_rows` | figure | `3` | a whole number >= 1 or None | legend above: largest number of rows |
| `legend.inside_max_rows` | figure | `10` | a whole number >= 1 or None | legend inside a plot: largest number of rows |
| `legend.max_height_fraction` | figure | `0.5` | a number above 0, up to 1 or None | legend inside a plot: largest part of its height |
| `legend.min_plot_fraction` | figure | `0.55` | a number from 0 to 0.9 | smallest part of the plots in the height of the grid; 0: off |
| `channels.cycles.linestyle` | figure | `['-', '--', '-.', ':']` | a non-empty list of line styles | line styles of several curves |
| `channels.cycles.marker` | figure | `['o', 's', '^', 'D', 'v', '<', '>', 'p']` | a non-empty list of marker codes | markers of several curves |
| `channels.default.vector` | figure | `None` | one of None, 'color', 'marker', 'linestyle', 'marker+linestyle' | what tells several Y apart |
| `lines.linewidth` | figure | `1.5` | a number >= 0 | width of the lines and error bars of a profile |
| `profile.error_bars` (own name of RootInteractive) | figure | `True` | True or False | error bars of a profile: shown or hidden |
| `quantile.mode` (own name of RootInteractive) | figure | `'discrete'` | one of 'auto', 'band', 'nested_band', 'discrete', 'error_bars' | form of the quantiles: lines (discrete), areas (band, nested_band), bars, or dfdraw's choice from the levels (auto) |
| `facet.subplot_spacing` (own name of RootInteractive) | figure | `None` | None or [between columns, between rows], two numbers >= 0 | space between the plots, as parts of a plot; None: only the room that the texts need |
| `facet.figure_margins` (own name of RootInteractive) | figure | `None` | None or [left, right, top, bottom], numbers from 0 to 1 with left < right and bottom < top | place of the plots, as parts of the grid; None: only the room that the texts need |
| `page.scroll` (own name of RootInteractive) | page | `'auto'` | one of 'auto', 'never' | page_layout: whether a tab of figures scrolls as the last resort |
| `page.min_plot_height` (own name of RootInteractive) | page | `40` | a number >= 10 (px) | page_layout: smallest height of a plot |
| `page.max_plot_height` (own name of RootInteractive) | page | `333` | a number >= 10 (px) | page_layout: largest height of a plot |
| `page.min_fontsize` (own name of RootInteractive) | figure | `8` | a number >= 1 | smallest font of numbers, headings and names of the axes in plots lower than 200 px |
| `page.max_cells` (own name of RootInteractive) | figure | `100` | a whole number >= 1 | largest number of plots in one grid |
| `page.max_lines` (own name of RootInteractive) | figure | `None` | a whole number >= 1 or None | largest number of curves in one grid, over all its plots; None: no limit |
| `page.many_groups` (own name of RootInteractive) | figure | `None` | one of None, 'tab20', 'repeat' | more than 10 groups with tab10: 20 colours, or 10 colours repeated; None: 20 colours in the grids of today's kind |
| `page.no_data.text` (own name of RootInteractive) | figure | `'(no data)'` | a text | text in an empty plot |
| `page.no_data.fontsize` (own name of RootInteractive) | figure | `11` | a number > 0 | text in an empty plot: font |
| `page.no_data.color` (own name of RootInteractive) | figure | `'gray'` | a colour | text in an empty plot: colour |

### Later: accepted; it works with a later step of PHASE_5_7 (16)

| Name | Of | Default | Allowed values | Meaning |
|---|---|---|---|---|
| `scatter.alpha` | figure | `0.7` | a number from 0 to 1 | points: opacity (0 is not visible) |
| `scatter.edgecolors` | figure | `'black'` | a colour | points: colour of the edges |
| `scatter.linewidths` | figure | `0.5` | a number >= 0 | points: width of the edges |
| `scatter.size` | figure | `50` | a number >= 0 | points: size, an area |
| `scatter.error_capsize` | figure | `2` | a number >= 0 | points: caps of the error bars |
| `scatter.error_elinewidth` | figure | `1.0` | a number >= 0 | points: width of the error bars |
| `scatter.error_ecolor` | figure | `None` | a colour or None | points: colour of the error bars; None: as the points |
| `quantile.band.hatch` | figure | `None` | a text, not empty or None | band of quantiles: hatching |
| `auto_title` | figure | `False` | True, False, 'all', or some of expr, group, weights, sel, joined with + | automatic title; here the texts are given with title and selection |
| `text_fit.strategy` | figure | `('wrap', 'shrink')` | a list of 'wrap', 'shrink', 'shorten', each at most once, 'shorten' as the last | long texts of the plots: steps, in this order |
| `text_fit.max_lines` | figure | `3` | a whole number >= 1 | long texts of the plots: largest number of lines |
| `text_fit.break_chars` | figure | `'/*+-, '` | a text, not empty | long texts of the plots: where a line may break |
| `text_fit.min_fragment_chars` | figure | `3` | a whole number >= 1 | long texts of the plots: smallest piece |
| `stats.boxstyle` | figure | `'round'` | a text, not empty | statistics box: form; it has round corners |
| `channels.default.quantiles` | figure | `None` | one of None, 'color', 'marker', 'linestyle' | what tells quantile lines apart |
| `channels.label.delta_separator` | figure | `' \| '` | a text, not empty | text between the names of Y, selection and weight |

### Start value: accepted; not a look, it is given in another place (12)

| Name | Default | Allowed values | Meaning |
|---|---|---|---|
| `hist.bins` | `50` | a whole number >= 1, edges, a pair of them, a rule such as 'auto', or None | number of bins; the bins are given with nbins of the histogram |
| `autorange.strategy` | `'hybrid'` | one of 'minmax', 'hybrid', 'percentile_99', 'percentile_95', 'robust_3mad', 'robust_4mad' | rule for the range; the ranges are given with range of the histogram |
| `autorange.k_robust` | `4.0` | a number > 0 | rule for the range; the ranges are given with range of the histogram |
| `autorange.k_outlier` | `1.5` | a number >= 0 | rule for the range; the ranges are given with range of the histogram |
| `autorange.percentile` | `(1.0, 99.0)` | two numbers with 0 <= low < high <= 100 | rule for the range; the ranges are given with range of the histogram |
| `quantile.central_default` | `'mean'` | one of 'mean', 'median', 'both', 'none' | central line; it is given as the Y column |
| `sample.max_points` | `None` | a whole number >= 1 or None | largest number of rows; choose the rows before the table is given to the page |
| `sample.random_state` | `42` | a whole number >= 0 or None | choice of rows; choose the rows before the table is given to the page |
| `channels.priority.categorical` | `['color', 'linestyle', 'marker']` | an order of 'color', 'linestyle', 'marker' | order of colour, line and marker; what shows which variable is decided by the figure's options |
| `channels.priority.ordinal` | `['linestyle', 'marker', 'color']` | an order of 'color', 'linestyle', 'marker' | order of colour, line and marker; what shows which variable is decided by the figure's options |
| `channels.default.selection_delta` | `None` | one of None, 'color', 'marker', 'linestyle' | what tells several selections apart; the figure has the option vector_style |
| `channels.default.weights_delta` | `None` | one of None, 'color', 'marker', 'linestyle' | what tells several weights apart; the figure has the option vector_style |

### Not drawn: accepted; a page does not draw this (35)

| Name | Default | Allowed values | Meaning |
|---|---|---|---|
| `fit.linewidth` | `1.5` | a number >= 0 | fit; fit numbers and fit lines are not drawn on a page |
| `fit.linestyle_cycle` | `['-', '--', '-.', ':']` | a non-empty list of line styles | fit; fit numbers and fit lines are not drawn on a page |
| `fit.format` | `'short'` | one of 'short', 'compact', 'multiline', 'auto' | fit; fit numbers and fit lines are not drawn on a page |
| `fit.fontsize` | `7` | a number >= 1 (points) | fit; fit numbers and fit lines are not drawn on a page |
| `fit.facet_fontsize` | `7` | a number >= 1 (points) | fit; fit numbers and fit lines are not drawn on a page |
| `fit.min_fontsize` | `2` | a number >= 1 (points) | fit; fit numbers and fit lines are not drawn on a page |
| `fit.max_rows` | `10` | a whole number >= 1 or None | fit; fit numbers and fit lines are not drawn on a page |
| `fit.max_height_fraction` | `0.5` | a number above 0, up to 1 | fit; fit numbers and fit lines are not drawn on a page |
| `fit.overflow` | `'note'` | one of 'note', 'keep', 'off' | fit; fit numbers and fit lines are not drawn on a page |
| `fit.value_format` | `'.2g'` | a text, not empty | fit; fit numbers and fit lines are not drawn on a page |
| `fit.error_format` | `'.1g'` | a text, not empty | fit; fit numbers and fit lines are not drawn on a page |
| `fit.precision_mode` | `None` | one of None, 'physics', 'uniform' | fit; fit numbers and fit lines are not drawn on a page |
| `fit.text_padding` | `0.4` | a number >= 0 | fit; fit numbers and fit lines are not drawn on a page |
| `fit.position` | `'upper left'` | one of 'upper left', 'upper center', 'upper right', 'center left', 'center', 'center right', 'lower left', 'lower center', 'lower right', 'above' | fit; fit numbers and fit lines are not drawn on a page |
| `fit.outline_color` | `'white'` | a colour | fit; fit numbers and fit lines are not drawn on a page |
| `fit.outline_width` | `1.0` | a number >= 0 or None | fit; fit numbers and fit lines are not drawn on a page |
| `normalize.panel.height_ratio` | `[3, 1]` | two numbers | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.panel.hspace` | `0.05` | a number >= 0 | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.panel.reference_line` | `True` | True or False | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.panel.ref_line_color` | `'gray'` | a colour | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.panel.ref_line_style` | `'--'` | one of '-', '--', '-.', ':', 'solid', 'dashed', 'dashdot', 'dotted' | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.pull.band_1sigma_alpha` | `0.15` | a number from 0 to 1 | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.pull.band_2sigma_alpha` | `0.08` | a number from 0 to 1 | ratio plot; difference and ratio plots are not drawn on a page |
| `normalize.pull.highlight_threshold` | `3.0` | a number | ratio plot; difference and ratio plots are not drawn on a page |
| `summary_fit.data_format` | `'dict'` | one of 'dict', 'pandas' | fit summary; fit summaries are not drawn on a page |
| `summary_fit.title.font_size_max` | `12` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.title.font_size_min` | `8` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.table.figsize_per_row` | `0.35` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.table.figsize_per_col` | `1.2` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.table.font_size_max` | `10` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.figure.subplot_width` | `4.0` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.figure.subplot_height` | `3.0` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.figure.annotate_fontsize` | `8` | a number >= 0 | fit summary; fit summaries are not drawn on a page |
| `summary_fit.figure.annotate_offset` | `(5, 5)` | two numbers | fit summary; fit summaries are not drawn on a page |
| `summary_fit.figure.legend_fontsize` | `8` | a number >= 1 (points) | fit summary; fit summaries are not drawn on a page |

### No meaning: accepted; it has no meaning on a page (6)

| Name | Default | Allowed values | Meaning |
|---|---|---|---|
| `figure.figsize` | `(8, 6)` | two numbers > 0 | size in inches; the size of a page follows the window |
| `figure.dpi` | `100` | a number > 0 | resolution; the browser decides it |
| `figure.margin_fraction` | `0.035` | a number from 0 to 0.2 | margin around everything; the page has facet.figure_margins |
| `channels.cycles.color_count` | `10` | a whole number >= 1 | largest number of colours; a page draws more groups with 20 colours |
| `channels.cycles.facet_max` | `16` | a whole number >= 1 | largest number of plots; the page has page.max_cells |
| `channels.overflow` | `'error'` | one of 'error', 'warn' | too many curves; a page repeats the colours or refuses the figure by its own rule |

### No effect: accepted; it has no effect in dfdraw either (18)

| Name | Default | Allowed values | Meaning |
|---|---|---|---|
| `profile2d.cmap` | `'viridis'` | any value | colours of a 2D profile; dfdraw does not use it either |
| `profile2d.colorbar` | `True` | any value | colour bar of a 2D profile; dfdraw does not use it either |
| `profile2d.min_entries` | `0` | any value | minimum entries of a 2D profile; dfdraw does not use it either |
| `colors.categorical_palette` | `'tab20'` | any value | colours; dfdraw uses colors.palette |
| `stats.robust` | `False` | any value | statistics box; dfdraw does not use it either |
| `legend.outside` | `False` | any value | legend; dfdraw does not use it either |
| `groupby.mode` | `'overlay'` | any value | groups; dfdraw does not use it either |
| `groupby.top_k` | `None` | any value | groups; dfdraw does not use it either |
| `groupby.other_label` | `'Other'` | any value | groups; dfdraw does not use it either |
| `channels.default.group_by` | `None` | any value | groups; dfdraw does not use it either |
| `channels.legend.factored` | `True` | any value | legend; dfdraw does not use it either |
| `channels.legend.facet_position` | `'upper right'` | any value | legend; dfdraw does not use it either |
| `channels.label.selection_truncate` | `25` | any value | names of selections; dfdraw does not use it either |
| `channels.label.weights_truncate` | `25` | any value | names of weights; dfdraw does not use it either |
| `summary_fit.title_overflow` | `'shrink'` | any value | fit summary; dfdraw does not use it either |
| `summary_fit.table.font_size_min` | `7` | any value | fit summary; dfdraw does not use it either |
| `summary_fit.table.row_color_alpha` | `0.3` | any value | fit summary; dfdraw does not use it either |
| `summary_fit.figure.errorbar_capsize` | `2.5` | any value | fit summary; dfdraw does not use it either |

## 3. Old names that stay valid

| Old name | New name |
|---|---|
| `fit.text_fontsize_default` | `fit.fontsize` |
| `fit.text_fontsize_facet` | `fit.facet_fontsize` |
| `fit.box_max_height_fraction` | `fit.max_height_fraction` |
| `fit.box_overflow` | `fit.overflow` |
| `legend.facet_figure_fontsize` | `legend.facet_fontsize` |
| `grid.max_cells` | `page.max_cells` |
| `grid.max_lines` | `page.max_lines` |
| `colors.many_groups` | `page.many_groups` |
