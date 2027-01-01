"""PHASE_5_7, delivery 1: all names of the style of a page, one row for each, and how a style is given in Python.

In plain words.
- A style is a dictionary of names and values, with dfdraw's names and defaults: {"profile.markersize": 8}. It is given for a
  figure (its option "style") or for the page (bokehDrawSA.fromArray(..., style=...)). Instead of the dictionary: the path of a file
  of dfdraw's save_style, or the name of one of dfdraw's ready styles ("publication", "presentation", "minimal", "default").
- SETTINGS is the one table: name, default, allowed values, what the page does with it, meaning. The document
  doc/RootInteractive_STYLE_SETTINGS.md is written from it:
      python3 -m RootInteractive.InteractiveDrawing.bokeh.styleSettings
- Every name of dfdraw is accepted, so that a complete file of dfdraw can be used. A name that does not exist and a wrong value are
  refused by name, for every kind of figure. A name without an effect on the page is reported in one line, if its value was changed.
- The order, a later one wins: the defaults; the style of the page; the style given once for a list of figures; the style of the
  figure; the function parameters of the figure.
dfdraw is not needed here; test_styleSettings.py compares the names, the defaults and the allowed values with an installed dfdraw.
Author: Claude10.RI, 2026-12-30."""
import copy
import difflib
import json
import logging
import math
import numbers
import os
import re

# ---------------------------------------------------------------- the allowed values: (text of the message, test)


def _isNumber(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _isCount(v, least):
    return _isNumber(v) and float(v).is_integer() and v >= least


def _orNone(kind):
    test = lambda v: v is None or kind[1](v)
    test.limits = getattr(kind[1], "limits", None)
    return kind[0] + " or None", test


def _within(low, high, above, whole, test):
    """The test with its limits, so that the browser can check a saved style by the same rule (limitsOf)."""
    test.limits = [None if math.isinf(low) else low, None if math.isinf(high) else high, above, whole]
    return test


def number(low=-math.inf, high=math.inf, above=False):
    text = "a number" if low == -math.inf else f"a number {'>' if above else '>='} {low}" if high == math.inf else \
        f"a number {'above' if above else 'from'} {low}{', up' if above else ''} to {high}"
    return text, _within(low, high, above, False, lambda v: _isNumber(v) and (low < v if above else low <= v) and v <= high)


def count(least=1):
    return f"a whole number >= {least}", _within(least, math.inf, False, True, lambda v: _isCount(v, least))


def choice(*allowed):
    return "one of " + ", ".join(repr(a) for a in allowed), \
        lambda v: any(type(v) is type(a) and v == a for a in allowed)


def listOf(kind, what):
    return f"a non-empty list of {what}", lambda v: isinstance(v, (list, tuple)) and len(v) > 0 and all(kind(x) for x in v)


SIZE_NAMES = {"xx-small": .579, "x-small": .694, "small": .833, "medium": 1., "large": 1.2, "x-large": 1.44, "xx-large": 1.728,
              "smaller": .833, "larger": 1.2}                   # matplotlib's names, as parts of font.size
ANY = "any value", lambda v: True
SWITCH = "True or False", lambda v: isinstance(v, bool)
TEXT = "a text, not empty", lambda v: isinstance(v, str) and v != ""
POINTS = "a number >= 1 (points)", number(1)[1]
SIZE = "a number > 0 (points) or a size name such as 'large'", _within(
    0, math.inf, True, False, lambda v: _isNumber(v) and v > 0 or isinstance(v, str) and v.lower() in SIZE_NAMES)
PIXELS = "a number >= 10 (px)", number(10)[1]
PART = number(0, 1)
PAIR = "two numbers", lambda v: isinstance(v, (list, tuple)) and len(v) == 2 and all(_isNumber(x) for x in v)
SHARE = choice(True, False, "all", "none", "row", "col")
LABEL = "True, False or a text", lambda v: isinstance(v, (bool, str))
LINE_CODES = ("-", "--", "-.", ":", "solid", "dashed", "dashdot", "dotted")
LINE = choice(*LINE_CODES)
MARKER_CODES = ("o", "s", "^", "v", "<", ">", "D", "h", "P", "X", "p")


def _isMarker(v):
    from bokeh.core.enums import MarkerType
    return isinstance(v, str) and (v in MARKER_CODES or v in MarkerType)


MARKER = f"a marker code ({' '.join(MARKER_CODES)}) or a marker name of Bokeh", _isMarker


def _isPart(v):
    return isinstance(v, str) and re.fullmatch(r"0(\.\d*)?|\.\d+|1(\.0*)?", v) is not None


TAB_COLORS = dict(zip(("blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan"),
                      ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")))
LETTER_COLORS = {"b": "#0000ff", "g": "#008000", "r": "#ff0000", "c": "#00bfbf", "m": "#bf00bf", "y": "#bfbf00", "k": "#000000",
                 "w": "#ffffff"}


def cssColor(v):
    """A colour as matplotlib writes it (a name, "tab:blue", "C0", "k", "0.5", "#1f77b4", (r, g, b) with 0 to 1) as a colour of the
    browser; "none" becomes None, no colour. Anything else: ValueError."""
    from bokeh.colors import named
    if isinstance(v, (list, tuple)) and len(v) in (3, 4) and all(_isNumber(x) and 0 <= x <= 1 for x in v):
        return "#" + "".join(f"{round(255 * x):02x}" for x in v)
    if isinstance(v, str):
        low = v.lower()
        if low in ("none", "transparent"):
            return None
        if v in LETTER_COLORS:
            return LETTER_COLORS[v]
        if re.fullmatch(r"#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})", low):
            return low
        if re.fullmatch(r"C\d+", v):
            return list(TAB_COLORS.values())[int(v[1:]) % 10]
        if low.startswith("tab:") and low[4:].replace("grey", "gray") in TAB_COLORS:
            return TAB_COLORS[low[4:].replace("grey", "gray")]
        if _isPart(v):
            return "#" + f"{round(255 * float(v)):02x}" * 3
        if hasattr(named, low) and re.fullmatch(r"[a-z]+", low):
            return low
    raise ValueError(f"{v!r} is not a colour")


def _isColor(v):
    try:
        cssColor(v)
        return True
    except ValueError:
        return False


COLOR = "a colour", _isColor
PALETTE_TEXT = "the name of a palette, such as 'tab10' or 'Dark2', or a list of colours"


def _isPalette(v):
    if isinstance(v, str):
        return paletteOf(v) is not None
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(c, str) and _isColor(c) for c in v)


# matplotlib's palettes of single colours -> Bokeh's palettes with the same colours
_LISTS = {"tab10": ("Category10", 10), "tab20": ("Category20", 20), "tab20b": ("Category20b", 20), "tab20c": ("Category20c", 20),
          "Set1": ("Set1", 9), "Set2": ("Set2", 8), "Set3": ("Set3", 12), "Paired": ("Paired", 12), "Accent": ("Accent", 8),
          "Dark2": ("Dark2", 8), "Pastel1": ("Pastel1", 9), "Pastel2": ("Pastel2", 8)}
_SCALES = {"viridis": "Viridis256", "plasma": "Plasma256", "magma": "Magma256", "inferno": "Inferno256", "cividis": "Cividis256",
           "turbo": "Turbo256"}


def paletteOf(name, n=10):
    """The colours of one of matplotlib's palettes by its name: all colours of a list of single colours; n colours at equal
    distances of a colour scale (dfdraw takes the first ten of its 256 colours there, which look the same). None: no such palette."""
    from bokeh import palettes
    if name in _LISTS:
        family, most = _LISTS[name]
        return list(palettes.all_palettes[family][most])
    back = name.endswith("_r")
    scale = _SCALES.get(name[:-2] if back else name)
    if scale is None:
        return None
    colors = list(getattr(palettes, scale))[::-1 if back else 1]
    return [colors[round(i * 255 / max(1, n - 1))] for i in range(max(1, n))]


def _isBins(v):
    edges = isinstance(v, (list, tuple)) and len(v) >= 2 and all(_isNumber(x) for x in v) and all(a <= b for a, b in zip(v, v[1:])) \
        and v[-1] > v[0]
    pair = isinstance(v, (list, tuple)) and len(v) == 2 and all(_isCount(x, 1) and isinstance(x, numbers.Integral) or _isBins(x) and isinstance(
        x, (list, tuple)) for x in v)
    return v is None or isinstance(v, numbers.Integral) and _isCount(v, 1) or edges or pair or \
        isinstance(v, str) and v in ("auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt")


def _isSteps(v):
    return isinstance(v, (list, tuple)) and all(isinstance(s, str) and s in ("wrap", "shrink", "shorten") for s in v) and \
        len(set(v)) == len(v) and "shorten" not in list(v)[:-1]


LEGEND_LOCS = ("best", "upper right", "upper left", "lower left", "lower right", "right", "center left", "center right", "lower center",
               "upper center", "center")
LOOKS = choice(None, "color", "marker", "linestyle")
STATS_FIELDS = ("n", "mean", "std", "median", "mad", "min", "max", "mean_x", "mean_y", "std_x", "std_y", "corr", "median_y", "mad_y")
CORNERS = choice("upper right", "upper left", "lower right", "lower left")
FIT_PLACES = choice("upper left", "upper center", "upper right", "center left", "center", "center right", "lower left", "lower center",
                    "lower right", "above")
ORDER = "an order of 'color', 'linestyle', 'marker'", \
    lambda v: isinstance(v, (list, tuple)) and sorted(map(str, v)) == ["color", "linestyle", "marker"]
MARGINS = "None or [left, right, top, bottom], numbers from 0 to 1 with left < right and bottom < top", \
    lambda v: v is None or isinstance(v, (list, tuple)) and len(v) == 4 and all(_isNumber(x) and 0 <= x <= 1 for x in v) and \
    v[0] < v[1] and v[3] < v[2]

# ---------------------------------------------------------------- what the page does with a name
USED = "used"                    # it changes the grid of facets and groups
LATER = "later"                  # the value is kept; the page uses it with a later step of PHASE_5_7
START = "start value"            # not a look: it belongs to another part of the page
NOT_DRAWN = "not drawn"          # dfdraw draws with it what a page does not have
NO_MEANING = "no meaning"        # on a page
NOWHERE = "no effect"            # in dfdraw neither
STATES = {USED: "changes the grid of facets and groups", LATER: "accepted; it works with a later step of PHASE_5_7",
          START: "accepted; not a look, it is given in another place", NOT_DRAWN: "accepted; a page does not draw this",
          NO_MEANING: "accepted; it has no meaning on a page", NOWHERE: "accepted; it has no effect in dfdraw either"}
_FIT, _SUM = "fit numbers and fit lines are not drawn on a page", "fit summaries are not drawn on a page"
_NORM, _P2D = "difference and ratio plots are not drawn on a page", "dfdraw does not use it either"
_OLD = "dfdraw does not use it either"
_CHAN = "what shows which variable is decided by the figure's options"

# name, default, allowed values, state, meaning (and, after "; ", the reason that is reported)
DFDRAW = [
    ("figure.figsize", (8, 6), ("two numbers > 0", lambda v: PAIR[1](v) and min(v) > 0), NO_MEANING, "size in inches; the size of a page follows the window"),
    ("figure.dpi", 100, number(0, above=True), NO_MEANING, "resolution; the browser decides it"),
    ("figure.facecolor", "white", COLOR, USED, "background"),
    ("figure.margin_fraction", .035, number(0, .2), NO_MEANING, "margin around everything; the page has facet.figure_margins"),
    ("font.size", 12, number(0, above=True), USED, "font of texts without an own setting; the common names of the axes have 1.2 of it, as in dfdraw"),
    ("axes.titlesize", 14, SIZE, USED, "font of the titles and of the headings of the plots"),
    ("axes.labelsize", 12, SIZE, USED, "font of the names of the axes of a single plot"),
    ("xtick.labelsize", 10, SIZE, USED, "font of the numbers at the X axis"),
    ("ytick.labelsize", 10, SIZE, USED, "font of the numbers at the Y axis"),
    ("legend.fontsize", 10, SIZE, USED, "legend: normal font in a single plot"),
    ("axes.grid", True, SWITCH, USED, "grid lines"),
    ("grid.alpha", .3, PART, USED, "grid lines: opacity (0 is not visible)"),
    ("grid.linestyle", "--", choice(*LINE_CODES, "none", "None", "", " "), USED, "grid lines: line style"),
    ("scatter.alpha", .7, PART, LATER, "points: opacity (0 is not visible)"),
    ("scatter.edgecolors", "black", COLOR, LATER, "points: colour of the edges"),
    ("scatter.linewidths", .5, number(0), LATER, "points: width of the edges"),
    ("scatter.size", 50, number(0), LATER, "points: size, an area"),
    ("scatter.error_capsize", 2, number(0), LATER, "points: caps of the error bars"),
    ("scatter.error_elinewidth", 1., number(0), LATER, "points: width of the error bars"),
    ("scatter.error_ecolor", None, _orNone(COLOR), LATER, "points: colour of the error bars; None: as the points"),
    ("profile2d.cmap", "viridis", ANY, NOWHERE, "colours of a 2D profile; " + _P2D),
    ("profile2d.colorbar", True, ANY, NOWHERE, "colour bar of a 2D profile; " + _P2D),
    ("profile2d.min_entries", 0, ANY, NOWHERE, "minimum entries of a 2D profile; " + _P2D),
    ("hist.bins", 50, ("a whole number >= 1, edges, a pair of them, a rule such as 'auto', or None", _isBins), START,
     "number of bins; the bins are given with nbins of the histogram"),
    ("hist.alpha", .7, PART, USED, "histogram: opacity (0 is not visible)"),
    ("hist.histtype", "stepfilled", choice("stepfilled", "step", "bar"), USED, "histogram: kind"),
    ("hist.edgecolor", "black", COLOR, USED, "histogram: colour of the edges"),
    ("hist.linewidth", 1., number(0), USED, "histogram: width of the edges"),
    ("hist.error_capsize", 2, number(0), USED, "histogram: caps of the error bars"),
    ("hist.error_elinewidth", 1., number(0), USED, "histogram: width of the error bars"),
    ("profile.marker", "o", MARKER, USED, "profile without groups: marker"),
    ("profile.markersize", 6, number(0), USED, "profile: size of the markers"),
    ("profile.capsize", 3, number(0), USED, "profile: caps of the error bars"),
    ("autorange.strategy", "hybrid", choice("minmax", "hybrid", "percentile_99", "percentile_95", "robust_3mad", "robust_4mad"), START,
     "rule for the range; the ranges are given with range of the histogram"),
    ("autorange.k_robust", 4., number(0, above=True), START, "rule for the range; the ranges are given with range of the histogram"),
    ("autorange.k_outlier", 1.5, number(0), START, "rule for the range; the ranges are given with range of the histogram"),
    ("autorange.percentile", (1., 99.), ("two numbers with 0 <= low < high <= 100", lambda v: PAIR[1](v) and 0 <= v[0] < v[1] <= 100), START,
     "rule for the range; the ranges are given with range of the histogram"),
    ("quantile.band.alpha", .25, PART, USED, "band of quantiles: opacity (0 is not visible)"),
    ("quantile.band.alpha_grouped", .15, PART, USED, "band of quantiles with groups: opacity (0 is not visible)"),
    ("quantile.band.hatch", None, _orNone(TEXT), LATER, "band of quantiles: hatching"),
    ("quantile.error_bars.capsize", 3., number(0), USED, "quantiles as error bars: caps"),
    ("quantile.central_default", "mean", choice("mean", "median", "both", "none"), START, "central line; it is given as the Y column"),
    ("auto_title", False, ("True, False, 'all', or some of expr, group, weights, sel, joined with +", lambda v: isinstance(v, bool) or isinstance(
        v, str) and (v == "all" or all(p in ("expr", "group", "weights", "sel") for p in v.split("+")))), LATER,
     "automatic title; here the texts are given with title and selection"),
    ("auto_title.fontsize", 10, POINTS, USED, "title: normal font in a single plot"),
    ("auto_title.min_fontsize", 6, POINTS, USED, "title: smallest font"),
    ("auto_title.max_rows", 2, _orNone(count(1)), USED, "title: largest number of lines"),
    ("auto_title.max_chars", 300, _orNone(count(20)), USED, "title: longest text"),
    ("auto_title.sel_fontsize", 8, POINTS, USED, "selection: normal font in a single plot"),
    ("auto_title.sel_min_fontsize", 6, POINTS, USED, "selection: smallest font"),
    ("auto_title.sel_max_rows", 2, _orNone(count(1)), USED, "selection: largest number of lines"),
    ("auto_title.sel_max_chars", 300, _orNone(count(20)), USED, "selection: longest text"),
    ("auto_title.facet_fontsize", None, _orNone(POINTS), USED, "title and selection over facets: normal font; None: as axes.titlesize"),
    ("facet.label_format", "auto", ("'auto', None or a format such as '.1f'", lambda v: v is None or isinstance(v, str)), USED,
     "numbers in the headings of the plots"),
    ("facet.names", "axis", choice("axis", "heading"), USED, "place of the names of two facet variables"),
    ("facet.row_position", "right", choice("right", "left"), USED, "place of the names of the rows"),
    ("facet.row_orientation", "vertical", choice("vertical", "horizontal"), USED, "direction of the names of the rows"),
    ("facet.sharex", True, SHARE, USED, "common X range of the plots"),
    ("facet.sharey", True, SHARE, USED, "common Y range of the plots"),
    ("facet.shared_xlabel", True, LABEL, USED, "one name of the X axis for the grid"),
    ("facet.shared_ylabel", True, LABEL, USED, "one name of the Y axis for the grid"),
    ("text_fit.strategy", ("wrap", "shrink"), ("a list of 'wrap', 'shrink', 'shorten', each at most once, 'shorten' as the last", _isSteps), LATER,
     "long texts of the plots: steps, in this order"),
    ("text_fit.min_fontsize", 7., number(0, above=True), USED, "headings and names of the axes that are too long: smallest font"),
    ("text_fit.max_lines", 3, count(1), LATER, "long texts of the plots: largest number of lines"),
    ("text_fit.break_chars", "/*+-, ", TEXT, LATER, "long texts of the plots: where a line may break"),
    ("text_fit.min_fragment_chars", 3, count(1), LATER, "long texts of the plots: smallest piece"),
    ("colors.palette", "tab10", (PALETTE_TEXT, _isPalette), USED, "colours of the curves"),
    ("colors.shades", True, SWITCH, USED, "shades of the group's colour for several selections or weights"),
    ("colors.shades_max", 4, count(2), USED, "shades: with more curves there are none"),
    ("colors.shades_lightest", .5, number(0, .8), USED, "shades: part of white in the lightest one"),
    ("colors.categorical_palette", "tab20", ANY, NOWHERE, "colours; dfdraw uses colors.palette"),
    ("markers.cycle", ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"], listOf(_isMarker, "marker codes"), USED, "markers of the groups"),
    ("stats.show", False, SWITCH, USED, "statistics box"),
    ("stats.position", "upper right", CORNERS, USED, "statistics box: place"),
    ("stats.fields", ["n", "mean", "std"], listOf(lambda v: v in STATS_FIELDS, "names of " + ", ".join(STATS_FIELDS)), USED,
     "statistics box: numbers; of a profile, mean, std, median, mad, min and max are those of Y"),
    ("stats.fontsize", 10, number(0, above=True), USED, "statistics box: font"),
    ("stats.alpha", .8, PART, USED, "statistics box: opacity (0 is not visible)"),
    ("stats.boxstyle", "round", TEXT, LATER, "statistics box: form; it has round corners"),
    ("stats.robust", False, ANY, NOWHERE, "statistics box; " + _OLD),
    ("fit.linewidth", 1.5, number(0), NOT_DRAWN, "fit; " + _FIT),
    ("fit.linestyle_cycle", ["-", "--", "-.", ":"], listOf(LINE[1], "line styles"), NOT_DRAWN, "fit; " + _FIT),
    ("fit.format", "short", choice("short", "compact", "multiline", "auto"), NOT_DRAWN, "fit; " + _FIT),
    ("fit.fontsize", 7, POINTS, NOT_DRAWN, "fit; " + _FIT),
    ("fit.facet_fontsize", 7, POINTS, NOT_DRAWN, "fit; " + _FIT),
    ("fit.min_fontsize", 2, POINTS, NOT_DRAWN, "fit; " + _FIT),
    ("fit.max_rows", 10, _orNone(count(1)), NOT_DRAWN, "fit; " + _FIT),
    ("fit.max_height_fraction", .5, number(0, 1, above=True), NOT_DRAWN, "fit; " + _FIT),
    ("fit.overflow", "note", choice("note", "keep", "off"), NOT_DRAWN, "fit; " + _FIT),
    ("fit.value_format", ".2g", TEXT, NOT_DRAWN, "fit; " + _FIT),
    ("fit.error_format", ".1g", TEXT, NOT_DRAWN, "fit; " + _FIT),
    ("fit.precision_mode", None, choice(None, "physics", "uniform"), NOT_DRAWN, "fit; " + _FIT),
    ("fit.text_padding", .4, number(0), NOT_DRAWN, "fit; " + _FIT),
    ("fit.position", "upper left", FIT_PLACES, NOT_DRAWN, "fit; " + _FIT),
    ("fit.outline_color", "white", COLOR, NOT_DRAWN, "fit; " + _FIT),
    ("fit.outline_width", 1., _orNone(number(0)), NOT_DRAWN, "fit; " + _FIT),
    ("legend.outside", False, ANY, NOWHERE, "legend; " + _OLD),
    ("legend.loc", "best", ("a place such as 'upper right', a number from 0 to 10, or a pair of numbers", lambda v: isinstance(v, str) and (
        v in LEGEND_LOCS or v.startswith("outside ")) or _isCount(v, 0) and v <= 10 or PAIR[1](v)), USED, "legend inside a plot: place"),
    ("legend.ncol", 1, count(1), USED, "legend inside a plot: smallest number of columns"),
    ("legend.frameon", True, SWITCH, USED, "legend inside a plot: frame"),
    ("legend.figure_title_gap_pt", 6., number(0), USED, "gap between title and legend"),
    ("legend.position", "above", choice("above", "inside"), USED, "legend: above the plots or inside them; the option legend of the figure wins"),
    ("legend.facet_fontsize", 9, POINTS, USED, "legend: normal font with facets"),
    ("legend.title_fontsize", None, _orNone(POINTS), USED, "legend: font of the heading; None: as the entries"),
    ("legend.min_fontsize", 6, POINTS, USED, "legend: smallest font"),
    ("legend.max_rows", 3, _orNone(count(1)), USED, "legend above: largest number of rows"),
    ("legend.inside_max_rows", 10, _orNone(count(1)), USED, "legend inside a plot: largest number of rows"),
    ("legend.max_height_fraction", .5, _orNone(number(0, 1, above=True)), USED, "legend inside a plot: largest part of its height"),
    ("legend.min_plot_fraction", .55, number(0, .9), USED, "smallest part of the plots in the height of the grid; 0: off"),
    ("groupby.mode", "overlay", ANY, NOWHERE, "groups; " + _OLD),
    ("groupby.top_k", None, ANY, NOWHERE, "groups; " + _OLD),
    ("groupby.other_label", "Other", ANY, NOWHERE, "groups; " + _OLD),
    ("sample.max_points", None, _orNone(count(1)), START, "largest number of rows; choose the rows before the table is given to the page"),
    ("sample.random_state", 42, _orNone(count(0)), START, "choice of rows; choose the rows before the table is given to the page"),
    ("channels.priority.categorical", ["color", "linestyle", "marker"], ORDER, START, "order of colour, line and marker; " + _CHAN),
    ("channels.priority.ordinal", ["linestyle", "marker", "color"], ORDER, START, "order of colour, line and marker; " + _CHAN),
    ("channels.cycles.linestyle", ["-", "--", "-.", ":"], listOf(LINE[1], "line styles"), USED, "line styles of several curves"),
    ("channels.cycles.marker", ["o", "s", "^", "D", "v", "<", ">", "p"], listOf(_isMarker, "marker codes"), USED, "markers of several curves"),
    ("channels.cycles.color_count", 10, count(1), NO_MEANING, "largest number of colours; a page draws more groups with 20 colours"),
    ("channels.cycles.facet_max", 16, count(1), NO_MEANING, "largest number of plots; the page has page.max_cells"),
    ("channels.default.vector", None, choice(None, "color", "marker", "linestyle", "marker+linestyle"), USED, "what tells several Y apart"),
    ("channels.default.group_by", None, ANY, NOWHERE, "groups; " + _OLD),
    ("channels.default.quantiles", None, LOOKS, LATER, "what tells quantile lines apart"),
    ("channels.default.selection_delta", None, LOOKS, START, "what tells several selections apart; the figure has the option vector_style"),
    ("channels.default.weights_delta", None, LOOKS, START, "what tells several weights apart; the figure has the option vector_style"),
    ("channels.overflow", "error", choice("error", "warn"), NO_MEANING, "too many curves; a page repeats the colours or refuses the figure by its own rule"),
    ("channels.legend.factored", True, ANY, NOWHERE, "legend; " + _OLD),
    ("channels.legend.facet_position", "upper right", ANY, NOWHERE, "legend; " + _OLD),
    ("channels.label.selection_truncate", 25, ANY, NOWHERE, "names of selections; " + _OLD),
    ("channels.label.weights_truncate", 25, ANY, NOWHERE, "names of weights; " + _OLD),
    ("channels.label.delta_separator", " | ", TEXT, LATER, "text between the names of Y, selection and weight"),
    ("normalize.panel.height_ratio", [3, 1], PAIR, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.panel.hspace", .05, number(0), NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.panel.reference_line", True, SWITCH, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.panel.ref_line_color", "gray", COLOR, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.panel.ref_line_style", "--", LINE, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.pull.band_1sigma_alpha", .15, PART, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.pull.band_2sigma_alpha", .08, PART, NOT_DRAWN, "ratio plot; " + _NORM),
    ("normalize.pull.highlight_threshold", 3., number(), NOT_DRAWN, "ratio plot; " + _NORM),
    ("summary_fit.data_format", "dict", choice("dict", "pandas"), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.title_overflow", "shrink", ANY, NOWHERE, "fit summary; " + _OLD),
    ("summary_fit.title.font_size_max", 12, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.title.font_size_min", 8, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.table.figsize_per_row", .35, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.table.figsize_per_col", 1.2, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.table.font_size_max", 10, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.table.font_size_min", 7, ANY, NOWHERE, "fit summary; " + _OLD),
    ("summary_fit.table.row_color_alpha", .3, ANY, NOWHERE, "fit summary; " + _OLD),
    ("summary_fit.figure.subplot_width", 4., number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.figure.subplot_height", 3., number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.figure.errorbar_capsize", 2.5, ANY, NOWHERE, "fit summary; " + _OLD),
    ("summary_fit.figure.annotate_fontsize", 8, number(0), NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.figure.annotate_offset", (5, 5), PAIR, NOT_DRAWN, "fit summary; " + _SUM),
    ("summary_fit.figure.legend_fontsize", 8, POINTS, NOT_DRAWN, "fit summary; " + _SUM),
]
# RootInteractive's own names. lines.linewidth has matplotlib's name and default: dfdraw draws with it and has no name for it
OWN = [
    ("lines.linewidth", 1.5, number(0), USED, "width of the lines and error bars of a profile"),
    ("profile.error_bars", True, SWITCH, USED, "error bars of a profile: shown or hidden"),
    ("quantile.mode", "discrete", choice("auto", "band", "nested_band", "discrete", "error_bars"), USED,
     "form of the quantiles: lines (discrete), areas (band, nested_band), bars, or dfdraw's choice from the levels (auto)"),
    ("facet.subplot_spacing", None, ("None or [between columns, between rows], two numbers >= 0", lambda v: v is None or PAIR[1](v) and min(v) >= 0),
     USED, "space between the plots, as parts of a plot; None: only the room that the texts need"),
    ("facet.figure_margins", None, MARGINS, USED, "place of the plots, as parts of the grid; None: only the room that the texts need"),
    ("page.scroll", "auto", choice("auto", "never"), USED, "page_layout: whether a tab of figures scrolls as the last resort"),
    ("page.min_plot_height", 40, PIXELS, USED, "page_layout: smallest height of a plot"),
    ("page.max_plot_height", 333, PIXELS, USED, "page_layout: largest height of a plot"),
    ("page.min_fontsize", 8, number(1), USED, "smallest font of numbers, headings and names of the axes in plots lower than 200 px"),
    ("page.max_cells", 100, count(1), USED, "largest number of plots in one grid"),
    ("page.max_lines", None, _orNone(count(1)), USED, "largest number of curves in one grid, over all its plots; None: no limit"),
    ("page.many_groups", None, choice(None, "tab20", "repeat"), USED,
     "more than 10 groups with tab10: 20 colours, or 10 colours repeated; None: 20 colours in the grids of today's kind"),
    ("page.no_data.text", "(no data)", ("a text", lambda v: isinstance(v, str)), USED, "text in an empty plot"),
    ("page.no_data.fontsize", 11, number(0, above=True), USED, "text in an empty plot: font"),
    ("page.no_data.color", "gray", COLOR, USED, "text in an empty plot: colour"),
]
# an old name and the new name of the same setting: dfdraw's, and RootInteractive's of PHASE_5_6
OLD_NAMES = {"fit.text_fontsize_default": "fit.fontsize", "fit.text_fontsize_facet": "fit.facet_fontsize",
             "fit.box_max_height_fraction": "fit.max_height_fraction", "fit.box_overflow": "fit.overflow",
             "legend.facet_figure_fontsize": "legend.facet_fontsize",
             "grid.max_cells": "page.max_cells", "grid.max_lines": "page.max_lines", "colors.many_groups": "page.many_groups"}
SETTINGS = {name: {"default": default, "allowed": allowed[0], "test": allowed[1], "state": state, "meaning": meaning.split("; ")[0],
                   "why": meaning.split("; ")[-1], "text": meaning, "own": own}
            for own, rows in ((False, DFDRAW), (True, OWN)) for name, default, allowed, state, meaning in rows}
DFDRAW_NAMES = tuple(n for n, s in SETTINGS.items() if not s["own"]) + tuple(
    o for o, n in OLD_NAMES.items() if not SETTINGS[n]["own"])
# dfdraw's names for the calculation of the table of an ND source (its PHASE_13_82, 2027-01-01). They change no plot, so a page accepts
# and leaves out every name that begins so: a complete style file stays valid while dfdraw adds more of them
ND_TABLE = "nd."
# dfdraw's ready styles (PREDEFINED_STYLES of its style.py); each one starts from the defaults
READY_STYLES = {
    "default": {},
    "publication": {"figure.figsize": (6, 4.5), "figure.dpi": 150, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                    "axes.grid": False, "scatter.size": 30, "scatter.alpha": .8, "hist.histtype": "step", "hist.linewidth": 1.5,
                    "legend.frameon": False, "stats.show": False},
    "presentation": {"figure.figsize": (10, 7), "figure.dpi": 100, "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "scatter.size": 80, "scatter.linewidths": 1.,
                     "axes.grid": True, "grid.alpha": .4},
    "minimal": {"axes.grid": False, "legend.frameon": False, "scatter.edgecolors": "none", "hist.edgecolor": "none"},
}


def newName(name):
    return OLD_NAMES.get(name, name)


def _plain(v):
    return [_plain(x) for x in v] if isinstance(v, (list, tuple)) else v


def isDefault(name, value):
    """Whether a value is the default of its name (a list of a file and a tuple in Python are the same)."""
    default = _plain(SETTINGS[newName(name)]["default"])
    return _plain(value) == default and isinstance(value, bool) == isinstance(default, bool)


def limitsOf(name):
    """The limits of a setting that is a number: [smallest, largest, whether the smallest itself is refused, whether only whole
    numbers]; None: no limit; None for a setting of another kind."""
    return getattr(SETTINGS[newName(name)]["test"], "limits", None)


def checkValue(name, value):
    """Refuses a wrong value by name and returns it."""
    s = SETTINGS[newName(name)]
    try:
        good = s["test"](value)
    except (TypeError, ValueError, OverflowError):
        good = False
    if not good:
        raise ValueError(f"style: {name} must be {s['allowed']}; got {value!r}")
    return value


def checkStyle(style):
    """A style as a dictionary or None, checked: returns a copy with the new names. An unknown name, a wrong value, and two values of
    one setting under its old and its new name are refused by name; of the two the one that is not the default counts, as in dfdraw.
    The names of dfdraw's ND table (ND_TABLE) are left out; outside of a complete style one line says it."""
    if style is None:
        return {}
    if not isinstance(style, dict):
        raise TypeError(f"style: a dictionary of style keys, not {type(style).__name__}")
    table = [k for k in style if isinstance(k, str) and k.startswith(ND_TABLE)]
    if table:
        style = {k: v for k, v in style.items() if k not in table}
        if not isComplete(style):
            logging.warning(f"style: without an effect are {', '.join(sorted(table))}: they belong to the ND table of dfdraw, not to a page")
    unknown = sorted(str(k) for k in style if not isinstance(k, str) or newName(k) not in SETTINGS)
    if unknown:
        near = [difflib.get_close_matches(u, [*SETTINGS, *OLD_NAMES], 1) for u in unknown[:5]]
        near = sorted({n[0] for n in near if n})
        raise ValueError(f"style: unknown keys {unknown}" + (f"; did you mean {near}?" if near else "") +
                         " All names are in doc/RootInteractive_STYLE_SETTINGS.md")
    out = {}
    for name, value in style.items():
        checkValue(name, value)
        new = newName(name)
        if new in out and _plain(out[new]) != _plain(value):
            if isDefault(new, value):
                continue
            if not isDefault(new, out[new]):
                old = next(o for o, n in OLD_NAMES.items() if n == new)
                raise ValueError(f"style: {new} and its old name {old} have two values: {style[new]!r}, {style[old]!r}")
        out[new] = copy.deepcopy(value)
    return out


def isComplete(style):
    """Whether a style holds all names of dfdraw, as a file of save_style: then a default in it is not a choice of the user."""
    return all(newName(n) in style for n in DFDRAW_NAMES)


def readStyle(style):
    """A style as the user gives it, for a figure or for the page: None, a dictionary, the name of a ready style, or the path of a file
    of dfdraw's save_style. Returns the checked dictionary; the message for a wrong file names the file."""
    if not isinstance(style, (str, os.PathLike)):
        return checkStyle(style)
    if isinstance(style, str) and style in READY_STYLES:
        return copy.deepcopy(READY_STYLES[style])
    path = os.path.expanduser(os.fspath(style))
    if not os.path.isfile(path):
        raise ValueError(f"style {os.fspath(style)!r}: neither a ready style ({', '.join(READY_STYLES)}) nor a file "
                         f"({os.path.abspath(path)} does not exist)")
    try:
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        return checkStyle(content)
    except (ValueError, TypeError) as e:                         # a JSON error is a ValueError
        raise ValueError(f"style file {os.path.abspath(path)}: {e}") from e


def joinStyles(*styles):
    """The styles as one dictionary, a later one before an earlier one. dfdraw's default palette in a complete style is not a palette
    chosen by the user: more than 10 groups then have 20 colours as without a style."""
    out = {}
    for style in styles:
        out.update(style or {})
        if style and isComplete(style) and isDefault("colors.palette", style["colors.palette"]):
            out.pop("colors.palette")
    return out


def mixWithWhite(color, white):
    """A colour with this part of white (dfdraw's shades): 0 the colour itself, 1 white."""
    from bokeh.colors import named
    if not white:
        return color
    c = cssColor(color)
    if c is None:
        return color
    c = c if c.startswith("#") else getattr(named, c).to_hex()
    c = "#" + "".join(x * 2 for x in c[1:4]) if len(c) in (4, 5) else c[:7]
    return "#" + "".join(f"{round(v + (255 - v) * white):02x}" for v in (int(c[i:i + 2], 16) for i in (1, 3, 5)))


def fontPoints(value, font_size=12):
    """A font size in points: a number, or one of matplotlib's names, which are parts of font.size."""
    return value * 1. if not isinstance(value, str) else font_size * SIZE_NAMES[value.lower()]


# "page": one value for the whole page; the others belong to a figure, and the style of the page gives them to every figure
PAGE_FIT = ("page.scroll", "page.min_plot_height", "page.max_plot_height")          # of the page, not of a figure


class StyleReport:
    """The names of a page that were changed and have no effect: collected while the figures are made, told in one line."""

    def __init__(self, page=None):
        self.page, self.used, self.figures = dict(page or {}), set(), []

    def figure(self, name, own, used):
        """One figure: its own style, and the names that change it (none for the older kinds of figures)."""
        self.used |= set(used)
        idle = [k for k in own or {} if k not in used and not isDefault(k, own[k])]
        if idle:
            self.figures.append((name, idle, bool(used)))

    def text(self):
        """The line, or None."""
        def reasons(names, here):
            out = {}
            for n in names:
                s = SETTINGS[n]
                why = "only in the style of the page, with page_layout='window'" if n in PAGE_FIT else \
                    here if s["state"] == USED else s["why"] if s["state"] != LATER else "comes with a later step"
                out.setdefault(why, []).append(n)
            return "; ".join(f"{', '.join(sorted(v))} ({k})" for k, v in out.items())
        parts = []
        page = [k for k in self.page if k not in self.used and not isDefault(k, self.page[k])]
        if page:
            parts.append("the style of the page: " + reasons(page, "no figure of this page uses it"))
        for name, idle, grid in self.figures:
            parts.append(f"{name}: " + reasons(idle, "this figure does not use it" if grid else
                                               "only a grid of facets or groups uses a style today"))
        return "style: without an effect are, in " + " | ".join(parts) if parts else None

    def tell(self):
        text = self.text()
        if text:
            logging.warning(text)
        return text


# ---------------------------------------------------------------- the document
def document():
    """The text of doc/RootInteractive_STYLE_SETTINGS.md."""
    def owner(n):
        return "page" if n in PAGE_FIT else "figure"

    def cell(v):
        return f"`{v!r}`".replace("|", "\\|")
    head = """# The style of a page: all settings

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
| a ready style of dfdraw | """ + ", ".join(f'`"{n}"`' for n in READY_STYLES) + """ |

- **The order,** a later one wins: the defaults, the style of the page, the style of the figure, the parameters of the figure (`histtype`, `legend`, ...).
- **A complete style file of dfdraw is accepted.** A name that does not exist and a wrong value are refused, for every kind of figure.
- **The names `nd.`...** of dfdraw belong to the calculation of its ND table. They are accepted and left out, because they change no plot.
- **A name without an effect** on this page is told in one line, if its value was changed. Today only the grids of facets and groups use a style.
- The style changes the look only, never the rows, the bins or the numbers.
- **On the page:** the page option `style_controls=True` adds the control tab **Style**, see [the facet grid](READMEfacetGrid.md), chapter 4.

## 2. The settings

**Of:** a setting of a *figure* can be given for one figure; in the style of the page it is for all figures. A setting of the *page* is given in the style of
the page only. On the page, the tab **Style** changes the largest plot height for each tab of figures.
"""
    out = [head]
    for state, text in STATES.items():
        rows = [(n, s) for n, s in SETTINGS.items() if s["state"] == state]
        which = state in (USED, LATER)
        out.append(f"### {state[0].upper() + state[1:]}: {text} ({len(rows)})\n\n| Name |{' Of |' if which else ''} Default | Allowed values | Meaning |\n"
                   f"|---|{'---|' if which else ''}---|---|---|\n" + "\n".join(
            f"| `{n}`{' (own name of RootInteractive)' if s['own'] and n != 'lines.linewidth' else ''} |{f' {owner(n)} |' if which else ''} {cell(s['default'])} | "
            f"{s['allowed'].replace('|', chr(92) + '|')} | {s['text']} |" for n, s in rows) + "\n")
    out.append("## 3. Old names that stay valid\n\n| Old name | New name |\n|---|---|\n" + "\n".join(
        f"| `{o}` | `{n}` |" for o, n in OLD_NAMES.items()) + "\n")
    return "\n".join(out)


DOCUMENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "doc", "RootInteractive_STYLE_SETTINGS.md")

if __name__ == "__main__":
    with open(DOCUMENT, "w", encoding="utf-8") as file:
        file.write(document())
    print(DOCUMENT)
