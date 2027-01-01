"""PHASE_5_7, delivery 3: the control tab "Style" (proposal v0.3 of Claude20.RI, chapters 3 and 6, with the corrections 1 to 4 of its reviews).

In plain words. The page option style_controls=True adds the tab "Style" to the controls. It changes the look of the figures of the open
tab: every figure has its own style, beginning with the one from Python. No histogram is calculated again. The state of the tab is one
control named "styles"; it holds the choices of the tab "Statistics" too (StatisticsTab.py). On the page and in the log it holds only what differs from Python: {"name of the figure":
{"profile.markersize": 13}}. A snapshot saves all settings of all figures (the Architect's decision, proposal v0.3, chapter 2): it brings
the saved picture back, also when the style in Python is another one meanwhile. What a state does not have is as in Python.
- A saved style belongs to a figure by its name. So two figures with one name are refused.
- CONTROLS: the settings, their subtabs and their widgets; the names are dfdraw's or RootInteractive's own (styleSettings.py).
- figureStyle: what the page has to know of one grid to draw it again with another style. Everything that needs a rule (colours of a
  palette for so many groups, shades, markers) is calculated here once for each choice, so that the browser only looks it up."""
import copy

from bokeh.core.properties import Any, List, String
from bokeh.models import Column, Div, TabPanel

from RootInteractive.InteractiveDrawing.bokeh.LabelsTab import addLabelsTab
from RootInteractive.InteractiveDrawing.bokeh.StatisticsTab import STATISTICS, addStatisticsTab, checkStatistic
from RootInteractive.InteractiveDrawing.bokeh.styleSettings import SETTINGS, STATS_FIELDS, checkValue, limitsOf, mixWithWhite
from RootInteractive.InteractiveDrawing.bokeh.styleTable import (NOT_GIVEN, bokehMarker, fontPoints, groupColors, lineDash, paletteColors,
                                                                  styleValue)

TAB_TITLE = "Style"
CONTROL = "styles"                                                     # its name among the controls of the page
PALETTES = ("tab10", "tab20", "Set1", "Dark2", "Paired", "viridis", "turbo")
CYCLES = {"o s ^ D v": ["o", "s", "^", "D", "v"], "D v s ^ o": ["D", "v", "s", "^", "o"], "o": ["o"]}
YES_NO = [["shown", True], ["hidden", False]]


def _slider(text, low, high, step, size=False):
    """size: a size, so that figures with different ones are changed by a factor."""
    return {"kind": "slider", "text": text, "range": [low, high, step], "size": size}


def _menu(text, options):
    return {"kind": "menu", "text": text, "options": options}


CONTROLS = {
    "auto_title": _menu("title", YES_NO),
    "auto_title.facet_fontsize": _slider("title font, pt", 6, 30, 1, True),
    "legend.position": _menu("legend", [["above", "above"], ["inside", "inside"], ["hidden", "none"]]),
    "legend.loc": _menu("legend inside: place", [[p, p] for p in ("upper right", "upper left", "lower right", "lower left")]),
    "legend.facet_fontsize": _slider("legend font, pt", 5, 20, 1, True),
    "legend.title_fontsize": _slider("legend heading, pt", 5, 20, 1, True),
    "legend.ncol": _slider("legend inside: columns", 1, 6, 1),
    "legend.frameon": _menu("legend inside: frame", [["shown", True], ["none", False]]),
    "font.size": _slider("axis names, base font, pt", 5, 24, 1, True),
    "axes.labelsize": _slider("axis names of a plot, pt", 5, 24, 1, True),
    "axes.titlesize": _slider("plot headings, pt", 5, 24, 1, True),
    "xtick.labelsize": _slider("x numbers, pt", 5, 20, 1, True),
    "ytick.labelsize": _slider("y numbers, pt", 5, 20, 1, True),
    "page.min_fontsize": _slider("smallest font in small plots, pt", 4, 12, .5),
    "axes.grid": _menu("grid lines", YES_NO),
    "grid.alpha": _slider("grid lines: opacity", 0, 1, .05),
    "grid.linestyle": _menu("grid lines: style", [["dashed", "--"], ["solid", "-"], ["dotted", ":"]]),
    "colors.palette": _menu("colours", [[p, p] for p in PALETTES]),
    "profile.markersize": _slider("marker size, pt", 0, 20, .5, True),
    "lines.linewidth": _slider("line width, pt", 0, 6, .25, True),
    "markers.cycle": _menu("markers", [[k, v] for k, v in CYCLES.items()]),
    "profile.error_bars": _menu("error bars", YES_NO),
    "profile.capsize": _slider("error bars: cap, pt", 0, 12, .5, True),
    "hist.histtype": _menu("histogram", [["filled", "stepfilled"], ["line", "step"]]),
    "hist.alpha": _slider("histogram: opacity", 0, 1, .05),
    "hist.edgecolor": _menu("histogram: edges", [["black", "black"], ["grey", "gray"], ["none", "none"]]),
    "hist.linewidth": _slider("histogram: edge width, pt", 0, 5, .25, True),
    "stats.show": _menu("statistics box", YES_NO),
    "stats.fields": _menu("box: numbers", [["N, mean, spread", ["n", "mean", "std"]], ["N", ["n"]], ["N, median, MAD", ["n", "median", "mad"]],
                                           ["N, mean, spread, min, max", ["n", "mean", "std", "min", "max"]],
                                           ["X and Y, correlation", ["n", "mean_x", "mean_y", "std_x", "std_y", "corr"]]]) | {"names": list(STATS_FIELDS)},
    "stats.position": _menu("box: place", [[p, p] for p in ("upper right", "upper left", "lower right", "lower left")]),
    "stats.fontsize": _slider("box: font, pt", 5, 20, 1, True),
    "stats.alpha": _slider("box: opacity", 0, 1, .05),
    "quantile.mode": _menu("quantiles as", [["lines", "discrete"], ["areas", "band"], ["error bars", "error_bars"], ["automatic", "auto"]]),
    "quantile.band.alpha_grouped": _slider("areas with groups: opacity", 0, 1, .05),
    "quantile.band.alpha": _slider("areas: opacity", 0, 1, .05),
    "figure.facecolor": _menu("background", [["white", "white"], ["light grey", "#f4f4f4"], ["cream", "#fffbe6"]]),
    "page.max_plot_height": _slider("largest plot height, px", 100, 800, 10),
}
SUBTABS = {
    "Main": ["profile.markersize", "lines.linewidth", "colors.palette", "legend.position", "legend.facet_fontsize", "xtick.labelsize", "grid.alpha"],
    "Title": ["auto_title", "auto_title.facet_fontsize"],
    "Legend": ["legend.position", "legend.loc", "legend.facet_fontsize", "legend.title_fontsize", "legend.ncol", "legend.frameon"],
    "Axes": ["font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize", "ytick.labelsize", "page.min_fontsize"],
    "Grid lines": ["axes.grid", "grid.alpha", "grid.linestyle"],
    "Curves": ["colors.palette", "profile.markersize", "lines.linewidth", "markers.cycle", "profile.error_bars", "profile.capsize"],
    "Histogram": ["hist.histtype", "hist.alpha", "hist.edgecolor", "hist.linewidth"],
    "Quantiles": ["quantile.mode", "quantile.band.alpha_grouped", "quantile.band.alpha"],
    "Statistics box": ["stats.show", "stats.fields", "stats.position", "stats.fontsize", "stats.alpha"],
    "Layout": ["figure.facecolor", "page.max_plot_height"],
}


class StyleTab(Div):
    """The content of the tab "Style" and the program that draws the figures with their styles."""
    __implementation__ = "StyleTab.ts"

    value = String(default="{}", help="the state: for each figure the settings that differ from Python, as JSON")
    figures = List(Any, help="for each figure: name, tab, start, used, parts (see figureStyle)")
    controls = Any(default={}, help="CONTROLS, and STATISTICS of the tab Statistics")
    subtabs = Any(default={}, help="SUBTABS")
    tabs = Any(default=None, help="the tabs of the figures, or None")


def startStyle(style, legend, texts):
    """The values of all controls of a figure as Python gives them; `legend` and `texts`: what the figure's parameters say (_gridTexts)."""
    out = {name: copy.deepcopy(styleValue(name, NOT_GIVEN, style)) for name in CONTROLS}
    base = fontPoints(out["font.size"])
    for name in ("axes.labelsize", "axes.titlesize", "xtick.labelsize", "ytick.labelsize"):
        out[name] = fontPoints(out[name], base)
    out["auto_title"] = True                                           # its texts are given as title and selection
    out["auto_title.facet_fontsize"] = texts[0]["fontsize"]
    out["legend.position"] = {"shared": "above", "none": "none"}.get(legend["mode"], "inside")
    out["legend.loc"] = {"top_right": "upper right", "top_left": "upper left", "bottom_right": "lower right",
                         "bottom_left": "lower left"}.get(legend["location"], "upper right")
    out["legend.facet_fontsize"] = legend["fontsize"]
    out["legend.title_fontsize"] = legend["fontsize"] if legend["title_fontsize"] is None else legend["title_fontsize"]
    return out


def _option(name, value, options=None):
    """The menu of a setting with Python's value, if that is not among its options."""
    options = CONTROLS[name]["options"] if options is None else options
    known = [list(o[1]) if isinstance(o[1], (list, tuple)) else o[1] for o in options]
    value = list(value) if isinstance(value, tuple) else value
    return options if value in known else [["from Python" if isinstance(value, list) else str(value), value], *options]


def colorChoices(options, start, given, n_groups, many, whites, curve_colors):
    """For each palette of the menu the colour of each group and curve [group][curve], and the one of each legend entry: groups, then
    curves."""
    out = {}
    for label, palette in _option("colors.palette", start["colors.palette"], options):
        own = _same(palette, start["colors.palette"])
        groups = given if own else [c for c in groupColors(palette, n_groups, many)]
        twenty = n_groups > 10 and groups == paletteColors("tab20")
        curves = None if curve_colors is None else curve_colors if own else paletteColors(palette, len(curve_colors))
        colour = lambda k, v: groups[k % len(groups)] if curves is None else curves[v % len(curves)]
        out[label] = {"value": palette,
                      "drawn": [[mixWithWhite(colour(k, v), 0 if twenty else w) for v, w in enumerate(whites)] for k in range(n_groups)],
                      "groups": [groups[k % len(groups)] for k in range(n_groups)],
                      "curves": [curves[v % len(curves)] if curves is not None else mixWithWhite("black", 0 if twenty else w)
                                 for v, w in enumerate(whites)]}
    return out


def markerChoices(options, start, given, n_groups):
    """For each list of markers of the menu the marker of each group: [name of Bokeh, angle]."""
    out = {}
    for label, cycle in _option("markers.cycle", start["markers.cycle"], options):
        own = _same(cycle, start["markers.cycle"])
        markers = given if own else [bokehMarker(m) for m in cycle]
        out[label] = {"value": list(cycle), "groups": [list(markers[k % len(markers)]) for k in range(n_groups)]}
    return out


def _same(a, b):
    return list(a) == list(b)


def dashes(options, start):
    return {str(v): lineDash(v, .8) for _, v in _option("grid.linestyle", start["grid.linestyle"], options) if v in ("-", "--", "-.", ":", "solid", "dashed",
                                                                                                              "dashdot", "dotted")}


def controlsOf(figures):
    """CONTROLS with the values of Python: menus have them as an option, sliders reach them."""
    out = copy.deepcopy({**CONTROLS, **STATISTICS})
    for name, c in out.items():
        if c["kind"] in ("numbers", "number"):
            continue
        values = [f["start"][name] for f in figures if name in f["used"]]
        if c["kind"] == "menu":
            for v in values:
                known = [o[1] for o in c["options"]]
                v = list(v) if isinstance(v, tuple) else v
                if v not in known:                      # its own name, so that two lists of two figures are told apart
                    label = " ".join(str(x) for x in v[:7]) + (" ..." if len(v) > 7 else "") if isinstance(v, list) else str(v)
                    taken = [o[0] for o in c["options"]]
                    c["options"].insert(0, [label if label not in taken else f"{label} ({len(taken)})", v])
        else:
            low, high, step = c["range"]
            c["range"] = [min([low, *values]), max([high, *values]), step]
            c["limits"], c["allowed"] = limitsOf(name), SETTINGS[name]["allowed"].split(" or a size name")[0]        # as in Python
    return out


def checkStyles(content, names):
    """The state of the tab in Python (for tests and files): {figure: {setting: value}}, each value checked."""
    for figure, style in content.items():
        for name, value in style.items():
            if name in STATISTICS:
                checkStatistic(name, value, f"{CONTROL}: {figure!r}")
                continue
            if name not in CONTROLS:
                raise ValueError(f"{CONTROL}: {figure!r} has the setting {name!r}, which the tab does not have")
            if not (name == "legend.position" and value == "none"):
                checkValue(name, value)
    return content


def addStyleTab(widgetList, figures, tabs, controls, titles, labels=False):
    """The controls with the tabs "Statistics" and "Style" after the other tabs; `figures`: figureStyle of each grid, `tabs`: the tabs of the figures."""
    if not figures:
        raise ValueError("style_controls: no figure of this page has a style; the tab Style changes grids of facets and groups")
    names = [f["name"] for f in figures]
    twice = [n for n in dict.fromkeys(names) if names.count(n) > 1]
    if twice:                                                          # a number would follow the order of the figures: another figure tomorrow
        raise ValueError(f"style_controls: {names.count(twice[0])} figures have the name {twice[0]!r}. Give each figure its own name, "
                         "{'name': 'my_figure'} in its options: a saved style and a saved title belong to the figure with this name")
    menus = controlsOf(figures)
    for f in figures:
        # every figure can be drawn with every choice of the menus, also with the own palette or markers of another figure
        for key, setting in (("colors", "colors.palette"), ("markers", "markers.cycle"), ("dashes", "grid.linestyle")):
            f[key] = f[key](menus[setting]["options"]) if f[key] is not None else None
        f["tab"] = next((i for i, t in enumerate(titles) if f["grid"] in t.references()), 0) if titles else 0
    tab = StyleTab(figures=figures, controls=menus, subtabs=SUBTABS, tabs=tabs, sizing_mode="stretch_width", name="ri_style")
    widgetList = addStatisticsTab(widgetList, tab)
    widgetList.renderers = list(widgetList.renderers) + [[]]
    widgetList.tabs = list(widgetList.tabs) + [TabPanel(title=TAB_TITLE, child=Column(tab, sizing_mode="stretch_width"))]
    controls.append({"name": CONTROL, "kind": "style", "widgets": [tab], "popup": None, "toggle": None, "filter": None, "limits": None,
                     "integer": False, "start": {"value": "{}"}, "table": None, "column": None, "parameter": False})
    if labels:
        widgetList = addLabelsTab(widgetList, tab, controls)
    return widgetList
