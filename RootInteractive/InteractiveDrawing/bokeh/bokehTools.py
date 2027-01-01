from bokeh.plotting import figure, show, output_file
from bokeh.models import ColorBar, HoverTool, VBar, HBar, Quad
from bokeh.models.sources import ColumnDataSource, CDSView
from bokeh.models.transforms import CustomJSTransform
from bokeh.models.mappers import LinearColorMapper
from bokeh.models.widgets.tables import ScientificFormatter, DataTable
from bokeh.models.widgets.markups import Div
from bokeh.models.plots import Plot
from bokeh.transform import factor_mark, factor_cmap
from RootInteractive.InteractiveDrawing.bokeh.ConcatenatedString import ConcatenatedString
from RootInteractive.InteractiveDrawing.bokeh.compileVarName import evaluateRows, getOrMakeColumns, math_functions
from RootInteractive.Tools.pandaTools import initMetadata
from bokeh.models.layouts import TabPanel, GridBox
from bokeh.models import Legend
from bokeh.layouts import row, column, gridplot
import logging
import os.path
from IPython import get_ipython
from bokeh.models.widgets import Select, Slider, RangeSlider, MultiSelect, TableColumn, TextAreaInput, Toggle, Spinner, Dropdown
from bokeh.models import CustomJS, ColumnDataSource, DataRange1d, InlineStyleSheet, CategoricalColorMapper
from RootInteractive.InteractiveDrawing.bokeh.bokehVisJS3DGraph import BokehVisJSGraph3D
from RootInteractive.InteractiveDrawing.bokeh.HistogramCDS import HistogramCDS
from RootInteractive.InteractiveDrawing.bokeh.MarkerTeeHead import MarkerTeeHead
from RootInteractive.InteractiveDrawing.bokeh.PlotStatistics import PlotStatistics
from RootInteractive.InteractiveDrawing.bokeh.StatisticsBox import StatisticsBox
from RootInteractive.InteractiveDrawing.bokeh.GridQuantiles import FORMS, GridQuantiles, checkLevels, quantileEntries, quantileLayout
from RootInteractive.InteractiveDrawing.bokeh.QuantileCurves import QuantileCurves
from RootInteractive.InteractiveDrawing.bokeh.HistoNdCDS import HistoNdCDS
from RootInteractive.Tools.compressArray import checkSafeIntegers, compressCDSPipe, removeInt64
from RootInteractive.InteractiveDrawing.bokeh.CDSCompress import CDSCompress
from RootInteractive.InteractiveDrawing.bokeh.HistoStatsCDS import HistoStatsCDS
from RootInteractive.InteractiveDrawing.bokeh.HistoNdProfile import HistoNdProfile
from RootInteractive.InteractiveDrawing.bokeh.DownsamplerCDS import DownsamplerCDS
from RootInteractive.InteractiveDrawing.bokeh.CDSAlias import CDSAlias
from RootInteractive.InteractiveDrawing.bokeh.CustomJSNAryFunction import CustomJSNAryFunction
from RootInteractive.InteractiveDrawing.bokeh.CDSJoin import CDSJoin
from RootInteractive.InteractiveDrawing.bokeh.MultiSelectFilter import MultiSelectFilter
from RootInteractive.InteractiveDrawing.bokeh.LazyTabs import LazyTabs
from RootInteractive.InteractiveDrawing.bokeh.RangeFilter import RangeFilter
from RootInteractive.InteractiveDrawing.bokeh.PopupButton import PopupButton  # noqa: F401  (PHASE_5_4: registers the model)
from RootInteractive.InteractiveDrawing.bokeh.StatsText import StatsText  # noqa: F401  (PHASE_5_4 stage 3: registers the model)
from RootInteractive.InteractiveDrawing.bokeh.RIStatistics import RIStatistics  # noqa: F401  (PHASE_5_4 stage 3)
from RootInteractive.InteractiveDrawing.bokeh.ColumnFilter import ColumnFilter
from RootInteractive.InteractiveDrawing.bokeh.BandPolygons import BandPolygons
from RootInteractive.InteractiveDrawing.bokeh.HistogramQuantiles import HistogramQuantiles
from RootInteractive.InteractiveDrawing.bokeh.LegendRows import LegendRows
from RootInteractive.InteractiveDrawing.bokeh.KeptDataRange1d import KeptDataRange1d
from RootInteractive.InteractiveDrawing.bokeh.RowsColorMapper import RowsColorMapper
from RootInteractive.InteractiveDrawing.bokeh.HistogramOutline import HistogramOutline
from RootInteractive.InteractiveDrawing.bokeh.styleTable import (GRID_LINE_COLOR, LAYOUT_KEYS, LINE_STYLES, MPL_DASH_PATTERNS, MANY_GROUPS, NOT_GIVEN,
                                                                   bokehMarker, checkLayoutValue, cssColor, fontPoints, fontSize, gridLook, textSize,
                                                                   groupColors, lineDash, paletteColors, ptToPx,
                                                                   styleValue)  # PHASE_5_6
from RootInteractive.InteractiveDrawing.bokeh.styleSettings import StyleReport, isDefault, joinStyles, mixWithWhite, readStyle  # PHASE_5_7
from RootInteractive.InteractiveDrawing.bokeh.StyleTab import colorChoices, dashes, markerChoices, startStyle  # PHASE_5_7
from RootInteractive.InteractiveDrawing.bokeh.GridDescription import GridDescription  # PHASE_5_6 group C
from RootInteractive.InteractiveDrawing.bokeh.GridLabels import GridLabels
from RootInteractive.InteractiveDrawing.bokeh.FitGrid import FitGrid
from RootInteractive.InteractiveDrawing.bokeh.PageFit import PageFit
from RootInteractive.InteractiveDrawing.bokeh.QuantileCurveLabels import QuantileCurveLabels
from RootInteractive.InteractiveDrawing.bokeh.PageStates import registerControl  # PHASE_5_6_1: the snapshots
from bokeh.models import LabelSet
from RootInteractive.InteractiveDrawing.bokeh.LazyIntersectionFilter import LazyIntersectionFilter
from RootInteractive.InteractiveDrawing.bokeh.ClientLinearFitter import ClientLinearFitter
from RootInteractive.InteractiveDrawing.bokeh.CDSStack import CDSStack
from RootInteractive.InteractiveDrawing.bokeh.OrtFunction import OrtFunction

import numpy as np
import pandas as pd
import re
import math
import numbers
import ast
import io
import itertools
import tokenize
import bokeh.colors.named
from RootInteractive.InteractiveDrawing.bokeh.compileVarName import ColumnEvaluator
from bokeh.palettes import all_palettes
from RootInteractive.InteractiveDrawing.bokeh.palette import kBird256
import base64

layoutColumn = column

# tuple of Bokeh markers
bokehMarkers = ["square", "circle", "triangle", "diamond", "square_cross", "circle_cross", "diamond_cross", "cross",
                "dash", "hex", "inverted_triangle", "asterisk", "square_x", "x"]

# default tooltips for 1D and 2D histograms
defaultHistoTooltips = [
    ("range", "[@{bin_bottom}, @{bin_top}]"),
    ("count", "@bin_count")
]

defaultHisto2DTooltips = [
    ("range X", "[@{bin_bottom_0}, @{bin_top_0}]"),
    ("range Y", "[@{bin_bottom_1}, @{bin_top_1}]"),
    ("count", "@bin_count")
]

BOKEH_DRAW_ARRAY_VAR_NAMES = ["X", "Y", "varZ", "colorZvar", "marker_field", "legend_field", "errX", "errY", "filter",
                              "upper"]   # PHASE_5_2 stage 3: the upper edge of a band (the Y column is the lower edge)

# PHASE_5_2 stage 1: the figure types of a figure entry (BR-RI-1: the histogram types are in the two histogram helpers)
LINE_TYPES = ("line", "scatter+line")
FIGURE_TYPES = ("scatter", "heatmap") + LINE_TYPES + ("band",)
BAND_STYLE_DEFAULTS = {"color": None, "alpha": 0.25, "legend_label": None}
HISTOGRAM_1D_TYPES = ("points", "bars")
HISTOGRAM_2D_TYPES = ("heatmap", "colZ")
LINE_STYLE_DEFAULTS = {"dash": "solid", "width": 1, "color": None, "alpha": 1.0, "legend_label": None}
LINE_DASHES = ("solid", "dashed", "dotted", "dotdash", "dashdot")      # Bokeh 3.3.2 DashPattern

ALLOWED_WIDGET_TYPES = ["slider", "range", "select", "multiSelect", "toggle", "multiSelectBitmask", "spinner", "spinnerRange"]

RE_CURLY_BRACE = re.compile(r"\{(.*?)\}")

RE_VALID_NAME = re.compile(r"^[a-zA-Z_$][0-9a-zA-Z_$]*$")

# PHASE_5 Group 6c (TQ-D3, the Architect, 2026-11-21): the state of a text field whose text becomes a function (a text
# query, or the text widget of an alias), shown on the field. Normal: unchanged. Orange: typed, not applied yet.
# Red: the function could not be used, or computing it failed; the title says why, in red, wrapped within the field's
# width. A field switched off by its "disable" toggle shows no colour. Orange is listed last, so it wins while the user
# types again after a failure.
# Group 6c v0.3 (TQ-D5): the title line is shown while the field is red. Bokeh hides that line when a field has no
# title of its own at load (display: none, written on the element), and a later title changes only its text; so the
# reason was not shown on the three text queries of the dashboard template. Only a rule marked !important wins over a
# style written on the element. Back to normal, the rule no longer applies and the line is hidden again.
TEXT_FUNCTION_CSS = """
:host(.ri-problem:not(.ri-off)) .bk-input { border: 2px solid #d32f2f; background-color: #ffebee; }
:host(.ri-problem:not(.ri-off)) label { color: #d32f2f; white-space: normal; overflow-wrap: anywhere; display: block !important; }
:host(.ri-pending:not(.ri-off)) .bk-input { border: 2px solid #f57c00; background-color: #fff3e0; }
"""

# Orange while the text typed differs from the text applied. Enter applies the text, Shift+Enter adds a new line; the
# key listener is attached at the first keystroke, on the field's own view (Bokeh has no event for it). Leaving the
# field applies the text too, as before.
TEXT_FUNCTION_TYPING_JS = """
const classes = this.css_classes.filter((c) => c !== "ri-pending")
this.css_classes = this.value_input !== this.value ? [...classes, "ri-pending"] : classes
if (!this.__ri_enter) {
  this.__ri_enter = true
  try {
    for (const view of Bokeh.index.query((v) => v.model === this)) {
      view.input_el.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
          event.preventDefault()
          this.value = view.input_el.value
        }
      })
    }
  } catch (error) {
    console.warn("RootInteractive: Enter cannot apply the text of this field; leaving the field applies it", error)
  }
}
"""

TEXT_FUNCTION_APPLIED_JS = """
this.css_classes = this.css_classes.filter((c) => c !== "ri-pending")
"""

# Red, and the reason in the title, while one of the functions built from the field has a problem
TEXT_FUNCTION_PROBLEM_JS = """
const text = transforms.map((t) => t.problem).find((p) => p) ?? ""
const classes = area.css_classes.filter((c) => c !== "ri-problem")
area.css_classes = text ? [...classes, "ri-problem"] : classes
area.title = text ? (title ? title + ": " : "") + text : title
"""


def markTextFunctionField(area, transforms):
    """PHASE_5 Group 6c (TQ-D3): show on the text field `area` the state of the functions built from its text."""
    # a style sheet of its own per field: a Bokeh model belongs to one page only
    area.stylesheets = list(area.stylesheets) + [InlineStyleSheet(css=TEXT_FUNCTION_CSS)]
    area.js_on_change("value_input", CustomJS(code=TEXT_FUNCTION_TYPING_JS))
    area.js_on_change("value", CustomJS(code=TEXT_FUNCTION_APPLIED_JS))
    for transform in transforms:
        transform.js_on_change("problem", CustomJS(args={"area": area, "transforms": transforms, "title": area.title},
                                                   code=TEXT_FUNCTION_PROBLEM_JS))

RE_MATHFORMULA = re.compile(r"\$\$|\\\(|\\\[")

IS_PANDAS_1 = pd.__version__.split('.')[0] == '1'

def mergeFigureArrays(figureArrayOld, figureArrayNew):
    if len(figureArrayOld) == 0:
        return figureArrayNew
    if len(figureArrayNew) == 0:
        return figureArrayOld
    figureArrayMerged = figureArrayOld.copy()
    if isinstance(figureArrayMerged[-1], dict):
        optionsOld = figureArrayMerged.pop().copy()
        figureArrayMerged = figureArrayMerged + figureArrayNew
        if isinstance(figureArrayNew[-1], dict):
            optionsNew = figureArrayMerged.pop()
            optionsOld.update(optionsNew)
        figureArrayMerged.append(optionsOld)
        return figureArrayMerged
    return figureArrayMerged + figureArrayNew

def processBokehLayoutArray(widgetLayoutDesc, widgetArray: list, widgetDict: dict={}, isHorizontal: bool=False, options: dict=None):
    """
    apply layout on plain array of bokeh figures, resp. interactive widgets
    :param widgetLayoutDesc: array or dict desciption of layout
    :param widgetArray: input plain array of widgets/figures
    :param widgetDict: input dict of widgets/figures, used for accessing them by name
    :param isHorizontal: whether to create a row or column
    :param options: options to use - can also be specified as the last element of widgetArray
    :return: combined figure
    Example:  in tutorial/bokehDraw/makePandaWidgets.ipynb
    widgetLayoutDesc=[
        [0,1,2],
        [3,4,5],
        [6,7],
        {'width':10,'sizing_mode':'scale_width'}
    ]
    figureLayoutDesc=[
        [0,1,2, {'commonX':1,'y_visible':2, 'plot_height':300}],
        [2, {'commonX':1, 'y_visible':0}],
        {'width':10,'plot_height':200, 'sizing_mode':'scale_width'}
    ]
    """
    return processBokehLayoutArrayRenderers(widgetLayoutDesc, widgetArray, widgetDict, isHorizontal, options)[0]

MAX_LIST_LINES = 12
PAGE_FIT_KEYS = ("scroll", "min_plot_height", "max_plot_height")


def pageFit(options):
    """PHASE_5_6 group C, the page layout (the Architect's decisions of 2026-12-24): the figures and the controls on one
    screen. The page asks for it with page_layout="window", or with a dictionary of PAGE_FIT_KEYS; without it the page is
    laid out as before.
    - The figures get the height that the window leaves above the controls; the plots become lower, down to
      min_plot_height (40 px).
    - scroll "auto" (the default): a tab of figures that still does not fit scrolls, each tab for itself; "never": its
      plots become lower still. The controls never scroll.
    - max_plot_height: the plots of a grid are not higher (333 px); the figure of an ordinary entry never becomes higher
      than its own height.
    The last dictionary of a tab's description (where plot_height stands) may give the same keys for this tab; then
    comes page_layout, then the page's style (page.scroll, ...), then the default.
    Returns None without page_layout, else the values of each tab of figures (one tab for a page without tabs)."""
    asked, layout = options.get("page_layout"), options.get("layout")
    tabs = layout if isinstance(layout, dict) and "facetGrid" not in layout else {None: layout}
    own = {}
    for title, desc in tabs.items():
        last = desc[-1] if isinstance(desc, list) and desc else desc
        last = last if isinstance(last, dict) else {}
        own[title] = {k: last[k] for k in PAGE_FIT_KEYS if last.get(k) is not None}
        if own[title] and asked is None:
            raise ValueError(f"layout: {list(own[title])} are used only with the page option page_layout='window'")
    if asked is None:
        return None
    given = {} if isinstance(asked, str) and asked == "window" else asked
    if not isinstance(given, dict) or any(k not in PAGE_FIT_KEYS for k in given):
        raise ValueError(f"page_layout must be 'window' or a dictionary with the keys {list(PAGE_FIT_KEYS)}; got {asked!r}")
    style = options.get("style") or {}
    out = []
    for title, desc in own.items():
        where = "page_layout" if title is None else f"layout, tab {title!r}"
        values = {}
        for k in PAGE_FIT_KEYS:
            source, name = (desc, where) if k in desc else (given, "page_layout") if given.get(k) is not None else (None, "")
            values[k] = checkLayoutValue(f"{name} {k}", k, source[k]) if source is not None else \
                checkLayoutValue(f"page.{k}", k, styleValue(f"page.{k}", NOT_GIVEN, style))
        if values["min_plot_height"] > values["max_plot_height"]:
            raise ValueError(f"{where}: min_plot_height {values['min_plot_height']!r} is larger than max_plot_height "
                             f"{values['max_plot_height']!r}")
        out.append(values)
    return out


def _fitLayout(desc):
    """The description of the figures' layout with "fit" in every facet grid (a copy)."""
    if isinstance(desc, dict) and "facetGrid" in desc:
        return {**desc, "facetGrid": {**desc["facetGrid"], "fit": True}} if isinstance(desc["facetGrid"], dict) else desc
    if isinstance(desc, dict):
        return {k: _fitLayout(v) if isinstance(v, (dict, list)) else v for k, v in desc.items()}
    if isinstance(desc, list):
        return [_fitLayout(v) if isinstance(v, (dict, list)) else v for v in desc]
    return desc


def fitPage(figures, controls, tabs):
    """The page of the figures' layout `figures` above the controls, fitted to the window (PageFit). Every figure keeps
    its width and gets its height from the page: the mode that couples the two ("scale_width") is replaced."""
    from bokeh.models import LayoutDOM
    for model in figures.references():
        if isinstance(model, LayoutDOM) and model.sizing_mode in ("scale_width", "scale_both"):
            model.sizing_mode = "stretch_width"
    panels = [(p.title, p.child) for p in figures.tabs] if isinstance(figures, LazyTabs) else [(None, figures)]
    for (title, panel), values in zip(panels, tabs):
        for grid in (m for m in panel.references() if isinstance(m, FitGrid) and m.max_plot_height is not None):
            if grid.max_plot_height < values["min_plot_height"]:       # v0.2: it was settled without a message
                logging.warning(
                    f"page_layout: the plot_height of the grid{'' if title is None else f' in the tab {title!r}'} allows "
                    f"plots of {grid.max_plot_height:g} px, min_plot_height asks for {values['min_plot_height']:g} px; "
                    f"the plots get {values['min_plot_height']:g} px")
    return PageFit(children=[figures] + ([controls] if controls is not None else []), tabs=tabs,
                   sizing_mode="stretch_width", name="ri_page")


def _tablesOfTab(plots):
    """The tables that LazyTabs watches: a plot of a closed tab calculates nothing."""
    out = []
    for renderer in (r for p in plots for r in p.renderers):
        table = renderer.data_source
        if isinstance(table, HistogramOutline):              # the bins from which a histogram's line is made
            table = table.source
        if isinstance(table, DownsamplerCDS):
            out.append(table)
    # PHASE_5_7: and the numbers of the statistics boxes, one for a grid
    return out + list({id(b.statistics): b.statistics for p in plots for b in p.center if isinstance(b, StatisticsBox)}.values())


def processBokehLayoutArrayRenderers(widgetLayoutDesc, widgetArray: list, widgetDict: dict={}, isHorizontal: bool=False, options: dict=None):
    if options is None:
        options = {
            'commonX': -1, 'commonY': -1,
            'x_visible': 1, 'y_visible': 1,
            'sizing_mode': 'scale_width',
            'legend_visible': True
        }
    if isinstance(widgetLayoutDesc, dict) and "facetGrid" in widgetLayoutDesc:
        # PHASE_5_2 stage 5 (FR-RI-5): a facet grid with its titles, headings, one legend and a footer
        grid, cells = buildFacetGrid(widgetLayoutDesc, widgetArray, widgetDict)
        return grid, _tablesOfTab(cells)
    if isinstance(widgetLayoutDesc, dict):
        tabsModel = LazyTabs(sizing_mode=options.get("sizing_mode", "scale_width"))
        tabs = []
        renderers = []
        for i, iPanel in widgetLayoutDesc.items():
            child, childRenderers = processBokehLayoutArrayRenderers(iPanel, widgetArray, widgetDict)
            tabs.append(TabPanel(child=child, title=i))
            renderers.append(childRenderers)
        tabsModel.tabs = tabs
        tabsModel.renderers = renderers
        return tabsModel, [tabsModel]

    widgetRows = []
    nRows = len(widgetArray)
    # get/apply global options if exist
    if len(widgetLayoutDesc) > 0 and isinstance(widgetLayoutDesc[-1], dict) and "facetGrid" not in widgetLayoutDesc[-1]:
        nRows -= 1
        optionLocal = options.copy()
        optionLocal.update(widgetLayoutDesc[-1])
        widgetLayoutDesc = widgetLayoutDesc[0:-1]
    else:
        optionLocal = options

    renderers = []

    for i, iWidget in enumerate(widgetLayoutDesc):
        if isinstance(iWidget, dict):
            child, childRenderers = processBokehLayoutArrayRenderers(iWidget, widgetArray, widgetDict, isHorizontal=False, options=optionLocal)
            widgetRows.append(child)
            renderers += childRenderers
            continue
        if isinstance(iWidget, list):
            child, childRenderers = processBokehLayoutArrayRenderers(iWidget, widgetArray, widgetDict, isHorizontal=not isHorizontal, options=optionLocal)
            widgetRows.append(child)
            renderers += childRenderers
            continue

        if isinstance(iWidget, int) and iWidget < len(widgetArray):
            figure = widgetArray[iWidget]
        else:
            figure = widgetDict[iWidget]
        widgetRows.append(figure)
        # if hasattr(figure, 'sizing_mode'):
        #    figure.sizing_mode = options['sizing_mode']
        if hasattr(figure, 'x_range'):
            if optionLocal['commonX'] >= 0:
                figure.x_range = widgetArray[int(optionLocal["commonX"])].x_range
            if optionLocal['commonY'] >= 0:
                figure.y_range = widgetArray[int(optionLocal["commonY"])].y_range
            if optionLocal['x_visible'] == 0:
                figure.xaxis.visible = False
            else:
                figure.xaxis.visible = True
            if optionLocal['y_visible'] == 0:
                figure.yaxis.visible = False
            if optionLocal['y_visible'] == 2:
                if i > 0: figure.yaxis.visible = False
        if hasattr(figure, 'legend'):
            figure.legend.visible = optionLocal["legend_visible"]
        if "plot_width" in optionLocal:
            figure.width = optionLocal["plot_width"] // nRows
        if "plot_height" in optionLocal and not isinstance(figure, FitGrid):
            figure.height = optionLocal["plot_height"]
        if isinstance(figure, Plot):
            renderers += _tablesOfTab([figure])
        elif isinstance(figure, GridBox):
            # PHASE_5_3 stage 2: a facet grid drawn from one histogram takes the place of its figure entry
            renderers += _tablesOfTab([c[0] for c in figure.children if isinstance(c[0], Plot)])

    if isHorizontal:
        return row(widgetRows, sizing_mode=options['sizing_mode']), renderers
    return column(widgetRows, sizing_mode=options['sizing_mode']), renderers  


FACET_GRID_KEYS = ("cells", "title", "xTitle", "yTitle", "columnHeadings", "rowHeadings", "cellTitles", "legend",
                   "commonX", "commonY", "footer", "plot_height", "sizing_mode", "min_border_left", "min_border_bottom",
                   "cellTexts",
                   # PHASE_5_6 group C: one axis label in each cell; no empty bands where a cell shows no numbers
                   "cellXTitle", "cellYTitle", "compact",
                   # a GridDescription above the cells instead of the title and the legend strip
                   "description",
                   # the page layout: dfdraw's distances and margins, and the plots' height from the window
                   "subplot_spacing", "figure_margins", "fit",
                   # PHASE_5_7: the look (gridLook), and where the headings of the rows stand: (position, orientation)
                   "look", "rowPlace")


def _facetText(text, vertical=False, size="10pt", bold=False, align="center", down=False):
    """A text panel of a facet grid: a Div; vertical text reads upwards (as Matplotlib's Y title). The text is escaped
    (TeX between $$ stays: Bokeh's Div draws it)."""
    import html
    lines = text if isinstance(text, list) else str(text).split("\n")
    styles = {"font-size": size, "text-align": align, "white-space": "nowrap", "line-height": "1.3"}
    if bold:
        styles["font-weight"] = "bold"
    if vertical:
        styles.update({"writing-mode": "vertical-rl", "margin": "auto", **({} if down else {"transform": "rotate(180deg)"})})
    return Div(text="<br>".join(html.escape(str(line)) for line in lines), styles=styles,
               sizing_mode="stretch_height" if vertical else "stretch_width", disable_math=False)


GLYPH_VISUAL_PREFIXES = ("line_", "fill_", "hatch_", "text_")


TRANSFORM_IDENTITY_PROPERTIES = ("name", "tags", "id", "syncable", "subscribed_events", "js_property_callbacks",
                                 "js_event_callbacks")


def _transformLook(spec):
    """Stage 8: what a field's transform (a colour or marker map) does, by content: its type and its properties
    (factors, palette, colour of an unknown factor, ...), not which object it is. None without a transform.
    Stage 10 (review G7-R1-P2): a categorical map is described by what it gives each factor, in any order: the factors
    (b, a) with the palette (blue, red) are the same look as (a, b) with (red, blue).
    Stage 11 (review S10-F1, decision D1 b): a factor listed twice counts with its first listing, as Bokeh draws it."""
    from bokeh.model import Model
    try:                                                         # a dict or Bokeh's Field
        transform = spec["transform"]
    except (TypeError, KeyError, IndexError):
        transform = getattr(spec, "transform", None)
    if not isinstance(transform, Model):
        return None
    properties = {k: v for k, v in transform.properties_with_values(include_defaults=True).items()
                  if k not in TRANSFORM_IDENTITY_PROPERTIES}
    kind = type(transform).__name__
    if kind in CATEGORICAL_MAP_VALUES and transform.start == 0 and transform.end is None:
        values = list(properties.pop(CATEGORICAL_MAP_VALUES[kind]))
        unknown = getattr(transform, "nan_color", getattr(transform, "default_value", None))
        first = {}
        for j, f in enumerate(properties["factors"]):
            first.setdefault(repr(f), repr(values[j] if j < len(values) else unknown))
        properties["factors"] = sorted(first.items())
    return kind, tuple(sorted((k, repr(v)) for k, v in properties.items()))


def _glyphSpecs(glyph):
    """A glyph's data specs as Bokeh sends them: {name: ("field", column, look of its transform) or ("value", its
    repr)}. Stage 6: Bokeh's own serialisation tells a column from a value (a string like "dash", "square" or "bevel"
    can be either). Stage 8 (review LG-A): a field's transform is part of its look, by content."""
    from bokeh.core.serialization import Serializer
    specs = {}
    for name in sorted(glyph.dataspecs()):
        value = getattr(glyph, name)
        encoded = Serializer().encode(glyph.lookup(name).property.to_serializable(glyph, name, value))
        if isinstance(encoded, dict) and encoded.get("type") == "field":
            specs[name] = ("field", encoded["field"], _transformLook(value))
        else:
            specs[name] = ("value", repr(encoded))
    return specs


def _isVisualSpec(name):
    return name.startswith(GLYPH_VISUAL_PREFIXES) or name == "marker"


CATEGORICAL_MAP_VALUES = {"CategoricalColorMapper": "palette", "CategoricalMarkerMapper": "markers",
                          "CategoricalPatternMapper": "patterns"}


def _labelLooks(renderer, label_field):
    """Stage 9 (review LG-B): what each label of a legend on a column is drawn as, from the glyph's categorical maps:
    {spec: (map type, ((label, value), ...), value of an unknown label)}. A map on the label's column maps the label
    itself; a map on "weights" with the label on "weights" or "weights_label" maps each weight column to its display
    name (the profile's weights_labels). None when it cannot be told (another column, two values for one label, a
    hierarchical map), and the cells are then compared by their maps (stage 8).
    Stage 11: the labels in the order of the map's factors; a factor listed twice counts with its first listing, as
    Bokeh draws it (review S10-F1, decision D1 b). Two factors with one display name and two values still give None."""
    from bokeh.model import Model
    labels = {}
    if label_field == "weights_label":
        source = renderer.data_source
        while source is not None and not isinstance(source, HistoNdProfile):
            source = getattr(source, "source", None)
        labels = dict(getattr(source, "weights_labels", None) or {})
    looks = {}
    for name in sorted(renderer.glyph.dataspecs()):
        if not _isVisualSpec(name):
            continue
        spec = getattr(renderer.glyph, name)
        try:                                                     # a dict or Bokeh's Field
            field, transform = spec["field"], spec["transform"]
        except (TypeError, KeyError, IndexError):
            field, transform = getattr(spec, "field", None), getattr(spec, "transform", None)
        if field is None or not isinstance(transform, Model):
            continue
        kind = type(transform).__name__
        if kind not in CATEGORICAL_MAP_VALUES or transform.start != 0 or transform.end is not None:
            return None
        if field == label_field:
            name_of = lambda f: f
        elif field == "weights" and label_field in ("weights", "weights_label"):
            name_of = lambda f: labels.get(f, f)
        else:
            return None
        values = list(getattr(transform, CATEGORICAL_MAP_VALUES[kind]))
        unknown = getattr(transform, "nan_color", getattr(transform, "default_value", None))
        mapping, listed = {}, set()
        for j, f in enumerate(str(f) for f in transform.factors):
            if f in listed:                                     # Bokeh draws a factor with its first listing
                continue
            listed.add(f)
            value = values[j] if j < len(values) else unknown
            if mapping.get(name_of(f), value) != value:
                return None
            mapping[name_of(f)] = value
        # stage 10 (review G7-R1-P2): compared as a mapping, in any order (stage 11: _gridLegend compares the labels)
        looks[name] = (kind, tuple(mapping.items()), unknown)
    return looks or None


def _standinGlyph(glyph, label_field, looks):
    """Stage 9: the glyph of a grid legend entry identified by its labels' looks: a copy of the cell's glyph whose
    categorical maps map the label itself (so a row of any cell gets its colour and marker, also a weight column the
    first cell's maps do not know)."""
    from bokeh.models import CategoricalColorMapper, CategoricalMarkerMapper, CategoricalPatternMapper
    kinds = {"CategoricalColorMapper": CategoricalColorMapper, "CategoricalMarkerMapper": CategoricalMarkerMapper,
             "CategoricalPatternMapper": CategoricalPatternMapper}
    standin = type(glyph)(**glyph.properties_with_values(include_defaults=False))
    for name, (kind, mapping, unknown) in looks.items():
        extra = {"nan_color": unknown} if kind == "CategoricalColorMapper" else {}
        transform = kinds[kind](factors=[k for k, _ in mapping], **{CATEGORICAL_MAP_VALUES[kind]: [v for _, v in mapping]},
                                **extra)
        setattr(standin, name, {"field": label_field, "transform": transform})
    return standin


def _weightLooks(param, labels, lookIndex, values, unknown):
    """Stage 10 (review G7-R1-P1, G7-R1-P2; PHASE_3 request PH3-2): the default look (a colour or a marker) of each
    weight column a weighted profile can show, the same whatever is selected: (columns, their values).
    - The columns are all the options of the figure's own weight parameter (its value when it has no options), so a
      map built from them is not rebuilt when the selection changes, and the grid legend's swatches stay right.
    - A column with a display name (labels: <column>.AxisTitle, the profile's weights_labels) takes the look of that
      name, from one list for the whole page (lookIndex: the k-th name met gets the k-th value), so a group looks the
      same in every figure, in whatever order a figure lists it. A column without one takes the look of its position in
      the figure's list (as since stage 9: the k-th weight of each figure gets the k-th value).
    - Beyond the given values, the look of an unknown value (a colour map's grey), as before."""
    columns = [str(w) for w in param.get("options", param["value"])]
    values = [values] if isinstance(values, str) else list(values)        # one marker given for all
    looks = []
    for k, w in enumerate(columns):
        index = lookIndex.setdefault(("name", labels[w]) if w in labels else ("position", k), len(lookIndex))
        looks.append(values[index] if index < len(values) else unknown)
    return columns, looks


def _gridLegend(figures, sizing_mode):
    """PHASE_5_2 stage 5: one legend for the grid, in a strip of its own above the cells. Its entries are the legend
    entries of the cells, once per label and look (a colour map is compared by content, stage 8; a legend on a column
    by what each label is drawn as, stage 9: cells mapping their own weight columns to the same groups are one), each drawn
    by a stand-in renderer that shares the first such cell renderer's glyph (so the colours it is given later are the
    same) and draws nothing in the strip: its rows (LegendRows) are one per value of a legend's column in all the
    cells with that entry (a group missing in the first cell is listed too), following them, or one row for a fixed
    text, with NaN positions. An entry follows the visibility of its cell entry (a weight series
    hidden in the cells is hidden here). The cells' own legends are hidden.
    Stage 11 (request PH3-1): an entry identified by its labels' looks joins the first earlier such entry that agrees
    on everything but the labels and draws every label both have the same way (cells taken row by row); the labels
    only it has are added to that entry's stand-in, in the order first seen. Cells {high, low} and {high, low, mid} are
    one entry; a cell drawing a shared label differently stays apart (stage 8's protection, finding LG-A)."""
    from bokeh.models import GlyphRenderer, LegendItem, Range1d
    strip = figure(height=40, sizing_mode=sizing_mode, toolbar_location=None, x_range=Range1d(0, 1),
                   y_range=Range1d(0, 1), outline_line_color=None, min_border=0, name="facet_grid_legend")
    strip.axis.visible = False
    strip.grid.visible = False
    items, seen, joinable = [], {}, []           # entries by exact key; entries identified by their labels' looks
    for fig in figures:
        for legend in fig.legend:
            for item in legend.items:
                # one entry per label and look: entries of differently drawn renderers (curves of other colours) stay
                # apart (stage 6), those of the same label and look in several cells are one; a colour map is part of
                # the look, by content (stage 8: two palettes are two entries, two equal maps are one)
                # a legend on a column is identified by what each of its labels is drawn as, when that can be told
                # (stage 9: the compiler's cells map their own weight columns to the same groups and colours)
                try:                                             # a dict or Bokeh's Field
                    label_field = item.label["field"]
                except (TypeError, KeyError, IndexError):
                    label_field = None
                glyph_renderers = [r for r in item.renderers if isinstance(r, GlyphRenderer)]
                looks = [_labelLooks(r, label_field) if label_field else None for r in glyph_renderers]
                if not item.renderers:
                    continue
                if glyph_renderers and all(looks):
                    # stage 11 (request PH3-1): the entry joins the first earlier entry that draws every label both
                    # have the same way and agrees on everything else; its labels are added (in the order first seen)
                    base = repr(item.label) + repr([
                        sorted((n, v) for n, v in _glyphSpecs(r.glyph).items() if _isVisualSpec(n) and n not in lk)
                        + sorted((n, (kind, repr(unknown))) for n, (kind, _, unknown) in lk.items())
                        for r, lk in zip(glyph_renderers, looks)])
                    mappings = [{n: dict(mapping) for n, (_, mapping, _) in lk.items()} for lk in looks]
                    # the same base means the same mapped properties; a label both have must have the same value
                    entry = next((e for e in joinable if e["base"] == base and all(
                        old[n].get(label, value) == value for old, new in zip(e["mappings"], mappings)
                        for n in new for label, value in new[n].items())), None)
                    if entry is not None:
                        for i, (old, new) in enumerate(zip(entry["mappings"], mappings)):
                            entry["rows"][i].sources = entry["rows"][i].sources + [glyph_renderers[i].data_source]
                            for n, mapping in new.items():          # the union, in the order first seen
                                for label, value in mapping.items():
                                    old[n].setdefault(label, value)
                                transform = getattr(entry["standins"][i].glyph, n)["transform"]
                                transform.factors = list(old[n])
                                setattr(transform, CATEGORICAL_MAP_VALUES[type(transform).__name__], list(old[n].values()))
                        continue
                    entry = {"base": base, "mappings": mappings, "rows": [], "standins": []}
                    joinable.append(entry)
                else:
                    key = repr(item.label) + repr([
                        sorted((n, v) for n, v in _glyphSpecs(r.glyph).items() if _isVisualSpec(n) and n not in (lk or {}))
                        + sorted((lk or {}).items())
                        for r, lk in zip(glyph_renderers, looks)])
                    if key in seen:                              # the same entry in another cell: its rows count too
                        for rows, r in zip(seen[key]["rows"], glyph_renderers):
                            rows.sources = rows.sources + [r.data_source]
                        continue
                    entry = seen[key] = {"rows": [], "standins": []}
                standins = []
                for r, lk in zip(glyph_renderers, looks):
                    glyph = _standinGlyph(r.glyph, label_field, lk) if lk else r.glyph
                    fields = [(n, v[1]) for n, v in _glyphSpecs(glyph).items() if v[0] == "field" and v[1] != label_field]
                    names = list(dict.fromkeys(c for n, c in fields if not _isVisualSpec(n)))
                    copied = list(dict.fromkeys(c for n, c in fields if _isVisualSpec(n) and c not in names))
                    rows = LegendRows(sources=[r.data_source], field=label_field, names=names, copied=copied,
                                      column_names=([label_field] if label_field else []) + names + copied)
                    standin = GlyphRenderer(data_source=rows, glyph=glyph)
                    entry["rows"].append(rows)
                    entry["standins"].append(standin)
                    strip.renderers.append(standin)
                    standins.append(standin)
                if standins:
                    copy = LegendItem(label=item.label, renderers=standins, visible=item.visible)
                    item.js_link("visible", copy, "visible")    # an entry hidden in the cell (its series) is hidden here
                    items.append(copy)
            legend.visible = False
    legend = Legend(items=items, orientation="horizontal", location="center", border_line_color=None,
                    background_fill_alpha=0, click_policy="none", name="facet_grid_legend")
    strip.add_layout(legend, "center")
    return strip, len(items)


def _cellText(fig, text, style=None):
    """Stage 11 (request PH3-5): a text in the middle of a cell's plot area. A Label in screen units (relative to the
    plot area), set to the middle of the plot area when the cell's size changes (inner_width, inner_height): the
    middle of the data range is not the middle on a log axis, and a zoom or pan must not move it (finding S11-F1)."""
    from bokeh.models import CustomJS, Label
    label = Label(x=0, y=0, x_units="screen", y_units="screen", text=text, text_align="center", text_baseline="middle",
                  text_color=cssColor(styleValue("page.no_data.color", NOT_GIVEN, style)),
                  text_font_size=f"{styleValue('page.no_data.fontsize', NOT_GIVEN, style):g}pt", name="facet_cell_text")
    fig.add_layout(label)
    centre = CustomJS(args={"label": label, "fig": fig},
                      code="label.x = fig.inner_width / 2; label.y = fig.inner_height / 2;")
    fig.js_on_change("inner_width", centre)
    fig.js_on_change("inner_height", centre)
    return label


LEGEND_PADDING = 3               # px between the frame and the texts of a legend inside a cell
LEGEND_STANDOFF = 5              # px between the heading and the entries of a legend inside a cell (FitGrid.ts has it too)


def _insideRows(n, options):
    """The columns and rows of a legend of n entries inside a cell."""
    ncol = min(options["ncol"], n) if options["ncol"] is not None else \
        min(n, max(options.get("min_ncol", 1), 1 if options["max_rows"] is None else math.ceil(n / options["max_rows"])))
    return ncol, math.ceil(n / ncol)


def _legendInside(fig, legend, options, plot_height):
    """PHASE_5_6 group C: a legend inside a cell by dfdraw's rule for legends inside (specification v0.8, section 2): one
    column first, more only when there are more entries than max_rows (or ncol, when given); not higher than
    max_height_fraction of the plot area, its heading included, else the font gets smaller, 1 pt at a time down to
    min_fontsize, the heading's by the same factor; there it stays complete and inside, with a Python warning. Only on a page
    fitted to the window (page_layout) FitGrid calculates it again, with the width of the plots too, and one legend stands
    above the cells where it does not fit."""
    ncol, rows = _insideRows(len(legend.items), options)
    n = len(legend.items)
    title = None if options["title"] is NOT_GIVEN else options["title"]

    def heading(pt):
        own = options["title_fontsize"]
        return pt if own is None else max(min(options["min_fontsize"], own), own * pt / options["fontsize"])

    # the heights in lines of the font: a text of n lines has n lines and n - 1 gaps of 0.2 lines (Bokeh's line height);
    # Bokeh places the names column by column, and a row is as high as its highest name
    def lines(text):
        n = len(text.split("\n"))
        return n + 0.2 * (n - 1)
    names = [lines(str(item.label.value)) for item in legend.items]
    entries = sum(max(names[r::rows]) for r in range(rows))

    def height(pt):
        return entries * 1.25 * ptToPx(pt) + (0 if title is None else
                                              lines(title) * 1.25 * ptToPx(heading(pt)) + LEGEND_STANDOFF)
    room = math.inf if options["max_height_fraction"] is None else \
        options["max_height_fraction"] * max(40, plot_height - CELL_TODAY)
    if options.get("frame", True):                  # Bokeh keeps the padding of a legend only with a frame
        room -= 2 * LEGEND_PADDING
    low = min(options["fontsize"], options["min_fontsize"])
    size = options["fontsize"]
    while size > low and height(size) > room:
        size = max(low, size - 1)
    if height(size) > room:
        logging.warning(f"facet_by / group_by: the legend inside the cells ({n} entries) is higher than "
                        f"{options['max_height_fraction']:g} of the plot at {size:g} pt; legend='shared' puts it above")
    px = ptToPx(size)
    legend.update(label_text_font_size=fontSize(size), ncols=ncol, nrows="auto", location=options["location"],
                  label_height=round(1.25 * px), glyph_height=round(1.25 * px), glyph_width=round(2 * px),
                  label_standoff=round(px / 2), spacing=0, padding=LEGEND_PADDING, margin=5,
                  # PHASE_5_7: matplotlib's frame of a legend, as in dfdraw
                  **({"background_fill_color": "white", "background_fill_alpha": 0.8, "border_line_color": "#cccccc",
                      "border_line_width": round(ptToPx(1), 2)} if options.get("frame", True) else
                     {"background_fill_alpha": 0, "border_line_color": None}))
    if title is not None:
        legend.update(title=title, title_text_font_size=fontSize(heading(size)), title_standoff=LEGEND_STANDOFF,
                      title_text_font_style="normal")
    fig.add_layout(legend)


def _noDataText(fig, sources, y_names, profiles=(), curves=(), counts=False, style=None):
    """PHASE_5_6 group C (the Architect's decision of 2026-12-23): a cell that a cut empties stays in its place and says
    "(no data)", as dfdraw does. The text is shown while none of the cell's curves has a point; it is checked when their
    rows change and when the cell gets its size. y_names: the Y column of each source.
    Delivery 2 v0.2: where the browser finds a selection that is not a condition (profiles), its curve is not drawn, and
    every cell names the selection.
    The review of Claude20.RI: only the shown curves count (curves: one renderer for each source); all, if none is shown.
    counts: y_names are the numbers of rows; a bin without rows has the count 0, which is no point. (Not the heights: they are
    0 also where the weights of a bin's rows cancel.)"""
    from bokeh.models import CustomJS
    no_data = styleValue("page.no_data.text", NOT_GIVEN, style)
    label = _cellText(fig, no_data, style)
    label.visible = False
    check = CustomJS(args={"label": label, "sources": sources, "columns": y_names, "profiles": list(profiles),
                           "curves": list(curves), "counts": counts, "no_data": no_data}, code="""
        // whether any curve of the cell has a point: the first finite Y ends the search
        let empty = true
        const all = curves.every(c => !c.visible)
        for (const [i, s] of sources.entries()) {
            if (!all && !curves[i].visible) continue
            for (const v of (s.get_column(columns[i]) ?? [])) if (Number.isFinite(v) && !(counts && v === 0)) { empty = false; break }
            if (!empty) break
        }
        const wrong = []
        for (const p of profiles) { p.get_column("mean"); wrong.push(...p.not_conditions.filter(n => !wrong.includes(n))) }
        if (profiles.length > 0) {
            const text = wrong.length > 0 ? ["not drawn, not a condition:", ...wrong].join("\\n") : no_data
            if (label.text !== text) {
                label.text = text
                label.background_fill_color = wrong.length > 0 ? "white" : null
            }
        }
        const visible = empty || wrong.length > 0
        if (label.visible !== visible) label.visible = visible
    """)
    for s in sources:
        s.js_on_change("change", check)
    for c in curves:
        c.js_on_change("visible", check)
    fig.js_on_change("inner_width", check)


def _countedText(fig, sources, columns, profiles):
    """PHASE_5_6, the memory work: the first cell of a grid says it when its quantiles are counted in steps, with the largest
    possible difference to the exact number, for example "counted, exact to 0.0025". The text goes when they are exact."""
    from bokeh.models import CustomJS, Label
    label = Label(x=4, y=4, x_units="screen", y_units="screen", text="", text_color="gray", text_font_size="8pt",
                  text_baseline="bottom", visible=False, name="facet_counted_text")
    fig.add_layout(label)
    check = CustomJS(args={"label": label, "sources": list(sources), "columns": columns, "profiles": profiles}, code="""
        for (const [i, s] of sources.entries()) s.get_column(columns[i])
        const roundedUp = (v) => {          // to 2 digits, never less than v (the review of GPT43.RI)
            const digits = 1 - Math.floor(Math.log10(v)), near = Number(v.toPrecision(2))
            return near >= v * (1 - 1e-12) ? near : Number((near + 10 ** -digits).toPrecision(2))
        }
        const step = Math.max(...profiles.map(p => p.quantile_step ?? 0))
        const text = step > 0 ? `counted, exact to ${roundedUp(step)}` : ""
        if (label.text !== text) label.text = text
        if (label.visible !== (step > 0)) label.visible = step > 0
    """)
    for s in sources:
        s.js_on_change("change", check)
    fig.js_on_change("inner_width", check)


def _replaceRange(fig, old, new):
    """Stage 7: a cell's range shared with the grid. The models of the cell that read its range (stage 4's quantile
    lines, stage 7's curve labels: the shown range decides what they draw) read the shared one too; else they would
    read a range no plot computes, and draw nothing."""
    for model in fig.references():
        if model is fig:
            continue
        for name in model.properties_with_refs():
            if getattr(model, name, None) is old:
                setattr(model, name, new)
    if fig.x_range is old:
        fig.x_range = new
    if fig.y_range is old:
        fig.y_range = new


def _hideTickLabels(axes):
    """The numbers of an inner cell's axis are not drawn. PHASE_5_6 group C: on a logarithmic axis Bokeh 3.3 writes
    powers of ten with an exponent, and with a font size of 0 it cannot place them ("invalid bbox"): the page stayed
    blank. There the labels are empty texts instead."""
    from bokeh.models import CustomJSTickFormatter, LogAxis
    for axis in axes:
        if isinstance(axis, LogAxis):
            axis.formatter = CustomJSTickFormatter(code="return ''")
        else:
            axis.major_label_text_font_size = "0px"


# the room of a cell around its plot area, in CSS pixels (Bokeh's fonts of 11 and 13 px): a heading; X numbers and Y
# numbers (min_border_left, 60 by default); the axis titles of the cell; the outer edge of the grid; between two plots
CELL_HEADING, CELL_X_NUMBERS, CELL_AXIS_TITLE, CELL_EDGE, CELL_GAP = 27, 28, 23, 8, 4
GRID_AXIS_LABEL = 29     # one X label under the grid (11 pt, with Bokeh's margin)
CELL_TODAY = 67          # the room of a cell of the older grid: a heading (27) and min_border_bottom (40)
GRID_TOOLBAR = 30        # the toolbar of the grid
ROW_HEADING_FONT = 12    # the font of a horizontal row heading in px


def _lookRooms(look, plot):
    """PHASE_5_7: the fonts of a grid with the look of dfdraw in px beside plots of this height (textSize), and the room that they need:
    a heading, X numbers, Y numbers, an axis title of a cell, the common names of the axes. FitGrid.ts calculates the fonts again
    when the page changes the height of the plots; there each text gives back the room of LINE_HEIGHT of its font."""
    px = {k: ptToPx(textSize(look[k], look["smallest"], plot)) for k in ("x", "y", "heading", "label", "own_label")}
    return px, {"heading": math.ceil(LINE_HEIGHT * px["heading"] + 11), "x": math.ceil(LINE_HEIGHT * px["x"] + 14),
                "y": math.ceil(4.45 * px["y"] + 11), "own_label": math.ceil(1.3 * px["own_label"] + 6),
                "label": math.ceil(1.3 * px["label"] + 10)}


LINE_HEIGHT = 1.25       # of a heading and of the numbers, in fonts


def _plotOf(d):
    """The height of a plot for the fonts of a grid: its own; on a page fitted to the window the full fonts, which the page makes smaller."""
    return math.inf if d.get("fit") else max(40, (d.get("plot_height") or 200) - CELL_TODAY)


def _styleCell(fig, look, px):
    """dfdraw's frame, axes, numbers and grid lines for one plot of a grid; its fonts in px."""
    line = round(ptToPx(0.8), 3)
    fig.update(outline_line_color="black", outline_line_width=line, outline_line_alpha=1.0)
    if look["background"] not in (None, "white", "#ffffff"):
        fig.border_fill_color = look["background"]
    fig.title.update(text_font_size=f"{px['heading']:.4g}px", text_font_style="normal", text_color="black")
    for axes, size in ((fig.xaxis, px["x"]), (fig.yaxis, px["y"])):
        for axis in axes:
            axis.update(axis_line_color="black", axis_line_width=line, major_tick_line_color="black", major_tick_line_width=line,
                        major_tick_in=0, major_tick_out=5, major_label_text_color="black", major_label_text_font_size=f"{size:.4g}px",
                        axis_label_text_font_size=f"{px['own_label']:.4g}px", axis_label_text_font_style="normal",
                        axis_label_text_color="black")
    for grid in fig.grid:
        if look["lines"]:
            grid.update(grid_line_color=GRID_LINE_COLOR, grid_line_alpha=look["alpha"], grid_line_width=line, grid_line_dash=look["dash"])
        else:
            grid.grid_line_color = None


def _rowHeadingsDown(texts, px):
    """PHASE_5_7: the headings of the rows as dfdraw writes them, vertical, read downwards. A text that is longer than a low plot gets
    more lines. Returns the text panels and their width in px."""
    longest = max(len(str(t)) for t in texts)
    lines = min(3, math.ceil(0.58 * min(px, ROW_HEADING_FONT) * longest / 70))
    panels = [_facetText(t, vertical=True, size=f"var(--ri-row, {px:.4g}px)", down=True) for t in texts]
    for panel in panels:
        panel.styles = {**panel.styles, "white-space": "normal", "max-height": "100%"}
    return panels, math.ceil(1.3 * px * lines + 4)


def _rowHeadings(texts, size=None):
    """The headings of the rows, horizontal, in at most two lines ("f [0, 1)": the variable, then its bin), so that they
    fit beside low plots. Returns the text panels and their width in px (estimated: 0.58 of the font per letter)."""
    import html
    panels, longest = [], 0
    for text in texts:
        name, _, rest = str(text).partition(" ")
        lines = [name, rest] if rest else [name]
        longest = max(longest, *(len(line) for line in lines))
        panels.append("<br>".join(html.escape(line) for line in lines))
    width = min(170, math.ceil(0.58 * ROW_HEADING_FONT * longest) + 8)
    return [Div(text=t, margin=0, sizing_mode="stretch_width", align="center", disable_math=False,
                styles={"font-size": size or f"{ROW_HEADING_FONT}px", "line-height": "1.15", "text-align": "center",
                        "overflow-wrap": "anywhere"}) for t in panels], width


def _gridToolbar(figures):
    """One toolbar for the whole grid, as Bokeh's gridplot makes it, instead of one in every cell (30 px each)."""
    from bokeh.layouts import group_tools
    from bokeh.models import Toolbar
    tools = [t for f in figures for t in f.toolbar.tools]
    logo = figures[0].toolbar.logo
    for f in figures:
        f.toolbar_location = None
    return Toolbar(tools=group_tools(tools), logo=logo) if tools else None


def gridLabels(grid, d, figures, texts, legends, keys):
    """PHASE_5_7, the control tab "Labels": the texts of a grid that the page can change, and the models that show them. A heading is known
    by its bin, a name of the legend by its bin or curve, not by its text: two bins with one text are told apart, and a saved text never
    reaches another bin. `figures`: {(row, column): figure}; `keys`: {"columns", "rows": the names of the bins, "legends": [(what the
    legend is of, the names of its entries)]}."""
    items, columns, rows = grid.children, keys["columns"], keys["rows"]

    def unique(names):
        """Names that are not known by a bin can be equal: the later ones get a number."""
        return [n if names[:i].count(n) == 0 else f"{n} ({names[:i].count(n) + 1})" for i, n in enumerate(names)]
    titled = [(r, c, f) for (r, c), f in figures.items() if f.title.text.strip()]
    alone = d.get("columnHeadings") is None and bool(rows)                # a heading for each plot of a grid of two variables
    of_plot = unique([(f"{columns[c]}, {rows[r]}" if alone else columns[c]) if columns else f.title.text for r, c, f in titled])
    models = [[f.title, "heading", key] for key, (r, c, f) in zip(of_plot, titled)]
    of_row = [m for m, *_ in items if m.tags[:1] == ["rowHeading"]]
    models += [[m, "row", rows[i] if rows else str(m.tags[1])] for i, m in enumerate(of_row)]
    headings = {key: str(m.tags[1]) if what == "row" else m.text for m, what, key in models}
    models += [[m, m.tags[0], ""] for m, *_ in items if m.tags[:1] in (["xlabel"], ["ylabel"])]
    models += [[axis, key, ""] for key, own, of in (("xlabel", "cellXTitle", "xaxis"), ("ylabel", "cellYTitle", "yaxis"))
               if d.get(own) for f in figures.values() for axis in getattr(f, of)]
    legend_keys = [[f"heading of {of}", unique(names)] for (of, names), _ in zip(keys["legends"], legends)]    # groups, then curves
    legend = {}
    for g, (heading, names) in zip(legends, legend_keys):
        if g["title"]:
            legend[heading] = str(g["title"])
        legend.update({key: e["label"] for key, e in zip(names, g["entries"])})
    return {"models": models, "headings": headings,
            "title": texts[0]["text"], "selection": texts[1]["text"],
            "xlabel": d.get("xTitle") or d.get("cellXTitle") or None, "ylabel": d.get("yTitle") or d.get("cellYTitle") or None,
            "legend": legend, "legend_keys": legend_keys}


def _yTitleWidth(d):
    """The width in px of the column of the common Y title."""
    return 30 if not d.get("look") else _lookRooms(d["look"], _plotOf(d))[1]["label"] + 1


def _compactCells(figures, numbers, d, heading_width, tools_width):
    """PHASE_5_6 group C (dfdraw's rule "space only for what is present"): the borders and the heights of the cells and
    the widths of their columns, so that a cell keeps room only for what it shows and all plot areas have the same
    size. Within a row all cells have the room of the fullest one, within a column too.
    - Two plots with nothing written between them are CELL_GAP px apart, and draw no ticks there; a cell's numbers that
      would touch each other or reach into the neighbour cell are left out (GridLabels).
    - subplot_spacing [w, h], as in dfdraw: the distance of two plots as a part of a plot's width and height; the room
      that the texts need is always kept.
    - figure_margins [left, right, top, bottom], as in dfdraw: where the plots begin and end, as parts of the grid's
      width and height; again the texts keep their room.
    Returns the tracks of the columns and of the rows as CSS lengths, the track of each column and of each row of cells
    (a given distance or margin is an empty track of its own), the borders above and below the plots of each row, and the
    numbers behind the widths of the columns (FitGrid calculates the width of a plot from them)."""
    frame = max(40, (d.get("plot_height") or 200) - CELL_TODAY)
    look = d.get("look")
    px, room_of = _lookRooms(look, _plotOf(d)) if look else (None, {
        "heading": CELL_HEADING, "x": CELL_X_NUMBERS, "y": 60, "own_label": CELL_AXIS_TITLE})
    left_numbers = d.get("min_border_left", room_of["y"])
    spacing, margins = d.get("subplot_spacing"), d.get("figure_margins")
    half = 0 if spacing is not None else CELL_GAP / 2
    nrows, ncols = len(figures), max(len(r) for r in figures)
    left, right = [half] * ncols, [half] * (ncols - 1) + [CELL_EDGE]
    borders = []
    for i, r in enumerate(figures):
        top = room_of["heading"] if any(f.title.text.strip() for f in r) else CELL_EDGE if i == 0 else half
        bottom = (room_of["x"] if any(numbers[(i, j)][0] for j in range(len(r))) else half) \
            + (room_of["own_label"] if d.get("cellXTitle") else 0)
        borders.append([top, bottom])
        for j, f in enumerate(r):
            left[j] = max(left[j], (left_numbers if numbers[(i, j)][1] else CELL_EDGE if j == 0 else half)
                          + (room_of["own_label"] if d.get("cellYTitle") else 0))
    if spacing is not None and ncols > 1:
        left[1:] = [max(left[1:])] * (ncols - 1)                 # one distance between all columns
    for i, r in enumerate(figures):
        for j, f in enumerate(r):
            f.min_border_top, f.min_border_bottom = map(math.ceil, borders[i])
            f.min_border_left, f.min_border_right = math.ceil(left[j]), math.ceil(right[j])
            f.height = frame + f.min_border_top + f.min_border_bottom
            f.title.visible = bool(f.title.text.strip())
            if look:
                _styleCell(f, look, px)
            for vertical, axes in enumerate((f.xaxis, f.yaxis)):
                for axis in axes:
                    axis.minor_tick_line_color = None                # as matplotlib; low plots would be full of them
                    if numbers[(i, j)][vertical]:
                        axis.major_label_policy = GridLabels(plot=f, vertical=bool(vertical))
                    else:                                        # no ticks into the narrow gap
                        if not isinstance(axis, bokeh.models.LogAxis):
                            axis.major_label_text_font_size = "0px"
                        axis.update(major_tick_out=0, minor_tick_out=0, major_tick_line_color=None,
                                    major_label_text_color=None)
    if look and d.get("fit"):                    # PHASE_5_7: the room of larger Y numbers and of a larger Y title (FitGrid.ts)
        tools_width_css = " - var(--ri-room, 0px)"
    else:
        tools_width_css = ""
    # the columns: lead (the Y title and the row headings), an optional margin, the cells, an optional margin, the tools
    lead = (_yTitleWidth(d) if d.get("yTitle") else 0) + heading_width
    room = f"100% - {lead + sum(left) + sum(right) + tools_width:g}px" + tools_width_css
    before = after = "0px"
    if margins is not None:
        before = f"calc(max(0px, {margins[0]:g} * 100% - {lead + left[0]:g}px))"
        after = f"calc(max(0px, {1 - margins[1]:g} * 100% - {right[-1] + tools_width:g}px))"
        room += f" - {before} - {after}"
    width, between = f"({room}) / {ncols}", "0px"
    if spacing is not None and ncols > 1:
        b, w = right[0] + left[1], spacing[0]
        width = f"min(({room}) / {ncols}, ({room} + {(ncols - 1) * b:g}px) / {ncols + (ncols - 1) * w:g})"
        between = f"calc(max(0px, {w:g} * {width} - {b:g}px))"
    cols, col_of = [before] if margins is not None else [], []
    for j in range(ncols):
        if j and spacing is not None:
            cols.append(between)
        col_of.append(len(cols))
        wider = " + var(--ri-left, 0px)" if tools_width_css and any(numbers.get((i, j), (0, 0))[1] for i in range(nrows)) else ""
        cols.append(f"calc({width} + {left[j] + right[j]:g}px{wider})")
    if margins is not None:
        cols.append(after)
    # the rows: --ri-plot is the height of a plot, set by the page (PageFit), else the grid's own
    borders = [[math.ceil(top), math.ceil(bottom)] for top, bottom in borders]
    plot = f"var(--ri-plot, {frame:g}px)"
    rows, row_of = ["var(--ri-above, 0px)"] if margins is not None else [], []
    for i, (top, bottom) in enumerate(borders):
        if i and spacing is not None:
            rows.append(f"calc(max(0px, {spacing[1]:g} * {plot} - {borders[i - 1][1] + top:g}px))")
        row_of.append(len(rows))
        # PHASE_5_7: the page takes the room back that smaller texts do not need
        rows.append(f"calc({plot} + {top + bottom}px" + (f" - var(--ri-less-{i}, 0px))" if look and d.get("fit") else ")"))
    if margins is not None:
        rows.append("var(--ri-below, 0px)")
    between = max((right[j] + left[j + 1] for j in range(ncols - 1)), default=0) if spacing is not None else \
        (sum(left[1:]) + sum(right[:-1])) / max(1, ncols - 1)
    return cols, rows, col_of, row_of, borders, {
        "n": ncols, "left": lead + left[0], "right": right[-1] + tools_width, "between": between,
        "spacing": None if spacing is None else spacing[0], "margins": None if margins is None else list(margins[:2])}


def buildFacetGrid(description, widgetArray, widgetDict):
    """PHASE_5_2 stage 5 (FR-RI-5): figures in a grid, as dfdraw draws a facet grid (its default page):
    - a title over the whole grid ("title", lines split at "\\n");
    - one legend for the grid, in a strip above the cells ("legend": "top", the default); with "none" no grid legend
      and every cell keeps its own legend;
    - column headings over the top row ("columnHeadings"), row headings left of each row ("rowHeadings", vertical), or
      a title per cell ("cellTitles"); otherwise the cells have no title;
    - one X title under the grid and one Y title left of it, vertical ("xTitle", "yTitle"); the cells show none;
    - the same ranges in every cell ("commonX", "commonY", both True by default). PHASE_5_6 group C, dfdraw's common
      rule (specification v0.8, section 3b): "row" or "col" give one range to each row or column, False to each cell.
      The numbers of an axis are left out only where a neighbour with the same range shows them: Y numbers stand at the
      first cell of a row with one Y range, X numbers at the lowest cell of a column with one X range (also when the
      last row is not complete), else at every cell (the compiler's request PH3-7);
    - "cellXTitle", "cellYTitle": an axis title in every cell instead of one for the grid;
    - "compact": a cell keeps room only for what it shows (numbers, a heading, its own axis titles); all plot areas have
      the same size, that of a cell of plot_height with a heading and numbers;
    - the page layout (PHASE_5_6 group C): "subplot_spacing" and "figure_margins" as in dfdraw (see _compactCells); "fit":
      the page gives the plots their height (FitGrid; pageFit); both build the grid "compact";
    - an optional footer under the grid ("footer": a text or a list of lines, e.g. the meaning of each variable);
    - stage 11 (request PH3-5): a text inside a cell ("cellTexts", rows of texts in the shape of "cells"; None or ""
      for none), e.g. "(no data)" where a facet value has no rows, as dfdraw writes it. It is given, not computed from
      the selection. It is drawn in grey in the middle of the cell's plot area, in screen units, and moved there when
      the cell's size changes: on a log axis the middle of the data range is not the middle of the plot area, and a
      zoom or pan does not move it (review of the proposal, finding S11-F1).
    "cells" is the list of rows of figure indices (or names). Every key and count is checked; a wrong one is refused
    by name. Returns the GridBox and its figures."""
    d = description["facetGrid"]
    if not isinstance(d, dict):
        raise ValueError("facetGrid must be a dict with the keys " + ", ".join(repr(k) for k in FACET_GRID_KEYS))
    for key in d:
        if key not in FACET_GRID_KEYS:
            raise ValueError(f"facetGrid: unknown key {key!r}; the accepted keys are "
                             + ", ".join(repr(k) for k in FACET_GRID_KEYS))
    cells = d.get("cells")
    if not isinstance(cells, list) or not cells or not all(isinstance(r, list) and r for r in cells):
        raise ValueError(f"facetGrid: cells must be a list of rows of figure indices; got {cells!r}")
    nrows, ncols = len(cells), max(len(r) for r in cells)
    for key in ("subplot_spacing", "figure_margins"):
        checkLayoutValue(f"facetGrid: {key}", key, d.get(key))
    fit = bool(d.get("fit"))
    if (fit or d.get("subplot_spacing") is not None or d.get("figure_margins") is not None) and not d.get("compact"):
        d = {**d, "compact": True}
    figures = []
    for r in cells:
        row_figures = []
        for c in r:
            f = widgetArray[c] if isinstance(c, int) and 0 <= c < len(widgetArray) else widgetDict.get(c)
            if not isinstance(f, Plot):
                raise ValueError(f"facetGrid: the cell {c!r} is not a figure of the page")
            row_figures.append(f)
        figures.append(row_figures)
    for key, n in (("columnHeadings", ncols), ("rowHeadings", nrows)):
        if d.get(key) is not None and (not isinstance(d[key], list) or len(d[key]) != n):
            raise ValueError(f"facetGrid: {key} must be a list of {n} texts; got {d[key]!r}")
    cell_titles = d.get("cellTitles")
    if cell_titles is not None and (not isinstance(cell_titles, list) or len(cell_titles) != nrows
                                    or any(not isinstance(t, list) or len(t) != len(r) for t, r in zip(cell_titles, cells))):
        raise ValueError(f"facetGrid: cellTitles must have the shape of cells; got {cell_titles!r}")
    cell_texts = d.get("cellTexts")
    if cell_texts is not None:
        if (not isinstance(cell_texts, list) or len(cell_texts) != nrows
                or any(not isinstance(t, list) or len(t) != len(r) for t, r in zip(cell_texts, cells))):
            raise ValueError(f"facetGrid: cellTexts must have the shape of cells (one text or None per cell); "
                             f"got {cell_texts!r}")
        for i, row_texts in enumerate(cell_texts):
            for j, text in enumerate(row_texts):
                if text is not None and not isinstance(text, str):
                    raise ValueError(f"facetGrid: cellTexts: the cell in row {i}, column {j} must be given a text or "
                                     f"None; got {text!r}")
    legend_mode = d.get("legend", "top")
    if legend_mode not in ("top", "none"):
        raise ValueError(f"facetGrid: unknown legend {legend_mode!r}; the accepted values are 'top', 'none'")
    sizing_mode = d.get("sizing_mode", "stretch_width")
    flat = [f for r in figures for f in r]
    share = {"x": d.get("commonX", True), "y": d.get("commonY", True)}
    lowest = {j: i for i, r in enumerate(figures) for j in range(len(r))}        # the last row of each column
    first_of = {}
    for i, r in enumerate(figures):
        for j, f in enumerate(r):
            for axis, get in (("x", lambda g: g.x_range), ("y", lambda g: g.y_range)):
                if share[axis]:
                    key = (axis, i if share[axis] == "row" else j if share[axis] == "col" else None)
                    shared = first_of.setdefault(key, get(f))
                    if get(f) is not shared:
                        _replaceRange(f, get(f), shared)
            f.sizing_mode = "stretch_width"
            if d.get("plot_height") is not None:
                f.height = d["plot_height"]
            f.title.text = " "           # a title line in every cell (empty where none), so that the frames line up
            for axes, text in ((f.xaxis, d.get("cellXTitle")), (f.yaxis, d.get("cellYTitle"))):
                for axis in axes:
                    axis.axis_label = text
    numbers = {}                                     # (row, column) -> whether the cell shows its X and its Y numbers
    for i, r in enumerate(figures):
        for j, f in enumerate(r):
            # every cell keeps the same border for the numbers (min_border_left, min_border_bottom), so that all frames
            # have the same size (with "compact" the borders are set below)
            numbers[(i, j)] = (i == lowest[j] or share["x"] in (False, "row"), j == 0 or share["y"] in (False, "col"))
            if not numbers[(i, j)][0]:
                _hideTickLabels(f.xaxis)
            if not numbers[(i, j)][1]:
                _hideTickLabels(f.yaxis)
            f.min_border_left = d.get("min_border_left", 60)
            f.min_border_bottom = d.get("min_border_bottom", 40)
            if cell_texts is not None and cell_texts[i][j]:
                _cellText(f, cell_texts[i][j])
            if cell_titles is not None:
                f.title.text = str(cell_titles[i][j]) or " "
            elif d.get("columnHeadings") is not None and i == 0:
                f.title.text = str(d["columnHeadings"][j]) or " "
            f.title.align = "center"
    row_headings, heading_width, row_letters = None, 0, 0
    look, right_headings = d.get("look"), False
    if look:                                 # PHASE_5_7: the fonts and rooms of the texts around the cells
        text_px, text_room = _lookRooms(look, _plotOf(d))
    if look and d.get("rowHeadings") is not None:
        position, orientation = d.get("rowPlace") or ("right", "vertical")
        right_headings = position == "right"
        row_letters = max(len(str(t)) for t in d["rowHeadings"]) if orientation == "vertical" else 0
        row_headings, heading_width = _rowHeadingsDown(d["rowHeadings"], text_px["heading"]) if orientation == "vertical" else \
            _rowHeadings(d["rowHeadings"], f"var(--ri-row, {min(text_px['heading'], ROW_HEADING_FONT):.4g}px)")
    elif d.get("rowHeadings") is not None:
        frame = (d.get("plot_height") or 200) - CELL_TODAY
        if d.get("compact") and (fit or any(8 * len(str(t)) > frame for t in d["rowHeadings"])):
            row_headings, heading_width = _rowHeadings(d["rowHeadings"])          # horizontal beside low plots
        else:
            row_headings, heading_width = [_facetText(t, vertical=True) for t in d["rowHeadings"]], 30
    # the page can change the font of vertical row headings (FitGrid.ts)
    heading_column = f"calc({heading_width}px + var(--ri-rowroom, 0px))" if row_letters and d.get("fit") else f"{heading_width}px"
    # the grid: column 0 the Y title, column 1 the row headings, then the cells
    cell_cols, cell_rows, col_of, row_of = ["1fr"] * ncols, None, list(range(ncols)), list(range(nrows))
    toolbar = None
    if d.get("compact"):
        toolbar = _gridToolbar(flat)
        cell_cols, cell_rows, col_of, row_of, borders, columns = _compactCells(
            figures, numbers, d, 0 if right_headings else heading_width,
            (GRID_TOOLBAR if toolbar is not None else 0) + (heading_width if right_headings else 0))
        if heading_width > 30 or look and row_headings:                       # beside the middle of the plot, not of the whole row
            for heading, (top, bottom) in zip(row_headings, borders):
                heading.margin = (top, 0, bottom, 0)
    for heading, text in zip(row_headings or [], d.get("rowHeadings") or []):
        heading.tags = ["rowHeading", str(text)]
    n_cols, n_rows = len(cell_cols), len(cell_rows) if cell_rows else nrows
    children = []
    row0 = 0
    texts_height = 0             # the texts of the grid other than the description, in px: a line is 1.3 fonts high
    line = 1.3 * 4 / 3
    description_model = d.get("description")
    if description_model is not None:        # PHASE_5_6 group C: title, selection and legend by dfdraw's common rule
        description_model.rows = [r[0] for r in figures]
        description_model.headings = [f.title for f in flat if f.title.visible and f.title.text.strip()]
        description_model.rest = (text_room["label"] if look else GRID_AXIS_LABEL) if d.get("xTitle") else 0
        if look:
            description_model.heading_px = round(text_px["heading"], 3)
        children.append((description_model, 0, 0, 1, n_cols + 2))
        row0 += 1
    elif d.get("title"):
        children.append((_facetText(d["title"], size="12pt", bold=True), 0, 0, 1, n_cols + 2))
        texts_height += 12 * line * len(str(d["title"]).split("\n")) + 10
        row0 += 1
    n_legend = 0
    if legend_mode == "top" and description_model is None:
        strip, n_legend = _gridLegend(flat, "stretch_width")
        if n_legend:
            children.append((strip, row0, 2, 1, n_cols))
            texts_height += strip.height
            row0 += 1
    if d.get("yTitle"):
        children.append((_facetText(d["yTitle"], vertical=True, size=f"var(--ri-ylabel, {text_px['label']:.4g}px)" if look else "11pt"),
                         row0, 0, n_rows, 1))
        children[-1][0].tags = ["ylabel"]
    for i, r in enumerate(figures):
        if row_headings is not None:
            children.append((row_headings[i], row0 + row_of[i], 2 + n_cols if right_headings else 1, 1, 1))
        for j, f in enumerate(r):
            children.append((f, row0 + row_of[i], 2 + col_of[j], 1, 1))
    last = row0 + n_rows
    if d.get("xTitle"):
        children.append((_facetText(d["xTitle"], size=f"var(--ri-xlabel, {text_px['label']:.4g}px)" if look else "11pt"), last, 2, 1, n_cols))
        children[-1][0].tags = ["xlabel"]
        texts_height += 1.3 * text_px["label"] + 10 if look else 11 * line + 10
        last += 1
    if d.get("footer"):
        children.append((_facetText(d["footer"], size="8pt", align="left"), last, 0, 1, n_cols + 2))
        texts_height += 8 * line * len(d["footer"] if isinstance(d["footer"], list) else str(d["footer"]).split("\n")) + 10
        last += 1
    cols = [f"calc({_yTitleWidth(d)}px + var(--ri-ytitle, 0px))" if d.get("yTitle") and look and fit else
            f"{_yTitleWidth(d)}px" if d.get("yTitle") else "0px", "0px" if right_headings else heading_column] + cell_cols
    if right_headings:
        cols.append(heading_column)
    if toolbar is not None:
        children.append((toolbar, row0, len(cols), n_rows, 1))
        cols.append(f"{GRID_TOOLBAR}px")
    if not fit:
        rows = None
        if d.get("subplot_spacing") is not None or d.get("figure_margins") is not None:
            rows = ["auto"] * row0 + cell_rows + ["auto"] * (last - row0 - n_rows)
            if d.get("figure_margins") is not None and tuple(d["figure_margins"][2:]) != (1, 0):
                logging.warning("figure_margins: top and bottom are used on a page fitted to the window "
                                "(page_layout='window'); here the grid is as high as its rows")
        return GridBox(children=children, cols=cols, rows=rows, sizing_mode=sizing_mode, name="facet_grid"), flat
    for f in flat:
        f.update(sizing_mode="stretch_both", height=None)
    margins = d.get("figure_margins")
    frame = max(40, d["plot_height"] - CELL_TODAY) if d.get("plot_height") is not None else None
    if description_model is not None:            # until the page has calculated the height: that of the CSS lengths
        description_model.plot = nrows * max(40, (d.get("plot_height") or 200) - CELL_TODAY)
    if look:
        # what the page needs to make the texts smaller with the plots: the fonts in pt, and for each row whether it has a heading,
        # X numbers and axis titles of its cells
        look = {**{k: look[k] for k in ("x", "y", "heading", "label", "own_label", "smallest", "fit_smallest", "background")},
                "rows": [[any(f.title.visible for f in r), any(numbers[(i, j)][0] for j in range(len(r))), bool(d.get("cellXTitle"))]
                         for i, r in enumerate(figures)],
                "left": [j for j in range(ncols) if any(numbers.get((i, j), (0, 0))[1] for i in range(nrows))],
                "ytitles": bool(d.get("cellYTitle")), "cells": figures, "headings": list(dict.fromkeys(f.title.text for f in flat if f.title.visible)),
                "xlabel": d.get("xTitle"), "ylabel": d.get("yTitle"), "row_font": min(look["heading"], ROW_HEADING_FONT * .75) if (
                    d.get("rowPlace") or ("", ""))[1] == "horizontal" else look["heading"], "row_letters": row_letters}
    return FitGrid(look=look, children=children, cols=cols, sizing_mode="stretch_width", name="facet_grid", borders=borders,
                   rows=["auto"] * row0 + cell_rows + ["auto"] * (last - row0 - n_rows), description=description_model,
                   texts_height=texts_height, max_plot_height=frame, columns=columns,
                   row_space=(d.get("subplot_spacing") or (0, 0))[1],
                   margin_top=margins[2] if margins is not None else None,
                   margin_bottom=margins[3] if margins is not None else None), flat


# PHASE_5_3 stage 2: the facet grid drawn from one histogram (proposal v0.9, section 4)
FACET_ENTRY_KEYS = ("facet_by", "group_by", "group_labels", "group_colors", "group_shown", "curve_shown")
# the other options a grid entry may give, each used by the grid (review of step 2, finding C5: any other option of
# the entry is refused by name instead of being ignored)
GRID_ENTRY_KEYS = FACET_ENTRY_KEYS + ("source", "name", "filter", "facetGrid", "visualization_type", "size",
                                      "plot_width", "tools", "x_axis_type", "y_axis_type",
                                      # PHASE_5_6 group B: error bars, minimum entries, group markers, the entry's style
                                      "error", "min_entries", "group_markers", "style",
                                      # PHASE_5_6 delivery 2: a histogram's counts, with dfdraw's parameter names
                                      "histtype", "hist_errors",
                                      # PHASE_5_6 group C: the grid's structure, with dfdraw's parameter names
                                      "ncols", "sharex", "sharey", "share_x", "share_y", "shared_xlabel",
                                      "shared_ylabel", "xlabel", "ylabel", "facet_label_format",
                                      # the texts above the cells
                                      "title", "selection", "auto_title", "legend",
                                      # dfdraw's distances between the plots and margins around them
                                      "subplot_spacing", "figure_margins",
                                      # PHASE_5_7: quantiles of a profile, with dfdraw's parameter names
                                      "quantiles", "quantile_mode")
# PHASE_5_6 delivery 2, several curves in one plot: their names, and what tells them apart (dfdraw's vector_style)
SEVERAL_Y_KEYS = ("curve_labels", "vector_style")
# several selections and several weights, with dfdraw's parameter names
VECTOR_KEYS = ("selection_vector", "weights_vector", "vector_compose", "selection_labels", "weights_labels")
VECTOR_COMPOSE = ("inner", "outer")
# any of these builds the grid by dfdraw's common rule (room only for what is present); without them it is built as before
GRID_STRUCTURE_KEYS = GRID_ENTRY_KEYS[GRID_ENTRY_KEYS.index("ncols"):]
# PHASE_5_6 group B: "scatter+line", dfdraw's profile: per group a marker joined by a line (and error bars when asked)
GRID_TYPES = ("line", "scatter", "scatter+line")
GRID_ERRORS = ("sem", "std", "none")
# one dash per curve (section 4.4: two curves never share one); Bokeh's named dashes, then dash patterns
CURVE_DASHES = ["solid", "dashed", "dotted", "dotdash", "dashdot", [10, 3], [2, 6], [12, 4, 2, 4, 2, 4]]
# a scatter grid (section 4.4, finding C5): one marker per curve, as many as dashes
CURVE_MARKERS = ["circle", "square", "triangle", "diamond", "inverted_triangle", "star", "hex", "plus"]
# several Y: what can tell them apart; the first four are dfdraw's values, the last one is its rule for a second grouping
# variable (marker and line style together)
VECTOR_STYLES = ("color", "linestyle", "marker", "marker+linestyle")
MAX_DENSE_BINS = 10 ** 6
# PHASE_5_6 delivery 2, counts: the Y columns that an entry may name (bin_count is the histogram's own name for the sum of
# the weights, the number of rows without a weight), and dfdraw's kinds of a histogram
COUNT_COLUMNS = {"bin_count": "entries", "entries": "entries", "count": "count"}
HIST_TYPES = ("step", "stepfilled", "bar")


def _isNumberOfBins(cdsDict, parameter):
    """Whether a histogram of the page takes its number of bins, of any axis, from this parameter."""
    return any(parameter in (n if isinstance(n, (list, tuple)) else [n]) for n in (c.get("nbins") for c in cdsDict.values()))


def _countsOf(cdsDict, paramDict, source):
    """PHASE_5_6 delivery 2 (requirement R2): the counts of a histogram without a Y axis. The source of a grid entry is
    usually a profile; where it is a histogram, its axes are X, the facets and the groups, and this makes the "profile" with
    no averaged axis that counts the rows of its bins, by the same code: selections, weights, cuts and shared memory work as
    for a profile. Returns its name; any other source is returned as it is."""
    hist = cdsDict.get(source) if isinstance(source, str) else None
    if (hist or {}).get("type") not in ("histo2d", "histoNd"):
        return source
    name = f"{source}_counts"
    if name not in cdsDict:
        like = {k: v for k, v in hist.items() if not k.startswith("quantile")}
        _, series_kind, method = checkProfileStatistics({**like, "statistics": "dfdraw", "unbinned_projections": True},
                                                        paramDict, cdsDict)
        leave = ("cdsOrig", "cdsFull", "cdsSel", "filters", "legend_field", "marker", "colorZvar", "quantile_algorithm",
                 "quantile_steps")
        cdsDict[name] = {**{k: v for k, v in cdsDict[f"{source}_0"].items() if k not in leave}, "name": name, "axis": -1,
                         "quantiles": [], "sum_range": [], "unbinned": True, "statistics": "dfdraw", "series_kind": series_kind,
                         "quantile_method": method, "counts": True}
    return name


def _facetNames(entry, key):
    """The variables of facet_by or group_by as a list of one or two names; refused by name otherwise."""
    value = entry.get(key)
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names or not all(isinstance(v, str) for v in names):
        raise ValueError(f"{key} must name one or two variables of the histogram; got {value!r}")
    if len(names) > 2:
        raise ValueError(f"{key} names {len(names)} variables {names}; one or two are accepted")
    if len(set(names)) != len(names):
        raise ValueError(f"{key} names a variable twice: {names}")
    return names


def _edgesIncrease(lo, hi, n):
    """HistogramBinEdges.ts edgesIncrease: whether lo + i * (hi - lo) / n, i = 1 ... n - 1, and hi increase strictly."""
    step = (hi - lo) / n
    if not step > 0:
        return False
    previous = lo
    for i in range(1, n + 1):
        edge = hi if i == n else lo + i * step
        if not edge > previous:
            return False
        previous = edge
    return True


def _binEdges(lo, hi, n, what):
    """The edges the histogram uses in the browser (review of step 2, finding C2), so that a heading or a legend
    label names the rows of its bin: HistogramBinEdges.ts numpyRange (two equal ends: [v - 0.5, v + 0.5]; a range
    too narrow for strictly increasing edges: its middle +- 0.5), then uniformBinEdges (lo + i * step, the ends
    pinned). A range that is not finite, not ordered or of infinite width is refused by name."""
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi and math.isfinite(hi - lo)):
        raise ValueError(f"{what}: the range [{lo}, {hi}] must be finite and ordered, with a finite width")
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    elif not _edgesIncrease(lo, hi, n):
        middle = lo + (hi - lo) / 2
        lo, hi = middle - 0.5, middle + 0.5
    step = (hi - lo) / n
    edges = [lo + i * step for i in range(n + 1)]
    edges[0], edges[n] = lo, hi
    return edges


def _edgeTexts(edges):
    """The edges as texts with the fewest significant digits (at least 6) such that each text, read as a number, is
    within a thousandth of a bin width of its edge (finding C2: with 6 digits the edges of [1000000, 1000001] all read
    1e+06; 1000000.25 must not read 1000000.2). Ordinary edges keep their short form (52, 1.7)."""
    width = min(b - a for a, b in zip(edges[:-1], edges[1:]))
    for digits in range(6, 18):
        texts = [f"{e:.{digits}g}" for e in edges]
        if all(abs(float(t) - e) <= 1e-3 * width for t, e in zip(texts, edges)) and len(set(texts)) == len(texts):
            return texts
    return [repr(float(e)) for e in edges]


def _shortEdgeTexts(edges):
    """The edges with as few digits as tell them apart, at least 3: dfdraw's facet.label_format "auto"
    (plots/_facet_label_format.py, _endpoint_map_auto)."""
    for digits in range(3, 18):
        texts = [f"{0. if e == 0 else e:.{digits}g}" for e in edges]
        if len(set(texts)) == len(texts):
            return texts
    return [repr(float(e)) for e in edges]


def _intervalLabel(texts, b):
    """The bin interval [low, high), the last one closed [low, high]; `texts` are the edges as _edgeTexts gives them."""
    close = "]" if b == len(texts) - 2 else ")"
    return f"[{texts[b]}, {texts[b + 1]}{close}"


def _binCount(value, what):
    """A number of bins: a positive whole number (finding C3: 0, -3 and 2.5 were accepted or failed without a name)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or \
            not math.isfinite(float(value)) or not float(value).is_integer() or value < 1:
        raise ValueError(f"{what}: the number of bins must be a positive whole number; got {value!r}")
    return int(value)


def _shownValues(paramDict, key, name, allowed, what):
    """The parameter `name` of a show/hide control (group_shown, curve_shown): it must exist and hold a list whose
    values (and options) are among `allowed` (texts compared, as a multi-select gives them). Returns the shown set."""
    if not isinstance(name, str) or name not in paramDict:
        raise ValueError(f"{key} must name a parameter with a list of {what}; got {name!r}")
    param = paramDict[name]
    if not isinstance(param.get("value"), list):
        raise ValueError(f"{key}: the parameter {name!r} holds {param.get('value')!r}, not a list of {what}")
    allowed = [str(a) for a in allowed]
    for listed in (param["value"], param.get("options") or []):
        wrong = [v for v in listed if str(v) not in allowed]
        if wrong:
            raise ValueError(f"{key}: the parameter {name!r} holds {wrong}, which are not {what} of the grid; the "
                             f"{what} are {allowed}")
    return {str(v) for v in param["value"]}


# dfdraw's places of a legend inside a cell -> Bokeh's; "best" (the place with the fewest points) does not exist in
# Bokeh and would jump with every cut: the upper right
LEGEND_PLACES = {"best": "top_right", "upper right": "top_right", "upper left": "top_left", "lower left": "bottom_left",
                 "lower right": "bottom_right", "right": "center_right", "center left": "center_left",
                 "center right": "center_right", "lower center": "bottom_center", "upper center": "top_center",
                 "center": "center"}
LEGEND_SHORTCUTS = {"shared": {"mode": "shared"}, "above": {"position": "above"}, "all": {"mode": "all"}, True: {"mode": "all"},
                    "inside": {"position": "inside"}, "first": {"mode": "first"}, "none": {"mode": "none"}, False: {"mode": "none"}}
LEGEND_OPTIONS = ("mode", "position", "loc", "title", "symbol", "fontsize", "title_fontsize", "min_fontsize", "max_rows",
                  "ncol", "max_height_fraction", "min_plot_fraction")
TITLE_OPTIONS = ("fontsize", "min_fontsize", "max_rows", "max_chars", "sel_fontsize", "sel_min_fontsize", "sel_max_rows",
                 "sel_max_chars")


def _gridTexts(entry, style, facets, groups, old):
    """PHASE_5_6 group C: the texts above the cells (title, selection, legend) as dfdraw's common rule takes them
    (specification v0.8, sections 2 to 4): each value from the call (title, selection, auto_title={...}, legend=...),
    else from the style, else dfdraw's default. Wrong or contradicting values are refused by name. Returns {"texts",
    "legend"}: legend holds "mode" (shared: above the cells; all, first: inside them; none), its place and its values."""
    in_facets = bool(facets)

    def value(option, key, given, name):
        """One value: `given` (a dictionary of the call) before the style, before the default."""
        v = given[option] if option in given else styleValue(key, NOT_GIVEN, style)
        if isinstance(v, str) and key == "legend.fontsize" and option not in given:          # a size name, such as "large"
            v = fontPoints(v, styleValue("font.size", NOT_GIVEN, style))
        return checkLayoutValue(f"{name} {option}" if option in given else key, key.split(".")[1], v)

    title = {}
    for key in ("title", "selection"):
        if entry.get(key) is not None:
            if not isinstance(entry[key], str):
                raise ValueError(f"facet_by / group_by: {key} must be a text; got {entry[key]!r}")
            title[key] = entry[key]
    if old.get("title"):
        if "title" in title and title["title"] != old["title"]:
            raise ValueError(f"facet_by / group_by: title and facetGrid title are two texts for one title: "
                             f"{title['title']!r}, {old['title']!r}")
        title["title"] = str(old["title"])
    fonts = entry.get("auto_title")
    if fonts is not None:
        if not isinstance(fonts, dict):
            raise ValueError(f"facet_by / group_by: auto_title must be a dictionary of {list(TITLE_OPTIONS)}; got {fonts!r}. "
                             f"The texts themselves are given as title and selection")
        if "parts" in fonts:
            raise ValueError("facet_by / group_by: auto_title: 'parts' chooses the parts of dfdraw's automatic title; "
                             "here the texts are given as title and selection")
        unknown = sorted(str(k) for k in fonts if k not in TITLE_OPTIONS)
        if unknown:
            raise ValueError(f"facet_by / group_by: auto_title: unknown keys {unknown}; the known keys are "
                             f"{list(TITLE_OPTIONS)}")
        if not title:
            raise ValueError("facet_by / group_by: auto_title is used with title or selection")
    fonts = fonts or {}
    texts = []
    for role, part in (("title", ""), ("selection", "sel_")):              # without a text, too: the page can write one (tab "Labels")
        if f"{part}fontsize" in fonts or not in_facets:
            normal = value(f"{part}fontsize", f"auto_title.{part}fontsize", fonts, "auto_title")
        else:
            normal = value("facet_fontsize", "auto_title.facet_fontsize", {}, "auto_title")
            normal = fontPoints(styleValue("axes.titlesize", NOT_GIVEN, style), styleValue("font.size", NOT_GIVEN, style)) if normal is None else normal
        texts.append({"role": role, "text": title.get(role) or "", "fontsize": normal,
                      **{k: value(f"{part}{k}", f"auto_title.{part}{k}", fonts, "auto_title")
                         for k in ("min_fontsize", "max_rows", "max_chars")}})
    given = entry.get("legend")
    if given is not None and not groups:
        raise ValueError("facet_by / group_by: legend is used with group_by or several curves; here is one curve per cell")
    if given is not None and not isinstance(given, dict) and (isinstance(given, (int, float)) and not isinstance(given, bool)
                                                              or not isinstance(given, (str, bool))
                                                              or given not in LEGEND_SHORTCUTS):
        raise ValueError(f"facet_by / group_by: legend {given!r}; one of 'shared', 'above', 'all', 'inside', 'first', "
                         f"'none', True, False, or a dictionary of {list(LEGEND_OPTIONS)}")
    legend = {} if given is None else dict(given) if isinstance(given, dict) else dict(LEGEND_SHORTCUTS[given])
    unknown = sorted(str(k) for k in legend if k not in LEGEND_OPTIONS)
    if unknown:
        raise ValueError(f"facet_by / group_by: legend: unknown keys {unknown}; the known keys are {list(LEGEND_OPTIONS)}")
    mode, position, loc = legend.get("mode"), legend.get("position"), legend.get("loc")
    for name, v, allowed in (("mode", mode, ("shared", "all", "first", "none")), ("position", position, ("above", "inside")),
                             ("loc", loc, tuple(LEGEND_PLACES)), ("symbol", legend.get("symbol"), ("line", "line+marker"))):
        if v is not None and v not in allowed:
            raise ValueError(f"facet_by / group_by: legend {name} {v!r}; one of {list(allowed)}")
    single = mode in ("all", "first") and not in_facets          # one plot: "all" and "first" leave the place open
    if position is not None and mode is not None and not single and (mode in ("shared", "none")) == (position == "inside"):
        raise ValueError(f"facet_by / group_by: legend mode {mode!r} and position {position!r} contradict each other")
    if loc is not None and (mode in ("shared", "none") or position == "above"):
        raise ValueError(f"facet_by / group_by: legend loc {loc!r} is a place inside a cell; the legend is "
                         f"{'above the cells' if mode != 'none' else 'not drawn'}")
    if mode is None or single:               # a shortcut and its dictionary mean the same (specification v0.8, section 3a)
        if position is None and loc is None and (not in_facets or "legend.position" in (style or {})):
            position = styleValue("legend.position", NOT_GIVEN, style)
            if position not in ("above", "inside"):
                raise ValueError(f"legend.position {position!r}; one of 'above', 'inside'")
        mode = "all" if position == "inside" or loc is not None else "shared"
    if old.get("legend") is not None and given is not None and (old["legend"] == "top") != (mode == "shared"):
        raise ValueError(f"facet_by / group_by: legend and facetGrid legend disagree: {given!r}, {old['legend']!r}")
    if given is None and old.get("legend") == "none":
        mode = "first"                       # the older meaning: no legend for the grid, the first cell keeps its own
    if not groups:
        mode = "none"
    size_key = "legend.fontsize"
    if in_facets:
        size_key = "legend.facet_fontsize"          # its old name is replaced when the style is read
    place = loc if loc is not None else styleValue("legend.loc", NOT_GIVEN, style)
    if place not in LEGEND_PLACES:
        raise ValueError(f"legend.loc {place!r}; one of {list(LEGEND_PLACES)}")
    out = {"mode": mode, "location": LEGEND_PLACES[place], "title": legend.get("title", NOT_GIVEN),
           "symbol": legend.get("symbol") or "line+marker", "ncol": checkLayoutValue("legend ncol", "ncol", legend.get("ncol")),
           "fontsize": value("fontsize", size_key, legend, "legend")}
    if out["title"] is not NOT_GIVEN and out["title"] is not None and not isinstance(out["title"], str):
        raise ValueError(f"facet_by / group_by: legend title must be a text or None; got {out['title']!r}")
    for option in ("title_fontsize", "min_fontsize", "max_height_fraction", "min_plot_fraction"):
        out[option] = value(option, f"legend.{option}", legend, "legend")
    # PHASE_5_7: the style's legend.ncol is the smallest number of columns of a legend inside, the call's ncol the exact one
    out["min_ncol"], out["frame"] = styleValue("legend.ncol", NOT_GIVEN, style), styleValue("legend.frameon", NOT_GIVEN, style)
    out["gap"] = styleValue("legend.figure_title_gap_pt", NOT_GIVEN, style)
    # its largest number of rows above the cells and inside them; the call's max_rows is meant for its own place
    for key, rows in (("max_rows_above", "legend.max_rows"), ("max_rows_inside", "legend.inside_max_rows")):
        out[key] = value("max_rows", rows, legend if (key == "max_rows_above") == (mode == "shared") else {}, "legend")
    out["max_rows"] = out["max_rows_above" if mode == "shared" else "max_rows_inside"]
    return {"texts": [t for t in texts if t["text"]], "all_texts": texts, "legend": out}


def _gridStructure(entry, facets, style=None):
    """PHASE_5_6 group C: the options of a grid entry that say how the grid is built, with dfdraw's parameter names
    (specification v0.8, section 3b), each checked and refused by name:
    - ncols: the cells of one facet variable in rows of ncols; left out, all in one row, as before;
    - sharex, sharey (or share_x, share_y): True or "all", False or "none", "row", "col";
    - xlabel, ylabel, and shared_xlabel, shared_ylabel: True one label for the grid, False one per cell, a text;
    - facet_label_format: the numbers in the headings: "auto" (the default: as few digits as tell them apart), None (long
      numbers), or a format, e.g. ".1f".
    A value that the entry does not give comes from the style (facet.sharex, ...), else dfdraw's default holds. The texts
    above the cells (title, selection, legend) are read by _gridTexts.
    Returns {} when none is given, the style has no layout key, and both facet_by and group_by are given (the grid is
    then built as before), else the values to write into the grid's description."""
    style = style or {}
    given = [k for k in GRID_STRUCTURE_KEYS if entry.get(k) is not None] + [k for k in LAYOUT_KEYS if k in style]
    # a page fitted to the window (page_layout) builds every grid by the common rule
    # and so does every grid with several Y, selections or weights, two group variables in the new look, or counts
    # (PHASE_5_6 delivery 2)
    if not given and facets and entry.get("group_by") is not None and entry.get("page_layout") is None \
            and not entry.get("_curves"):
        return {}
    old = entry.get("facetGrid") or {}
    out = {"compact": True, **_gridTexts(entry, style, facets, entry.get("group_by") or entry.get("curve_labels"), old)}
    checkLayoutValue("page.max_cells", "max_cells", styleValue("page.max_cells", NOT_GIVEN, style))
    entry = {**{option: style[key] for option, key in (
        ("sharex", "facet.sharex"), ("sharey", "facet.sharey"), ("shared_xlabel", "facet.shared_xlabel"),
        ("shared_ylabel", "facet.shared_ylabel"), ("facet_label_format", "facet.label_format"),
        ("subplot_spacing", "facet.subplot_spacing"), ("figure_margins", "facet.figure_margins"))
        if key in style and entry.get(option) is None and entry.get(option.replace("share", "share_")) is None}, **entry}
    ncols = entry.get("ncols")
    if ncols is not None:
        if isinstance(ncols, bool) or not isinstance(ncols, numbers.Real) or not math.isfinite(ncols) \
                or not float(ncols).is_integer() or ncols < 1:
            raise ValueError(f"facet_by / group_by: ncols must be a whole number >= 1; got {ncols!r}")
        if len(facets) != 1:
            raise ValueError("facet_by / group_by: ncols is used with one facet variable; with two, the first gives the "
                             "rows and the second the columns")
        out["ncols"] = int(ncols)
    for axis, common, title in (("x", "commonX", "xTitle"), ("y", "commonY", "yTitle")):
        shares = {}
        for key in (f"share{axis}", f"share_{axis}"):
            value = entry.get(key)
            if value is None:
                continue
            if not (isinstance(value, bool) or (isinstance(value, str) and value in ("all", "none", "row", "col"))):
                raise ValueError(f"facet_by / group_by: {key} {value!r}; one of True, False, 'row', 'col' (or 'all', "
                                 f"'none')")
            shares[key] = {"all": True, "none": False}.get(value, value)
        if old.get(common) is not None:
            shares[f"facetGrid {common}"] = old[common]
        if len(set(shares.values())) > 1:
            raise ValueError(f"facet_by / group_by: {' and '.join(shares)} disagree: {list(shares.values())}")
        if shares:
            out[common] = next(iter(shares.values()))
        label, shared = entry.get(f"{axis}label"), entry.get(f"shared_{axis}label")
        if label is not None and not isinstance(label, str):
            raise ValueError(f"facet_by / group_by: {axis}label must be a text; got {label!r}")
        if shared is not None and not isinstance(shared, (bool, str)):
            raise ValueError(f"facet_by / group_by: shared_{axis}label must be True, False or a text; got {shared!r}")
        text = shared if isinstance(shared, str) else label
        if text is not None and old.get(title) not in (None, text):
            raise ValueError(f"facet_by / group_by: {f'shared_{axis}label' if isinstance(shared, str) else f'{axis}label'}"
                             f" and facetGrid {title} are two texts for one label: {text!r}, {old[title]!r}")
        # (one label for the grid, dfdraw's default, or one per cell; its text or None = the variable's name)
        out[f"{axis}label"] = (shared is not False, text if text is not None else old.get(title))
    label_format = entry.get("facet_label_format", "auto")
    if label_format == "auto":
        out["label_format"] = "auto"
    elif label_format is not None and (facets or "facet.label_format" not in style):
        if not facets:
            raise ValueError("facet_by / group_by: facet_label_format is used with facet_by")
        try:
            format(1.0, label_format)
        except (ValueError, TypeError):
            raise ValueError(f"facet_by / group_by: facet_label_format {label_format!r} is not a number format, e.g. "
                             f"'.1f', nor 'auto' (short numbers)") from None
        headings = [k for k in ("columnHeadings", "rowHeadings", "cellTitles") if old.get(k) is not None]
        if headings:
            raise ValueError(f"facet_by / group_by: facet_label_format and facetGrid {headings[0]} are both given; the "
                             f"format is for the headings the grid writes itself")
        out["label_format"] = label_format
    for key in ("subplot_spacing", "figure_margins"):
        if entry.get(key) is not None:
            if old.get(key) not in (None, entry[key]):
                raise ValueError(f"facet_by / group_by: {key} and facetGrid {key} are two values: {entry[key]!r}, {old[key]!r}")
            out[key] = checkLayoutValue(f"facet_by / group_by: {key}", key, entry[key])
    return out


def colorsTitle(group_axes, entry):
    """dfdraw's heading of the legend of the groups: the variables, and the numbers of bins of ranges."""
    return "Colors: " + ", ".join(a["name"] for a in group_axes) + (
        "" if entry.get("group_labels") else f" ({' x '.join(str(a['nbins']) for a in group_axes)} global bins)")


def curvesLabel(names):
    """dfdraw's Y title of several expressions (its _vector_list_label): "<common beginning>*" when they share two or more
    letters, else the list; a long list one name per line, beyond three names shortened."""
    names = list(dict.fromkeys(names))
    if len(names) == 1:
        return names[0]
    prefix = os.path.commonprefix(names).split("\n")[0]       # names of several lines: what their first lines share
    if len(prefix) >= 2:
        return f"{prefix}*"
    joined = ", ".join(names)
    if len(joined) > 40:
        joined = ", ".join(names[:3]) + f", ... (+{len(names) - 3} more)" if len(names) > 3 else ",\n".join(names)
    return f"[{joined}]"


def _curveLook(entry, own, style, curves, labels, groups, vtype):
    """PHASE_5_6 delivery 2: what tells the curves of one plot apart: {"colors", "markers", "dashes"}, each a list with
    one value per curve, or None. `curves`: per curve its numbers (Y, selection, weight), 0 for the first different one.
    - With groups the colour is the groups' (the Architect, 2026-12-26: the convention of the proposal
      "Ranges&Facetting", chapter 5): several Y are told apart by the line style, several selections or weights by the
      marker, one for each different pair (selection, weight). Where only lines, or only markers, are drawn, that one
      tells all curves apart.
    - Without groups each curve has its own colour (dfdraw's rule). When two or more of Y, selection and weight differ,
      the line style also shows the first of them and the marker the others, as far as the cycles reach.
    - vector_style (in the call), else channels.default.vector (in the style), names what tells all curves apart instead.
    Two curves that would look alike are refused by name: the looks are compared, not only the lengths of the cycles."""
    look, name = entry.get("vector_style"), "vector_style"
    if look is None:
        look, name = styleValue("channels.default.vector", NOT_GIVEN, style), "channels.default.vector"
    possible = {"line": ("color", "linestyle"), "scatter": ("color", "marker")}.get(vtype or "line", VECTOR_STYLES)
    if look is not None and look not in VECTOR_STYLES:
        raise ValueError(f"facet_by / group_by: {name} {look!r}; one of {list(VECTOR_STYLES)}")
    if look is not None and look not in possible:
        raise ValueError(f"facet_by / group_by: {name} {look!r} is not visible with visualization_type {vtype or 'line'!r}; "
                         f"one of {list(possible)}")
    if look == "color" and groups:
        raise ValueError(f"facet_by / group_by: {name} 'color': the colour belongs to the groups (group_by); one of "
                         f"{[v for v in possible if v != 'color']}")
    n = len(curves)
    each = list(range(n))
    cycles = {"colors": lambda: paletteColors(style["colors.palette"] if "colors.palette" in style else
                                              styleValue("colors.palette"), n),
              "markers": lambda: [bokehMarker(m) for m in styleValue("channels.cycles.marker", NOT_GIVEN, style)],
              "dashes": lambda: [lineDash(code, styleValue("lines.linewidth", NOT_GIVEN, style))
                                 for code in styleValue("channels.cycles.linestyle", NOT_GIVEN, style)]}
    differ = [i for i in range(3) if len({c[i] for c in curves}) > 1]            # which of Y, selection, weight

    def number(parts):
        """Per curve the number of its different combination of these parts, in the order of the curves."""
        keys = [tuple(c[i] for i in parts) for c in curves]
        return [list(dict.fromkeys(keys)).index(k) for k in keys]

    use, spare = {}, {}                      # the look -> each curve's place in its cycle; spare: shown once more
    if look is not None:
        use = {part: each for part, word in (("colors", "color"), ("markers", "marker"), ("dashes", "linestyle"))
               if word in look}
    elif not groups:
        use = {"colors": each}
        if len(differ) > 1:
            spare = {part: number(parts) for part, parts in (("dashes", differ[:1]), ("markers", differ[1:]))
                     if {"dashes": "linestyle", "markers": "marker"}[part] in possible}
    elif vtype == "scatter+line":
        use = {**({"dashes": number([0])} if 0 in differ else {}),
               **({"markers": number([1, 2])} if {1, 2} & set(differ) else {})}
    elif n > 1:
        use = {"markers" if vtype == "scatter" else "dashes": each}
    if "markers" in use and own.get("group_markers") is not None:
        raise ValueError("facet_by / group_by: group_markers: the marker tells the curves apart here; with vector_style "
                         "'linestyle' it belongs to the groups")
    out = {"colors": None, "markers": None, "dashes": None}
    white = _shades(style, curves) if groups else [0] * n
    words = {"colors": "colours", "markers": "markers", "dashes": "line styles"}
    # with marker and line style together, one of them may repeat as long as no pair does
    together = look == "marker+linestyle"
    for part, places in use.items():
        cycle = cycles[part]()
        if max(places) >= len(cycle) and not together:
            raise ValueError(f"facet_by / group_by: {n} curves in one plot need {max(places) + 1} {words[part]}; the style "
                             f"has {len(cycle)}, and no two curves may look alike. vector_style names another look: "
                             f"{[v for v in possible if v != 'color' or not groups]}. The curves: {labels}")
        out[part] = [cycle[p % len(cycle)] for p in places]
    for part, places in spare.items():
        cycle = cycles[part]()
        if max(places) < len(cycle):
            out[part] = [cycle[p] for p in places]
    def seen(part, value):
        """What the eye sees of a value: two names of one colour are the same."""
        named = getattr(bokeh.colors.named, value.lower(), None) if part == "colors" else None
        return str(value).lower() if named is None else named.to_hex().lower()

    looks = {}
    for v in range(n):
        this = tuple(seen(part, out[part][v]) if out[part] else None for part in out)
        if this in looks:
            raise ValueError(f"facet_by / group_by: the curves {labels[looks[this]]!r} and {labels[v]!r} would look alike ("
                             + ", ".join(f"{words[p]}: {out[p][v]}" for p in out if out[p])
                             + "); give the style different values")
        looks[this] = v
    return {**out, "white": white}


def _shades(style, curves):
    """dfdraw's shades (PHASE_5_7): with groups the colour shows the group, and its shade the selection, or the weight if all curves have
    the same selection. The part of white of each curve: 0 for the first one, colors.shades_lightest for the last one; none with more
    than colors.shades_max of them. `curves`: per curve the numbers of its Y, selection and weight."""
    none = [0] * len(curves)
    if not styleValue("colors.shades", NOT_GIVEN, style):
        return none
    ranks = [c[1] for c in curves]
    ranks = ranks if max(ranks) > 0 else [c[2] for c in curves]
    n = max(ranks) + 1
    if n < 2 or n > styleValue("colors.shades_max", NOT_GIVEN, style):
        return none
    return [styleValue("colors.shades_lightest", NOT_GIVEN, style) * k / (n - 1) for k in ranks]


def _rowExpression(text, key, menus=None, isWhole=None):
    """PHASE_5_6 delivery 2: a selection or a weight as dfdraw writes it (pandas' query: "a > 1 and b < 2", "a > 1 & b < 2",
    "not a", "0 < a < 1", "a in [1, 2]") as the expression RootInteractive calculates for each row, in Python or in the
    browser: "&", "and", "|", "or" join conditions with pandas' order (after the comparisons).
    v0.2: a part of "and", "or", "not" that is no comparison (a column or an alias of 1 and 0, or true and false) is the
    condition "it equals 1", after "not" "it equals 0": a row with a missing value is in neither.
    v0.4 (review C2): "&" and "|" of whole numbers inside a comparison calculate with bits, "(sec & 4) > 0". isWhole tells
    whether a name holds whole numbers (a column, or a parameter that is one number).
    menus: {parameter with options: the parameter that holds the entries' expressions}, for the names used as conditions
    or as the whole weight.
    Returns (the expression, the parts that must be conditions because nothing compares them: [(text, menu or None)])."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"facet_by / group_by: {key}: {text!r}; each value is a column, an alias or an expression, or None")
    try:
        words = [(tokenize.NAME, {"&": "and", "|": "or"}[t.string]) if t.string in ("&", "|") else (t.type, t.string)
                 for t in tokenize.generate_tokens(io.StringIO(text.strip()).readline)]
        tree = ast.parse(tokenize.untokenize(words).strip(), mode="eval")
    except (SyntaxError, tokenize.TokenError) as err:
        raise ValueError(f"facet_by / group_by: {key}: {text!r} is not an expression ({err})") from None
    parts = []

    def joined(values, op):
        out = values[0]
        for v in values[1:]:
            out = ast.BinOp(left=out, op=op(), right=v)
        return out

    def compared(a, op, b):
        return ast.Compare(left=a, ops=[op], comparators=[b])

    def one_of(a, op, b):
        """a in [1, 2]: a == 1 | a == 2. pandas reads "==" and "!=" with a list in the same way."""
        if not isinstance(b, (ast.List, ast.Tuple, ast.Set)):
            raise ValueError(f"facet_by / group_by: {key}: {text!r}: 'in' needs a list of values, for example "
                             f"\"{ast.unparse(a)} in [1, 2]\"")
        inside = isinstance(op, (ast.In, ast.Eq))
        if not b.elts:                       # no value: no row, or every row
            nothing = joined([compared(a, ast.Eq(), a), compared(a, ast.NotEq(), a)], ast.BitAnd)
            return nothing if inside else ast.BinOp(left=ast.Constant(1), op=ast.Sub(), right=nothing)
        return joined([compared(a, ast.Eq() if inside else ast.NotEq(), v) for v in b.elts], ast.BitOr if inside else ast.BitAnd)

    def comparison(node):
        values, out = [value(v) for v in [node.left] + node.comparators], []
        for a, op, b in zip(values, node.ops, values[1:]):
            listed = isinstance(op, (ast.In, ast.NotIn)) or (isinstance(op, (ast.Eq, ast.NotEq))
                                                             and isinstance(b, (ast.List, ast.Tuple, ast.Set)))
            out.append(one_of(a, op, b) if listed else compared(a, op, b))
        return joined(out, ast.BitAnd)

    def condition(node, wanted=True):
        """The rows where the condition is true (wanted), or false."""
        if isinstance(node, ast.BoolOp):
            both = isinstance(node.op, ast.And) == wanted                 # not (a and b): not a or not b
            return joined([condition(v, wanted) for v in node.values], ast.BitAnd if both else ast.BitOr)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
            return condition(node.operand, not wanted)
        if isinstance(node, ast.Compare):
            done = comparison(node)
            # 1 - condition: the same in Python and in the browser
            return done if wanted else ast.BinOp(left=ast.Constant(1), op=ast.Sub(), right=done)
        if isinstance(node, ast.Name) and node.id in (menus or {}):
            parts.append((node.id, node.id))
            node = ast.Name(menus[node.id])
        else:
            node = value(node)
            parts.append((ast.unparse(node), None))
        # v0.4 (review C1): compared directly; "1 * value" made 0 of a missing value that is null
        return compared(node, ast.Eq(), ast.Constant(int(wanted)))

    def whole(node):
        """Whether the node is made of whole numbers only (no condition, no unknown name)."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int) and not isinstance(node.value, bool)
        if isinstance(node, ast.Name):
            return isWhole is not None and isWhole(node.id)
        if isinstance(node, ast.BoolOp):
            return all(whole(v) for v in node.values)
        if isinstance(node, ast.BinOp):
            return not isinstance(node.op, ast.Div) and whole(node.left) and whole(node.right)
        return isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert)) and whole(node.operand)

    def bits(node):
        """Whether "&" or "|" joins the bits of numbers: all are whole numbers, or one is a number such as 4 (not 0 or 1)."""
        return isinstance(node, ast.BoolOp) and (whole(node) or any(
            isinstance(v, ast.Constant) and whole(v) and v.value not in (0, 1) for v in node.values))

    class Values(ast.NodeTransformer):
        def generic_visit(self, node):
            if bits(node):
                # the review of GPT43.RI: inside "&" and "|" of numbers, "~4" turns the bits; it is not "not"
                parts = [ast.UnaryOp(op=v.op, operand=value(v.operand)) if isinstance(v, ast.UnaryOp)
                         and isinstance(v.op, ast.Invert) and whole(v.operand) else value(v) for v in node.values]
                return joined(parts, ast.BitAnd if isinstance(node.op, ast.And) else ast.BitOr)
            if isinstance(node, (ast.BoolOp, ast.Compare)) or (isinstance(node, ast.UnaryOp)
                                                               and isinstance(node.op, (ast.Not, ast.Invert))):
                return condition(node)
            return super().generic_visit(node)

    def value(node):
        return Values().visit(node)

    body = tree.body
    if isinstance(body, ast.Name) and body.id in (menus or {}):
        parts.append((body.id, body.id))
        body = ast.Name(menus[body.id])
    else:
        body = value(body)
        done = not bits(tree.body) and (isinstance(tree.body, (ast.Compare, ast.BoolOp)) or (
            isinstance(tree.body, ast.UnaryOp) and isinstance(tree.body.op, (ast.Not, ast.Invert))))
        if key == "selection_vector" and not done:
            parts.append((ast.unparse(body), None))
    return ast.unparse(body), parts


def _vectorOf(entry, key):
    """selection_vector or weights_vector as a list of texts or None (all rows, no weight); not given: [None]."""
    value = entry.get(key)
    if value is None:
        return [None]
    value = list(value) if isinstance(value, (list, tuple)) else [value]
    if not value:
        raise ValueError(f"facet_by / group_by: {key} is an empty list")
    return [None if _isNone(v) else v for v in value]


def _checkRows(cdsDict, table, expression, parts, text, key, median):
    """What can be checked in Python: a selection holds only true and false (or 1 and 0), also each part of it that nothing
    compares, and a weight is not negative when a median is asked for. Returns the parts that only the browser calculates
    (an alias, a slider): the profile checks them there."""
    data = (cdsDict.get(table) or {}).get("data")

    def values(of):
        """The values without the missing ones; None: the browser calculates them."""
        names = {node.id for node in ast.walk(ast.parse(of, mode="eval")) if isinstance(node, ast.Name)}
        if data is None or not all(v in data or v in math_functions for v in names):
            return None
        try:
            out = np.asarray(evaluateRows(compile(of, of, "eval"), {v: data[v] for v in names if v in data},
                                          {"__builtins__": {}}))
        except Exception as err:
            raise ValueError(f"facet_by / group_by: {key}: {text!r} cannot be calculated from the table's columns "
                             f"({type(err).__name__}: {err})") from None
        if out.dtype.kind not in "biuf":
            raise ValueError(f"facet_by / group_by: {key}: {of!r} is not a number or a condition ({out.dtype})")
        return out[~np.isnan(out)] if out.dtype.kind == "f" else out

    in_browser = []
    for part in parts:
        found = values(part)
        if found is None:
            in_browser.append(part)
        elif not np.isin(found, (0, 1)).all():
            raise ValueError(f"facet_by / group_by: {key}: {part!r} has values other than true and false (1 and 0); a selection "
                             f"is a condition, for example \"{part if part.isidentifier() else f'({part})'} > 0\"")
    found = values(expression)
    if key == "weights_vector" and median and found is not None and (found < 0).any():
        raise ValueError(f"facet_by / group_by: weights_vector: {text!r} has negative values; a weighted median needs "
                         f"weights >= 0")
    return in_browser


class _MenuEvents(list):
    """The events of a parameter that holds the expressions of a menu's entries: each event is given to the menu, and gets
    the expression of the chosen entry as its value."""
    def __init__(self, menu, expressions):
        super().__init__()
        self.menu, self.expressions = menu, expressions

    def append(self, event):
        super().append(event)
        from bokeh.models import CustomJS
        attribute, callback = event
        self.menu.setdefault("subscribed_events", []).append([attribute, CustomJS(
            args={**callback.args, "entries_of_menu": self.expressions},
            code="const chosen = entries_of_menu.find(e => e[0] === String(this.value ?? 'None'));\n"
                 "if (chosen != null) (function() {" + callback.code + "\n}).call({value: chosen[1]})")])


def _readSelection(cdsDict, paramDict, table, text, key, median):
    """v0.2: the text of a selection or a weight, read and checked. A parameter with options as a condition, or as the whole
    weight, is a menu: each option is treated as an entry of the list (None, "a & b", "not a"); a second parameter holds
    the options' expressions. Returns (the expression, what the profile must check in the browser: [[part, name for the
    message, menu or None, option or None]], the menu that is the whole weight or None)."""
    second = {name: f"{name}_as_{'condition' if key == 'selection_vector' else 'weight'}" for name, p in paramDict.items()
              if p.get("options") is not None and not isinstance(p.get("value"), list)}
    data = (cdsDict.get(table) or {}).get("data")

    def isWhole(name):
        if name in paramDict:
            value = paramDict[name].get("value")
            return paramDict[name].get("options") is None and isinstance(value, (int, float)) and float(value).is_integer()
        return data is not None and name in data and getattr(getattr(data[name], "dtype", None), "kind", "") in ("i", "u")
    expression, parts = _rowExpression(text, key, second, isWhole)
    check = [[p, text, None, None] for p in _checkRows(cdsDict, table, expression, [p for p, menu in parts if menu is None],
                                                       text, key, median)]
    menus = list(dict.fromkeys(menu for _, menu in parts if menu is not None))
    for menu in menus:
        expressions = []
        for option in paramDict[menu]["options"]:
            if _isNone(option):
                expressions.append([str(option), "1"])
                continue
            made, of_option = _rowExpression(str(option), key, isWhole=isWhole)
            check += [[p, str(option), menu, str(option)] for p in
                      _checkRows(cdsDict, table, made, [p for p, _ in of_option], str(option), key, median)]
            expressions.append([str(option), made])
        if second[menu] not in paramDict:
            now = dict(expressions).get(str(paramDict[menu]["value"]))
            if now is None:
                raise ValueError(f"facet_by / group_by: {key}: the value {paramDict[menu]['value']!r} of the parameter {menu!r} "
                                 f"is not one of its options {paramDict[menu]['options']}")
            paramDict[second[menu]] = {"name": second[menu], "value": now, "options": list(dict.fromkeys(e for _, e in expressions)),
                                       "subscribed_events": _MenuEvents(paramDict[menu], expressions)}
    return expression, check, menus[0] if expression in second.values() else None


def _smallest(column):
    """A calculated selection or weight in the smallest size that holds exactly the same numbers: 1 byte per row for a
    selection, 4 for one multiplied with a weight of 32 bits; before, 4 and 8 bytes."""
    values = np.asarray(column)
    if values.dtype.kind not in "iuf" or values.dtype.itemsize < 4:
        return column
    for size in (np.uint8, np.float32):
        if values.dtype == size:
            break
        with np.errstate(invalid="ignore", over="ignore"):
            smaller = values.astype(size)
        if np.array_equal(smaller, values, equal_nan=values.dtype.kind == "f") and not (size == np.uint8 and np.signbit(values).any()):
            return smaller
    return column


def _isNone(value):
    """An entry that means all rows, or no weight."""
    return value is None or (isinstance(value, str) and value.strip().lower() == "none")


def _profileOfSeries(cdsDict, paramDict, source, wanted, grid):
    """The profile `source` for several selections and weights: a second histogram with the same axes and options, whose
    weight is a list with one series per wanted (selection, weight). The series share the bins of the rows, which are
    calculated once. Returns (the name of its profile, {(selection, weight): series})."""
    projection = cdsDict[source]
    hist = cdsDict[projection["source"]]
    own = hist.get("weights")
    if own in paramDict:
        raise ValueError(f"facet_by / group_by: the histogram {hist['name']!r} takes its weight from the parameter {own!r}; "
                         f"with selection_vector or weights_vector write the weights into weights_vector")
    own_kind = (hist.get("series_kind") or {}).get(str(own), "weighted")
    counts = bool(projection.get("counts"))
    median = bool(hist.get("quantiles")) and not counts
    series, kinds, conditions, unweighted, read = {}, {}, [], [], {}

    for selection, weight in wanted:
        factors, check, menu = [], [], None
        for text, key in ((selection, "selection_vector"), (weight, "weights_vector")):
            if text is not None:
                if (text, key) not in read:
                    read[(text, key)] = _readSelection(cdsDict, paramDict, hist.get("source"), text, key, median)
                expression, of_text, menu = read[(text, key)]
                factors.append(expression)
                check += of_text
        if not factors:
            series[(selection, weight)] = own
        else:
            # a number first: the browser's product of a condition and a number is false, not 0, where the condition fails;
            # 1 or 1.0, so that one column as a selection and as a weight are two series, each with its own statistics
            series[(selection, weight)] = "*".join(["1" if weight is None else "1.0"] +
                                                   [f"({f})" for f in factors + ([own] if own is not None else [])])
        text = str(series[(selection, weight)])
        kinds[text] = "weighted" if weight is not None or (own is not None and own_kind == "weighted") else "unweighted"
        conditions += [[text] + c for c in check]
        if weight is not None and menu is not None and not (own is not None and own_kind == "weighted"):
            # the menu's entry "None": the statistics without a weight
            unweighted.append([text, menu, [str(o) for o in paramDict[menu]["options"] if _isNone(o)]])
    values = list(dict.fromkeys(series.values()))
    # names that an expression can hold: the profile's columns are found by them
    name = re.sub(r"\W", "_", f"{hist['name']}_of_{grid}", flags=re.ASCII)
    while name in cdsDict or f"{name}_weights" in paramDict:
        name += "_"
    parameter = f"{name}_weights"
    leave = ("cdsOrig", "cdsFull", "cdsSel", "filters", "sources", "legend_field", "marker", "colorZvar")
    copied = {k: v for k, v in hist.items() if k not in leave}
    if isinstance(copied.get("quantile_method"), dict):
        copied.pop("quantile_method")        # one rule per series: of the histogram's own series
    if counts:                               # rows are counted; nothing is averaged
        copied = {k: v for k, v in copied.items() if not k.startswith("quantile")}
        copied.update({"statistics": "dfdraw", "unbinned_projections": True})
    axis = "counts" if counts else projection["axis"]
    copied.update({"name": name, "weights": parameter, "series_kind": kinds, "series_of_grid": True})
    paramDict[parameter] = {"name": parameter, "value": values, "options": values, "subscribed_events": []}
    statistics, series_kind, method = checkProfileStatistics(copied, paramDict, cdsDict)
    cdsDict[name] = copied
    cdsDict[f"{name}_{axis}"] = {
        **{k: v for k, v in projection.items() if k not in leave}, "name": f"{name}_{axis}", "source": name,
        "weights": parameter, "statistics": statistics, "series_kind": series_kind, "quantile_method": method,
        "conditions": conditions, "unweighted_entries": unweighted}
    return f"{name}_{axis}", {k: str(v) for k, v in series.items()}


def _checkSeveralCurves(variables, entry, cdsDict, paramDict):
    """PHASE_5_6 delivery 2: a grid entry with several curves in each plot, from three lists:
    - several Y: `source` and Y are lists of one length, or one of them is a single value used for all: Y number i is the
      column Y[i] of the profile source[i]. Each Y has its own histogram, so a row that misses one Y still counts for the
      others;
    - selection_vector: conditions on the rows (columns, aliases or expressions; None: all rows);
    - weights_vector: weights of the rows (None: no weight).
    vector_compose "inner" (the default): curve i takes the i-th Y, selection and weight; a list of one value counts for
    all curves. "outer": every combination, Y outermost, then the selection, then the weight. A selection is joined to the
    page's cuts, a weight multiplied with the histogram's own.
    Each profile is checked as a grid of its own; then X, the facets and the groups must be the same. Returns the grid's
    description, as checkFacetGridEntry, with "curves": one description per curve."""
    own = variables[-1] if isinstance(variables[-1], dict) else {}
    sources = entry["source"] if isinstance(entry.get("source"), list) else [entry.get("source")]
    sources = [_countsOf(cdsDict, paramDict, s) for s in sources]
    ys = variables[1] if isinstance(variables[1], list) else [variables[1]]
    if not sources or not ys:
        raise ValueError(f"facet_by / group_by: an empty list; got source {entry.get('source')!r}, Y {variables[1]!r}")
    n = max(len(sources), len(ys))
    if len(sources) not in (1, n) or len(ys) not in (1, n):
        raise ValueError(f"facet_by / group_by: several Y are pairs in the order of the lists: {len(sources)} sources "
                         f"{sources} and {len(ys)} Y columns {ys}; give lists of one length, or one value for all")
    pairs = list(zip(sources * n if len(sources) == 1 else sources, ys * n if len(ys) == 1 else ys))
    selections, weights = _vectorOf(entry, "selection_vector"), _vectorOf(entry, "weights_vector")
    compose = entry.get("vector_compose") or "inner"
    if compose not in VECTOR_COMPOSE:
        raise ValueError(f"facet_by / group_by: vector_compose {compose!r}; one of {list(VECTOR_COMPOSE)}")
    names = {}
    for key, of, values, nothing in (("selection_labels", "selection_vector", selections, "all rows"),
                                     ("weights_labels", "weights_vector", weights, "no weight")):
        given = entry.get(key)
        if given is not None and (entry.get(of) is None or not isinstance(given, (list, tuple)) or len(given) != len(values)):
            raise ValueError(f"{key} must be a list with one name per value of {of} ({len(values)}); got {given!r}")
        names[of] = [str(w) for w in given] if given is not None else [nothing if v is None else str(v) for v in values]
    lengths = [len(pairs), len(selections), len(weights)]
    if compose == "outer":
        order = list(itertools.product(*[range(k) for k in lengths]))
    else:
        n = max(lengths)
        if any(k not in (1, n) for k in lengths):
            raise ValueError(f"facet_by / group_by: {lengths[0]} Y, {lengths[1]} selections and {lengths[2]} weights: they are "
                             f"combined in the order of the lists, so give lists of one length or one value for all; "
                             f"vector_compose 'outer' draws all combinations")
        order = [tuple(0 if k == 1 else i for k in lengths) for i in range(n)]
    n = len(order)
    # each profile with the selections and weights it needs, as series of one second histogram
    vectors = entry.get("selection_vector") is not None or entry.get("weights_vector") is not None
    profiles, checked = {}, {}
    single = {k: v for k, v in own.items() if k not in SEVERAL_Y_KEYS + VECTOR_KEYS + ("curve_shown",)}

    def described(source, y):
        """The profile's description, checked as a grid of its own."""
        # the labels are put into the entry so that the layout knows of several curves (a legend without groups)
        one = {**{k: w for k, w in entry.items() if k not in VECTOR_KEYS + ("curve_shown",)}, "source": source,
               "curve_labels": (entry.get("curve_labels") or ["several"]) if n > 1 else None, "_curves": n}
        return checkFacetGridEntry([variables[0], [y], {**single, "source": source}], one, cdsDict, paramDict, several=True)

    curves = []
    for i, j, k in order:
        source, y = pairs[i]
        if (source, y) not in checked:
            checked[(source, y)] = described(source, y)
            if len(checked[(source, y)]["series"]) > 1:
                raise ValueError(f"facet_by / group_by: the profile {source!r} has several weights "
                                 f"{checked[(source, y)]['series']} of its own; write them into weights_vector instead")
        one = checked[(source, y)]
        if vectors:
            if source not in profiles:
                wanted = list(dict.fromkeys((selections[b], weights[c]) for a, b, c in order if pairs[a][0] == source))
                profiles[source] = _profileOfSeries(cdsDict, paramDict, source, wanted, entry.get("name", f"grid_{source}"))
            of_series, series = profiles[source]
            one = {**one, "source": of_series, "weight": series[(selections[j], weights[k])]}
        curves.append(one)
    first = curves[0]
    checkNumberOfLines(first["style"], n * first["n_groups"] * int(np.prod([a["nbins"] for a in first["facets"]] or [1])))
    for (i, _, _), other in list(zip(order, curves))[1:]:
        for what, a, b in [("X", first["x_label"], other["x_label"])] + [
                (f"the {name}", [(x["name"], x["nbins"], list(x["edges"])) for x in first[key]],
                 [(x["name"], x["nbins"], list(x["edges"])) for x in other[key]]) for key, name in
                (("facets", "facet variables"), ("groups", "group variables"))] + [
                ("the X axis", first["x_bins"], other["x_bins"])]:
            if a != b:
                raise ValueError(f"facet_by / group_by: several Y need one X, one set of facets and one of groups; {what} of "
                                 f"{pairs[0][0]!r}: {a}, of {pairs[i][0]!r}: {b}")

    def number(values):
        """Each value's number among the different ones."""
        return [list(dict.fromkeys(values)).index(v) for v in values]

    # the different Y, selections and weights; the names of the curves say only what differs. (A curve written twice is
    # drawn twice: then each place in the list of Y counts as one more Y)
    parts = list(zip(number([pairs[i] for i, _, _ in order]), number([selections[j] for _, j, _ in order]),
                     number([weights[k] for _, _, k in order])))
    if len(set(parts)) != n:
        parts = [(v, p[1], p[2]) for v, p in enumerate(parts)]
    differ = [len({p[i] for p in parts}) > 1 for i in range(3)]
    n_y = len({p[0] for p in parts})
    y_names = [c["y_name"] for c in curves]
    if len(set(y_names)) != n_y:
        y_names = [c["y_label"] for c in curves]
    labels = entry.get("curve_labels")
    if labels is None:
        labels = [", ".join(t for t, use in zip((y_names[v], names["selection_vector"][j], names["weights_vector"][k]), differ)
                            if use) or y_names[v] for v, (_, j, k) in enumerate(order)]
        if len(set(labels)) != n:
            raise ValueError(f"facet_by / group_by: the curves have the names {labels}; give curve_labels, a list of "
                             f"different names")
    elif not isinstance(labels, list) or len(labels) != n or len(set(map(str, labels))) != n:
        raise ValueError(f"curve_labels must be a list of {n} different names, one per curve; got {labels!r}")
    labels = [str(w) for w in labels]
    vtype = "line" if first["histtype"] else entry.get("visualization_type")          # a histogram's outline is a line
    look = _curveLook(entry, own, first["style"], parts, labels, first["groups"], vtype)
    if first["two"]:                         # two group variables: colour, marker and line style are taken; no shades, as in dfdraw
        look["white"] = [0] * n
    if first["histtype"] and look["colors"]:
        look["dashes"] = None                # the colour is enough, as in dfdraw; dashes make short steps hard to see
    two = first["two"] and _twoGroupsLook(entry, first["style"], first["groups"], vtype,
                                          [part for part in ("markers", "dashes") if look[part]], first["histtype"])
    shown = set(labels) if entry.get("curve_shown") is None else \
        _shownValues(paramDict, "curve_shown", entry["curve_shown"], labels, "curves")
    # the Y title (dfdraw's rule, curvesLabel): one Y by its own title; several Y by the names given, if nothing else differs,
    # else by the variables of one statistic; else by the titles of the Y
    titles = [c["y_label"] for c in curves]
    y_labels = {c: curvesLabel([one["y_labels"][c] for one in curves]) for c in first["y_labels"]}
    if n_y > 1 and not vectors and entry.get("curve_labels") is not None:
        titles, y_labels = labels, {}
    elif n_y > 1 and len({y for _, y in pairs}) == 1:
        titles, y_labels = y_names, {}
    heading = [w for w, use in zip(("variable", "selection", "weight"), differ) if use]
    return {**first, "series": labels, "shown_curves": shown, "curves": curves, "look": look, "two": two,
            "curves_title": ", ".join(heading).capitalize(),
            "y_label": curvesLabel(titles), "y_labels": y_labels,
            "central": first["central"] if len({c["central"] for c in curves}) == 1 else None}


def _histogramType(own, entry, counts, vtype, style):
    """PHASE_5_6 delivery 2 (requirement R17): how the counts are drawn: one of HIST_TYPES, or None for lines or markers
    through the counts (visualization_type). Left out both: dfdraw's hist.histtype."""
    for key in ("histtype", "hist_errors"):
        if not counts and own.get(key):
            raise ValueError(f"facet_by / group_by: {key} is used with the counts of a histogram; the source "
                             f"{own.get('source')!r} is a profile")
    if own.get("hist_errors") not in (None, True, False):
        raise ValueError(f"facet_by / group_by: hist_errors must be True or False; got {own['hist_errors']!r}")
    if not counts:
        return None
    given = entry.get("histtype")
    if given is not None and vtype is not None:
        raise ValueError(f"facet_by / group_by: histtype {given!r} and visualization_type {vtype!r} are two ways to draw the "
                         f"counts; give one of them")
    if vtype is not None:
        return None
    kind = given if given is not None else styleValue("hist.histtype", NOT_GIVEN, style)
    if kind not in HIST_TYPES:
        raise ValueError(f"facet_by / group_by: histtype {kind!r}; one of {list(HIST_TYPES)}")
    return kind


def _pairsOf(hist, hvars, groups):
    """The number of combinations of two group variables; 0 where the numbers of bins are not known yet."""
    nbins = hist.get("nbins")
    try:
        n = [int(nbins[hvars.index(v)] if isinstance(nbins, list) else nbins) for v in groups]
    except (TypeError, ValueError, IndexError):
        return 0
    return n[0] * n[1]


def _twoGroupsLook(entry, style, group_axes, vtype, used, histtype=None):
    """PHASE_5_6 delivery 2 (requirement R14, dfdraw's PHASE_13_120, sections 6 and 7): two group variables. All combinations
    are drawn: the first variable gives the colour, the second one the marker and the line style together. With several Y the
    line style is theirs, with several selections or weights the marker (`used`): the second variable then has the other one.
    Two legends name the two variables. Options for two variables: group_labels [[names of the first], [names of the second]]
    (one of them may be None), group_colors one per bin of the first, group_markers one per bin of the second.
    No colour, marker or line style has two meanings: more bins than the style has are refused by name."""
    first, second = group_axes
    n0, n1 = first["nbins"], second["nbins"]
    names = [first["name"], second["name"]]
    possible = {"line": ["dashes"], "scatter": ["markers"]}.get(vtype or "line", ["markers", "dashes"])
    free = [part for part in possible if part not in used]
    words = {"markers": "marker", "dashes": "line style"}
    if not free:
        raise ValueError(f"facet_by / group_by: two group variables {names} together with several curves: the "
                         f"{' and the '.join(words[p] for p in used if p in possible)} tell the curves apart, so nothing is left "
                         f"for {names[1]!r}. Use it as a facet variable, or draw fewer lists")
    labels = entry.get("group_labels")
    if labels is None:
        labels = [None, None]
    if len(labels) != 2 or not all(v is None or (isinstance(v, (list, tuple)) and len(v) == n) for v, n in zip(labels, (n0, n1))):
        raise ValueError(f"group_labels: with two group variables a list of two lists, {n0} names for {names[0]!r} and {n1} for "
                         f"{names[1]!r} (None: the bins), or one name for each of the {n0 * n1} pairs; got {labels!r}")
    given = [v is not None for v in labels]
    labels = [[str(t) for t in v] if v is not None else [_intervalLabel(a["texts"], b) for b in range(a["nbins"])]
              for v, a in zip(labels, group_axes)]
    colors, markers = entry.get("group_colors"), entry.get("group_markers")
    if colors is None:
        many = styleValue("page.many_groups", NOT_GIVEN, style)
        colors = paletteColors(style["colors.palette"], n0) if "colors.palette" in style else \
            groupColors(styleValue("colors.palette"), n0, "tab20" if many is None else many)
        colors = list(dict.fromkeys(colors))
        if n0 > len(colors):
            raise ValueError(f"facet_by / group_by: {names[0]!r} has {n0} bins, the style has {len(colors)} colours; no colour is "
                             f"used twice. Give group_colors, or a longer colors.palette")
    elif len(colors) != n0:
        raise ValueError(f"group_colors has {len(colors)} entries; with two group variables one for each of the {n0} bins of "
                         f"{names[0]!r}, or one for each of the {n0 * n1} pairs")
    width = styleValue("hist.linewidth" if histtype else "lines.linewidth", NOT_GIVEN, style)
    dashes = [lineDash(code, width) for code in dict.fromkeys(styleValue("channels.cycles.linestyle", NOT_GIVEN, style))]
    if markers is not None:
        if "markers" not in free:
            raise ValueError(f"facet_by / group_by: group_markers: the marker tells the curves apart here; {names[1]!r} has the "
                             f"line style")
        if len(markers) != n1:
            raise ValueError(f"group_markers has {len(markers)} entries; with two group variables one for each of the {n1} bins of "
                             f"{names[1]!r}, or one for each of the {n0 * n1} pairs")
        markers = [bokehMarker(m) for m in markers]
    else:
        markers = list(dict.fromkeys(bokehMarker(m) for m in styleValue("channels.cycles.marker", NOT_GIVEN, style)))
    room = len(markers) if "markers" in free else len(dashes)
    if n1 > room:
        raise ValueError(f"facet_by / group_by: {names[1]!r} has {n1} bins, the style has {room} "
                         f"{words[free[0]]}s; none is used twice. Exchange the two variables, or give the style more "
                         f"(channels.cycles.{'marker' if 'markers' in free else 'linestyle'})")

    def bins(axis, named):
        return "" if named else f" ({axis['nbins']} bin{'' if axis['nbins'] == 1 else 's'})"
    word = {("markers", "dashes"): "Markers and line styles", ("markers",): "Markers", ("dashes",): "Line styles"}[tuple(free)]
    return {"colors": list(colors[:n0]), "markers": markers[:n1] if "markers" in free else None,
            "dashes": [dashes[k % len(dashes)] for k in range(n1)] if "dashes" in free else None, "labels": labels,
            "titles": [f"Colors: {names[0]}{bins(first, given[0])}", f"{word}: {names[1]}{bins(second, given[1])}"]}


def checkNumberOfLines(style, n):
    """The safeguard page.max_lines (its old name: grid.max_lines): a grid with more curves in all its plots is refused."""
    most = styleValue("page.max_lines", NOT_GIVEN, style)
    if most is not None and n > most:
        raise ValueError(f"facet_by / group_by: the grid has {n} curves in all its plots; at most {most} are drawn (the style's "
                         f"page.max_lines)")


def _yLabel(projection, column, name):
    """The Y title of a column of a profile, as dfdraw's: <y>, median(y)."""
    level = re.fullmatch(r"quantile_(\d+)", column)
    levels = projection.get("quantiles") or []
    if level is not None and int(level.group(1)) < len(levels) and levels[int(level.group(1))] == .5:
        return f"median({name})"
    return f"<{name}>" if column == "mean" else f"{column}({name})"


def _quantileColumn(cdsDict, paramDict, source, level=.5):
    """PHASE_5_7: the column of a quantile of a profile with dfdraw's statistics; a level that is not there is added to the profile. It
    costs nothing: a page calculates a quantile when it is drawn. ValueError: such a profile has no quantiles (negative weights)."""
    projection = cdsDict[source]
    levels = list(projection.get("quantiles") or [])
    if level not in levels:
        checkProfileStatistics({**cdsDict[projection["source"]], "quantiles": [level]}, paramDict, cdsDict)
        levels.append(level)
        projection["quantiles"] = levels
        if "cdsOrig" in projection:          # an earlier figure has made the profile
            for profile in getattr(projection["cdsOrig"], "sources", None) or [projection["cdsOrig"]]:
                profile.quantiles = levels
    return f"quantile_{levels.index(level)}"


def checkFacetGridEntry(variables, entry, cdsDict, paramDict, several=False):
    """PHASE_5_3 stage 2 (proposal v0.9, section 4.9): a figure entry with facet_by / group_by, checked in Python
    before the page is written; each wrong description is refused with a ValueError that names the wrong key,
    variable or value. Returns the grid's description: the projection, its histogram, X, the facet and group axes
    (histogram axis numbers) with their numbers of bins and edges, and the weight series (curves)."""
    # finding C5: an option of the entry's own description that the grid does not use is refused by name; the
    # options of a group of figures (a dict alone in the figure array) are not checked, they serve other figures too
    own = variables[-1] if isinstance(variables[-1], dict) else {}
    # PHASE_5_6 delivery 2: lists of sources or of Y columns, selections and weights are several curves, each checked as
    # a grid of its own (several=True)
    if not several and (any(isinstance(v, list) and len(v) > 1 for v in (entry.get("source"), variables[1]))
                        or any(entry.get(k) is not None for k in ("selection_vector", "weights_vector"))):
        return _checkSeveralCurves(variables, entry, cdsDict, paramDict)
    if not several:
        if isinstance(entry.get("source"), list) and len(entry["source"]) == 1:
            entry = {**entry, "source": entry["source"][0]}
        alone = [k for k in SEVERAL_Y_KEYS + VECTOR_KEYS if own.get(k) is not None]
        if alone:
            raise ValueError(f"facet_by / group_by: {alone} are used with several curves (a list of sources or of Y columns, "
                             f"selection_vector or weights_vector)")
    if not several:
        entry = {**entry, "source": _countsOf(cdsDict, paramDict, entry.get("source"))}
    counts = isinstance(entry["source"], str) and bool((cdsDict.get(entry["source"]) or {}).get("counts"))
    unused = [k for k in own if k not in GRID_ENTRY_KEYS and k not in SEVERAL_Y_KEYS + VECTOR_KEYS]
    if unused:
        raise ValueError(f"facet_by / group_by: the grid does not use the option(s) {unused}; a grid entry accepts "
                         f"{list(GRID_ENTRY_KEYS)}")
    vtype = entry.get("visualization_type")
    if vtype is not None and vtype not in GRID_TYPES:
        raise ValueError(f"facet_by / group_by: visualization_type {vtype!r}; a grid draws {list(GRID_TYPES)} (lines "
                         f"when not given)")
    for key in entry:
        if key in ("group_labels", "group_colors", "group_markers") and entry[key] is not None \
                and not isinstance(entry[key], list):
            raise ValueError(f"{key} must be a list, one per group; got {entry[key]!r}")
    # PHASE_5_6 group B: the entry's style (dfdraw's key names), its error bars and markers, each refused by name
    style = readStyle(entry.get("style"))
    histtype = _histogramType(own, entry, counts, vtype, style)
    error = entry.get("error", "none")
    if counts:
        if own.get("error") not in (None, "none"):
            raise ValueError(f"facet_by / group_by: error {own['error']!r} is the error of a mean; for the counts of a histogram "
                             f"give hist_errors=True (the square root of the sum of the squared weights)")
        error = "none"
    if error not in GRID_ERRORS:
        raise ValueError(f"facet_by / group_by: error {error!r}; the error bars are one of {list(GRID_ERRORS)} "
                         f"(none when not given)")
    if not styleValue("profile.error_bars", NOT_GIVEN, style) and not entry.get("style_controls"):
        error = "none"
    # group B v0.2 (review summary 3.6): an option or style key that changes nothing in this grid is refused by name
    # group C: only what the entry itself gives; options given once for the page serve other figures too
    marked = vtype == "scatter+line"
    if not marked and own.get("group_markers") is not None:
        raise ValueError(f"facet_by / group_by: ['group_markers'] are used only with visualization_type "
                         f"'scatter+line', not {vtype!r}")
    used_keys = {"colors.palette", "page.many_groups", "page.max_lines", "page.no_data.text", "page.no_data.fontsize",
                 "page.no_data.color", "quantile.mode", "quantile.band.alpha", "quantile.band.alpha_grouped", "quantile.error_bars.capsize",
                 "stats.show", "stats.fields", "stats.position", "stats.fontsize", "stats.alpha"}     # PHASE_5_7
    # group C: the layout's keys; a font of single plots does nothing in facets, and the other way round
    in_facets = entry.get("facet_by") is not None
    used_keys |= {k for k in LAYOUT_KEYS if k not in (
        ("auto_title.fontsize", "auto_title.sel_fontsize", "legend.fontsize") if in_facets else
        ("auto_title.facet_fontsize", "legend.facet_fontsize", "facet.sharex", "facet.sharey",
         "facet.label_format"))}
    if marked or error != "none":
        used_keys.add("lines.linewidth")                 # the line's and the error bars' width
    if error != "none":
        used_keys.add("profile.capsize")
    if marked:
        used_keys |= {"profile.markersize", "markers.cycle"}
    if histtype:
        used_keys |= {"hist.histtype", "hist.alpha", "hist.linewidth"} | ({"hist.edgecolor"} if histtype != "step" else set())
    if counts and entry.get("hist_errors"):
        used_keys |= {"hist.error_capsize", "hist.error_elinewidth"}
    if isinstance(entry.get("group_by"), list) and len(entry["group_by"]) == 2:
        used_keys |= {"channels.cycles.marker"} if marked or vtype == "scatter" else set()
        used_keys |= {"channels.cycles.linestyle"} if vtype != "scatter" else set()
    if several:                                          # what tells several Y apart (_curveLook)
        used_keys.add("channels.default.vector")
        if vtype in ("scatter", "scatter+line"):
            used_keys.add("channels.cycles.marker")
        if vtype != "scatter":
            used_keys |= {"channels.cycles.linestyle", "lines.linewidth"}
    if marked and not entry.get("group_by"):
        used_keys.add("profile.marker")
    if entry.get("error", "none") != "none" and not counts:
        used_keys.add("profile.error_bars")
    if isinstance(entry.get("facet_by"), (list, tuple)) and len(entry["facet_by"]) == 2:
        used_keys |= {"facet.names", "facet.row_position", "facet.row_orientation"}
    if several and entry.get("group_by"):
        used_keys |= {"colors.shades", "colors.shades_max", "colors.shades_lightest"}
    # PHASE_5_7: a name that this grid does not use is reported (StyleReport), no longer refused: a complete style file of
    # dfdraw, or one style for all figures, holds names for other kinds of figures
    own_style = readStyle(own.get("style"))
    cycle = style.get("markers.cycle", ["o"])
    if not isinstance(cycle, (list, tuple)) or not cycle:
        raise ValueError(f"markers.cycle must be a non-empty list of marker codes; got {cycle!r}")
    if style.get("page.many_groups") is not None:          # None, the default of the style table: as left out
        if style["page.many_groups"] not in MANY_GROUPS:
            raise ValueError(f"page.many_groups {style['page.many_groups']!r}: one of "
                             f"{list(MANY_GROUPS)}")
        if "colors.palette" in style and own_style.get("page.many_groups") is not None:
            raise ValueError("page.many_groups applies to the default palette only; a colors.palette written in "
                             "the style is used as it is (its colours repeat beyond its length)")
    markers = [bokehMarker(m) for m in entry["group_markers"]] if marked and entry.get("group_markers") is not None \
        else None
    source = entry.get("source")
    if not isinstance(source, str) or (cdsDict.get(source) or {}).get("type") != "projection":
        raise ValueError(f"facet_by / group_by: the source {source!r} is not a histogram projection (a profile); the "
                         f"grid draws the rows of one histogram's profile")
    projection = cdsDict[source]
    hist_name = projection["source"]
    hist = cdsDict[hist_name]
    dfdraw = hist.get("statistics") == "dfdraw"
    if error == "sem" and not dfdraw:
        raise ValueError(f"facet_by / group_by: error 'sem' needs the histogram {hist_name!r} with statistics "
                         f"'dfdraw' (its profile has no column sem otherwise); give statistics='dfdraw' or error 'std'")
    min_entries = entry.get("min_entries")
    if min_entries is not None:
        value = paramDict[min_entries]["value"] if isinstance(min_entries, str) and min_entries in paramDict \
            else min_entries
        # group B v0.2 (review summary 3.6): every value a slider or menu of the parameter can reach, its range's ends
        # and its options, is a whole number >= 0 too (a fractional position of a slider's step acts as the next whole
        # number, count >= 2.5 being count >= 3, so the step is not checked)
        # group C: the range and the options may be a list, a tuple or a numpy array; 3.0 is the whole number 3
        param = paramDict[min_entries] if isinstance(min_entries, str) and min_entries in paramDict else {}
        reach = [v for key in ("options", "range") if param.get(key) is not None for v in param[key]]
        if not all(isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)
                   and float(v).is_integer() and v >= 0 for v in [value] + reach):
            raise ValueError(f"facet_by / group_by: min_entries {min_entries!r} must be a whole number >= 0, or the "
                             f"name of a parameter with such a value (a point with fewer entries is not drawn)")
    hvars = list(hist.get("variables") or [])
    y_axis = projection["axis"]
    x_names = variables[0] if isinstance(variables[0], list) else [variables[0]]
    y_names = variables[1] if isinstance(variables[1], list) else [variables[1]]
    if len(x_names) != 1 or len(y_names) != 1 or not isinstance(x_names[0], str) or not isinstance(y_names[0], str):
        raise ValueError(f"facet_by / group_by: the grid draws one X and one Y column of the profile; got X {x_names!r}, "
                         f"Y {y_names!r}")
    if histtype and min_entries is not None and min_entries != 0:
        raise ValueError(f"facet_by / group_by: min_entries {min_entries!r}: a histogram draws every bin, also with few rows; "
                         f"with visualization_type 'line', 'scatter' or 'scatter+line' the bins with fewer rows are left out")
    m = re.fullmatch(r"bin_center_(\d+)", x_names[0])
    if m is None or int(m.group(1)) == y_axis or int(m.group(1)) >= len(hvars):
        raise ValueError(f"facet_by / group_by: X must be bin_center_j of an axis of {hist_name!r} other than the "
                         f"profile's axis {y_axis}; got {x_names[0]!r}")
    x_axis = int(m.group(1))
    # PHASE_5_6 group C (requirement R1): one of the two may be left out; each names one or two variables
    if entry.get("facet_by") is None and entry.get("group_by") is None:
        raise ValueError("facet_by / group_by: a grid needs facet_by or group_by, or both; each names one or two "
                         "variables of the histogram")
    facets = _facetNames(entry, "facet_by") if entry.get("facet_by") is not None else []
    groups = _facetNames(entry, "group_by") if entry.get("group_by") is not None else []
    without_groups = [k for k in ("group_labels", "group_colors", "group_markers", "group_shown")
                      if own.get(k) is not None] if not groups else []
    if without_groups:
        raise ValueError(f"facet_by / group_by: {without_groups} are used only with group_by")
    # PHASE_5_6 delivery 2, two group variables: colour for the first, marker and line style for the second one, in the new
    # drawing; the older line and marker grids keep a colour for each pair, and so does a grid that gives a look for each pair
    per_pair = [k for k in ("group_labels", "group_colors", "group_markers") if isinstance(entry.get(k), list)
                and len(groups) == 2 and len(entry[k]) == _pairsOf(hist, hvars, groups)
                and not any(isinstance(v, (list, tuple)) for v in entry[k])]
    two = len(groups) == 2 and bool(marked or error != "none" or several or counts) and not per_pair
    if (two or counts) and not entry.get("_curves"):
        entry = {**entry, "_curves": 1}
    # the page's own default ncols is -1 (not given); only the entry, or options given once for the page, set it
    structure = _gridStructure({**entry, "ncols": own.get("ncols", None if entry.get("ncols") == -1 else entry.get("ncols"))},
                               facets, style)
    for key, names in (("facet_by", facets), ("group_by", groups)):
        for v in names:
            if v not in hvars:
                raise ValueError(f"{key}: {v!r} is not a variable of the histogram {hist_name!r}; its variables are "
                                 f"{hvars}")
            j = hvars.index(v)
            if j == y_axis:
                raise ValueError(f"{key}: {v!r} is the profile's own axis (Y); a cell or group is a bin of another axis")
            if j == x_axis:
                raise ValueError(f"{key}: {v!r} is the figure's X axis; a cell or group is a bin of another axis")
    both = [v for v in groups if v in facets]
    if both:
        raise ValueError(f"group_by: {both} also in facet_by; a variable is a facet or a group, not both")
    used = {y_axis, x_axis} | {hvars.index(v) for v in facets + groups}
    left = [hvars[j] for j in range(len(hvars)) if j not in used]
    if counts:
        if y_names[0] not in COUNT_COLUMNS:
            raise ValueError(f"facet_by / group_by: the source {hist_name!r} is a histogram, so Y is one of "
                             f"{list(COUNT_COLUMNS)}; got {y_names[0]!r}. A mean or median needs a profile, for example "
                             f"{hist_name + '_0'!r}")
        y_names = [COUNT_COLUMNS[y_names[0]]]
        error = f"{y_names[0]}_error" if entry.get("hist_errors") else "none"
    if left:
        raise ValueError(f"facet_by / group_by: the histogram's axis {left} is neither X nor a facet nor a group; its "
                         f"bins would be drawn on one line. Give it to facet_by or group_by, or leave it out of the "
                         f"histogram")
    ranges = hist.get("range")
    nbins = hist.get("nbins")
    if not isinstance(ranges, list) or len(ranges) != len(hvars):
        raise ValueError(f"facet_by / group_by: every axis of the histogram {hist_name!r} needs a given range; got "
                         f"range {ranges!r}")
    dense = 1
    for j, v in enumerate(hvars):
        r = ranges[j]
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, (int, float, np.number)) for x in r)):
            raise ValueError(f"facet_by / group_by: the axis {v!r} of {hist_name!r} has no given range ({r!r}); every "
                             f"axis of a grid's histogram needs one")
        n = nbins[j] if isinstance(nbins, list) else nbins
        what = f"facet_by / group_by: the axis {v!r} of {hist_name!r}"
        if isinstance(n, str):
            if j not in (x_axis, y_axis):
                raise ValueError(f"facet_by / group_by: nbins of the axis {v!r} is the parameter {n!r}; a facet or "
                                 f"group axis has a fixed number of bins (a live number is accepted for X and Y)")
            # finding C3: every number the control can reach, its range's ends included, counts for the limit
            param = paramDict[n]
            reach = [param["value"]] + list(param.get("options") or [])
            if param.get("range") is not None:
                reach += list(param["range"])
            elif not param.get("options"):
                raise ValueError(f"{what}: nbins is the parameter {n!r}, which has neither options nor a range; the grid "
                                 f"needs to know the largest number of bins it can reach")
            n = max(_binCount(x, f"{what} (parameter {n!r})") for x in reach)
        else:
            n = _binCount(n, what)
        dense *= n
    if dense > MAX_DENSE_BINS:
        raise ValueError(f"facet_by / group_by: the histogram {hist_name!r} has {dense} dense bins (the product of its "
                         f"numbers of bins); at most {MAX_DENSE_BINS} bins are accepted")
    # codes (section 4.7): an integer column whose type cannot hold its axis's range (unsigned: its largest value is
    # the missing sentinel)
    hsource = (cdsDict.get(hist.get("source")) or {}).get("data")
    for v in facets + groups:
        j = hvars.index(v)
        column = hsource[v] if hsource is not None and v in getattr(hsource, "columns", ()) else None
        if column is not None and np.asarray(column).dtype.kind in "iu":
            info = np.iinfo(np.asarray(column).dtype)
            # the axis of codes 0 ... K-1 is [-0.5, K-0.5]
            top = info.max - 0.5 if info.kind == "u" else info.max + 0.5
            if ranges[j][0] < info.min - 0.5 or ranges[j][1] > top:
                raise ValueError(f"facet_by / group_by: the column {v!r} is of type {np.asarray(column).dtype} and "
                                 f"cannot hold its axis's range {ranges[j]} (codes up to {top:g}; the largest unsigned "
                                 f"value is the missing sentinel)")

    def axes_of(names):
        out = []
        for v in names:
            j = hvars.index(v)
            n = int(nbins[j] if isinstance(nbins, list) else nbins)
            edges = _binEdges(ranges[j][0], ranges[j][1], n, f"facet_by / group_by: the axis {v!r} of {hist_name!r}")
            out.append({"name": v, "axis": j, "nbins": n, "edges": edges, "texts": _edgeTexts(edges)})
        return out

    facet_axes, group_axes = axes_of(facets), axes_of(groups)
    n_cells = int(np.prod([a["nbins"] for a in facet_axes])) if facet_axes else 1
    if structure and n_cells > styleValue("page.max_cells", NOT_GIVEN, style):
        raise ValueError(f"facet_by / group_by: the grid has {n_cells} cells; at most "
                         f"{styleValue('page.max_cells', NOT_GIVEN, style)} are drawn (the style's page.max_cells)")
    n_groups = int(np.prod([a["nbins"] for a in group_axes])) if group_axes else 1
    weights = projection.get("weights")
    if isinstance(weights, str) and weights in paramDict and isinstance(paramDict[weights]["value"], list) \
            and len(paramDict[weights]["value"]) > 1:
        two = False                          # the profile's own list of weights takes marker and line style
    if two:
        two = _twoGroupsLook(entry, style, group_axes, "line" if histtype else vtype, [], histtype)
    for key in () if two else ("group_labels", "group_colors") + (("group_markers",) if marked else ()):
        if entry.get(key) is not None and len(entry[key]) != n_groups:
            raise ValueError(f"{key} has {len(entry[key])} entries; the grid has {n_groups} groups")
    if isinstance(weights, str) and weights in paramDict and isinstance(paramDict[weights]["value"], list):
        series = [str(w) for w in paramDict[weights]["value"]]
    else:
        series = [str(weights)]
    # finding C4: the list of curves is what the profile computes; a show/hide control on the same parameter would
    # remove a hidden curve from the computation
    for key in ("group_shown", "curve_shown"):
        if isinstance(weights, str) and entry.get(key) == weights:
            raise ValueError(f"{key}: the parameter {weights!r} is also the profile's list of curves (weights); the "
                             f"show/hide control needs a parameter of its own, so that hiding a curve does not remove "
                             f"it from the computation")
    shown_groups = set(str(k) for k in range(n_groups))
    if entry.get("group_shown") is not None:
        shown_groups = _shownValues(paramDict, "group_shown", entry["group_shown"], range(n_groups), "groups")
    shown_curves = set(series)
    if entry.get("curve_shown") is not None:
        shown_curves = _shownValues(paramDict, "curve_shown", entry["curve_shown"], series, "curves")
    checkNumberOfLines(style, n_cells * n_groups * len(series))
    if len(series) > len(CURVE_DASHES):
        raise ValueError(f"facet_by / group_by: {len(series)} curves; at most {len(CURVE_DASHES)} have dashes that "
                         f"differ")
    return {"source": source, "hist": hist_name, "x": x_names[0], "y": y_names[0], "x_axis": x_axis,
            "facets": facet_axes, "groups": group_axes, "n_groups": n_groups, "series": series,
            "shown_groups": shown_groups, "shown_curves": shown_curves,
            # PHASE_5_6 group C
            "structure": structure, "x_label": hvars[x_axis], "y_name": "Count" if counts else hvars[y_axis],
            # PHASE_5_6 delivery 2
            "two": two, "counts": counts, "histtype": histtype,
            "x_bins": (nbins[x_axis] if isinstance(nbins, list) else nbins, list(ranges[x_axis])),
            "y_label": "Count" if counts else _yLabel(projection, y_names[0], hvars[y_axis]),
            # PHASE_5_7: what the tab "Statistics" can draw in place of Y, and the Y title then
            "central": None if counts or not dfdraw else {"mean": "mean", f"median({hvars[y_axis]})": "median"}.get(
                "mean" if y_names[0] == "mean" else _yLabel(projection, y_names[0], hvars[y_axis])),
            "y_labels": {"mean": f"<{hvars[y_axis]}>", "median": f"median({hvars[y_axis]})"},
            # PHASE_5_6 group B
            "style": style, "used_style": used_keys, "own_style": own_style, "error": error, "markers": markers, "min_entries": min_entries,
            "count_column": "count" if dfdraw or counts else "entries"}


def drawFacetGridEntry(variables, entry, options, cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict,
                       sources, colorAll):
    """PHASE_5_3 stage 2 (proposal v0.9, sections 4.3-4.6): the figure entry with facet_by / group_by, drawn as a grid
    of cells from ONE histogram's profile, through the existing facet grid (buildFacetGrid).
    - The cell in row r, column c (the bin numbers of the first and second facet variable; one facet variable: r = 0)
      is the figure "E[r,c]"; it draws the profile rows with those bin numbers (bin_index_j), never chosen by the
      float centre, AND-ed with the entry's filter (e.g. "count >= minEntries").
    - In each cell, one line per group k (k = k1 * n2 + k2) and per curve v (a weight series of the profile):
      "E[r,c]:k", or "E[r,c]:k:v" with two or more curves. Bokeh refuses a filtered view on a line, so each line reads
      its own small source of the profile's rows, as today's lines of weight series do: the rows are narrowed one bin
      number at a time (a DownsamplerCDS with a ColumnFilter on bin_index_j, then on "weights"), each step shared by
      the lines below it. Not an intersection filter: it counts incrementally over rows of a fixed number, and the
      profile's number of rows changes with a live number of X bins (test B8).
    - Group k has colour k of the style table's colors.palette (styleTable.py; by default dfdraw's tab10, which is
      Category10; group_colors overrides), curve v its own dash; one legend for the grid: the
      group labels (group_labels, by default the bin interval) then the curve labels.
    - group_shown and curve_shown name list parameters; they change only the lines' visibility.
    - visualization_type "scatter" (review of step 2, finding C5): markers instead of lines, the group's colour and one
      marker shape per curve (CURVE_MARKERS); the legend shows the curves by their marker.
    - PHASE_5_6 group B, as dfdraw draws a profile:
      - visualization_type "scatter+line": per group a marker joined by a line, both reading the group's rows; the
        marker of group k is dfdraw's markers.cycle[k] (group_markers overrides), its size profile.markersize (size
        overrides, in pixels), the line's width matplotlib's lines.linewidth; with several curves, curve v its dash;
      - error "sem" or "std": an error bar of y -/+ that column at each point, with caps of profile.capsize, in the
        group's colour, reading the same rows (so the same points); "none" (the default) draws none. v0.2: a bin with
        one row has no bar (dfdraw's statistics); an invisible segment between the bar's ends puts them in the cell's
        automatic Y range;
      - quantiles (a list of levels, [0.16, 0.5, 0.84]) and quantile_mode ("discrete": lines, "band": areas, "error_bars", "auto": dfdraw's
        choice; left out: the style's quantile.mode, lines): PHASE_5_7, GridQuantiles.py; needs "statistics": "dfdraw";
      - min_entries (a number, or a parameter for a slider): a point of a bin with fewer rows is not drawn (dfdraw's
        rule on rows: the column count with dfdraw's statistics, else entries), joined to the entry's filter by a
        logical "and" (v0.2);
      - the colours: more than 10 groups switch tab10 to tab20 as page.many_groups says (v0.2: left out, "tab20"
        for the new drawing and "repeat" for the older grids); a colors.palette written in the style is used as it
        is; a size that names a parameter follows its slider (v0.2);
      - a style key that changes nothing in this grid is refused by name (v0.2);
      - the values come from the entry's style, then the defaults of the style table (styleTable.py); the markers,
        lines and error bars of group k are shown and hidden together.
    - PHASE_5_6 delivery 2, several Y, selections and weights (_checkSeveralCurves, _curveLook): curve v is its own
      profile, another column of the same one, or one of its series, with its own rows, minimum of entries and error bars;
      it is named by curve_labels (by default what differs: the Y variable, the selection, the weight) and shown by
      curve_shown; the groups keep the colour, several Y take the line style, several selections or weights the marker.
    - PHASE_5_6 delivery 2, two group variables (_twoGroupsLook): colour for the first, marker and line style for the second;
      group k is k1 * n2 + k2 as before.
    - PHASE_5_6 delivery 2, counts: the source is a histogram with the axes X, facets and groups, Y is bin_count (the sum of
      the weights) or count (the rows). histtype "step", "stepfilled" or "bar" draws it as dfdraw does (hist.histtype when
      left out), visualization_type as lines or markers; hist_errors=True adds the square root of the sum of the squared
      weights.
    Returns the grid (GridBox) and the memoized columns."""
    from bokeh.models import LegendItem, Whisker
    desc = checkFacetGridEntry(variables, entry, cdsDict, paramDict)
    style, structure = desc["style"], desc["structure"]
    if options.get("style_report") is not None:
        options["style_report"].figure(f"figure {entry.get('name') or desc['source']!r}", desc["own_style"], desc["used_style"])
    source, x_name, y_name = desc["source"], desc["x"], desc["y"]
    facet_axes, group_axes, series = desc["facets"], desc["groups"], desc["series"]
    # PHASE_5_6 delivery 2: with several Y, selections or weights, each curve is a profile, or one series of it, with its
    # own look (several); a profile with a list of weights of its own draws all its series, as before (with_weights)
    several = desc.get("curves")
    look = desc["look"] if several else None
    with_curves = len(series) > 1
    with_weights = with_curves and not several
    two, counts, histtype = desc["two"], desc["counts"], desc["histtype"]
    name = entry.get("name", f"grid_{desc['hist'] if counts else source}")
    error = desc["error"]
    # PHASE_5_7: the quantiles
    levels = [] if entry.get("quantiles") is None else checkLevels(entry["quantiles"])
    quantile_mode = entry.get("quantile_mode") or styleValue("quantile.mode", NOT_GIVEN, style)
    if quantile_mode not in FORMS:
        raise ValueError(f"facet_by / group_by: quantile_mode {quantile_mode!r}: one of {FORMS}")
    has_quantiles = not counts and desc["count_column"] == "count"
    if levels and not has_quantiles:
        raise ValueError(f"facet_by / group_by: quantiles {levels} need a profile of a histogram with \"statistics\": \"dfdraw\"")
    if levels:
        for one in several or [desc]:
            for level in levels:
                _quantileColumn(cdsDict, paramDict, one["source"], level)

    profiles = []                            # v0.2: those whose selections are checked in the browser
    # PHASE_5_7: with the page's tabs "Style" and "Statistics"
    styled = bool(entry.get("style_controls")) and bool(structure)
    if styled and has_quantiles:             # the page can ask for them; not where the weights allow none
        try:
            for one in several or [desc]:
                _quantileColumn(cdsDict, paramDict, one["source"])
        except ValueError:
            has_quantiles = False
    with_quantiles = has_quantiles and bool(styled or levels)
    # the minimum of entries: a filter of this figure alone, which the page can change; a parameter keeps its own control
    min_filters = [] if styled and not histtype and not isinstance(desc["min_entries"], str) else None

    def checkInBrowser(of):
        """The columns that must hold a condition, and the menus' chosen entries, are given to the profile."""
        nonlocal memoized_columns
        conditions, unweighted = of.get("conditions") or [], of.get("unweighted_entries") or []
        profile = getOrMakeCdsOrig(cdsDict, paramDict, of["name"])
        if not (conditions or unweighted) or profile.conditions or profile.unweighted_entries:
            return
        table = cdsDict[of["source"]].get("source")
        # a parameter alone is no column: 1 * the parameter is one
        texts = [f"1*({c[1]})" if c[1] in paramDict else c[1] for c in conditions]
        columns, _, memoized_columns, used = getOrMakeColumns(texts, [table] * len(texts), cdsDict, paramDict, jsFunctionDict,
                                                              memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
        sources.update(used)
        profile.conditions = [[c[0], column["name"]] + c[2:] for c, column in zip(conditions, columns or [])]
        profile.unweighted_entries = unweighted
        menus = list(dict.fromkeys([c[3] for c in conditions if c[3] is not None] + [u[1] for u in unweighted]))
        profile.chosen = [[m, str(paramDict[m]["value"])] for m in menus]
        for m in menus:                      # before the events that calculate the menu's column
            paramDict[m]["subscribed_events"].insert(0, ["value", CustomJS(args={"profile": profile, "menu": m}, code="""
                profile.chosen = profile.chosen.map(c => c[0] === menu ? [menu, String(this.value ?? "None")] : c)""")])
        if conditions:
            profiles.append(profile)

    def prepared(one):
        """The rows of one profile that the grid draws, and the names of its columns: {"rows", "x", "y", "ends" (of the
        error bars, or None), "facets", "groups"}; `one` is the description of a grid with one Y."""
        nonlocal memoized_columns
        source = one["source"]
        median = _quantileColumn(cdsDict, paramDict, source) if styled and desc["central"] and has_quantiles else None
        columns = [one["x"], one["y"]] + ([f"bin_{end}_{one['x_axis']}" for end in ("bottom", "top")] if histtype else [])
        columns += [f"bin_index_{a['axis']}" for a in one["facets"] + one["groups"]]
        if with_weights or one.get("weight") is not None:
            columns.append("weights")
        _, _, memoized_columns, used = getOrMakeColumns(columns, [source] * len(columns), cdsDict, paramDict,
                                                        jsFunctionDict, memoized_columns, aliasDict,
                                                        cdsFullGetter=getOrMakeCdsFull)
        sources.update(used)
        checkInBrowser(cdsDict[source])
        filter_name = None
        # PHASE_5_6 group B: min_entries is a condition on the rows of each bin, joined to the entry's own filter with a
        # logical 'and': the bitwise '&' would lose a filter with an even number (2 & true is 0)
        conditions = [f"({entry['filter']})"] if entry.get("filter") is not None else []
        params_of_filter = paramDict
        if one["min_entries"] is not None and min_filters is None:
            minimum = one["min_entries"]
            if isinstance(minimum, str) and paramDict[minimum].get("options") is not None:
                # group C: a menu. In an expression a parameter with options names a column (one of its options); here
                # its value is a number. The condition reads the same value through a second name without options, whose
                # events are those of the menu (the menu's text "3" is compared as the number 3)
                menu = paramDict[minimum]
                minimum = f"{minimum}_as_number"
                params_of_filter = {**paramDict, minimum: {"name": minimum, "value": menu["value"],
                                                           "subscribed_events": menu.setdefault("subscribed_events", [])}}
            conditions.append(f"({one['count_column']} >= {minimum})")
        if conditions:
            filter_columns, _, memoized_columns, used = getOrMakeColumns(
                [" and ".join(conditions)], [source], cdsDict, params_of_filter, jsFunctionDict, memoized_columns, aliasDict,
                cdsFullGetter=getOrMakeCdsFull)
            sources.update(used)
            filter_name = filter_columns[0]["name"]
        # PHASE_5_6 group B: the ends of the error bars, y -/+ the error column, computed once on the profile's rows
        ends = choices = None
        if median is not None:               # PHASE_5_7: for the mean and the median the columns of Y and of the ends of both error bars
            choices = {}
            for central, y in (("mean", "mean"), ("median", median)):
                choices[central] = {"y": y}
                for kind in ("sem", "std") if error != "none" else ():
                    size_of = f"({kind} if {one['count_column']} > 1 else 0 / 0)"
                    made, _, memoized_columns, used = getOrMakeColumns([y, f"{y} - {size_of}", f"{y} + {size_of}"], [source] * 3, cdsDict, paramDict,
                                                                       jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
                    sources.update(used)
                    choices[central][kind] = [made[1]["name"], made[2]["name"]]
        if error != "none":
            # group B v0.2 (review summary 3.3): one row has no spread, so no bar, as in dfdraw (the profile's std and
            # sem are missing there, or 0 with one_row_std; 0 / 0 is NaN in the browser, and a Whisker leaves out a NaN end).
            # The classic statistics
            # have no count of rows (entries is the sum of the weights), so their bars stay as before
            # (a count of one row has its error)
            size_of = f"({error} if {one['count_column']} > {0 if counts else 1} else 0 / 0)" if one["count_column"] == "count" else error
            made, _, memoized_columns, used = getOrMakeColumns([f"{one['y']} - {size_of}", f"{one['y']} + {size_of}"],
                                                               [source] * 2, cdsDict, paramDict, jsFunctionDict,
                                                               memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
            sources.update(used)
            ends = (made[0]["name"], made[1]["name"])
        # the profile's rows that pass the entry's filter
        if min_filters is None:
            rows = makeCdsSel(cdsDict, paramDict, source, filter_name)
        else:
            full = getOrMakeCdsFull(cdsDict, paramDict, source)
            min_filters.append(ColumnFilter(source=full, field=filter_name or "", count_field=one["count_column"], minimum=float(one["min_entries"] or 0)))
            rows = DownsamplerCDS(source=full, nPoints=-1, filter=min_filters[-1], name=f"{name} rows of {source}")
        return {"rows": rows, "x": one["x"], "y": one["y"], "ends": ends,
                "facets": one["facets"], "groups": one["groups"], "x_axis": one["x_axis"], "choices": choices}

    if several:
        rows_of = {}
        for one in several:                  # curves of one profile and one Y column share their rows
            key = (one["source"], one["y"])
            if key not in rows_of:
                if one.get("weight") is not None:            # a menu of columns in a selection writes into the table's model
                    getOrMakeCdsFull(cdsDict, paramDict, cdsDict[cdsDict[one["source"]]["source"]].get("source"))
                try:
                    rows_of[key] = prepared(one)
                except KeyError as err:
                    if one.get("weight") is None:
                        raise
                    raise ValueError(f"facet_by / group_by: selection_vector {entry.get('selection_vector')!r}, weights_vector "
                                     f"{entry.get('weights_vector')!r}: {err.args[0]}") from err
        drawn_from = [rows_of[(one["source"], one["y"])] for one in several]
    else:
        drawn_from = [prepared(desc)] * len(series)
    error_ends = drawn_from[0]["ends"]
    profile = getOrMakeCdsOrig(cdsDict, paramDict, source)
    labels = {} if several else getattr(profile, "weights_labels", None) or {}
    # the rows narrowed one bin number (or curve) at a time; each step is shared by the lines below it
    narrowed = {}

    def narrow(src, field, value, label):
        key = (id(src), field, value)
        if key not in narrowed:
            narrowed[key] = DownsamplerCDS(source=src, nPoints=-1, name=label,
                                           filter=ColumnFilter(source=src, field=field, value=str(value)))
        return narrowed[key]

    nb = [a["nbins"] for a in facet_axes]
    cells = [(0, 0)] if not nb else [(0, c) for c in range(nb[0])] if len(nb) == 1 else \
        [(r, c) for r in range(nb[0]) for c in range(nb[1])]
    group_bins = [tuple(int(x) for x in idx) for idx in np.ndindex(*[a["nbins"] for a in group_axes])] \
        if group_axes else [()]
    # PHASE_5_6: the default colours come from the style table (colors.palette, dfdraw's tab10 = Category10). With more
    # than 10 groups, tab10 becomes tab20 (the Architect, 2026-12-23) as page.many_groups says (D2, 2026-12-24): left
    # out, "tab20" for the new drawing (markers joined by lines, or error bars) and "repeat" for the older grids. A
    # palette written in the style is used as it is (group B v0.2, review summary 3.5)
    many = styleValue("page.many_groups", NOT_GIVEN, style)
    if many is None:
        many = "tab20" if entry.get("visualization_type") == "scatter+line" or desc["error"] != "none" or counts else "repeat"
    palette = entry.get("group_colors") or (paletteColors(style["colors.palette"], desc["n_groups"]) if "colors.palette" in style
                                            else groupColors(styleValue("colors.palette"), desc["n_groups"], many))
    twenty = desc["n_groups"] > 10 and palette == paletteColors("tab20")          # its 20 colours are pairs of a colour and its shade
    group_labels = (None if two else entry.get("group_labels")) or [
        ", ".join(_intervalLabel(a["texts"], b) for a, b in zip(group_axes, gb)) or y_name for gb in group_bins]
    # finding C5: a scatter grid draws markers, the marker telling the curves apart (section 4.4); else lines
    scatter = entry.get("visualization_type") == "scatter"
    marked = entry.get("visualization_type") == "scatter+line"        # PHASE_5_6 group B
    # group B v0.2 (review summary 3.4): a size that names a parameter follows its slider, as in an ordinary figure
    size = entry.get("size", 2)
    size_name = None
    if isinstance(size, str) and size in paramDict:
        size_name, size = size, paramDict[size]["value"]
    if marked:
        # PHASE_5_6 group B: dfdraw's marker by group rank, its size in points (a given size is in pixels, as in
        # every RootInteractive figure), the line's and error bars' width, the caps (full width = 2 x capsize)
        group_markers = desc["markers"] or [bokehMarker(m) for m in styleValue("markers.cycle", NOT_GIVEN, style)]
        # one curve without groups has dfdraw's profile.marker; a list of markers written in the style stays valid
        if not group_axes and desc["markers"] is None and (
                "markers.cycle" not in style or not isDefault("profile.marker", style.get("profile.marker", "o"))):
            group_markers = [bokehMarker(styleValue("profile.marker", NOT_GIVEN, style))]
        # the entry's own options (the merged options hold the page's default size 2 for every figure)
        own = variables[-1] if isinstance(variables[-1], dict) else {}
        size = own["size"] if "size" in own else ptToPx(styleValue("profile.markersize", NOT_GIVEN, style))
        size_name = None
        if isinstance(size, str) and size in paramDict:
            size_name, size = size, paramDict[size]["value"]
    line_px = ptToPx(styleValue("lines.linewidth", NOT_GIVEN, style)) if marked or error_ends else 2
    cap_px = 2 * ptToPx(styleValue("profile.capsize", NOT_GIVEN, style))
    error_px = line_px
    if counts:                               # dfdraw's error bars of a histogram
        error_px = ptToPx(styleValue("hist.error_elinewidth", NOT_GIVEN, style))
        cap_px = 2 * ptToPx(styleValue("hist.error_capsize", NOT_GIVEN, style))
    if histtype:
        line_px = ptToPx(styleValue("hist.linewidth", NOT_GIVEN, style))
        hist_alpha = styleValue("hist.alpha", NOT_GIVEN, style)
        hist_edge = cssColor(styleValue("hist.edgecolor", NOT_GIVEN, style))
        size, size_name = 10, None           # the coloured square in the legend
    group_dashes = None
    if two:                                  # group k = k1 * n2 + k2: colour k1, marker and line style k2
        n2 = group_axes[1]["nbins"]
        palette = [two["colors"][k // n2] for k in range(len(group_bins))]
        if two["markers"]:
            group_markers = [two["markers"][k % n2] for k in range(len(group_bins))]
        if two["dashes"]:
            group_dashes = [two["dashes"][k % n2] for k in range(len(group_bins))]
    # group C: the entry's own options (merged with those given once for the page), then the page's arguments
    width, height = entry.get("plot_width", 600), (entry.get("facetGrid") or {}).get("plot_height") or 200
    figures, renderers = {}, []
    # what tells the curves apart: several Y, selections and weights by _curveLook, a profile's own list as before
    curve_markers = look["markers"] or [("circle", 0.0)] * len(series) if several else [(m, 0.0) for m in CURVE_MARKERS]
    curve_dashes = look["dashes"] or ["solid"] * len(series) if several else CURVE_DASHES
    parts = []                               # PHASE_5_7: what is drawn, [model, what, group, curve, its Y column]
    first_of = {}                            # (group, curve): what is drawn of them in the first cell
    quantile_curves, curve_colours = {}, {}  # PHASE_5_7: for each cell what QuantileCurves reads; (group, curve): its colour
    for (r, c) in cells:
        fig = figure(width=width, height=height, tools=entry["tools"], x_axis_type=entry["x_axis_type"],
                     y_axis_type=entry["y_axis_type"], sizing_mode="stretch_width", name=f"{name}[{r},{c}]")
        if structure:                        # the automatic Y range follows the shown groups and curves
            # v0.2: without a shown curve the range is that of all curves, so that the axis has numbers
            # the review of Claude20.RI: while nothing is drawn, the axes keep their last numbers
            fig.x_range = KeptDataRange1d(counts=counts)
            fig.y_range = KeptDataRange1d(counts=counts, from_zero=counts, only_visible=bool(desc["shown_groups"]) and bool(desc["shown_curves"]))
        cell_bins = [c] if len(facet_axes) == 1 else [r, c] if facet_axes else []
        cell_sources, cell_columns, cell_curves = [], [], []
        for k, gb in enumerate(group_bins):
            for v, w in enumerate(series):
                one = drawn_from[v]
                x_name, y_name, error_ends = one["x"], one["y"], one["ends"]
                of_curve = f" of {v}" if several else ""
                rows = one["rows"]
                for i, (a, b) in enumerate(zip(one["facets"], cell_bins)):
                    rows = narrow(rows, f"bin_index_{a['axis']}", b, (f"{name}[{r},{c}] rows" if i + 1 == len(cell_bins)
                                                                      else f"{name}[{r},*] rows") + of_curve)
                for a, b in zip(one["groups"], gb):
                    rows = narrow(rows, f"bin_index_{a['axis']}", b, f"{name}[{r},{c}]:{k} rows" + of_curve)
                line_name = f"{name}[{r},{c}]:{k}" + (f":{v}" if with_curves else "")
                weight = w if with_weights else several[v].get("weight") if several else None
                line_rows = rows if weight is None else narrow(rows, "weights", weight, f"{line_name} rows")
                shown = str(k) in desc["shown_groups"] and w in desc["shown_curves"]
                colour = palette[k % len(palette)] if not (look and look["colors"]) else look["colors"][v]
                if look and look["white"][v] and not twenty:             # PHASE_5_7: a lighter shade for each selection or weight
                    colour = mixWithWhite(colour, look["white"][v])
                curve_colours[(k, v)] = colour
                dash = group_dashes[k] if group_dashes else curve_dashes[v]
                drawn = []
                if histtype:
                    steps = HistogramOutline(source=line_rows, left=f"bin_bottom_{one['x_axis']}", height=y_name,
                                             right=f"bin_top_{one['x_axis']}", bars=histtype == "bar",
                                             log=entry["y_axis_type"] == "log", name=f"{line_name} steps")
                    filled = histtype != "step"
                    parts.append([steps, "steps", k, v, y_name])
                    drawn.append(fig.line(x="x", y="y", source=steps, line_color=hist_edge if filled else colour, line_dash=dash,
                                          line_alpha=hist_alpha, line_width=line_px, name=line_name, visible=shown))
                    if filled or styled:     # under its line: matplotlib draws the filled shape and its edge together
                        drawn.append(fig.varea(x="x", y1="base", y2="y", source=steps, fill_color=colour, fill_alpha=hist_alpha if filled else 0,
                                               name=f"{line_name}/area", visible=shown))
                        i = fig.renderers.index(drawn[0])
                        fig.renderers[i:] = [drawn[1], drawn[0]]
                elif scatter:
                    marker, angle = group_markers[k] if two and two["markers"] else curve_markers[v]
                    drawn.append(fig.scatter(x=x_name, y=y_name, source=line_rows, marker=marker, angle=angle, size=size,
                                             fill_color=colour, line_color=colour, name=line_name, visible=shown))
                    if size_name is not None:
                        paramDict[size_name]["subscribed_events"].append(["value", drawn[-1].glyph, "size"])
                else:
                    drawn.append(fig.line(x=x_name, y=y_name, source=line_rows, line_color=colour,
                                          line_dash=dash, line_width=line_px if marked else 2,
                                          name=line_name, visible=shown))
                if marked:
                    marker, angle = look["markers"][v] if look and look["markers"] else group_markers[k % len(group_markers)]
                    drawn.append(fig.scatter(x=x_name, y=y_name, source=line_rows, marker=marker, angle=angle,
                                             size=size, fill_color=colour, line_color=colour,
                                             name=f"{line_name}/markers", visible=shown))
                    if size_name is not None:
                        paramDict[size_name]["subscribed_events"].append(["value", drawn[-1].glyph, "size"])
                if error_ends is not None:
                    # the bar from y - error to y + error at each point of the line, with dfdraw's caps
                    # v0.2: no cap where the bar ends inside the marker
                    caps = [MarkerTeeHead(size=cap_px, line_color=colour, line_width=error_px,
                                          marker_size=size if marked or scatter else 0) for _ in range(2)]
                    if size_name is not None and (marked or scatter):
                        for cap in caps:
                            paramDict[size_name]["subscribed_events"].append(["value", cap, "marker_size"])
                    bars = Whisker(source=line_rows, base=x_name, lower=error_ends[0], upper=error_ends[1],
                                   dimension="height", line_color=colour, line_width=error_px, name=f"{line_name}/errors",
                                   visible=shown,
                                   lower_head=caps[0], upper_head=caps[1])
                    fig.add_layout(bars)
                    drawn.append(bars)
                    # group B v0.2 (review summary 3.2): the cell's automatic Y range (DataRange1d) counts glyphs, not
                    # annotations; this segment, not visible, holds the bars' two ends, so a long bar is not cut off
                    drawn.append(fig.segment(x0=x_name, x1=x_name, y0=error_ends[0], y1=error_ends[1],
                                             source=line_rows, line_alpha=0, nonselection_line_alpha=0,
                                             muted_line_alpha=0,
                                             name=f"{line_name}/reach", visible=shown))
                if styled:
                    parts += [[m, {"markers": "markers", "errors": "bars", "reach": "reach", "area": "area"}.get(
                        m.name[len(line_name):].strip("/"), "points" if scatter else "outline" if histtype else "line"), k, v, y_name] for m in drawn]
                first_of.setdefault((k, v), drawn[0])
                quantile_curves.setdefault((r, c), []).append({"renderer": drawn[0], "source": line_rows, "x": x_name, "group": k, "curve": v})
                for renderer in drawn:
                    renderer.tags = [{"group": str(k), "curve": w}]
                    renderers.append(renderer)
                cell_sources.append(line_rows)
                cell_columns.append(y_name)
                cell_curves.append(drawn[0])
        if structure:
            _noDataText(fig, cell_sources, ["count"] * len(cell_sources) if counts else cell_columns, profiles, cell_curves, counts,
                        style)
        if not figures and not with_quantiles:       # the first cell; only where the quantiles may be counted (QuantileCurves says it itself)
            counted = {}
            for one in several or [desc]:
                algorithm = cdsDict[one["source"]].get("quantile_algorithm")
                options_of = paramDict[algorithm].get("options") if algorithm in paramDict else [algorithm]
                if one["y"].startswith("quantile_") and "counted" in (options_of or []):
                    counted[one["source"]] = getOrMakeCdsOrig(cdsDict, paramDict, one["source"])
            if counted:
                _countedText(fig, cell_sources, cell_columns, list(counted.values()))
        figures[(r, c)] = fig
    # PHASE_5_7: the quantiles under the curves of each plot
    if with_quantiles and quantileLayout(levels, quantile_mode, bool(group_axes))["left_out"]:
        logging.warning(f"{name}: quantiles {levels}: only the three outer areas are drawn, as in dfdraw; the form 'discrete' draws all levels")
    quantiles = None
    if with_quantiles:
        cycle = [c for c in styleValue("channels.cycles.linestyle", NOT_GIVEN, style) if c not in ("-", "solid")] or ["--"]
        quantiles = GridQuantiles(
            levels=levels, mode=quantile_mode, grouped=bool(group_axes), line_width=line_px,
            alpha=styleValue("quantile.band.alpha_grouped" if group_axes else "quantile.band.alpha", NOT_GIVEN, style),
            capsize=ptToPx(styleValue("quantile.error_bars.capsize", NOT_GIVEN, style)), dashes=[list(MPL_DASH_PATTERNS[LINE_STYLES[c]]) for c in cycle],
            colors=[[curve_colours[(k, v)] for v in range(len(series))] for k in range(len(group_bins))],
            profiles=[getOrMakeCdsOrig(cdsDict, paramDict, d["source"]) for d in (several or [desc] * len(series))], counted=True, name=f"{name}/quantiles")
        for n, cell in enumerate(cells):
            figures[cell].add_layout(QuantileCurves(quantiles=quantiles, curves=quantile_curves[cell], first=n == 0, name=f"{name}/quantiles/{n}"))
    # PHASE_5_7: the statistics box of each plot; with the page's tab "Style" it can be shown later
    statistics = boxes = None
    drawn_profiles = [getOrMakeCdsOrig(cdsDict, paramDict, one["source"]) for one in several or [desc]]
    if (styled or styleValue("stats.show", NOT_GIVEN, style)) and all(isinstance(p, HistoNdProfile) for p in drawn_profiles):
        statistics = PlotStatistics(
            show=bool(styleValue("stats.show", NOT_GIVEN, style)), fields=list(styleValue("stats.fields", NOT_GIVEN, style)), name=f"{name}/statistics",
            # every curve with the axes of its own histogram: the histograms of several Y can have them in another order
            curves=[{"profile": drawn_profiles[v if several else 0], "weight": w if with_weights else (several[v] if several else {}).get("weight"),
                     "name": str(labels.get(w, w)), "renderers": [first_of[(k, v)] for k in range(len(group_bins))], "x": one["x_axis"],
                     "facets": [a["axis"] for a in one["facets"]], "groups": [a["axis"] for a in one["groups"]]}
                    for v, w in enumerate(series) for one in [several[v] if several else desc]])
        boxes = [StatisticsBox(statistics=statistics, cell=n, position=styleValue("stats.position", NOT_GIVEN, style),
                               fontsize=styleValue("stats.fontsize", NOT_GIVEN, style), alpha=styleValue("stats.alpha", NOT_GIVEN, style),
                               smallest=styleValue("page.min_fontsize", NOT_GIVEN, style), name=f"{name}/statistics/{n}") for n in range(len(cells))]
        for box, cell in zip(boxes, cells):
            figures[cell].add_layout(box)
    # the grid's legend: group k by a stand-in line of its colour, then curve v by one of its dash (section 4.4);
    # drawn by renderers without rows, so that it stays the same whatever is shown or selected
    first = figures[cells[0]]
    empty = ColumnDataSource(data={x_name: [], y_name: []})
    # group C, for a legend inside a cell: Bokeh draws a symbol only for a source with a row, so the one row without a
    # position of the older legend strip, which draws no point and counts for no range. (A plain ColumnDataSource with
    # one row does the same, but made every cut 2.5 times slower with 100 cells: measured, the reason is not known.)
    no_position = LegendRows(sources=[], names=[x_name, y_name], column_names=[x_name, y_name])

    # PHASE_5_6 delivery 2, several Y: the entries of the legend(s), {"label", "color", "dash", "marker", "angle"}: the
    # groups by colour (and by marker, where it is theirs), then the curves by what tells them apart, in black, as in dfdraw;
    # without groups the curves alone, in their colours
    group_entries, second_entries, curve_entries = [], [], []
    use_entries = bool(several or two or histtype)
    if use_entries:
        def entry_of(label, color, dash, marker):
            if histtype in ("stepfilled", "bar") and dash == "solid":        # the colour of an area, as matplotlib's legend
                return {"label": str(label), "color": color, "dash": "none", "marker": "square", "angle": 0.0}
            return {"label": str(label), "color": color, "dash": "none" if scatter else dash,
                    "marker": marker[0] if marker else None, "angle": marker[1] if marker else 0.0}
        # legend symbol "line" leaves the markers out, but not where the marker tells the curves apart
        symbols = scatter or (marked and structure["legend"]["symbol"] == "line+marker")
        if two:                              # PHASE_5_6 delivery 2: one legend for each variable, none for the pairs
            group_entries = [entry_of(label, color, "solid", ("circle", 0.0) if scatter else None)
                             for label, color in zip(two["labels"][0], two["colors"])]
            second_entries = [entry_of(label, "black", two["dashes"][j] if two["dashes"] else "solid",
                                       two["markers"][j] if two["markers"] else None) if not histtype else
                              {"label": label, "color": "black", "dash": two["dashes"][j], "marker": None, "angle": 0.0}
                              for j, label in enumerate(two["labels"][1])]
        elif group_axes:
            own_marker = None if not symbols else ("circle", 0.0) if scatter else None if look and look["markers"] else "group"
            group_entries = [entry_of(label, palette[k % len(palette)], "solid",
                                      group_markers[k % len(group_markers)] if own_marker == "group" else own_marker)
                             for k, label in enumerate(group_labels)]
        curve_entries = [] if not with_curves else [
            {"label": str(labels.get(w, w)), "color": "gray", "dash": curve_dashes[v], "marker": None, "angle": 0.0}
            for v, w in enumerate(series)] if not several else [entry_of(
            w, look["colors"][v] if look["colors"] else mixWithWhite("black", 0 if twenty else look["white"][v]), curve_dashes[v],
            look["markers"][v] if look["markers"] else None if group_axes or not symbols else
            group_markers[0] if marked else ("circle", 0.0)) for v, w in enumerate(series)]

    def legendOfEntries(fig, entries):
        """A legend inside a cell with these entries, drawn by Bokeh's legend, which draws a marker without its angle."""
        items = []
        for e in entries:
            stand_ins = []
            both = bool(styled and histtype)             # the tab Style can change a filled histogram into a line and back
            if e["dash"] != "none" or both:
                stand_ins.append(fig.line(x=x_name, y=y_name, source=no_position, line_color=e["color"],
                                          line_dash="solid" if e["dash"] == "none" else e["dash"], line_alpha=float(e["dash"] != "none"),
                                          line_width=line_px if marked else 2))
            if both and e["marker"] is None:
                stand_ins.append(fig.scatter(x=x_name, y=y_name, source=no_position, marker="square", size=size, fill_color=e["color"],
                                             line_color=e["color"], fill_alpha=0, line_alpha=0))
            if e["marker"] is not None:
                marker = "diamond" if e["marker"] == "square" and e["angle"] else e["marker"]
                stand_ins.append(fig.scatter(x=x_name, y=y_name, source=no_position, marker=marker, size=size,
                                             angle=0.0 if marker != e["marker"] else e["angle"], fill_color=e["color"],
                                             line_color=e["color"]))
            items.append(LegendItem(label=e["label"], renderers=stand_ins))
        return Legend(items=items)

    def standInLegend(fig, turned=True, with_marker=True):
        """The entries of a legend in the figure `fig`; turned False: a legend inside a cell, drawn by Bokeh's legend,
        which draws a marker without its angle; with_marker False: only the lines (legend symbol "line")."""
        items = []
        empty_or_row = empty if turned else no_position
        for k, label in enumerate(group_labels):
            r = fig.line(x=x_name, y=y_name, source=empty_or_row, line_color=palette[k % len(palette)],
                         line_width=line_px if marked else 2)
            stand_ins = [r]
            if marked and with_marker:       # PHASE_5_6 group B: the legend shows the group's marker on its line
                marker, angle = group_markers[k % len(group_markers)]
                if not turned and marker == "square" and angle:
                    marker, angle = "diamond", 0.0
                stand_ins.append(fig.scatter(x=x_name, y=y_name, source=empty_or_row, marker=marker, angle=angle, size=size,
                                             fill_color=palette[k % len(palette)], line_color=palette[k % len(palette)]))
            items.append(LegendItem(label=str(label), renderers=stand_ins))
        if with_curves:
            for v, w in enumerate(series):
                if scatter:
                    r = fig.scatter(x=x_name, y=y_name, source=empty_or_row, marker=CURVE_MARKERS[v], size=max(size, 6),
                                    fill_color="gray", line_color="gray")
                else:
                    r = fig.line(x=x_name, y=y_name, source=empty_or_row, line_color="gray", line_dash=CURVE_DASHES[v],
                                 line_width=2)
                items.append(LegendItem(label=str(labels.get(w, w)), renderers=[r]))
        return Legend(items=items)

    description = None
    if not structure:
        if group_axes or with_curves:
            first.add_layout(standInLegend(first))
    else:                                    # PHASE_5_6 group C: title, selection and legend by dfdraw's common rule
        options_of = structure["legend"]
        if options_of["title"] is NOT_GIVEN and options_of["mode"] in ("all", "first") and group_axes and not (
                second_entries or curve_entries or with_curves):
            # PHASE_5_7: a legend inside a plot has dfdraw's heading, as the one above
            options_of = {**options_of, "title": colorsTitle(group_axes, entry)}
        in_cells = options_of["mode"] in ("all", "first")
        if styled and not in_cells and (group_axes or with_curves or curve_entries):
            # the legend inside the plots that the user can choose on the page; hidden until then
            one = not (second_entries or curve_entries or with_curves)
            options_of = {**options_of, "title": colorsTitle(group_axes, entry) if one and group_axes and options_of["title"] is NOT_GIVEN
                          else options_of["title"], "mode": "all", "max_rows": options_of["max_rows_inside"]}
            in_cells = None
        inside = None
        fit = entry.get("page_layout") is not None
        if options_of["mode"] in ("all", "first"):
            for key in cells if options_of["mode"] == "all" else cells[:1]:
                _legendInside(figures[key], legendOfEntries(figures[key], group_entries + second_entries + curve_entries)
                              if use_entries else
                              standInLegend(figures[key], turned=False,
                                            with_marker=options_of["symbol"] == "line+marker"), options_of,
                              (entry.get("facetGrid") or {}).get("plot_height") or 200)
        legends = []
        if options_of["mode"] == "shared" or styled or (with_weights and not group_axes) or (
                fit and options_of["mode"] in ("all", "first")):
            common = {**{k: options_of[k] for k in ("title_fontsize", "fontsize", "min_fontsize", "ncol")}, "max_rows": options_of["max_rows_above"]}
            if group_axes:
                heading = options_of["title"]
                if heading is NOT_GIVEN and two:
                    heading = two["titles"][0]
                elif heading is NOT_GIVEN:
                    heading = colorsTitle(group_axes, entry)
                with_marker = options_of["symbol"] == "line+marker"
                legends.append({"title": heading, **common, "entries": group_entries if use_entries else [
                    {"label": str(label), "color": palette[k % len(palette)], "dash": "none" if scatter else "solid",
                     "marker": (group_markers[k % len(group_markers)][0] if marked else CURVE_MARKERS[0])
                     if (marked and with_marker) or scatter else None,
                     "angle": group_markers[k % len(group_markers)][1] if marked and with_marker else 0.0}
                    for k, label in enumerate(group_labels)]})
                if two:
                    legends.append({"title": two["titles"][1], **common, "entries": second_entries})
            if curve_entries and several:    # dfdraw's heading; without groups its legend of the curves has none
                heading = desc["curves_title"] if group_axes else None if options_of["title"] is NOT_GIVEN else options_of["title"]
                legends.append({"title": heading, **common, "entries": curve_entries})
            elif with_curves:
                legends.append({"title": "Curves", **common, "entries": [
                    {"label": str(labels.get(w, w)), "color": "gray", "dash": "none" if scatter else CURVE_DASHES[v],
                     "marker": CURVE_MARKERS[v] if scatter else None, "angle": 0.0} for v, w in enumerate(series)]})
        if fit and options_of["mode"] in ("all", "first"):
            # the page calculates the font of the legends inside from the height of the plots; where they do not fit at
            # the smallest font, one legend stands above the cells instead (dfdraw's rule for low plots)
            texts = [e["label"] for e in group_entries + second_entries + curve_entries] if use_entries else \
                [str(t) for t in group_labels] + ([str(labels.get(w, w)) for w in series] if with_curves else [])
            ncol, nlines = _insideRows(len(texts), options_of)
            inside = {"legends": [m for f in figures.values() for m in f.legend], "above": legends,
                      "rows": nlines, "ncol": ncol, "labels": texts, "least_ncol": _insideRows(len(texts), {**options_of, "min_ncol": 1})[0],
                      "title": None if options_of["title"] is NOT_GIVEN else options_of["title"],
                      "title_fontsize": options_of["title_fontsize"],
                      "fontsize": options_of["fontsize"], "max_height_fraction": options_of["max_height_fraction"],
                      "min_fontsize": min(options_of["fontsize"], options_of["min_fontsize"])}
            if in_cells is None:                  # only for the page's tab "Style": the legend stays above
                for m in inside["legends"]:
                    m.visible = False
            else:
                legends = []
        # PHASE_5_7: the levels of the quantiles have a legend of their own, always above the plots
        above_plots, quantiles_legend = legends, None
        if with_quantiles:
            quantiles_legend = {"title": "Quantiles", **{k: options_of[k] for k in ("title_fontsize", "fontsize", "min_fontsize", "ncol")},
                                "max_rows": options_of["max_rows_above"], "entries": []}
            # without groups and curves there is no other legend, and nothing to say about it: the levels have theirs
            hidden = options_of["mode"] == "none" and bool(group_axes or with_curves)
            if hidden and not inside:
                quantiles_legend = None      # the page has no control that could show it
            if levels and not hidden:
                of_levels = [{**quantiles_legend, "entries": quantileEntries(levels, quantile_mode, bool(group_axes), quantiles.dashes, line_px)}]
                legends = legends + of_levels
                if inside and in_cells is not None:
                    inside["always"] = of_levels
        if structure["texts"] or legends or inside or styled:
            description = GridDescription(texts=structure["texts"], legends=legends, to_legend=options_of["gap"], marker_size=max(size, 1),
                                          min_plot_fraction=options_of["min_plot_fraction"], text="", disable_math=True,
                                          sizing_mode="stretch_width", margin=0, name=f"{name}/description")
            if size_name is not None:
                paramDict[size_name]["subscribed_events"].append(["value", description, "marker_size"])
    # the controls: only the lines' visibility changes (section 4.5); a multi-select gives texts
    for key, part in (("group_shown", "group"), ("curve_shown", "curve")):
        if entry.get(key) is not None:
            paramDict[entry[key]]["subscribed_events"].append(["value", CustomJS(
                args={"renderers": renderers, "part": part, "figures": [figures[c] for c in cells] if structure else []}, code="""
        // PHASE_5_3 stage 2: show the lines of the shown groups and curves; nothing else changes
        const shown = new Set(this.value.map(String))
        // PHASE_5_6 delivery 2 v0.2: without a shown curve the Y axis keeps its last range: that of the curves that were
        // shown before; else it follows the shown curves
        const before = renderers.filter(r => r.visible)
        const any = renderers.some(r => {
            const t = Object.assign({}, r.tags[0])
            t[part + "_on"] = shown.has(t[part])
            return (t.group_on ?? true) && (t.curve_on ?? true)
        })
        for (const range of new Set(figures.map(f => f.y_range))) {
            if (range.only_visible === undefined || (!any && before.length === 0)) continue
            range.setv({renderers: any ? [] : before.filter(r => r.glyph != null), only_visible: any}, {silent: true})
        }
        for (const r of renderers) {
            const t = Object.assign({}, r.tags[0])
            t[part + "_on"] = shown.has(t[part])
            const on = (t.group_on ?? true) && (t.curve_on ?? true)
            r.tags = [t]
            if (r.visible !== on) r.visible = on
        }
    """)])
    for r in renderers:
        r.tags = [dict(r.tags[0], group_on=r.tags[0]["group"] in desc["shown_groups"],
                       curve_on=r.tags[0]["curve"] in desc["shown_curves"])]
    # the cells in the existing facet grid, with headings from the facet bins unless given
    grid_desc = dict(entry.get("facetGrid") or {})
    nrows = (nb[0] if len(nb) == 2 else 1) if facet_axes else 1
    ncols = (nb[1] if len(nb) == 2 else nb[0]) if facet_axes else 1
    names = [[f"{name}[{r},{c}]" for c in range(ncols)] for r in range(nrows)]
    wrapped = structure.get("ncols")
    if wrapped is not None:                  # PHASE_5_6 group C: one facet variable, row by row
        names = [names[0][i:i + wrapped] for i in range(0, ncols, wrapped)]
        if grid_desc.get("columnHeadings") is not None and len(grid_desc["columnHeadings"]) == ncols:
            headings = grid_desc.pop("columnHeadings")               # one per facet value: each cell's own heading
            grid_desc["cellTitles"] = [headings[i:i + wrapped] for i in range(0, ncols, wrapped)]
    grid_desc["cells"] = names
    # only where the grid writes both names itself; a name given by the user is not changed (dfdraw's rule)
    names_at_axis = bool(structure) and len(facet_axes) == 2 and styleValue("facet.names", NOT_GIVEN, style) == "axis" and not any(
        k in grid_desc for k in ("columnHeadings", "rowHeadings", "cellTitles", "xTitle", "yTitle")) and all(
        structure[f"{a}label"] == (True, None) for a in "xy")
    if not any(k in grid_desc for k in ("columnHeadings", "rowHeadings", "cellTitles")) and facet_axes:
        def heading(axis, b):
            form = structure.get("label_format")
            texts = axis["texts"] if form is None else _shortEdgeTexts(axis["edges"]) if form == "auto" \
                else [format(e, form) for e in axis["edges"]]
            return _intervalLabel(texts, b) if names_at_axis else f"{axis['name']} {_intervalLabel(texts, b)}"
        headings = [heading(facet_axes[-1], b) for b in range(ncols)]
        if wrapped is not None:
            grid_desc["cellTitles"] = [headings[i:i + wrapped] for i in range(0, ncols, wrapped)]
        else:
            grid_desc["columnHeadings"] = headings
        if len(facet_axes) == 2:
            grid_desc["rowHeadings"] = [heading(facet_axes[0], b) for b in range(nrows)]
    if structure:
        grid_desc.update({k: structure[k] for k in ("compact", "commonX", "commonY", "subplot_spacing", "figure_margins")
                          if k in structure})
        grid_desc["fit"] = entry.get("page_layout") is not None
        grid_desc.pop("title", None)                 # it is in the description
        grid_desc["legend"] = "none"                 # no strip: the legend is in the description or inside the cells
        grid_desc["description"] = description
        grid_desc["look"] = look_of = gridLook(style, len(facet_axes))
        grid_desc["rowPlace"] = (styleValue("facet.row_position", NOT_GIVEN, style), styleValue("facet.row_orientation", NOT_GIVEN, style))
        for axis, one, each in (("x", "xTitle", "cellXTitle"), ("y", "yTitle", "cellYTitle")):
            if f"{axis}label" in structure:
                for_grid, text = structure[f"{axis}label"]
                grid_desc.pop(one, None)
                grid_desc[one if for_grid else each] = text if text is not None else desc[f"{axis}_label"]
        if names_at_axis:                            # PHASE_5_7: dfdraw writes the names of two facet variables to those of the axes
            for one, what, axis in (("xTitle", "columns", facet_axes[1]), ("yTitle", "rows", facet_axes[0])):
                grid_desc[one] = f"{grid_desc[one]}   ({what}: {axis['name']})"
    grid, _ = buildFacetGrid({"facetGrid": grid_desc}, [], {f"{name}[{r},{c}]": f for (r, c), f in figures.items()})
    grid.name = name
    for fig in figures.values():             # the automatic range of Y contains the quantiles
        if with_quantiles and isinstance(fig.y_range, KeptDataRange1d):
            fig.y_range.also = fig.y_range.also + [m for m in fig.center if isinstance(m, QuantileCurves)]
    if structure and inside and in_cells is not None:
        grid.inside = inside
    if styled:
        start = startStyle(style, structure["legend"], structure["all_texts"])
        if histtype:
            start["hist.histtype"] = histtype                      # the parameter of the figure wins over the style
        choices = [d["choices"] for d in drawn_from] if all(d["choices"] for d in drawn_from) else None
        # the kind of the error bars in Python, and mean or median (the tab "Statistics")
        start.update({"statistics.central": desc["central"] or "mean", "statistics.error": error if error in ("sem", "std") else "sem"})
        algorithms = [cdsDict[one["source"]].get("quantile_algorithm", "automatic") for one in several or [desc]]
        parameter_of = {"statistics.min_entries": [desc["min_entries"]], "statistics.algorithm": algorithms if has_quantiles else []}
        hints = {k: f"parameter {v[0]}" for k, v in parameter_of.items() if v and isinstance(v[0], str) and v[0] in paramDict}
        start.update({"statistics.quantiles": levels, "statistics.min_entries": int(desc["min_entries"] or 0) if min_filters is not None else 0,
                      "statistics.algorithm": algorithms[0] if algorithms[0] in QUANTILE_ALGORITHMS else "automatic", "quantile.mode": quantile_mode})
        own_size = marked and "size" in (variables[-1] if isinstance(variables[-1], dict) else {})
        used = {"page.max_plot_height", "figure.facecolor", "font.size", "axes.titlesize", "xtick.labelsize", "ytick.labelsize",
                "page.min_fontsize", "axes.grid", "grid.alpha", "grid.linestyle"}
        used |= {"auto_title", "auto_title.facet_fontsize"}            # grey on the page while there is no title
        if not (grid_desc.get("xTitle") or grid_desc.get("yTitle")):
            used.discard("font.size")
        if grid_desc.get("cellXTitle") or grid_desc.get("cellYTitle"):
            used.add("axes.labelsize")
        if inside:
            used |= {"legend.position", "legend.loc", "legend.facet_fontsize", "legend.title_fontsize", "legend.frameon"} | (
                {"legend.ncol"} if options_of["ncol"] is None else set())
        used |= {"hist.histtype", "hist.alpha", "hist.edgecolor", "hist.linewidth"} if histtype else \
            {"profile.markersize"} if (marked or scatter) and not own_size and size_name is None else set()
        used |= {"lines.linewidth"} if marked or error_ends else set()
        used |= {"profile.error_bars", "profile.capsize"} if error_ends and not counts else set()
        used |= {"statistics.central"} if choices else set()
        used |= {"statistics.min_entries"} if min_filters else set()
        if quantiles is not None:
            used |= {"statistics.quantiles", "quantile.mode", "quantile.band.alpha_grouped" if group_axes else "quantile.band.alpha"} | (
                {"statistics.algorithm"} if len(set(algorithms)) == 1 and algorithms[0] in QUANTILE_ALGORITHMS else set())
        used |= {"statistics.error"} if choices and error_ends else set()
        used |= {"stats.show", "stats.fields", "stats.position", "stats.fontsize", "stats.alpha"} if boxes else set()
        used |= {"colors.palette"} if not entry.get("group_colors") else set()
        by_group = marked and not (look and look["markers"]) and not two and desc["markers"] is None
        used |= {"markers.cycle"} if by_group else set()
        whites = look["white"] if look else [0] * len(series)
        # what the texts of the grid stand for, whatever they are: bins of the facets, bins of the groups, curves
        bin_of = lambda axis, b: f"{axis['name']} {_intervalLabel(axis['texts'], b)}"
        keys = {"columns": [bin_of(facet_axes[-1], b) for b in range(ncols)] if facet_axes else [],
                "rows": [bin_of(facet_axes[0], b) for b in range(nrows)] if len(facet_axes) == 2 else [],
                "legends": ([(a["name"], [bin_of(a, b) for b in range(a["nbins"])]) for a in group_axes] if two else
                            [(", ".join(a["name"] for a in group_axes), [", ".join(bin_of(a, b) for a, b in zip(group_axes, gb)) for gb in group_bins])]
                            if group_axes else []) + [("the curves", [str(w) for w in series])]}
        own_colors, n_colors = (two["colors"], len(two["colors"])) if two else (palette, desc["n_groups"])
        options["style_figures"].append({
            "name": name, "grid": grid, "start": start, "used": sorted(used), "parts": parts, "pairs": n2 if two else None,
            # called with the menus of the page, when all its figures are known (addStyleTab)
            "colors": lambda options: colorChoices(options, start, own_colors, n_colors, many, whites, look["colors"] if look else None),
            "markers": (lambda options: markerChoices(options, start, group_markers, desc["n_groups"])) if by_group else None,
            "dashes": lambda options: dashes(options, start),
            "patterns": [list(p) for p in MPL_DASH_PATTERNS.values()],
            "facets": len(facet_axes), "counts": bool(counts), "description": description, "texts": structure["all_texts"],
            "labels": gridLabels(grid, grid_desc, figures, structure["all_texts"], inside["above"] if inside else [], keys),
            "legends": inside["above"] if inside else [], "inside": inside, "choices": choices, "statistics": statistics, "boxes": boxes or [],
            "quantiles": quantiles, "quantiles_legend": quantiles_legend, "above": above_plots, "filters": min_filters or [], "hints": hints,
            "reads_quantile": desc["y"].startswith("quantile_"),
            "y_labels": desc["y_labels"] if desc["central"] else {},
            "groups": len(group_entries) if use_entries else len(group_labels) if group_axes else 0})
    if structure and look_of["background"] not in (None, "white", "#ffffff"):
        grid.styles = {"background-color": look_of["background"]}
    return grid, memoized_columns


def gridplotRow(figList0, **options):
    """
    Make gridplot -resizing properly rows

    :param figList0: input array of figures
    :param options:
    :return:
    """
    figList = []
    for frow in figList0:
        figList.append([row(frow)])
    pAll = gridplot(figList, **options)
    return pAll


def makeBokehDataTable(dataFrame, source, include, exclude, **kwargs):
    """
    Create widget for datatable

    :param dataFrame:
    input data frame
    :param source:
    :return:
    """
    columns = []
    for col in dataFrame.columns.values:
        isOK = True
        if hasattr(dataFrame, "meta"):
            title = dataFrame.meta.metaData.get(col + ".OrigName", col)
        else:
            title = col
        if include:
            isOK = False
            if re.match(include, col):
                isOK = True
        if exclude:
            if re.match(exclude, col):
                isOK = False
        if isOK:
            columns.append(TableColumn(field=col, title=title))
    data_table = DataTable(source=source, columns=columns, **kwargs)
    return data_table


def makeBokehHistoTable(histoDict: dict, include: str, exclude: str, rowwise=False, paramDict=None, **kwargs):
    histo_names = []
    histo_columns = []
    bin_centers = []
    edges_left = []
    edges_right = []
    sources = []
    quantiles = []
    compute_quantile = []
    sum_range = []

    if "formatter" in kwargs:
        formatter = kwargs["formatter"]
    else:
        formatter = ScientificFormatter(precision=3)

    if paramDict is None:
        paramDict = {}

    for iHisto in histoDict:
        # We are only interested in histograms so we filter the dict for histograms
        if histoDict[iHisto]["type"] not in ["histogram", "histo2d", "histoNd"]:
            continue
        isOK = True
        if include:
            isOK = False
            if re.match(include, histoDict[iHisto]["name"]):
                isOK = True
        if exclude:
            if re.match(exclude, histoDict[iHisto]["name"]):
                isOK = False
        if isOK:
            if histoDict[iHisto]["type"] == "histogram":
                histo_names.append(histoDict[iHisto]["name"])
                histo_columns.append("bin_count")
                bin_centers.append("bin_center")
                edges_left.append("bin_bottom")
                edges_right.append("bin_top")
                sources.append(getOrMakeCdsOrig(histoDict, paramDict, iHisto))
                compute_quantile.append(True)
                if "quantiles" in histoDict[iHisto]:
                    quantiles += histoDict[iHisto]["quantiles"]
                if "sum_range" in histoDict[iHisto]:
                    sum_range += histoDict[iHisto]["sum_range"]
            elif histoDict[iHisto]["type"] in ["histo2d", "histoNd"]:
                for i in range(len(histoDict[iHisto]["variables"])):
                    histo_names.append(histoDict[iHisto]["name"]+"_"+str(i))
                    histo_columns.append("bin_count")
                    bin_centers.append("bin_center_"+str(i))
                    edges_left.append("bin_bottom_"+str(i))
                    edges_right.append("bin_top_"+str(i))
                    sources.append(getOrMakeCdsOrig(histoDict, paramDict, iHisto))
                    compute_quantile.append(False)
    quantiles = [*{*quantiles}]
    sum_range_uniq = []
    for i in sum_range:
        if i not in sum_range_uniq:
            sum_range_uniq.append(i)
    stats_cds = HistoStatsCDS(sources=sources, names=histo_names, bincount_columns=histo_columns, bin_centers=bin_centers,
                              quantiles=quantiles, compute_quantile=compute_quantile, rowwise=rowwise,
                              edges_left=edges_left, edges_right=edges_right, sum_range=sum_range_uniq)
    if rowwise:
        columns = [TableColumn(field="description")]
        for i in histo_names:
            columns.append(TableColumn(field=i, formatter=formatter))
        data_table = DataTable(source=stats_cds, columns=columns, **kwargs)
    else:
        columns = [TableColumn(field="name"), TableColumn(field="mean", formatter=formatter),
                   TableColumn(field="std", formatter=formatter), TableColumn(field="entries", formatter=formatter)]
        for (i, iQuantile) in enumerate(quantiles):
            columns.append(TableColumn(field="quantile_"+format(i), title="Quantile "+format(iQuantile),
                                       formatter=formatter))
        for (i, iBox) in enumerate(sum_range_uniq):
            columns.append(TableColumn(field="sum_"+format(i), title="Σ("+format(iBox[0])+","+format(iBox[1])+")",
                                       formatter=formatter))
            columns.append(TableColumn(field="sum_normed_"+format(i), title="Σ_normed("+format(iBox[0])+","+format(iBox[1])+")",
                                       formatter=formatter))
        data_table = DataTable(source=stats_cds, columns=columns, **kwargs)
    return stats_cds, data_table


def bokehDrawArray(dataFrame, query, figureArray, histogramArray=[], parameterArray=[], jsFunctionArray=[], aliasArray=[], sourceArray=None, **kwargs):
    """
    Wrapper bokeh draw array of figures

    :param dataFrame:         - input data frame
    :param query:             - query
    :param figureArray:       - figure array
    :param histogramArray:    - (optional) histogram array
    :param parameterArray:    - (optional) parameter array for parameters controllable on client
    :param kwargs:
    :return:
        variable list:
            * pAll
            * handle
            * source
            * plotArray

        PHASE_5 group 6: the full return value is (pAll, the selection source of the last figure's table, plotArray,
        colorMapperDict, the main table's source, histoList, cdsHistoSummary, [], paramDict, aliasDict, plotDict).
        The main table's source is None when the page builds no source for the main table (for example a page
        that only shows other tables of sourceArray, register R-4); callers must not assume it exists.

    See example test:
        RootInteractive/InteractiveDrawing/bokeh/test_bokehDrawSA.py
    """
    options = {
        'line': -1,
        'size': 2,
        'tools': 'pan,box_zoom, wheel_zoom,box_select,lasso_select,reset,save',
        'tooltips': [],
        'histoTooltips': defaultHistoTooltips,
        'histo2dTooltips': defaultHisto2DTooltips,
        'y_axis_type': 'auto',
        'x_axis_type': 'auto',
        'commonX': 0,
        'commonY': 0,
        'ncols': -1,
        'layout': '',
        'widgetLayout': '',
        'palette': kBird256,
        "markers": bokehMarkers,
        "colors": 'Category10',
        "rescaleColorMapper": False,
        'doDraw': False,
        "legend_field": None,
        "legendTitle": None,
        "nbins": 10,
        "range": None,
        "flip_histogram_axes": False,
        "show_histogram_error": False,
        "arrayCompression": None,
        "removeExtraColumns": False,
        "axis_label_text_font_size":"12pt",
        "major_label_text_font_size":"12pt",
        "page_layout": None       # PHASE_5_6 group C: "window", the figures and the controls on one screen (pageFit)
        #p.xaxis.axis_label_text_font_size = "40pt"
    }
    options.update(kwargs)
    page_fit = pageFit(options)
    pageMissing = options.get("missing", "include")
    # PHASE_5_4 stage 3 (8.3): the title-row numbers and the table lines (the selection table counts in any case)
    controlCounts = options.get("controlCounts", True)
    if not isinstance(controlCounts, (bool, np.bool_)):
        raise ValueError(f"the page-wide option controlCounts={controlCounts!r} must be True or False")
    # PHASE_5_4 stage 4: the self-consistency checks of the statistics ("basic" by default; "full" for debugging)
    statisticsCheck = options.get("statisticsCheck", STATISTICS_CHECK_DEFAULT)
    if statisticsCheck not in STATISTICS_CHECK_MODES:
        raise ValueError(f"the page-wide option statisticsCheck={statisticsCheck!r} must be one of {STATISTICS_CHECK_MODES}")
    if pageMissing not in ("include", "reject"):
        raise ValueError(f"the page-wide option missing={pageMissing!r} is not one of 'include', 'reject'")
    if query is not None:
        dfQuery = dataFrame.query(query).copy()
        if hasattr(dataFrame, 'metaData'):
            dfQuery.metaData = dataFrame.metaData
            logging.info(dfQuery.metaData)
    else:
        dfQuery = dataFrame.copy()
        initMetadata(dfQuery)
    # Check/resp. load derived variables

    if isinstance(figureArray[-1], dict):
        options.update(figureArray[-1])

    if sourceArray is not None:
        sourceArray = histogramArray + sourceArray
    else:
        sourceArray = histogramArray

    sourceArray = [{"data": dfQuery, "enableDithering":options.get("enableDithering", "enableDithering"), "arrayCompression": options["arrayCompression"], "name":None, "tooltips": options["tooltips"], "meta":options.get("meta", None)}] + sourceArray

    paramDict = {}
    for param in parameterArray:
        if not str(param["name"]).isascii():
            # PHASE_5 Group 5a (review finding F1): the Architect's rule of 2026-11-18, parameter names are plain ASCII
            raise ValueError(f"The parameter name {param['name']!r} is not plain ASCII; parameter names must be plain "
                             f"ASCII")
        paramDict[param["name"]] = param.copy()
        paramDict[param["name"]]["subscribed_events"] = []

    widgetParams = []
    widgetArray = []
    widgetDict = {}

    selectionTables = []

    cdsDict = makeCDSDict(sourceArray, paramDict, options=options)

    jsFunctionDict = {}
    fitterColumns = []      # PHASE_5 Group 4 (ST-D1): (table, columns) that each linear fit reads itself
    for i in jsFunctionArray:
        customJsArgList = {}
        transformType = i.get("type", "customJS")
        if transformType == "onnx":
            jsFunctionDict[i["name"]] = OrtFunction(v_func=i["v_func"])
            continue
        if transformType == "linearFit":
            iFitter = jsFunctionDict[i["name"]] = ClientLinearFitter(varY=i["varY"], source=getOrMakeCdsFull(cdsDict, paramDict, i.get("source", None)), alpha=i.get("alpha", 0), weights=i.get("weights", None))
            if isinstance(i["varX"], str):
                if i["varX"] in paramDict:
                    varX = paramDict[i["varX"]]["value"]
                    paramDict[i["varX"]]["subscribed_events"].append(["value", CustomJS(args={"fitter":iFitter}, code="""
        fitter.varX = this.value
        fitter.onChange()
                """)])
                else:
                    varX = [i["varX"]]
            else:
                varX = i["varX"]
            iFitter.varX = varX
            # The fitter reads its response, weight and predictor columns from the table itself, so they must be
            # sent although no figure may show them; with a predictor parameter, every column it can select.
            fitColumns = [i["varY"]] + list(varX)
            if i.get("weights", None) is not None:
                fitColumns.append(i["weights"])
            if isinstance(i["varX"], str) and i["varX"] in paramDict:
                fitColumns += [j for j in paramDict[i["varX"]].get("options", []) if isinstance(j, str)]
            fitterColumns.append((i.get("source", None), list(dict.fromkeys(fitColumns))))
            continue
        if isinstance(i["parameters"], list):
            for j in i["parameters"]:
                customJsArgList[j] = paramDict[j]["value"]
        if "v_func" in i:
            jsFunctionDict[i["name"]] = CustomJSNAryFunction(parameters=customJsArgList, fields=i["fields"], v_func=i["v_func"])
        else:
            jsFunctionDict[i["name"]] = CustomJSNAryFunction(parameters=customJsArgList, fields=i["fields"], func=i["func"])
        if isinstance(i["parameters"], list):
            for j in i["parameters"]:
                paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":jsFunctionDict[i["name"]], "param":j}, code="""
        mapper.parameters[param] = this.value
        mapper.update_args()
                """)])

    aliasDict = {None:{}}
    aliasSet = set()
    for i in aliasArray:
        customJsArgList = {}
        variableParameters = []
        if isinstance(i, dict):
            variables = i.get("variables", [])
            # PHASE_5 group 6 (answer G11 a): a variable of a function alias that is a parameter (not a column of the
            # alias's table, not an alias, not a column selector) takes the parameter's value and follows its widget,
            # as in an expression alias; before, it was looked up as a column and the page failed with a TypeError
            if isinstance(variables, list) and ("func" in i or "v_func" in i):
                variableParameters = [v for v in variables if isinstance(v, str) and v in paramDict
                                      and "options" not in paramDict[v] and v not in aliasSet
                                      and not _isTableColumn(cdsDict, i.get("context", None), v)]
                variables = [v for v in variables if v not in variableParameters]
                for j in variableParameters:
                    customJsArgList[j] = paramDict[j]["value"]
        transform = None
        out = None
        if not isinstance(i, dict):
            if len(i) == 2:
                i = {"name":i[0], "expr":i[1]}
            if len(i) == 3:
                i = {"name":i[0], "expr":i[1], "context": i[2]}
        aliasSet.add(i["name"])
        if "parameters" in i:
            if isinstance(i["parameters"], list):
                for j in i["parameters"]:
                    customJsArgList[j] = paramDict[j]["value"]
            elif isinstance(i["parameters"], dict):
                for j, jv in i["parameters"].items():
                    customJsArgList[j] = jv
        if "out" in i:
            out = i["out"]
        if "transform" in i and i["transform"] in jsFunctionDict:
            transform = jsFunctionDict[i["transform"]]
        elif "v_func" in i:
            transform = CustomJSNAryFunction(parameters=customJsArgList, fields=variables, v_func=i["v_func"])
        elif "func" in i:
            if i["func"] in paramDict:
                transform = CustomJSNAryFunction(parameters=customJsArgList, fields=variables, func=paramDict[i["func"]]["value"])
                # PHASE_5 Group 6c (TQ-D3): the text widget of this parameter shows the state of this function
                paramDict[i["func"]].setdefault("text_function_transforms", []).append(transform)
                paramDict[i["func"]]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform}, code="""
        mapper.func = this.value
        mapper.update_func()
                """)])
            else:
                transform = CustomJSNAryFunction(parameters=customJsArgList, fields=variables, func=i["func"])
        if "expr" in i:
            exprTree = ast.parse(i["expr"], filename="<unknown>", mode="eval")
            context = i.get("context", None)
            evaluator = ColumnEvaluator(context, cdsDict, paramDict, jsFunctionDict, i["expr"], aliasDict)
            result = evaluator.visit(exprTree.body)
            # PHASE_5 Batch 3 (A-D2): a plain column, another alias, a constant or a parameter is an alias too; before,
            # it stopped the processing of every later alias (break)
            if result["type"] in ("javascript", "column", "alias", "constant", "parameter"):
                func = evaluator.make_vfunc(result["implementation"])
                fields = list(evaluator.aliasDependencies.values())
                parameters = [i for i in evaluator.paramDependencies if "options" not in paramDict[i]]
                variablesParam = [i for i in evaluator.paramDependencies if "options" in paramDict[i]]
                # PHASE_5 Batch 3 (A-D3): a column selector is a field of the function, not also a scalar parameter (the
                # browser refused the function: "Duplicate parameter name"), as getOrMakeColumns already does
                customJsArgList = {i:paramDict[i]["value"] for i in evaluator.paramDependencies if "options" not in paramDict[i]}
                nvars_local = len(fields)
                variablesAlias = list(evaluator.aliasDependencies.keys())
                for j in variablesParam:
                    if "subscribed_events" not in paramDict[j]:
                        paramDict[j]["subscribed_events"] = []
                    # PHASE_5 Batch 3 (A-D3): the table's alias model is made here if it does not exist yet (KeyError before)
                    paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"idx":nvars_local, "column_name":i["name"], "table":getOrMakeCdsFull(cdsDict, paramDict, context)}, code="""
                                        table.mapping[column_name].fields[idx] = this.value
                                        table.invalidate_column(column_name)
                                                """)])
                    variablesAlias.append(paramDict[j]["value"])
                    fields.append(j)
                    nvars_local = nvars_local+1
                transform = CustomJSNAryFunction(parameters={**customJsArgList, **{i[0]:getOrMakeCdsFull(cdsDict, paramDict, i[0]) for i in evaluator.dependencies_table.keys()}}, fields=fields.copy(), v_func=func)
                # PHASE_5 Batch 3 (A-D4, A-D3): what the expression reads beyond this table's own columns - other tables'
                # columns and aliases, the options of column selectors - read by compileVarName when the alias is used
                transform._ri_dependencies = sorted(evaluator.dependencies, key=repr)
                transform._ri_size = result.get("size")           # PHASE_5_6 delivery 2 v0.3: 32-bit numbers, see sizeOfColumn
                fields = variablesAlias
            else:
                raise NotImplementedError(f"alias {i['name']!r}: the expression {i['expr']!r} is not a column expression "
                                          f"({result['type']})")
        else:
            parameters = i.get("parameters", None)
            fields = i.get("variables", None)
            if variableParameters:
                fields = variables          # PHASE_5 group 6 (G11 a): the parameters are arguments, not columns
            if isinstance(fields, str):
                if fields in paramDict:
                    # PHASE_5 Batch 3 (A-D3): the alias's own table (before: `context` left over from an earlier alias)
                    paramDict[fields]["subscribed_events"].append(["value", CustomJS(args={"column_name":i["name"], "table":getOrMakeCdsFull(cdsDict, paramDict, i.get("context", None))}, code="""
                        table.mapping[column_name].fields = this.value
                        table.invalidate_column(column_name)
                        """)])
                    fields = paramDict[fields]["value"]
        source = i.get("context", None)
        if source not in aliasDict:
            aliasDict[source] = {}
        aliasDict[source][i["name"]] = {"fields": fields, "transform": transform}
        if out is not None:
            aliasDict[source][i["name"]]["out"] = out
        if parameters is not None:
            if isinstance(parameters, list):
                for j in parameters:
                    paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform, "param":j}, code="""
            mapper.parameters[param] = this.value
            mapper.update_args()
                    """)])
        # PHASE_5 group 6 (G11 a): a parameter among the variables follows its widget; the alias is computed again
        for j in variableParameters:
            paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper": transform, "param": j,
                "table": getOrMakeCdsFull(cdsDict, paramDict, i.get("context", None)), "column_name": i["name"]}, code="""
            mapper.parameters[param] = this.value
            mapper.update_args()
            table.invalidate_column(column_name)
                    """)])

    plotArray = []
    colorAll = all_palettes[options['colors']] if isinstance(options['colors'], str) else options['colors']
    colorMapperDict = {}
    weightLookIndex = {}                     # stage 10: the default look of each weight's display name on this page
    cdsHistoSummary = None

    memoized_columns = {}
    sources = set()

    meta = dfQuery.meta.metaData.copy()

    optionsChangeList = []
    for i, variables in enumerate(figureArray):
        if isinstance(variables, dict):
            optionsChangeList.append(i)

    plotDict = {}

    # PHASE_5_7: the style of the page, then the one given once for a list of figures, then the one of a figure
    if options.get("style") is not None:
        options["style"] = joinStyles(readStyle(options["style"]))

    def groupOptions(own):
        group = {**options, **own}
        if own.get("style") is not None:
            group["style"] = joinStyles(options.get("style"), readStyle(own["style"]))
        return group
    optionsIndex = 0
    optionGroup = groupOptions(figureArray[optionsChangeList[0]]) if len(optionsChangeList) != 0 else options
    for i, variables in enumerate(figureArray):
        logging.info("%d\t%s", i, variables)
        if isinstance(variables, dict):
            optionsIndex = optionsIndex + 1
            optionGroup = groupOptions(figureArray[optionsChangeList[optionsIndex]]) if optionsIndex < len(optionsChangeList) \
                else options
            continue
        optionLocal = optionGroup.copy()
        nvars = len(variables)
        if isinstance(variables[-1], dict):
            logging.info("Option %s", variables[-1])
            optionLocal.update(variables[-1])
            nvars -= 1
        if variables[0] == 'selectionTable':
            columns = [
                TableColumn(title="Affected source", field="cdsName"),
                TableColumn(title="Field", field="field"),
                TableColumn(title="Widget type", field="type"),
                TableColumn(title="Value", field="value"),
                # PHASE_5_4 iteration 2b (stage 3 item 2): no column "Is active": the column State shows the popup's
                # live state (the data field "active" stays, for the code that reads it)
                # PHASE_5_4 stage 3 (8.3): the name, the popup's state and the exact numbers of each control; one row
                # "all controls" per table
                TableColumn(title="Control", field="control"),
                TableColumn(title="State", field="state"),
                TableColumn(title="Missing", field="missing"),
                TableColumn(title="Selected", field="selected"),
                TableColumn(title="Rejected", field="rejected"),
                TableColumn(title="Only here", field="only_here"),
            ]
            widget = DataTable(columns=columns, sizing_mode=optionLocal.get("sizing_mode", "inherit"))
            if "name" in optionLocal:                # PHASE_5_4 stage 3: the table can be found by its name
                widget.name = optionLocal["name"]
            selectionTables.append(widget)
            plotArray.append(widget)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = widget       
            continue
        elif variables[0] == 'div':
            text_content = optionLocal.get("text", variables[1])
            widget = Div(text=text_content, sizing_mode=optionLocal.get("sizing_mode", "inherit"))
            plotArray.append(widget)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = widget           
            continue
        elif variables[0] == 'descriptionTable':
            data_source = optionLocal.get("source", None)
            meta_fields = optionLocal.get("meta_fields", ["AxisTitle", "Description"])
            if "variables" in optionLocal:
                used_variables = optionLocal["variables"]
            else:
                meta = cdsDict[data_source]["meta"]
                used_variables = [*{i.split(".")[0] for i in meta.keys()}]
            widget = makeDescriptionTable(cdsDict, data_source, used_variables, meta_fields)
            plotArray.append(widget)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = widget           
            continue
        elif variables[0] == 'table':
            TOptions = {
                'include': '',
                'exclude': ''
            }
            if len(variables) > 1:
                TOptions.update(variables[1])
            # TODO: This is broken if compression is used because CDSCompress isn't a ColumnDataSource
            dataTable = makeBokehDataTable(dfQuery, cdsDict[None]["cdsOrig"], TOptions['include'], TOptions['exclude'])
            plotArray.append(dataTable)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = dataTable
            continue
        elif variables[0] == 'tableHisto':
            histoListLocal = []
            TOptions = {
                'include': '',
                'exclude': '',
                'rowwise': False
            }
            for key, value in cdsDict.items():
                if value["type"] in ["histogram", "histo2d", "histoNd"]:
                    histoListLocal.append(key)
            # We just want to add them to the dependency tree
            _, _, memoized_columns, used_names_local = getOrMakeColumns("bin_count", histoListLocal, cdsDict, paramDict, jsFunctionDict, memoized_columns, cdsFullGetter=getOrMakeCdsFull)
            sources.update(used_names_local)
            if len(variables) > 1:
                TOptions.update(variables[1])
            cdsHistoSummary, tableHisto = makeBokehHistoTable(cdsDict, include=TOptions["include"], exclude=TOptions["exclude"], rowwise=TOptions["rowwise"], paramDict=paramDict)
            plotArray.append(tableHisto)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = tableHisto
            continue
        elif variables[0] in ALLOWED_WIDGET_TYPES:
            optionWidget = {}
            if len(variables) == 3:
                optionWidget = variables[2].copy()
            fakeDf = None
            widgetFilter = None
            filterField = variables[1][0]
            if "callback" not in optionLocal:
                if variables[1][0] in paramDict:
                    optionWidget["callback"] = "parameter"
                    varName = variables[1]
                else:
                    optionWidget["callback"] = "selection"
                    column, cds_names, memoized_columns, used_names_local = getOrMakeColumns(variables[1][0], None, cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
                    varName = column[0]["name"]
                    if column[0]["type"] == "column":
                        # PHASE_5_4 stage 3 (T25): a control on another table's column ("tr.pt") takes the values of
                        # that table, under both names (the control's and the table's own)
                        if cds_names[0] is not None and "data" not in cdsDict[cds_names[0]]:
                            # PHASE_5_4 iteration 2c (2C-12): a joined view has no rows of its own to filter (its rows
                            # are its child table's); the control is refused by name (it failed with KeyError 'data')
                            raise ValueError(f"control {optionWidget.get('name', variables[1][0])!r} on "
                                             f"{variables[1][0]!r}: {cds_names[0]!r} is a joined view, not a table with "
                                             f"rows of its own; put the control on the table it joins")
                        ownData = dfQuery if cds_names[0] is None else cdsDict[cds_names[0]]["data"]
                        fakeDf = {varName: ownData[varName]}
                        if variables[1][0] != varName:
                            fakeDf[variables[1][0]] = fakeDf[varName]
                        if cds_names[0] is not None:
                            filterField = varName       # the filter reads the column in its own table
                    elif column[0]["type"] == "server_derived_column":
                        fakeDf = {varName: column[0]["value"]}
                    if variables[0] != 'multiSelect':
                        sources.update(used_names_local)
            rangeKind = variables[0] in ("slider", "range", "spinnerRange")
            popupState = None
            widgetToggle = None
            popup = statsText = controlName = None        # PHASE_5_4 stage 3: kept with the control for the statistics
            if rangeKind and optionWidget["callback"] == "parameter":
                bad = [k for k in ("missing", "outside") if k in optionWidget]
                if bad:
                    raise ValueError(f"{variables[0]} control {variables[1][0]!r} is a control of a parameter and selects "
                                     f"no rows; the option {bad[0]!r} does not apply")
            if rangeKind and optionWidget["callback"] == "selection":
                proven = _provenWithoutMissing(fakeDf, varName, column[0]["type"], options.get("arrayCompression"))
                popupState = _rangeControlState(variables[0], variables[1][0], optionWidget, pageMissing, proven)
            # PHASE_5_4 stage 2 (7.1, 6.4 for lists): the list and bit-mask controls get the same popup and options
            listKind = variables[0] in ("select", "multiSelect", "multiSelectBitmask")
            if listKind and optionWidget["callback"] == "parameter":
                bad = [k for k in ("missing", "outside") if k in optionWidget]
                if bad:
                    raise ValueError(f"{variables[0]} control {variables[1][0]!r} is a control of a parameter and selects "
                                     f"no rows; the option {bad[0]!r} does not apply")
            if listKind and optionWidget["callback"] == "selection":
                if variables[0] == "multiSelectBitmask":
                    if "missing" in optionWidget:
                        raise ValueError(f"multiSelectBitmask control {variables[1][0]!r} has no missing-value setting; "
                                         f"the option 'missing' does not apply")
                    proven = True                     # raw integer masks: every integer is a valid value
                else:
                    proven = fakeDf is not None and not _listMissingMask(fakeDf[varName]).any()
                popupState = _rangeControlState(variables[0], variables[1][0], optionWidget, pageMissing, proven)
            if variables[0] == 'slider':
                localWidget = makeBokehSliderWidget(fakeDf, False, variables[1], paramDict, **optionWidget)
                if optionWidget["callback"] == "selection":
                    widgetFilter = RangeFilter(range=(localWidget.value-.5*localWidget.step, localWidget.value+.5*localWidget.step), field=filterField, name=variables[1][0],
                                               **_filterState(popupState))
                    _browserLimits(widgetFilter, [localWidget], "slider", optionWidget,
                                   getattr(localWidget, "_ri_limits_flag", "") == "browser")
                    localWidget.js_on_change("value", CustomJS(args={"target":widgetFilter}, code="""
                        target.range = [this.value-.5*this.step, this.value+.5*this.step]
                    """
                    ))
                widgetFull = localWidget
            if variables[0] == 'range':
                localWidget = makeBokehSliderWidget(fakeDf, True, variables[1], paramDict, **optionWidget)
                if optionWidget["callback"] == "selection":
                    # PHASE_5 Batch 1 (WT-D6, H01-D1): a range widget whose limits come from the data keeps every exported
                    # row while it is at its limits - also when the page receives rounded (compressed) values. A value
                    # nearer to a limit than half the distance to the next slider position is that limit (v0.2, review
                    # C4: no slider position is ever swallowed; arrow keys can stop a few float spacings short of it).
                    openEnds = len(variables[1]) == 1 and optionWidget.get("type", "auto") in ("auto", "minmax", "unique")
                    initialRange = [float("-inf"), float("inf")] if openEnds else list(localWidget.value)
                    widgetFilter = RangeFilter(range=initialRange, field=filterField, name=variables[1][0], **_filterState(popupState))
                    _browserLimits(widgetFilter, [localWidget], "range", optionWidget,
                                   getattr(localWidget, "_ri_limits_flag", "") == "browser")
                    localWidget.js_on_change("value", CustomJS(args={"target": widgetFilter, "open_ends": openEnds}, code="""
                        const w = cb_obj, span = w.end - w.start
                        const ulp = x => Math.max(Math.abs(x) * 2.220446049250313e-16, 5e-324)   // float spacing at x
                        const s = (w.step > 0 && w.step <= span) ? w.step : span
                        let gap = span - Math.floor(span / s) * s       // from the end to the last slider position below it
                        if (!(gap > 4 * ulp(w.end))) gap = s
                        const tol_lo = Math.max(0.5 * s, 4 * ulp(w.start)), tol_hi = Math.max(0.5 * gap, 4 * ulp(w.end))
                        const lo = w.value[0] <= w.start + tol_lo ? (open_ends ? -Infinity : w.start) : w.value[0]
                        const hi = w.value[1] >= w.end - tol_hi ? (open_ends ? Infinity : w.end) : w.value[1]
                        target.range = [lo, hi]
                    """))
                widgetFull = localWidget
            if variables[0] == 'select':
                localWidget, widgetFilter, newColumn = makeBokehSelectWidget(fakeDf, variables[1], paramDict, **optionWidget)
                if newColumn is not None:
                    memoized_columns[None][newColumn["name"]] = newColumn
                    sources.add((None, newColumn["name"]))
                widgetFull = localWidget
            if variables[0] == 'multiSelect':
                localWidget, widgetFilter, newColumn = makeBokehMultiSelectWidget(fakeDf, variables[1], paramDict, **optionWidget)
                if newColumn is not None:
                    memoized_columns[None][newColumn["name"]] = newColumn
                    sources.add((None, newColumn["name"]))
                widgetFull = localWidget
            if variables[0] == 'multiSelectBitmask':
                localWidget, widgetFilter = makeBokehMultiSelectBitmaskWidget(column[0], **optionWidget)
                widgetFull = localWidget
            if page_fit is not None and isinstance(localWidget, MultiSelect) and "size" not in optionWidget:
                # the page layout: a list is as high as its entries, at most 12 lines, then it scrolls inside
                localWidget.size = min(MAX_LIST_LINES, max(1, len(localWidget.options)))
            if variables[0] == 'toggle':
                label = variables[1][0]
                if "label" in optionWidget:
                    label = optionWidget["label"]
                active = False
                if optionWidget["callback"] == "parameter":
                    active = paramDict[variables[1][0]]["value"]
                localWidget = Toggle(label=label, active=active, sizing_mode="stretch_width")
                widgetFull = localWidget
            if variables[0] == 'spinner':
                label = variables[1][0]
                if "label" in optionWidget:
                    label = optionWidget["label"]
                value = 1
                if optionWidget["callback"] == "parameter":
                    value = paramDict[variables[1][0]]["value"]
                formatter = optionWidget.get("format", "0.[0000]")
                # a number of bins is at least 1 (PHASE_5_6_1, chapter 3): the field does not take less
                low = {"low": 1} if optionWidget["callback"] == "parameter" and _isNumberOfBins(cdsDict, variables[1][0]) else {}
                localWidget = Spinner(title=label, value=value, format=formatter, sizing_mode="stretch_width", **low)
                widgetFull = localWidget
            if variables[0] == 'spinnerRange':
                label = variables[1][0]
                if optionWidget["callback"] == "parameter":
                    start, end, step, flag = 0, 1, 0.1, ""
                else:
                    limitOptions = {k: optionWidget[k] for k in ("type", "bins", "sigma", "limits") if k in optionWidget}
                    # the spinner pair takes the column's own limits, also when limits are written (kept as today,
                    # the Architect's decision of 2026-12-13)
                    start, end, step, flag, _ = sliderLimits(fakeDf, variables[1][:1], "spinnerRange", **limitOptions)
                formatter = optionWidget.get("format", "0.[0000]")
                relativeStep = optionWidget.get("relativeStep", .05)
                step = max(step, SPINNER_MIN_STEP)
                localWidgetMin = Spinner(title=f"min({label})", value=start, step=step, format=formatter, sizing_mode="stretch_width")
                localWidgetMax = Spinner(title=f"max({label})", value=end, step=step, format=formatter, sizing_mode="stretch_width")
                if flag == "degenerate":
                    localWidgetMin.disabled = True
                    localWidgetMax.disabled = True
                if optionWidget["callback"] == "parameter":
                    pass
                else:
                    widgetFilter = RangeFilter(range=[start, end], field=filterField, name=variables[1][0], **_filterState(popupState))
                    _browserLimits(widgetFilter, [localWidgetMin, localWidgetMax], "spinner", optionWidget, flag == "browser")
                    for index, (this, other) in enumerate(((localWidgetMin, localWidgetMax), (localWidgetMax, localWidgetMin))):
                        this.js_on_change("value", CustomJS(args={"other": other, "filter": widgetFilter, "relative_step": relativeStep,
                                                                  "index": index}, code=_SPINNER_JS))
                widgetFull=localWidget=row([localWidgetMin, localWidgetMax])
            if rangeKind and isinstance(widgetFilter, RangeFilter) and column[0].get("size") == "single":
                widgetFilter.single = True             # PHASE_5_6 delivery 2 v0.4: limits rounded as the column's numbers
            if popupState is not None and listKind:
                missing, outside, off, label, _ = popupState
                controlName = optionWidget.get("name", variables[1][0])
                if getattr(widgetFilter, "_ri_only_missing", False) and not off:
                    missing, label = "only", "∅"        # an old default "nan": only the missing rows (7.2)
                    popupState = (missing, outside, off, label, popupState[4])
                widgetFilter.update(name=controlName, outside=outside, **({} if variables[0] == "multiSelectBitmask"
                                                                          else {"missing": missing}))
                if off:
                    widgetFilter.active = False
                    localWidget.disabled = True
                popup = _makeControlPopup(label, popupState, widgetFilter, [localWidget], controlName, texts=_LIST_TEXTS)
                statsText = _statsText(controlName) if controlCounts else None
                widgetFull = _listTitleRow(localWidget, popup, statsText)
            elif popupState is not None:
                spinners = [localWidgetMin, localWidgetMax] if variables[0] == "spinnerRange" else [localWidget]
                degenerate = all(w.disabled for w in spinners)
                widgetFilter.degenerate = degenerate      # the popup's "on" asks the filter (review H06)
                missing, outside, off, label, _ = popupState
                if off:
                    widgetFilter.active = False
                    for w in spinners:
                        w.disabled = True
                controlName = optionWidget.get("name", variables[1][0])
                popup = _makeControlPopup(label, popupState, widgetFilter, spinners, controlName)
                statsText = _statsText(controlName) if controlCounts else None
                widgetFull = _titleRow(variables[0], variables[1][0], optionWidget, spinners, popup, widgetFull, statsText)
            if "toggleable" in optionWidget and popupState is None:
                widgetToggle = Toggle(label="disable", active=True, width=70, sizing_mode="stretch_width")
                if widgetFilter is not None:
                    widgetFilter.active = False
                if variables[0] == 'spinnerRange':
                    localWidgetMin.disabled = True
                    localWidgetMax.disabled = True
                    widgetToggle.js_on_change("active", CustomJS(args={"widgetMin":localWidgetMin, "widgetMax": localWidgetMax, "filter": widgetFilter}, code="""
                    widgetMin.disabled = this.active
                    widgetMax.disabled = this.active
                    filter.change.emit()
                    """))
                else:
                    localWidget.disabled=True
                    widgetToggle.js_on_change("active", CustomJS(args={"widget":localWidget}, code="""
                    widget.disabled = this.active
                    widget.properties.value.change.emit()
                    """))
                if widgetFilter is not None:
                    widgetToggle.js_on_change("active", CustomJS(args={"filter": widgetFilter}, code="""
                    filter.active = !this.active
                    filter.change.emit()
                    """))
                widgetFull = row([widgetFull, widgetToggle], sizing_mode=optionLocal.get("sizing_mode", "inherit"))
            # PHASE_5_6_1: the control's fixed name: the parameter it moves, or its own name, or its column as written
            ofParameter = optionWidget["callback"] == "parameter"
            if not (ofParameter and variables[0] == "spinnerRange"):          # that pair moves nothing
                registerControl(options, variables[1][0] if ofParameter else optionWidget.get("name", variables[1][0]), variables[0],
                                [localWidgetMin, localWidgetMax] if variables[0] == "spinnerRange" else [localWidget],
                                popup=popup, toggle=widgetToggle, widgetFilter=widgetFilter,
                                integer=ofParameter and _isNumberOfBins(cdsDict, variables[1][0]),
                                table=None if ofParameter else cds_names[0], column=variables[1][0], isParameter=ofParameter)
            plotArray.append(widgetFull)
            if "name" in optionWidget:
                plotDict[optionWidget["name"]] = widgetFull
            if optionWidget["callback"] != "selection" and localWidget:
                widgetArray.append(localWidget)
                widgetParams.append(variables)
            if optionWidget["callback"] == "selection":
                cds_used = cds_names[0]
                if cds_used not in widgetDict:
                    widgetDict[cds_used] = {"widgetList":[]}
                widgetDictLocal = {"widget": localWidget, "type": variables[0], "key": varName, "filter": widgetFilter, "isIndex": optionWidget.get("index", False),
                                   "name": controlName, "popup": popup, "stats": statsText}
                widgetDict[cds_used]["widgetList"].append(widgetDictLocal)
            continue
        elif variables[0] == "textQuery":
            optionWidget = {}
            if len(variables) >= 2:
                optionWidget.update(variables[-1])
            cds_used = optionWidget.get("source", None)
            if "missing" in optionWidget:
                raise ValueError(f"textQuery {optionWidget.get('name', '')!r} has no missing-value setting; the option "
                                 f"'missing' does not apply")
            # By default, uses all named variables from the data source - but they can't be known at this point yet
            localWidget = TextAreaInput(sizing_mode="scale_width", **optionWidget.get("options", {}))
            widgetName = optionWidget.get("name", f"$widget_{len(plotArray)}")
            # PHASE_5 Group 4 (TQ-D1): the query's function gets every parameter of the page, and follows its changes.
            # Before, it got the parameter list left over from the last alias, with its values at build time.
            # (TQ-D2): an empty text is no condition ("return true"); before, it dropped the function, the previous
            # selection stayed, and the next query logged a TypeError.
            queryParameters = {j: paramDict[j]["value"] for j in paramDict}
            # PHASE_5_4 iteration 2c (2C-10): one query, shown and applied: `value`, else the editor's own options.value
            # (applied too: before, only shown, and "return true" applied); two different ones are refused by name
            editorText = optionWidget.get("options", {}).get("value", None)
            queryValue = optionWidget.get("value", None)
            if queryValue is not None and editorText is not None and queryValue != editorText:
                raise ValueError(f"textQuery {optionWidget.get('name', '')!r}: two different queries, value "
                                 f"{queryValue!r} and options.value {editorText!r}; give one")
            queryText = queryValue if queryValue is not None else (editorText if editorText is not None else "return true")
            localWidget.value = queryText
            transform = CustomJSNAryFunction(parameters=queryParameters, fields=[], func=queryText if queryText.strip() else "return true")
            localWidget.js_on_change("value", CustomJS(args={"mapper":transform}, code="""
                mapper.func = this.value.trim() === "" ? "return true" : this.value
                mapper.update_func()
                        """))
            for j in queryParameters:
                # a boolean parameter is controlled by a toggle, whose property is "active", not "value"
                attr = "active" if isinstance(queryParameters[j], bool) else "value"
                paramDict[j]["subscribed_events"].append([attr, CustomJS(args={"mapper":transform, "param":j, "attr":attr}, code="""
                mapper.parameters[param] = this[attr]
                if (mapper.uses_parameter(param)) {    // PHASE_5 Group 5c: read as the function reads it
                    mapper.update_args()
                }
                        """)])
            aliasDict[cds_used][widgetName] = {"fields": None, "transform": transform}
            memoized_columns[cds_used][widgetName] = {"type":"alias", "name":widgetName}
            widgetFilter = ColumnFilter(field=widgetName, name=widgetName)
            markTextFunctionField(localWidget, [transform])   # PHASE_5 Group 6c (TQ-D3)
            # PHASE_5_4 stage 2 (7.1): the popup off / on / ¬ replaces the "disable" button; `toggleable` starts off
            _, outside, off, label, _ = _rangeControlState("textQuery", widgetName, optionWidget, pageMissing, True)
            widgetFilter.outside = outside
            if off:
                localWidget.disabled = True
                localWidget.css_classes = list(localWidget.css_classes) + ["ri-off"]    # Group 6c: no colour while off
                widgetFilter.active = False
            popup = _makeControlPopup(label, ("include", outside, off, label, True), widgetFilter, [localWidget],
                                      widgetName, texts=_QUERY_TEXTS)
            statsText = _statsText(widgetName) if controlCounts else None
            # PHASE_5_6_1: a query without a name is called by its table, never by its place on the page
            registerControl(options, optionWidget.get("name", "textQuery" if cds_used is None else f"{cds_used}.textQuery"), "textQuery",
                            [localWidget], popup=popup, table=cds_used, functions=[transform])
            localWidget = _listTitleRow(localWidget, popup, statsText)
            plotArray.append(localWidget)
            plotDict[widgetName] = localWidget
            if cds_used not in widgetDict:
                widgetDict[cds_used] = {"widgetList":[]}
            widgetDict[cds_used]["widgetList"].append({"widget": localWidget, "type": variables[0], "key": widgetName, "filter": widgetFilter,
                                                       "name": widgetName, "popup": popup, "stats": statsText})
            continue
        elif variables[0] == "text":
            optionWidget = {"title": variables[1][0]}
            if len(variables) > 2:
                optionWidget.update(variables[-1])
            value = paramDict[variables[1][0]]["value"]
            localWidget = TextAreaInput(value=value, sizing_mode="scale_width", **optionWidget)
            # PHASE_5 Group 6c (TQ-D3): the state of the functions built from this text, if any
            if paramDict[variables[1][0]].get("text_function_transforms"):
                markTextFunctionField(localWidget, paramDict[variables[1][0]]["text_function_transforms"])
            registerControl(options, variables[1][0], "text", [localWidget], column=variables[1][0], isParameter=True,
                            functions=paramDict[variables[1][0]].get("text_function_transforms") or ())
            plotArray.append(localWidget)
            if "name" in optionWidget:
                plotDict[optionWidget["name"]] = localWidget
            widgetArray.append(localWidget)
            widgetParams.append(variables)
            continue
        elif isinstance(variables[0], str):
            raise NotImplementedError(f"Widget not supported: {variables[0]}")

        if "facet_by" in optionLocal or "group_by" in optionLocal:
            # PHASE_5_3 stage 2 (proposal v0.9, section 4): a facet grid drawn from one histogram's profile
            # PHASE_5_6 group C: the entry's style changes only the keys it gives; the others come from the style given
            # once for all figures of the page
            if isinstance(variables[-1], dict) and variables[-1].get("style") is not None:
                optionLocal["style"] = joinStyles(optionGroup.get("style"), readStyle(variables[-1]["style"]))
            grid, memoized_columns = drawFacetGridEntry(variables, optionLocal, options, cdsDict, paramDict, jsFunctionDict,
                                                        memoized_columns, aliasDict, sources, colorAll)
            plotArray.append(grid)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = grid
            cds_name = optionLocal["source"]        # the last figure's table, as for any other entry
            if isinstance(cds_name, list):
                cds_name = cds_name[0]              # several Y (PHASE_5_6 delivery 2)
            continue
        # PHASE_5_7: the older kinds of figures do not use a style yet; a wrong name or value is refused all the same
        if isinstance(variables[-1], dict) and variables[-1].get("style") is not None and options.get("style_report") is not None:
            options["style_report"].figure(f"figure {variables[-1].get('name') or variables[1]!r}", readStyle(variables[-1]["style"]), ())

        x_transform = optionLocal.get("x_transform", None)
        x_transform_parsed, x_transform_customjs = make_transform(x_transform, paramDict, aliasDict, cdsDict, jsFunctionDict)
        y_transform = optionLocal.get("y_transform", None)
        y_transform_parsed, y_transform_customjs = make_transform(y_transform, paramDict, aliasDict, cdsDict, jsFunctionDict, orientation=1)

        variablesLocal = [None]*len(BOKEH_DRAW_ARRAY_VAR_NAMES)
        for axis_index, axis_name  in enumerate(BOKEH_DRAW_ARRAY_VAR_NAMES):
            if axis_index < nvars:
                variablesLocal[axis_index] = variables[axis_index].copy()
            elif axis_name in optionLocal:
                variablesLocal[axis_index] = optionLocal[axis_name]
            if variablesLocal[axis_index] is not None and not isinstance(variablesLocal[axis_index], list):
                variablesLocal[axis_index] = [variablesLocal[axis_index]]
        length = max(j is not None and len(j) for j in variablesLocal)
        cds_names = [None]*length
        if "source" in optionLocal:
            cds_names = optionLocal["source"]
        for i, iY in enumerate(variablesLocal[1]):
            if iY in cdsDict and cdsDict[iY]["type"] in ["histogram", "histo2d"]:
                cds_names[i] = "$IGNORE"
                _, _, memoized_columns, used_names_local = getOrMakeColumns("bin_count", variablesLocal[1][i], cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
                sources.update(used_names_local)

        for axis_index, axis_name  in enumerate(BOKEH_DRAW_ARRAY_VAR_NAMES):
            variablesLocal[axis_index], cds_names, memoized_columns, used_names_local = getOrMakeColumns(variablesLocal[axis_index], cds_names, cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
            sources.update(used_names_local)

        # varZ - if 3D use 3D
        if variablesLocal[2] is not None:
            cds_name = cds_names[0]
            varNameX = variablesLocal[0][0]["name"]
            varNameY = variablesLocal[1][0]["name"]
            varNameZ = variablesLocal[2][0]["name"]
            if variablesLocal[8] is not None:
                varNameFilter = variablesLocal[8][0]["name"]
            else:
                varNameFilter = None           
            if variablesLocal[3] is not None:
                varNameColor = variablesLocal[3][0]["name"]
            else:
                varNameColor = None
            options3D = {"width": "99%", "height": "99%"}
            cds_used = makeCdsSel(cdsDict, paramDict, cds_name, varNameFilter)
            plotI = BokehVisJSGraph3D( data_source=cds_used, x=varNameX, y=varNameY, z=varNameZ, style=varNameColor,
                                      options3D=options3D)
            plotArray.append(plotI)
            if "name" in optionLocal:
                plotDict[optionLocal["name"]] = plotI
            continue
        
        figureI = figure(width=options.get("plot_width", 600), height=options.get("plot_height", 400),
                tools=options['tools'], x_axis_type=options['x_axis_type'],
                            y_axis_type=options['y_axis_type'], sizing_mode=options.get("sizing_mode", "stretch_width"),
                            title=r"\[x\pi\]")
        # PHASE_5_6 delivery 2: a figure in a tab that was not opened yet calculates nothing and has no points
        for axis in ("x_range", "y_range"):
            if type(getattr(figureI, axis)) is DataRange1d:
                setattr(figureI, axis, KeptDataRange1d(keep=False))
        figureI.xaxis.axis_label_text_font_size = options["axis_label_text_font_size"]
        figureI.xaxis.major_label_text_font_size = options["major_label_text_font_size"]
        figureI.yaxis.axis_label_text_font_size = options["axis_label_text_font_size"]
        figureI.yaxis.major_label_text_font_size = options["major_label_text_font_size"]

        lengthY = len(variables[1])
        length = max(len(variables[0]), len(variables[1]))
        color_bar = None

        hover_tool_renderers = {}

        figure_cds_name = None
        mapperC = None

        xAxisTitleBuilder = []
        yAxisTitleBuilder = []
        color_axis_title = None

        for i in range(length):
            variables_dict = {}
            for axis_index, axis_name  in enumerate(BOKEH_DRAW_ARRAY_VAR_NAMES):
                variables_dict[axis_name] = variablesLocal[axis_index]
                if isinstance(variables_dict[axis_name], list):
                    variables_dict[axis_name] = variables_dict[axis_name][i % len(variables_dict[axis_name])]
            cds_name = cds_names[i]
            cds_used = None
            varFilter = variables_dict["filter"]
            if varFilter is None:
                varNameFilter = None
            else:
                varNameFilter = varFilter["name"]
            if cds_name != "$IGNORE":
                cds_used = makeCdsSel(cdsDict, paramDict, cds_name, varNameFilter)
            varColor = variables_dict["colorZvar"]
            weightsColour = None                 # stage 10: a weighted profile's default colour map, for its lines too
            if varColor is not None:
                if mapperC is not None:
                    color = mapperC
                else:
                    palette = optionLocal['palette']
                    if isinstance(palette, str):
                        palette = all_palettes[palette]
                    rescaleColorMapper = optionLocal["rescaleColorMapper"] or varColor["type"] == "parameter" or cdsDict[cds_name]["type"] in ["histogram", "histo2d", "histoNd"]
                    if not rescaleColorMapper and cdsDict[cds_name]["type"] == "source":
                        low = np.nanmin(cdsDict[cds_name]["data"][varColor["name"]])
                        high= np.nanmax(cdsDict[cds_name]["data"][varColor["name"]])
                        mapperC = {"field": varColor["name"], "transform": RowsColorMapper(palette=palette, low=low, high=high)}
                    else:
                        if varColor["name"] in colorMapperDict:
                            mapperC = colorMapperDict[varColor["name"]]
                        else:
                            mapperC = {"field": varColor["name"], "transform": RowsColorMapper(palette=palette)}
                            colorMapperDict[varColor["name"]] = mapperC
                    # HACK for projections - should probably just remove the rows as there's no issue with joins at all
                    if cdsDict[cds_name]["type"] == "projection" and not rescaleColorMapper and varColor["name"].split('_')[0] == 'bin':
                        makeCdsSel(cdsDict, paramDict, cds_name, varNameFilter)
                        cdsDict[cds_name]["cdsSel"][varNameFilter].js_on_change('change', CustomJS(code="""
                        const col = this.get_column(field)
                        const isOK = this.get_column("isOK")
                        const low = col.map((x,i) => isOK[i] ? col[i] : Infinity).reduce((acc, cur)=>Math.min(acc,cur), Infinity);
                        const high = col.map((x,i) => isOK[i] ? col[i] : -Infinity).reduce((acc, cur)=>Math.max(acc,cur), -Infinity);
                        cmap.high = high;
                        cmap.low = low;
                        """, args={"field": mapperC["field"], "cmap": mapperC["transform"]})) 
                    color = mapperC
                    # Also add the color bar
                    if "colorAxisTitle" in optionLocal:
                        color_axis_title = optionLocal["colorAxisTitle"]
                    else:
                        color_axis_title = getHistogramAxisTitle(cdsDict, varColor["name"], cds_name)
                    color_bar = ColorBar(color_mapper=mapperC['transform'], width=8, location=(0, 0))
                    if optionLocal.get("showColorAxisTitle", True):
                        color_axis_title_model = makeAxisLabelFromTemplate(color_axis_title, paramDict, meta)
                        applyParametricAxisLabel(color_axis_title_model, color_bar, "title")
            elif 'color' in optionLocal:
                color=optionLocal['color']
            elif cds_name in cdsDict and isinstance(cds_used.source.source, CDSStack):
                color = factor_cmap("_source_index", colorAll[10], cdsDict[cds_name]["cdsOrig"].activeSources)
                stack_sources = cdsDict[cds_name]["sources"]
                if isinstance(stack_sources, str):
                    if stack_sources in paramDict:
                        paramDict[stack_sources]["subscribed_events"].append(("value", color["transform"], "factors"))
            elif cds_name in cdsDict and isinstance(cds_used.source.source, HistoNdProfile) and isinstance(cds_used.source.source.weights, list):
                weights = cdsDict[cds_name]["weights"]
                # stage 10 (review G7-R1-P1, G7-R1-P2): over the figure's own weight parameter, all its options, each
                # weight in the colour of its display name, not rebuilt when the selection changes (_weightLooks)
                columns, colours = _weightLooks(paramDict[weights], cdsDict[cds_name]["cdsOrig"].weights_labels or {},
                                                weightLookIndex, colorAll[10], "gray")
                color = factor_cmap("weights", colours, columns)
                weightsColour = color
            else:
                color = colorAll[max(length, 4)][i]
            markerSize = optionLocal['size']
            if markerSize in paramDict:
                markerSize = paramDict[markerSize]['value']
            if len(variables) > 2:
                logging.info("Option %s", variables[2])
                optionLocal.update(variables[2])
            varY = variables[1][i % lengthY]
            markersAll = optionLocal["markers"]
            markerField = variables_dict.get("marker_field", None)
            if markerField is not None:
                # TODO: Also support marker fields created on the client
                if markerField["type"] == "column":
                    uniq_values = np.unique(dfQuery[varName])
                elif markerField["type"] == "server_derived_column":
                    uniq_values = np.unique(column[0]["value"])
                else:
                    raise NotImplementedError("Marker field not implemented for aliases yet")
                marker = factor_mark(markerField["name"], markersAll, uniq_values)
            elif cds_name in cdsDict and isinstance(cds_used.source.source, CDSStack):
                marker = factor_mark("_source_index", markersAll, cds_used.source.source.activeSources)
                stack_sources = cdsDict[cds_name]["sources"]
                if isinstance(stack_sources, str):
                    if stack_sources in paramDict:
                        paramDict[stack_sources]["subscribed_events"].append(("value", marker["transform"], "factors"))
            elif cds_name in cdsDict and isinstance(cds_used.source.source, HistoNdProfile) and isinstance(cds_used.source.source.weights, list):
                weights = cdsDict[cds_name]["weights"]
                # stage 9 (review LG-B): over the figure's own weight parameter (the page's "weights" may list the
                # weight columns of all cells); stage 10: all its options, each weight in the marker of its display
                # name, not rebuilt when the selection changes (_weightLooks)
                columns, markers = _weightLooks(paramDict[weights], cdsDict[cds_name]["cdsOrig"].weights_labels or {},
                                                weightLookIndex, markersAll, "circle")
                marker = factor_mark("weights", markers, columns)
            else:
                try:
                    marker = optionLocal['markers'][i]
                except:
                    marker = optionLocal['markers']

            if isinstance(varY, str) and varY in cdsDict and cdsDict[varY]["type"] in ["histogram", "histo2d"]:
                histoHandle = cdsDict[varY]
                makeCdsSel(cdsDict, paramDict, varY, varNameFilter)
                if histoHandle["type"] == "histogram":
                    colorHisto = colorAll[max(length, 4)][i]
                    x_label = f"{{{histoHandle['variables'][0]}}}"
                    y_label = "entries"
                    addHistogramGlyph(figureI, histoHandle, marker, colorHisto, markerSize, optionLocal)
                    if optionLocal.get("quantile_lines") is not None:
                        addQuantileLines(figureI, histoHandle, optionLocal["quantile_lines"],
                                         optionLocal.get("color", colorHisto), optionLocal["flip_histogram_axes"])
                    if optionLocal.get("quantile_curves") is not None:
                        raise ValueError(f"quantile_curves: the histogram {varY!r} is 1-D; quantile curves are drawn "
                                         f"on a 2-D histogram (quantile_lines on a 1-D one)")
                elif histoHandle["type"] == "histo2d":
                    if optionLocal.get("quantile_lines") is not None:
                        raise ValueError(f"quantile_lines: the histogram {varY!r} is 2-D; quantile lines are drawn on a "
                                         f"1-D histogram")
                    x_label = f"{{{histoHandle['variables'][0]}}}"
                    y_label = f"{{{histoHandle['variables'][1]}}}"
                    addHisto2dGlyph(figureI, histoHandle, marker, optionLocal)
                    if optionLocal.get("quantile_curves") is not None:
                        addQuantileCurves(figureI, histoHandle, optionLocal["quantile_curves"], optionLocal)
            else:
                drawnGlyph = None
                colorMapperCallback = """
                glyph.fill_color={...glyph.fill_color, field:this.value}
                glyph.line_color={...glyph.line_color, field:this.value}
                """
                # PHASE_5_2 stage 3: visualization_type, line_style and band_style may be lists, one per Y column, so
                # that one figure holds bands (outer first) and a line on top
                visualization_type = perColumn(optionLocal.get("visualization_type"), i)
                if visualization_type is None:
                    if isinstance(variables_dict["X"], tuple):
                        visualization_type = "heatmap"
                    else:
                        visualization_type = "scatter"
                if visualization_type == "band":
                    # PHASE_5_2 stage 3 (FR-RI-2): checked before anything is drawn
                    bandStyleChecked = checkBandStyle(perColumn(optionLocal.get("band_style"), i))
                    checkLineSource(cdsDict, cds_name, visualization_type)
                    checkLineSeries(cdsDict, cds_name, visualization_type, optionLocal["legend_field"], bandStyleChecked)
                    if variables_dict["upper"] is None:
                        raise ValueError("visualization_type 'band': the option upper (the upper edge's column) is "
                                         "missing; the Y column is the lower edge")
                    if varColor is not None:
                        raise ValueError("visualization_type 'band': a band has one colour; colorZvar is not supported")
                    if x_transform or y_transform:
                        raise ValueError("visualization_type 'band': x_transform and y_transform are not supported on "
                                         "a band; give the transformed columns")
                if visualization_type in LINE_TYPES:
                    # PHASE_5_2 stage 1 (FR-RI-1): checked before anything is drawn
                    lineStyleChecked = checkLineStyle(perColumn(optionLocal.get("line_style"), i))
                    checkLineSource(cdsDict, cds_name, visualization_type)
                    if visualization_type == "line" and varColor is not None:
                        raise ValueError("visualization_type 'line': a line has one colour; colorZvar is not supported, "
                                         "use 'scatter+line' for markers coloured by a column")
                    checkLineSeries(cdsDict, cds_name, visualization_type, optionLocal["legend_field"], lineStyleChecked)
                if visualization_type == "heatmap":
                    left = variables_dict["X"][0]["name"]
                    right = variables_dict["X"][1]["name"]
                    bottom = variables_dict["Y"][0]["name"]
                    top = variables_dict["Y"][1]["name"]
                    left_transform_modified = modify_2d_transform(x_transform_parsed, x_transform_customjs, variables_dict["Y"][0]["name"], cds_used) if x_transform else None
                    right_transform_modified = modify_2d_transform(x_transform_parsed, x_transform_customjs, variables_dict["Y"][1]["name"], cds_used) if x_transform else None
                    bottom_transform_modified = modify_2d_transform(y_transform_parsed, y_transform_customjs, variables_dict["X"][0]["name"], cds_used) if y_transform else None
                    top_transform_modified = modify_2d_transform(y_transform_parsed, y_transform_customjs, variables_dict["X"][1]["name"], cds_used) if y_transform else None
                    dataSpecBottom = {"field":bottom, "transform":bottom_transform_modified} if y_transform else bottom
                    dataSpecTop = {"field":top, "transform":top_transform_modified} if y_transform else top
                    dataSpecLeft = {"field":left, "transform":left_transform_modified} if x_transform else left
                    dataSpecRight = {"field":right, "transform":right_transform_modified} if x_transform else right
                    x_label = getHistogramAxisTitle(cdsDict, left, cds_name)
                    if x_transform:
                        x_label = f"{{{x_transform}}} {x_label}"
                    y_label = getHistogramAxisTitle(cdsDict, bottom, cds_name)
                    if y_transform:
                        y_label = f"{{{y_transform}}} {y_label}"
                    legend_label = makeAxisLabelFromTemplate(f"{y_label} vs {x_label}", paramDict, meta)
                    if isinstance(legend_label, str):
                        drawnGlyph = figureI.quad(top=dataSpecTop, bottom=dataSpecBottom, left=dataSpecLeft, right=dataSpecRight,
                        fill_alpha=1, source=cds_used, color=color, legend_label=legend_label)
                    else:
                        drawnGlyph = figureI.quad(top=dataSpecTop, bottom=dataSpecBottom, left=dataSpecLeft, right=dataSpecRight,
                        fill_alpha=1, source=cds_used, color=color, legend_label=''.join(legend_label.components))
                elif visualization_type in ("scatter", "scatter+line"):
                    varNameX = variables_dict["X"]["name"]
                    varNameY = variables_dict["Y"]["name"]
                    x_transform_modified = modify_2d_transform(x_transform_parsed, x_transform_customjs, variables_dict["Y"]["name"], cds_used) if x_transform else None
                    y_transform_modified = modify_2d_transform(y_transform_parsed, y_transform_customjs, variables_dict["X"]["name"], cds_used) if y_transform else None
                    dataSpecX = {"field":varNameX, "transform":x_transform_modified} if x_transform else varNameX
                    dataSpecY = {"field":varNameY, "transform":y_transform_modified} if y_transform else varNameY
                    if optionLocal["legend_field"] is not None:
                        x_label = getHistogramAxisTitle(cdsDict, varNameX, cds_name)
                        if x_transform:
                            x_label = f"{{{x_transform}}} {x_label}"
                        y_label = getHistogramAxisTitle(cdsDict, varNameY, cds_name)
                        if y_transform:
                            y_label = f"{{{y_transform}}} {y_label}"
                        declareLegendColumn(cds_used, optionLocal["legend_field"])
                        drawnGlyph = figureI.scatter(x=dataSpecX, y=dataSpecY, fill_alpha=1, source=cds_used, size=markerSize,
                                    color=color, marker=marker, legend_field=optionLocal["legend_field"])
                    elif isinstance(cdsDict[cds_name]["cdsOrig"], CDSStack):
                        #TODO: Use more reasonable axis labels
                        x_label = getHistogramAxisTitle(cdsDict, varNameX, cds_name)
                        if x_transform:
                            x_label = f"{{{x_transform}}} {x_label}"
                        y_label = getHistogramAxisTitle(cdsDict, varNameY, cds_name)
                        if y_transform:
                            y_label = f"{{{y_transform}}} {y_label}"
                        declareLegendColumn(cds_used, "_source_index")
                        drawnGlyph = figureI.scatter(x=dataSpecX, y=dataSpecY, fill_alpha=1, source=cds_used, size=markerSize,
                                    color=color, marker=marker, legend_field="_source_index")
                    elif isinstance(cdsDict[cds_name]["cdsOrig"], HistoNdProfile) and isinstance(cdsDict[cds_name]["cdsOrig"].weights, list):
                        x_label = getHistogramAxisTitle(cdsDict, varNameX, cds_name)
                        if x_transform:
                            x_label = f"{{{x_transform}}} {x_label}"
                        y_label = getHistogramAxisTitle(cdsDict, varNameY, cds_name)
                        if y_transform:
                            y_label = f"{{{y_transform}}} {y_label}"
                        legendColumn = "weights_label" if cdsDict[cds_name]["cdsOrig"].weights_labels else "weights"
                        declareLegendColumn(cds_used, legendColumn)
                        drawnGlyph = figureI.scatter(x=dataSpecX, y=dataSpecY, fill_alpha=1, source=cds_used, size=markerSize,
                                    color=color, marker=marker, legend_field=legendColumn)
                    else:
                        x_label = getHistogramAxisTitle(cdsDict, varNameX, cds_name)
                        if x_transform:
                            x_label = f"{{{x_transform}}} {x_label}"
                        y_label = getHistogramAxisTitle(cdsDict, varNameY, cds_name)
                        if y_transform:
                            y_label = f"{{{y_transform}}} {y_label}"
                        legend_label = makeAxisLabelFromTemplate(f"{y_label} vs {x_label}", paramDict, meta)
                        if isinstance(legend_label, str):
                            drawnGlyph = figureI.scatter(x=dataSpecX, y=dataSpecY, fill_alpha=1, source=cds_used, size=markerSize,
                                    color=color, marker=marker, legend_label=legend_label)
                        else:
                            drawnGlyph = figureI.scatter(x=dataSpecX, y=dataSpecY, fill_alpha=1, source=cds_used, size=markerSize,
                                color=color, marker=marker, legend_label=''.join(legend_label.components))
                    if optionLocal['size'] in paramDict:
                        paramDict[optionLocal['size']]["subscribed_events"].append(["value", drawnGlyph.glyph, "size"])
                elif visualization_type in ("line", "band"):
                    varNameX = variables_dict["X"]["name"]
                    varNameY = variables_dict["Y"]["name"]
                    x_transform_modified = modify_2d_transform(x_transform_parsed, x_transform_customjs, variables_dict["Y"]["name"], cds_used) if x_transform else None
                    y_transform_modified = modify_2d_transform(y_transform_parsed, y_transform_customjs, variables_dict["X"]["name"], cds_used) if y_transform else None
                    dataSpecX = {"field":varNameX, "transform":x_transform_modified} if x_transform else varNameX
                    dataSpecY = {"field":varNameY, "transform":y_transform_modified} if y_transform else varNameY
                    x_label = getHistogramAxisTitle(cdsDict, varNameX, cds_name)
                    if x_transform:
                        x_label = f"{{{x_transform}}} {x_label}"
                    y_label = getHistogramAxisTitle(cdsDict, varNameY, cds_name)
                    if y_transform:
                        y_label = f"{{{y_transform}}} {y_label}"
                else:
                    raise NotImplementedError(f"Visualization type not supported: {visualization_type}; the accepted "
                                              f"types are " + ", ".join(repr(t) for t in FIGURE_TYPES))
                lineRenderers = []
                if visualization_type == "band":
                    lineRenderers = addBands(figureI, cdsDict, paramDict, cds_name, cds_used, varNameX, varNameY,
                                             variables_dict["upper"]["name"], bandStyleChecked,
                                             color if isinstance(color, str) else colorAll[max(length, 4)][i],
                                             list(colorAll[10]), optionLocal.get("color", weightsColour))
                    drawnGlyph = lineRenderers[0]
                if visualization_type in LINE_TYPES:
                    lineLegend = None
                    if visualization_type == "line":
                        lineLegend = makeAxisLabelFromTemplate(f"{y_label} vs {x_label}", paramDict, meta)
                        if not isinstance(lineLegend, str):
                            lineLegend = ''.join(lineLegend.components)
                    if lineStyleChecked["legend_label"] is not None:
                        lineLegend = lineStyleChecked["legend_label"]
                    lineRenderers = addLines(figureI, cdsDict, paramDict, cds_name, cds_used, dataSpecX, dataSpecY,
                                             lineStyleChecked, color if isinstance(color, str) else colorAll[max(length, 4)][i],
                                             list(colorAll[10]), lineLegend, optionLocal.get("color", weightsColour))
                    if drawnGlyph is None:
                        drawnGlyph = lineRenderers[0]
                if varColor is not None and varColor["name"] in paramDict:
                    if len(color["transform"].domain) == 0:
                        color["transform"].domain = [(drawnGlyph, color["field"])]
                        # HACK: This changes the color mapper's domain, which only consists of one field. 
                        paramDict[varColor["name"]]["subscribed_events"].append(["value", CustomJS(args={"transform": color["transform"]}, code="""
                            transform.domain[0] = [transform.domain[0][0], this.value]
                            transform.change.emit()
                        """)])
                    paramDict[varColor["name"]]["subscribed_events"].append(["value", CustomJS(args={"glyph": drawnGlyph.glyph}, code=colorMapperCallback)])
                if cds_name not in hover_tool_renderers:
                    hover_tool_renderers[cds_name] = []
                if visualization_type == "line":
                    hover_tool_renderers[cds_name].extend(lineRenderers)
                elif visualization_type == "band":
                    pass                                         # the band's polygons have no rows to hover over
                else:
                    hover_tool_renderers[cds_name].append(drawnGlyph)
                if variables_dict['errX'] is not None:
                    if isinstance(variables_dict['errX'], dict):
                        if x_transform:
                            barLower, barUpper = errorBarWidthAsymmetric((variables_dict['errX'],variables_dict['errX']), variables_dict['X'], cds_used, x_transform_parsed, paramDict,
                                                                         varOther=variables_dict['Y'], orientation=0)
                            errorX = Quad(top=dataSpecY, bottom=dataSpecY, left=barLower, right=barUpper, line_color=color)                          
                        else:
                            errWidthX = errorBarWidthTwoSided(variables_dict['errX'], paramDict)
                            errorX = VBar(top=dataSpecY, bottom=dataSpecY, width=errWidthX, x=varNameX, line_color=color)
                    elif isinstance(variables_dict['errX'], tuple):
                        barLower, barUpper = errorBarWidthAsymmetric(variables_dict['errX'], variables_dict['X'], cds_used)
                        errorX = Quad(top=dataSpecY, bottom=dataSpecY, left=barLower, right=barUpper, line_color=color)                        
                    figureI.add_glyph(cds_used, errorX)
                if variables_dict['errY'] is not None:
                    if isinstance(variables_dict['errY'], dict):
                        if y_transform:
                            barLower, barUpper = errorBarWidthAsymmetric((variables_dict['errY'],variables_dict['errY']), variables_dict['Y'], cds_used, y_transform_parsed, paramDict,
                                                                         varOther=variables_dict['X'], orientation=1)
                            errorY = Quad(top=barUpper, bottom=barLower, left=dataSpecX, right=dataSpecX, line_color=color)
                        else:
                            errWidthY = errorBarWidthTwoSided(variables_dict['errY'], paramDict)
                            errorY = HBar(left=dataSpecX, right=dataSpecX, height=errWidthY, y=varNameY, line_color=color)
                    elif isinstance(variables_dict['errY'], tuple):
                        barLower, barUpper = errorBarWidthAsymmetric(variables_dict['errY'], variables_dict['Y'], cds_used, y_transform_parsed, paramDict,
                                                                     varOther=variables_dict['X'], orientation=1)
                        errorY = Quad(top=barUpper, bottom=barLower, left=dataSpecX, right=dataSpecX, line_color=color)
                    figureI.add_glyph(cds_used, errorY)
                if 'tooltips' in optionLocal and cds_names[i] is None:
                    tooltipColumns = getTooltipColumns(optionLocal['tooltips'])
                else:
                    tooltipColumns = getTooltipColumns(cdsDict[cds_name].get("tooltips", []))
                _, _, memoized_columns, tooltip_sources = getOrMakeColumns(list(tooltipColumns), cds_names[i], cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
                sources.update(tooltip_sources)
            if cds_name == "$IGNORE":
                cds_name = varY
            if figure_cds_name is None and cds_name != "$IGNORE":
                figure_cds_name = cds_name
            elif figure_cds_name != cds_name:
                figure_cds_name = ""
            if len(variables[0]) > len(xAxisTitleBuilder):
                xAxisTitleBuilder.append(x_label)
            if len(variables[1]) > len(yAxisTitleBuilder):
                yAxisTitleBuilder.append(y_label)

        xAxisTitle = ", ".join(xAxisTitleBuilder)
        yAxisTitle = ", ".join(yAxisTitleBuilder)

        xAxisTitle = optionLocal.get("xAxisTitle", xAxisTitle)
        yAxisTitle = optionLocal.get("yAxisTitle", yAxisTitle)
        plotTitle = yAxisTitle + " vs " + xAxisTitle
        if color_axis_title is not None:
            plotTitle = f"{plotTitle} vs {color_axis_title}"
        plotTitle = optionLocal.get("plotTitle", plotTitle)

        xAxisTitleModel = makeAxisLabelFromTemplate(xAxisTitle, paramDict, meta)
        applyParametricAxisLabel(xAxisTitleModel, figureI.xaxis[0], "axis_label")
        yAxisTitleModel = makeAxisLabelFromTemplate(yAxisTitle, paramDict, meta)
        applyParametricAxisLabel(yAxisTitleModel, figureI.yaxis[0], "axis_label")
        plotTitleModel = makeAxisLabelFromTemplate(plotTitle, paramDict, meta)
        applyParametricAxisLabel(plotTitleModel, figureI.title, "text")

        if color_bar is not None:
            figureI.add_layout(color_bar, 'right')
        for iCds, iRenderers in hover_tool_renderers.items():
            if cdsDict[iCds].get("tooltips", None) is not None:
                figureI.add_tools(HoverTool(tooltips=cdsDict[iCds]["tooltips"], renderers=iRenderers))
        if figureI.legend:
            figureI.legend.click_policy = "hide"
            if optionLocal["legendTitle"] is not None:
                logging.warn("legendTitle is deprecated, please use the 'title' field in 'legend_options'")
                figureI.legend.title = optionLocal["legendTitle"]
            elif figure_cds_name != "":
                figureI.legend.title = figure_cds_name
            if 'legend_options' in optionLocal:
                legend_options = optionLocal['legend_options'].copy()
                legend_options_parameters = {}
                for i, iOption in legend_options.items():
                    if iOption in paramDict:
                        legend_options_parameters[i] = paramDict[iOption]
                for i, iOption in legend_options_parameters.items():
                    legend_options[i] = iOption['value']
                figureI.legend.update(**legend_options)
                for i, iOption in legend_options_parameters.items():
                    iOption["subscribed_events"].append(["value", figureI.legend[0], i])        
        plotArray.append(figureI)
        if "name" in optionLocal:
            plotDict[optionLocal["name"]] = figureI
    # PHASE_5 Group 4 (ST-D1): the columns the linear fits read are used columns of their tables
    for fitSource, fitColumns in fitterColumns:
        _, _, memoized_columns, fit_sources = getOrMakeColumns(fitColumns, fitSource, cdsDict, paramDict, jsFunctionDict, memoized_columns, aliasDict, cdsFullGetter=getOrMakeCdsFull)
        sources.update(fit_sources)
    # PHASE_5_4 iteration 2c (2C-12): a table with its own controls but no figure gets its tables made too (they are
    # made when a figure or a histogram uses the table); its controls' filters read them. Before, the page build failed
    # ("source doesn't have a value set").
    for iName, widgets in widgetDict.items():
        if iName in cdsDict and any("filter" in w for w in widgets.get("widgetList", [])):
            getOrMakeCdsFull(cdsDict, paramDict, iName)
    histoList = []
    # PHASE_5_6, the memory work: the columns that hold a grid's selections and weights
    seriesOfGrids = {i for h in cdsDict.values() if h.get("series_of_grid") for i in paramDict[h["weights"]]["options"]}
    for cdsKey, cdsValue in cdsDict.items():
        # Ignore unused data sources
        if cdsKey not in memoized_columns or "cdsOrig" not in cdsValue:
            continue
        # Populate the data sources - original columns
        if cdsValue["type"] == "source":
            sent_data = {}
            for key, value in memoized_columns[cdsKey].items():
                if (cdsKey, value["name"]) in sources:
                    if value["type"] == "server_derived_column":
                        sent_data[value["name"]] = _smallest(value["value"]) if value["name"] in seriesOfGrids else value["value"]
                    elif value["type"] == "column":
                        sent_data[value["name"]] = cdsValue["data"][value["name"]]
            cdsOrig = cdsValue["cdsOrig"]
            for i, iColumn in sent_data.items():   # PHASE_5 v0.2 (review F2): beyond 2^53 refused, compressed or not
                checkSafeIntegers(np.asarray(iColumn), i)
            if cdsValue['arrayCompression'] is not None:
                # PHASE_5 Batch 2A (B7, TR-D3): integer columns are never rounded; beyond 2^53 they are refused
                integerColumns = {i for i, iColumn in sent_data.items() if np.asarray(iColumn).dtype.kind in "iu"}
                sent_data = {i:removeInt64(iColumn, i) for i, iColumn in sent_data.items()}
                cdsCompress0, sizeMap= compressCDSPipe(sent_data, options["arrayCompression"],1, integerColumns=integerColumns)
                for keyCompressed, valueCompressed in cdsCompress0.items():
                    if isinstance(valueCompressed["array"], bytes):
                        cdsCompress0[keyCompressed]["array"] = base64.b64encode(valueCompressed["array"]).decode("utf-8")
                        cdsCompress0[keyCompressed]["actionArray"].append("base64")
                        cdsCompress0[keyCompressed]["decodeProgram"].insert(0,"base64_decode")
                cdsOrig.inputData = cdsCompress0
                cdsOrig.sizeMap = sizeMap
                # PHASE_5 group 6: the table's own row count; before, the first decoded column set the length, so a
                # corrupted first column made the good columns be refused
                cdsOrig.nRows = _tableRowCount(sent_data, cdsValue["data"])
            else:
                cdsOrig.data = sent_data
        elif cdsValue["type"] in ["histogram", "histo2d", "histoNd"]:
            cdsOrig = cdsValue["cdsOrig"]
            if "histograms" in cdsValue:
                for key, value in memoized_columns[cdsKey].items():
                    if key in cdsValue["histograms"]:
                        if value["type"] == "column":
                            cdsOrig.histograms[key] = cdsValue["histograms"][key]
        # Nothing needed for projections, they already come populated on initialization because of a quirk in the interface
        # In future an option can be added for creating them from array

        # Add aliases
        if "cdsFull" not in cdsValue:
            continue
        aliasArrayLocal = set()
        weakAll = []
        for key, value in memoized_columns[cdsKey].items():
            columnKey = value["name"]
            # PHASE_5 Group 6 (F1, the Architect, 2026-11-21: column names are plain ASCII, and this is enforced): a
            # column whose name is a variable name but not plain ASCII, such as sigma-cut, is listed too, so that a
            # function which uses it is refused by name (CustomJSNAryFunction); the function never gets it. Before, it
            # was left out, and such a function failed with a ReferenceError. Pages without such columns are unchanged.
            if re.match(RE_VALID_NAME, columnKey) or (columnKey.isidentifier() and not columnKey.isascii()):
                if (cdsKey, columnKey) in sources:
                    weakAll.append(columnKey)
                elif cdsKey in aliasDict and columnKey in aliasDict[cdsKey] and aliasDict[cdsKey][columnKey].get("fields", []) is not None:
                    weakAll.append(columnKey)
        cdsFull = cdsValue["cdsFull"]
        for key, value in memoized_columns[cdsKey].items():
            columnKey = value["name"]
            if (cdsKey, columnKey) not in sources:
                # User defined aliases
                if value["type"] in ["alias", "expr"]:
                    cdsFull.mapping[columnKey] = aliasDict[cdsKey][columnKey]
                    if "transform" in aliasDict[cdsKey][columnKey]:
                        aliasArrayLocal.add(aliasDict[cdsKey][columnKey]["transform"])
                    if "fields" in aliasDict[cdsKey][columnKey] and aliasDict[cdsKey][columnKey]["fields"] is None:
                        aliasDict[cdsKey][columnKey]["fields"] = "auto"
                        aliasDict[cdsKey][columnKey]["transform"].fields = weakAll
                        aliasDict[cdsKey][columnKey]["transform"].auto_fields = True
                # Columns directly controlled by parameter
                elif value["type"] == "parameter":
                    cdsFull.mapping[columnKey] = paramDict[value["name"]]["value"]
                    paramDict[value["name"]]["subscribed_events"].append(["value", CustomJS(args={"cdsAlias": cdsDict[cdsKey]["cdsFull"], "key": columnKey},
                                                                                            code="""
                                                                                                cdsAlias.mapping[key] = this.value;
                                                                                                cdsAlias.invalidate_column(key);
                                                                                            """)])
        cdsFull.columnDependencies = list(aliasArrayLocal)

    tableIntersections = {}       # PHASE_5_4 stage 3: each table's intersection of its controls' filters
    unattachedIntersections = []  # iteration 2c (2C-12): those no figure, histogram or drawn table uses
    for iName, iCds in cdsDict.items():
        if "cdsFull" not in iCds:
            continue
        widgets = widgetDict.get(iName, {})
        widgetList = widgets.get("widgetList", [])
        cdsOrig = iCds["cdsOrig"]
        cdsFull = iCds["cdsFull"]
        cdsSel = iCds.get("cdsSel", None)
        histoList = []
        for cdsKey, cdsValue in cdsDict.items():
            if cdsKey not in memoized_columns or "cdsOrig" not in cdsValue:
                continue
            if cdsValue["type"] in ["histogram", "histo2d", "histoNd"] and cdsValue.get("source", None) == iName:
                if isinstance(cdsValue["cdsOrig"], CDSStack):
                    for i in cdsValue["cdsOrig"].sources:
                        histoList.append(i)
                else:
                    histoList.append(cdsValue["cdsOrig"])
        intersectionFilter = LazyIntersectionFilter(filters=[])
        for iWidget in widgetList:
            if "filter" in iWidget:
                field = iWidget["filter"].field
                # iteration 2c (2C-12): a control's column on a table without figures is known only under its full name
                # ("coll.vz"), not under the field its filter reads ("vz"): then it is a column of the table
                memo = memoized_columns.get(iName, {}).get(field, {"type": "column"})
                if memo["type"] in ["alias", "expr"]:
                    iWidget["filter"].source = cdsFull
                else:
                    iWidget["filter"].source = cdsOrig    
                intersectionFilter.filters.append(iWidget["filter"])
        # PHASE_5_4 stage 4: the statistics count a table only when its intersection is part of the page (a figure or a
        # histogram of the table uses it); else no model id would name it (found by the checks on a joined page)
        # iteration 2c (2C-12): also a table with controls and no figure; its intersection is then made part of the page
        # by the statistics model (its tags), so that the model finds it by its id
        onPage = len(intersectionFilter.filters) > 0
        if onPage:
            tableIntersections[iName] = intersectionFilter
            if not (histoList or cdsSel):
                unattachedIntersections.append(intersectionFilter)
        if cdsSel is not None:
            for iFilter, iCdsSel in cdsSel.items():
                filterNew = iCds.get("filters", {}).get(iFilter, None)
                if filterNew is not None:
                    if len(intersectionFilter.filters)>0:
                        iCdsSel.filter = LazyIntersectionFilter(filters=[intersectionFilter, filterNew])
                    else:
                        iCdsSel.filter = filterNew
                elif len(intersectionFilter.filters)>0:
                    iCdsSel.filter = intersectionFilter
        if len(intersectionFilter.filters)>0:
            for i in histoList:
                i.filter = intersectionFilter
    connectWidgetCallbacks(widgetParams, widgetArray, paramDict, None)
    if selectionTables:
        widgetNames = []
        widgetFields = []
        widgetTypes = []
        widgetActive = []
        widgetValues = []
        i=0
        selectionCDS = ColumnDataSource()
        for iCds, widgets in widgetDict.items():
            widgetList = widgets["widgetList"]
            for iWidget in widgetList:
                widgetActive.append(iWidget["filter"].active)
                widgetNames.append(iCds if iCds is not None else "")
                widgetFields.append(iWidget["filter"].field)
                iFilter = iWidget["filter"]
                if isinstance(iFilter, RangeFilter) and iWidget.get("type") == "range" and isinstance(iWidget.get("widget"), RangeSlider):
                    # PHASE_5 Batch 1: a range slider's filter is open (+-Infinity) at automatic limits, so the table shows
                    # the slider's value - what it showed before, when the filter range was linked to that value
                    widgetTypes.append("range")
                    widgetValues.append(f"[{iWidget['widget'].value[0]}, {iWidget['widget'].value[1]}]")
                    if selectionCDS is not None:
                        iWidget["widget"].js_on_change("value", CustomJS(args={"target":selectionCDS, "i":i}, code="""
                            target.patch({"value": [[i, "["+cb_obj.value.join(', ')+ "]" ]]},{});
                        """))
                elif isinstance(iFilter, RangeFilter):
                    widgetTypes.append("range")
                    widgetValues.append(f"[{iFilter.range[0]}, {iFilter.range[1]}]")
                    if selectionCDS is not None:
                        iFilter.js_on_change("change", CustomJS(args={"target":selectionCDS, "i":i}, code="""
                            target.patch({"value": [[i, "["+this.range.join(', ')+ "]" ]]},{});
                        """))
                elif isinstance(iWidget["filter"], MultiSelectFilter):
                    widgetTypes.append(f"multiselect ({iFilter.how})")
                    widgetValues.append(f"{{{', '.join(iFilter.selected)}}}")
                    if selectionCDS is not None:
                        iFilter.js_on_change("change", CustomJS(args={"target":selectionCDS, "i":i}, code="""
                            target.patch({"value": [[i, '{'+this.selected.join(', ')+'}' ]]},{});
                        """))
                elif isinstance(iWidget["filter"], ColumnFilter):
                    widgetTypes.append("expression")
                    if iFilter.field in aliasDict[iCds]:
                        widgetValues.append(aliasDict[iCds][iFilter.field]["transform"].func)
                        if selectionCDS is not None:
                            aliasDict[iCds][iFilter.field]["transform"].js_on_change("change", CustomJS(args={"target":selectionCDS, "i":i}, code="""
                                target.patch({"value": [[i, this.func ]]},{});
                            """))
                    else:
                        widgetValues.append("true")
                iWidget["row"] = i            # PHASE_5_4 stage 3: the control's row, for its numbers
                i += 1
        # PHASE_5_4 stage 3 (8.3): one row "all controls" per table with controls, after the controls' rows
        controlColumn = [w.get("name") or w["filter"].field for widgets in widgetDict.values() for w in widgets["widgetList"]]
        tableRows = {}
        for iCds in widgetDict:
            if iCds in tableIntersections:
                tableRows[iCds] = i
                i += 1
                widgetTypes.append("all controls")
                widgetNames.append(iCds if iCds is not None else "")
                widgetFields.append("")
                widgetValues.append("")
                widgetActive.append("")
                controlColumn.append("")
        blank = [""] * len(widgetTypes)
        selectionTableData={"type":widgetTypes, "cdsName":widgetNames, "field":widgetFields, "value":widgetValues, "active":widgetActive,
                            "control": controlColumn, "state": list(blank), "missing": list(blank), "selected": list(blank),
                            "rejected": list(blank), "only_here": list(blank)}
        selectionCDS.data = selectionTableData
    for i in selectionTables:
        i.source = selectionCDS
        i.view = CDSView()
    _stats = _makeStatistics(widgetDict, tableIntersections, controlCounts, selectionCDS if selectionTables else None,
                             tableRows if selectionTables else {}, selectionTables, plotDict, statisticsCheck)
    if _stats is not None and unattachedIntersections:
        _stats.tags = list(_stats.tags) + unattachedIntersections
    if isinstance(options['layout'], list) or isinstance(options['layout'], dict):
        pAll = processBokehLayoutArray(options['layout'] if page_fit is None else _fitLayout(options['layout']),
                                       plotArray, plotDict)
    if options['doDraw']:
        show(pAll)
    # PHASE_5 Group 4 (R-4): the main table's model exists only if something on the page uses the main table
    return pAll, makeCdsSel(cdsDict, paramDict, cds_name), plotArray, colorMapperDict, cdsDict.get(None, {}).get("cdsOrig"), histoList, cdsHistoSummary, [], paramDict, aliasDict, plotDict


def _makeStatistics(widgetDict, tableIntersections, controlCounts, tableSource, tableRows, selectionTables, plotDict,
                    checkMode=None):
    """PHASE_5_4 stage 3 (proposal v0.4, section 8): one RIStatistics model for the page, when anything shows the
    numbers (the title rows and table lines with controlCounts, or a selection table); none otherwise - then nothing is
    computed. Each table line is registered in plotDict under its name, for the tab's legend line."""
    if not tableIntersections or not (controlCounts or tableSource is not None):
        return None
    from RootInteractive.InteractiveDrawing.bokeh.RIStatistics import RIStatistics
    tables, controls = [], []
    for iCds, widgets in widgetDict.items():
        intersection = tableIntersections.get(iCds)
        if intersection is None:
            continue
        t = len(tables)
        tables.append((iCds, intersection))
        for w in widgets["widgetList"]:
            if w.get("filter") is not None and w["filter"] in intersection.filters:
                controls.append((t, w))
    names = ["main" if iCds is None else str(iCds) for iCds, _ in tables]
    lines = [_tableLine(name) if controlCounts else None for name in names]
    ident = lambda m: m.id if m is not None else ""
    stats = RIStatistics(
        table_names=names, intersections=[x.id for _, x in tables], table_lines=[ident(x) for x in lines],
        all_rows=[tableRows.get(iCds, -1) for iCds, _ in tables],
        control_names=[w.get("name") or w["filter"].field for _, w in controls], control_tables=[t for t, _ in controls],
        filters=[w["filter"].id for _, w in controls], popups=[ident(w.get("popup")) for _, w in controls],
        texts=[ident(w.get("stats")) for _, w in controls], table_rows=[w.get("row", -1) for _, w in controls],
        table_source=ident(tableSource), only_here=tableSource is not None,
        check_mode=checkMode or STATISTICS_CHECK_DEFAULT)
    # the model is part of the page through every element that shows its numbers (any of them may be laid out alone);
    # it holds only ids, so nothing else becomes reachable from these elements
    for m in [x for x in lines if x is not None] + [w.get("stats") for _, w in controls if w.get("stats") is not None] \
            + list(selectionTables):
        m.tags = list(m.tags) + [stats]
    for line in lines:
        if line is not None:
            plotDict[line.name] = line
    return stats


def addHisto2dGlyph(fig, histoHandle, marker, options):
    visualization_type = "heatmap"
    if "visualization_type" in options:
        visualization_type = options["visualization_type"]
    checkHistogramType(visualization_type, HISTOGRAM_2D_TYPES, "2-D", histoHandle)
    cdsHisto = histoHandle["cdsSel"][None]

    tooltips = None
    if "tooltips" in histoHandle:
        tooltips = histoHandle["tooltips"]
    elif "tooltips" in options:
        tooltips = options["histo2dTooltips"]

    if visualization_type == "heatmap":
        # Flipping histogram axes probably doesn't make sense in this case.
        mapperC = {"field": "bin_count", "transform": LinearColorMapper(palette=options['palette'])}
        color_bar = ColorBar(color_mapper=mapperC['transform'], width=8, location=(0, 0),
                             title="Count")
        histoGlyph = Quad(left="bin_bottom_0", right="bin_top_0", bottom="bin_bottom_1", top="bin_top_1",
                          fill_color=mapperC, line_width=0)
        histoGlyphRenderer = fig.add_glyph(cdsHisto, histoGlyph)
        fig.add_layout(color_bar, 'right')
    elif visualization_type == "colZ":
        mapperC = {"field": "bin_count", "transform": LinearColorMapper(palette=options['palette'])}
        color_bar = ColorBar(color_mapper=mapperC['transform'], width=8, location=(0, 0),
                             title=histoHandle["variables"][1])
        if options["legend_field"] is None:
            histoGlyphRenderer = fig.scatter(x="bin_center_0", y="bin_count", fill_alpha=1, source=cdsHisto, size=options['size'],
                            color=mapperC, marker=marker, legend_label="Histogram of " + histoHandle["variables"][0])
        else:
            histoGlyphRenderer = fig.scatter(x="bin_center_0", y="bin_count", fill_alpha=1, source=cdsHisto, size=options['size'],
                            color=mapperC, marker=marker, legend_field=options["legend_field"])
        if "show_histogram_error" in options:
            errorbar = VBar(x="bin_center_0", width=0, top="errorbar_high", bottom="errorbar_low", line_color=mapperC)
            fig.add_glyph(cdsHisto, errorbar)
        fig.add_layout(color_bar, 'right')
    if tooltips is not None:
        fig.add_tools(HoverTool(renderers=[histoGlyphRenderer], tooltips=tooltips))


def addHistogramGlyph(fig, histoHandle, marker, colorHisto, size, options):
    cdsHisto = histoHandle["cdsSel"][None]
    if 'color' in options:
        colorHisto = options['color']
    tooltips = None
    if "tooltips" in histoHandle:
        tooltips = histoHandle["tooltips"]
    elif "histoTooltips" in options:
        tooltips = options["histoTooltips"]
    visualization_type = "points"
    histoGlyphRenderer = None
    if "visualization_type" in options:
        visualization_type = options["visualization_type"]
    checkHistogramType(visualization_type, HISTOGRAM_1D_TYPES, "1-D", histoHandle)
    if visualization_type == "bars":
        if options['flip_histogram_axes']:
            histoGlyph = Quad(left=0, right="bin_count", bottom="bin_bottom", top="bin_top", fill_color=colorHisto)
        else:
            histoGlyph = Quad(left="bin_bottom", right="bin_top", bottom=0, top="bin_count", fill_color=colorHisto)
        histoGlyphRenderer = fig.add_glyph(cdsHisto, histoGlyph)
    elif visualization_type == "points":
        if options['flip_histogram_axes']:
            histoGlyphRenderer = fig.scatter(y="bin_center", x="bin_count", color=colorHisto, marker=marker, source=cdsHisto, size=size,
                        legend_label=histoHandle["variables"][0])
            if "show_histogram_error" in options:
                errorbar = HBar(y="bin_center", height=0, left="errorbar_low", right="errorbar_high", line_color=colorHisto)
                fig.add_glyph(cdsHisto, errorbar)
        else:
            histoGlyphRenderer = fig.scatter(x="bin_center", y="bin_count", color=colorHisto, marker=marker, source=cdsHisto, size=size,
                        legend_label=histoHandle["variables"][0])
            if "show_histogram_error" in options:
                errorbar = VBar(x="bin_center", width=0, top="errorbar_high", bottom="errorbar_low", line_color=colorHisto)
                fig.add_glyph(cdsHisto, errorbar)
    if tooltips is not None:
        fig.add_tools(HoverTool(renderers=[histoGlyphRenderer], tooltips=tooltips))

_SIGMA_TYPES = ("sigma", "sigmaMed", "sigmaTM")
_AUTOMATIC_TYPES = ("auto", "minmax", "unique") + _SIGMA_TYPES
SPINNER_MIN_STEP = 1e-16          # Bokeh 3.3: Spinner.step is a Float in [1e-16, inf]


def _isNumber(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _padConstant(v: float):
    """PHASE_5_4 6.7: the limits around a constant v: [v - 0.5, v + 0.5] when those differ; otherwise a padding of a
    few float spacings, one-sided at the largest double."""
    lo, hi = v - 0.5, v + 0.5
    if lo != hi and math.isfinite(lo) and math.isfinite(hi):
        return lo, hi
    a = abs(v)
    spacing = float(np.nextafter(a, np.inf) - a)
    if not math.isfinite(spacing):               # at the largest double: the spacing below it
        spacing = float(a - np.nextafter(a, 0.0))
    d = 4 * spacing                              # the same distance on both sides, so that the midpoint is v
    lo, hi = v - d, v + d
    if not math.isfinite(hi):
        lo, hi = v - 2 * d, v
    if not math.isfinite(lo):
        lo, hi = v, v + 2 * d
    return lo, hi


def sliderLimits(df, params: list, kind: str = "range", **kwargs):
    """PHASE_5_4 6.7: (start, end, step, flag, centre) of a control on a column (centre: where a single slider
    starts, the midpoint, or the value of a constant column): flag is "" for ordinary limits, "degenerate"
    for a column without two distinct finite values (editing disabled), "browser" for a column whose values only the
    browser knows (the page takes its finite limits at the first load). Every refusal is a ValueError naming the
    control."""
    options = {'type': 'auto', 'bins': 30, 'sigma': 4, 'limits': (0.05, 0.05)}
    options.update(kwargs)
    name = params[0]
    who = f"{kind} control {name!r}"
    t = options['type']
    bins = options['bins']
    if not (_isNumber(bins) and math.isfinite(bins) and float(bins).is_integer() and bins > 0):
        raise ValueError(f"{who}: bins={bins!r} must be a positive integer")
    sigma = options['sigma']
    if not (_isNumber(sigma) and math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"{who}: sigma={sigma!r} must be a positive finite number")
    if len(params) > 1:
        t = "user"
    if t == "sigmaTM":
        try:
            from scipy.stats import mstats
            mstats.trimmed_mean(np.arange(100.0), limits=options['limits'])
            mstats.trimmed_std(np.arange(100.0), limits=options['limits'])
        except Exception as e:                                       # noqa: BLE001 - SciPy decides
            raise ValueError(f"{who}: limits={options['limits']!r} are not accepted by SciPy: {e}") from None
    if t == "user":
        start, end = params[1], params[2]
        if not (_isNumber(start) and _isNumber(end) and math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{who}: the explicit limits {start!r}, {end!r} must be finite numbers")
        # PHASE_5_4 iteration 2b (register A1): NumPy numbers are made Python floats first; subtracted in their own
        # type (int8 -128 .. 127) the difference overflowed into a reversed range or a negative step
        start, end = float(start), float(end)
        if start > end:
            raise ValueError(f"{who}: the explicit limits {start!r}, {end!r} are reversed")
        if len(params) > 3 and not (_isNumber(params[3]) and math.isfinite(params[3]) and params[3] > 0):
            raise ValueError(f"{who}: the explicit step {params[3]!r} must be a positive finite number")
        if df is not None and name in df and np.asarray(df[name]).dtype.kind not in "fiub":
            raise ValueError(f"{who}: the column {name!r} is not numeric ({np.asarray(df[name]).dtype}); a range "
                             f"control needs numbers, also with explicit limits")
        if not math.isfinite(end - start):
            raise ValueError(f"{who}: the explicit span {start!r} to {end!r} cannot be represented (it is wider than "
                             f"the largest double)")
        if start == end:
            v = float(start)
            start, end = _padConstant(v)
            return start, end, (end - start) / bins, "degenerate", v
        step = (end - start) / bins
        if not step > 0:                      # a span of a few subnormal numbers: the smallest positive step
            step = min(end - start, 5e-324)
        return start, end, step, "", start / 2 + end / 2
    if t not in _AUTOMATIC_TYPES:
        raise ValueError(f"{who}: unknown type {t!r}; the automatic types are {list(_AUTOMATIC_TYPES)}")
    if df is None or name not in df:
        if t in _SIGMA_TYPES:
            raise ValueError(f"{who}: the type {t!r} needs statistics that only Python computes, and the column "
                             f"{name!r} is computed in the browser; give explicit limits")
        return 0.0, 1.0, 1.0 / bins, "browser", 0.5
    values = np.asarray(df[name])
    if values.dtype.kind not in "fiub":
        raise ValueError(f"{who}: the column {name!r} is not numeric ({values.dtype}); a range control needs numbers")
    v = values.astype(np.float64)
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        return 0.0, 1.0, 1.0 / bins, "degenerate", 0.5
    nUnique = None
    if t in ("auto", "minmax", "unique"):
        start, end = float(fin.min()), float(fin.max())
        if t == "unique":
            nUnique = np.unique(fin).size
    else:
        # computed around the median, so that a sum of large equal values cannot overflow
        ordered = np.sort(fin)
        half = ordered.size // 2
        shift = float(ordered[half])
        median = shift if ordered.size % 2 else float(ordered[half - 1]) / 2 + shift / 2   # cannot overflow
        with np.errstate(over="ignore", invalid="ignore"):
            rel = fin - shift
        if t == "sigmaTM":
            from scipy.stats import mstats
            centre = mstats.trimmed_mean(rel, limits=options['limits'])
            spread = mstats.trimmed_std(rel, limits=options['limits'])
            if np.ma.is_masked(centre) or np.ma.is_masked(spread):
                raise ValueError(f"{who}: the trim limits {options['limits']!r} leave no value of the column")
            centre, spread = shift + float(centre), float(spread)
        else:
            centre = median if t == "sigmaMed" else shift + float(rel.mean())
            spread = float(rel.std(ddof=1)) if fin.size > 1 else 0.0
        start, end = centre - sigma * spread, centre + sigma * spread
    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(end - start)):
        raise ValueError(f"{who}: the span {start!r} to {end!r} cannot be represented (it is wider than the largest "
                         f"double); give explicit limits")
    if start == end:
        v = start
        start, end = _padConstant(v)
        return start, end, (end - start) / bins, "degenerate", v
    step = (end - start) / (nUnique - 1) if nUnique else (end - start) / bins
    if not step > 0:
        step = min(end - start, 5e-324) if end - start > 0 else 5e-324
    return start, end, step, "", start / 2 + end / 2


def makeBokehSliderWidget(df: pd.DataFrame, isRange: bool, params: list, paramDict: dict, **kwargs):
    options = {
        'type': 'auto',
        'bins': 30,
        'sigma': 4,
        'limits': (0.05, 0.05),
        'title': '',
    }
    options.update(kwargs)
    name = params[0]
    title = params[0]
    if len(options['title']) > 0:
        title = options['title']
    start = 0
    end = 0
    step = 0
    value=None
    flag = ""
    centre = None
    if options['callback'] == 'parameter':
        if options['type'] == 'user':
            start, end, step = params[1], params[2], params[3]
        else:
            param = paramDict[params[0]]
            start = param['range'][0]
            end = param['range'][1]
            bins = options['bins']
            if 'bins' in param:
                bins = param['bins']
            if 'step' in param:
                step = param['step']
            else:
                step = (end - start) / bins
            value = paramDict[params[0]]["value"]
        if isRange and start == end:
            start -= 1
            end += 1
    else:
        limitOptions = {k: options[k] for k in ("type", "bins", "sigma", "limits") if k in options}
        start, end, step, flag, centre = sliderLimits(df, params, "range" if isRange else "slider", **limitOptions)
    if isRange:
        if value is None:
            value = (start, end)
        slider = RangeSlider(title=title, start=start, end=end, step=step, value=value, name=name, sizing_mode="stretch_width")
    else:
        if value is None:
            value = centre if centre is not None else start / 2 + end / 2   # PHASE_5_4 6.7: the midpoint
        slider = Slider(title=title, start=start, end=end, step=step, value=value, name=name, sizing_mode="stretch_width")
    if flag == "degenerate":
        slider.disabled = True
    slider._ri_limits_flag = flag
    return slider


def makeSliderParameters(df: pd.DataFrame, params: list, **kwargs):
    """start, end, step of a control (PHASE_5_4: see sliderLimits)."""
    limitOptions = {k: kwargs[k] for k in ("type", "bins", "sigma", "limits") if k in kwargs}
    start, end, step, _, _ = sliderLimits(df, params, kwargs.get("_kind", "range"), **limitOptions)
    return start, end, step


# ------------------------------------------------------------------ PHASE_5_4 stage 1: the control's popup (6.1 - 6.4)
_POPUP_TEXTS = {"off": "off: all rows", "on": "inside the range", "¬": "outside the range",
                "+∅": "inside the range, keep missing values", "−∅": "inside the range, remove missing values",
                "¬+∅": "outside the range, keep missing values", "¬−∅": "outside the range, remove missing values",
                "∅": "only the rows with missing values"}
_LOSSY_ACTIONS = ("relative", "delta", "sqrt_scaling")
# PHASE_5_4 stage 2 (7.1): the texts of the list controls' and the text query's popups
_LIST_TEXTS = {"off": "off: all rows", "on": "the selected values", "¬": "all except the selected values",
               "+∅": "the selected values, keep missing values", "−∅": "the selected values, remove missing values",
               "¬+∅": "all except the selected values, keep missing values",
               "¬−∅": "all except the selected values, remove missing values",
               "∅": "only the rows with missing values"}
_QUERY_TEXTS = {"off": "off: all rows", "on": "the rows where the query is true",
                "¬": "the rows where the query is false (this includes rows where a missing value makes the query false)"}


def _isMissingScalar(x) -> bool:
    """PHASE_5_4 iteration 2c (2C-09): one value of a list, missing or not: None, pandas' NA and NaT, and a number that
    is not finite (NaN, +inf, -inf), also inside a column of mixed values. Texts ("inf", "nan", "<NA>", "") are values."""
    if x is None or x is pd.NA or x is pd.NaT:
        return True
    if isinstance(x, (float, np.floating)):
        return not np.isfinite(x)
    if isinstance(x, (str, bytes)):
        return False
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def _listMissingMask(values) -> np.ndarray:
    """PHASE_5_4 stage 2 (7.2): missing values of a list column, decided on the original values: a number that is not
    finite (NaN, +inf, -inf); a text pandas calls missing (None, NaN). The texts "nan", "None", "inf", "" are values.
    Iteration 2c (2C-09): in a column of mixed values too, a number that is not finite is missing (before, +-inf were
    taken as choices there), and pandas' NA."""
    a = np.asarray(values)
    if a.dtype.kind == "f":
        return ~np.isfinite(a)
    if a.dtype.kind in "iub":
        return np.zeros(len(a), dtype=bool)
    miss = np.asarray(pd.isna(pd.Series(a, dtype=object)), dtype=bool)
    numeric = np.fromiter((isinstance(x, (float, np.floating)) for x in a.tolist()), dtype=bool, count=len(a))
    if numeric.any():
        miss |= numeric & np.fromiter((_isMissingScalar(x) for x in a.tolist()), dtype=bool, count=len(a))
    return miss


def _numericListEncoding(a, miss, authorList, name=None):
    """PHASE_5_4 iteration 3 (stage 2 item 8): _listEncoding of a column of numbers (integers or floats) with the same
    result - the entries, codes and missing rows - found by sorting and binary search instead of one Python object per
    row (1.6 s for a million float32 rows before). None when the column or the author's list is not one this path
    reproduces exactly (booleans, objects, texts or very large integers in the list): the general path is used then."""
    if a.ndim != 1 or a.dtype.kind not in "iuf":
        return None
    present = a[~miss]
    # iteration 4 (GPT49 finding 3, Claude3 N1): an integer column with a value beyond 2^53 cannot be compared as float64
    # (2^53 and 2^53 + 1 are the same float64): the general, exact path. Ordinary columns keep the fast path
    if a.dtype.kind in "iu" and present.size and (int(present.max()) > 2 ** 53 or int(present.min()) < -(2 ** 53)):
        return None
    if authorList is None:
        uniq, first = np.unique(present, return_index=True)
        entries = list(present[first])           # of equal values (0.0 and -0.0) the first one seen
        codes = np.full(len(a), -2, dtype=np.int32)
        codes[~miss] = np.searchsorted(uniq, present).astype(np.int32)
        codes[miss] = -1
        return [str(e) for e in entries], codes, miss
    entries, keys, index = [], [], []
    for e in dict.fromkeys(authorList):
        if _isMissingScalar(e):             # logged by the general path's rule, below
            continue
        if isinstance(e, (bool, np.bool_)) or not isinstance(e, (int, float, np.integer, np.floating)):
            if isinstance(e, (str, bytes)):          # a text is never equal to a number: no match, kept as an entry
                entries.append(e)
                continue
            return None
        if isinstance(e, (int, np.integer)) and abs(int(e)) > 2 ** 53:
            return None
        entries.append(e)
        keys.append(float(e))
        index.append(len(entries) - 1)
    # the same texts rule as the general path: two entries shown alike are refused there
    if len({str(e) for e in entries}) != len(entries):
        return None
    dropped = [e for e in authorList if _isMissingScalar(e)]
    if dropped:
        logging.getLogger(__name__).info("list control on column %r: %r in the author's list are missing values, "
                                         "not entries; their rows are selected by the popup's states", name, dropped)
    codes = np.full(len(a), -2, dtype=np.int32)
    if keys:
        k = np.asarray(keys, dtype=np.float64)
        order = np.argsort(k, kind="stable")
        k, idx = k[order], np.asarray(index, dtype=np.int32)[order]
        v = present.astype(np.float64)
        pos = np.clip(np.searchsorted(k, v), 0, len(k) - 1)
        hit = k[pos] == v
        sub = np.full(v.size, -2, dtype=np.int32)
        sub[hit] = idx[pos[hit]]
        codes[~miss] = sub
    codes[miss] = -1
    return [str(e) for e in entries], codes, miss


def _listEncoding(values, authorList=None):
    """PHASE_5_4 stage 2 (7.2): (labels, codes, missingMask) of a list control: the entries are the distinct
    non-missing values (sorted), or the author's list; each row's code is its entry's index, -1 for a missing value,
    -2 for a value outside the author's list."""
    a = np.asarray(values)
    miss = _listMissingMask(a)
    fast = _numericListEncoding(a, miss, authorList, getattr(values, "name", None))
    if fast is not None:            # iteration 3 (stage 2 item 8): numbers without a Python object per row
        return fast
    if authorList is None:
        present = pd.unique(a[~miss])
        try:
            entries = sorted(present)
        except TypeError:                       # mixed types: by their text
            entries = sorted(present, key=str)
    else:
        # PHASE_5_4 iteration 2b (stage 2 item 6): a missing value in the author's list (None, NaN, +-inf) is no entry:
        # its rows are the missing rows of the popup's states, never a choice; the texts 'inf', 'nan', 'None', '' stay
        def _isMissingEntry(e):       # iteration 2c (2C-09): pandas' NA too (it became a choice "<NA>")
            return _isMissingScalar(e)
        dropped = [e for e in authorList if _isMissingEntry(e)]
        if dropped:
            logging.getLogger(__name__).info("list control on column %r: %r in the author's list are missing values, "
                                             "not entries; their rows are selected by the popup's states",
                                             getattr(values, "name", None), dropped)
        entries = [e for e in dict.fromkeys(authorList) if not _isMissingEntry(e)]
    # PHASE_5_4 iteration 2b (stage 2 item 3): an entry is chosen by its text; two different values with the same text
    # (the number 1 and the text '1') could not be told apart: refused by name
    texts = {}
    for e in entries:
        t = str(e)
        if t in texts and texts[t] is not e and type(texts[t]) is not type(e):
            raise ValueError(f"list control on column {getattr(values, 'name', None)!r}: the values {texts[t]!r} and "
                             f"{e!r} are both shown as {t!r} and cannot be told apart; give one list of one type")
        texts[t] = e
    codes = np.full(len(a), -2, dtype=np.int32)
    if len(entries):
        # iteration 4: numpy's integer scalars compared with Python integers can go through float64 (np.uint64(2^53)
        # equals 2^53 + 1): the entries are matched as Python integers, exactly; their texts are unchanged
        keys = [int(e) if isinstance(e, np.integer) else e for e in entries]
        pos = pd.Index(keys, dtype=object).get_indexer(pd.Index(a.tolist(), dtype=object))
        codes[pos >= 0] = pos[pos >= 0]
    codes[miss] = -1
    return [str(e) for e in entries], codes, miss


def _provenWithoutMissing(df, name, columnType, arrayCompression) -> bool:
    """PHASE_5_4 6.1 (P-D2 a): True when Python proves the column has no missing value: an integer column, or a float
    column whose values are all finite; not compressed lossily and not computed in the browser."""
    if df is None or columnType not in ("column", "server_derived_column") or name not in df:
        return False
    values = np.asarray(df[name])
    if values.dtype.kind in "iub":
        proven = True
    elif values.dtype.kind == "f":
        proven = bool(np.isfinite(values).all())
    else:
        return False
    for pattern, actions in (arrayCompression or []):
        if re.match(pattern, name):
            return proven and not any(isinstance(a, (tuple, list)) and a and a[0] in _LOSSY_ACTIONS for a in actions)
    return proven


def _rangeControlState(kind, name, optionWidget, pageMissing, proven):
    """(missing, outside, off, label) of a range control at the start (6.4): toggleable first, then missing="only",
    then outside, then missing; the options validated by name."""
    who = f"{kind} control {name!r}"
    if "missing" in optionWidget and optionWidget["missing"] is None:
        raise ValueError(f"{who}: missing=None is not one of 'include', 'reject', 'only'; leave the option out to "
                         f"take the page's default")
    missing = optionWidget.get("missing", None)
    if missing is not None and missing not in ("include", "reject", "only"):
        raise ValueError(f"{who}: missing={missing!r} is not one of 'include', 'reject', 'only'")
    outside = optionWidget.get("outside", False)
    if not isinstance(outside, (bool, np.bool_)):
        raise ValueError(f"{who}: outside={outside!r} must be True or False")
    if missing == "only" and proven:
        raise ValueError(f"{who}: missing='only' would keep no row: Python proves the column {name!r} has no "
                         f"missing value")
    if missing is None:
        missing = pageMissing
    off = "toggleable" in optionWidget
    if proven:
        label = "¬" if outside else "on"
    elif missing == "only":
        label = "∅"
    else:
        label = ("¬" if outside else "") + ("+∅" if missing == "include" else "−∅")
    return missing, bool(outside), off, "off" if off else label, proven


def _browserLimits(widgetFilter, display, kind, optionWidget, fromData: bool = True) -> None:
    """PHASE_5_4 6.7 (review H01, H02): a control on a column computed in the browser takes its limits there, with the
    same automatic type and bins as Python would use. Iteration 3 (R04): every range filter knows its editors, so that
    a change of its column in the page gives them the new column's limits; only a browser column (`fromData`) takes
    its limits there at the first load and follows its revisions."""
    if not fromData:
        widgetFilter.update(display=list(display), display_kind=kind)
        return
    widgetFilter.update(limits_from_data=True, display=list(display), display_kind=kind,
                        bins=optionWidget.get("bins", 30), limits_type=optionWidget.get("type", "auto"))


def _filterState(popupState) -> dict:
    if popupState is None:
        return {}
    return {"missing": popupState[0], "outside": popupState[1]}


_POPUP_JS = """
const v = this.item
// the text query's field shows no colour while off (PHASE_5 Group 6c, class ri-off); other editors keep their classes
const offClass = (w, off) => { if (w.type === 'TextAreaInput')
  w.css_classes = off ? [...w.css_classes.filter(c => c !== 'ri-off'), 'ri-off'] : w.css_classes.filter(c => c !== 'ri-off') }
if (v === 'off') {
  for (const w of widgets) { w.disabled = true; offClass(w, true) }
  popup.label = 'off'
  filter.active = false
  return
}
let missing = filter.missing, outside = filter.outside
if (v === 'on') outside = false
else if (v === '¬') outside = true
else if (v === '∅') missing = 'only'
else { outside = v.startsWith('¬'); missing = v.endsWith('+∅') ? 'include' : 'reject' }
for (const w of widgets) { w.disabled = !!filter.degenerate; offClass(w, false) }   // the data decide, as last seen
popup.label = v
filter.setv('missing' in filter.properties ? {active: true, missing, outside} : {active: true, outside})
"""


# the button keeps the longest state '¬−∅' whole in 40 px: a small caret (Bokeh's takes 18 px) and 2 px of padding
_POPUP_CSS = (":host{--font-size:10px} .bk-btn{font-size:10px;line-height:12px;height:16px;padding:0 2px;min-width:0;"
              "white-space:nowrap} .bk-caret{margin:0 0 0 2px;border-top-width:3px;border-left-width:3px;"
              "border-right-width:3px}"
              " .bk-menu{min-width:max-content;left:auto;right:0;font-size:12px} .bk-menu>*{white-space:nowrap}"
              " .bk-menu>.bk-active{background-color:#e6e6e6}")
# PHASE_5_4 stage 1b v0.2 (review H07, the lighter control): the slider keeps its own title line, which Bokeh updates
# in place when the value moves (no extra text element to draw again); the title stops with an ellipsis 44 px before
# the right edge, where the popup button lies over the same line
_SLIDER_TITLE_CSS = (".bk-slider-title{display:block;margin-right:44px;white-space:nowrap;overflow:hidden;"
                     "text-overflow:ellipsis}")
# the button lies over the slider's title line, so it is drawn above the slider (the slider comes after it); while its
# menu is open the button rises above every other control (PopupButton.ts)
_POPUP_OVER_CSS = ":host{z-index:1}"
# the spinner pair's titles min(..) and max(..) shorten the same way instead of running into each other
_SPINNER_TITLE_CSS = (":host{min-width:0} .bk-input-group{min-width:0;max-width:100%} label{display:block;max-width:100%;"
                      "min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}")
LEGEND_TEXT = "∅ = missing (NaN, ±inf; no value in text) · +∅ kept · −∅ removed · ∅ only · ¬ outside / all except"

# PHASE_5_4 stage 4: the self-consistency checks of the statistics (RIStatistics.ts explains them). "basic" reuses what
# the statistics compute anyway and is on in every page; "full" counts everything again (debugging; the test harness
# sets STATISTICS_CHECK_DEFAULT to "full" for the pages built by the tests, except the speed tests); "off" checks nothing.
# A page chooses with its option statisticsCheck; in a browser, RI_STATISTICS_CHECK = "full" in the console overrides.
STATISTICS_CHECK_MODES = ("off", "basic", "full")
STATISTICS_CHECK_DEFAULT = "basic"

# PHASE_5_4 stage 3 (8.3): a control's numbers "sel 812k ∅3.1k" on its title row, at the left of the popup button,
# in a box of fixed width (the longest text, "sel 999k ∅999k", fits whole); the title stops before them
_STATS_WIDTH = 84
_STATS_CSS = (":host{font-size:10px;line-height:16px;white-space:nowrap;text-align:right;color:#444;"
              "pointer-events:none;z-index:1;overflow:hidden}")
_STATS_TITLE_MARGIN = 44 + _STATS_WIDTH + 10
_TABLE_LINE_CSS = ":host{line-height:16px;font-size:12px;white-space:nowrap;font-weight:bold}"


def _statsText(name):
    from RootInteractive.InteractiveDrawing.bokeh.StatsText import StatsText
    return StatsText(text="", name=f"ri_stats:{name}", render_as_text=True, width=_STATS_WIDTH, height=16,
                     sizing_mode="fixed", stylesheets=[InlineStyleSheet(css=_STATS_CSS)])


def _tableLine(table):
    from RootInteractive.InteractiveDrawing.bokeh.StatsText import StatsText
    return StatsText(text="", name=f"ri_table_line:{table}", render_as_text=True, margin=(2, 10, 0, 5),
                     stylesheets=[InlineStyleSheet(css=_TABLE_LINE_CSS)])


def _titleRow(kind, field, optionWidget, widgets, popup, body, stats=None):
    """PHASE_5_4 6.2 (the compact title row the Architect chose, 2026-12-13): the control's title on one row with the
    popup button at its right; the slider or the spinner pair below. Stage 1b v0.2 (review H07): the slider's own
    title line is that row (Bokeh writes the value into it in place), and the button lies over its right end; per
    control one column and the button are added to the slider, no text element and no row."""
    if kind == "spinnerRange":
        # the spinner pair keeps its two titles, min(..) and max(..); the button sits at the right of their title line
        popup.margin = (5, 5, 0, 0)
        for w in widgets:
            w.stylesheets = list(w.stylesheets) + [InlineStyleSheet(css=_SPINNER_TITLE_CSS)]
        if stats is not None:            # stage 3: the numbers between the spinners and the button
            stats.margin = (5, 5, 0, 0)
        return row(list(widgets) + ([stats] if stats is not None else []) + [popup], sizing_mode="stretch_width")
    w = widgets[0]
    w.stylesheets = list(w.stylesheets) + [InlineStyleSheet(css=_SLIDER_TITLE_CSS)]
    if stats is not None:
        w.stylesheets = list(w.stylesheets) + [InlineStyleSheet(css=f".bk-slider-title{{margin-right:{_STATS_TITLE_MARGIN}px}}")]
    # the column takes the slider's outer margin of 5 px above and below, so that it is exactly as tall as the slider
    # was alone; the button (Bokeh draws a dropdown positioned, so above the slider that follows it) takes no height
    w.margin = (0, 5, 0, 5)
    popup.align = "end"
    popup.margin = (0, 5, -16, 0)
    popup.stylesheets = list(popup.stylesheets) + [InlineStyleSheet(css=_POPUP_OVER_CSS)]
    return column(_withStats(stats, [popup, body]), sizing_mode="stretch_width", margin=(5, 0, 5, 0))


def _withStats(stats, children):
    """PHASE_5_4 stage 3 (8.3): the numbers lie over the title line as the button does, at its left; no height."""
    if stats is None:
        return children
    stats.align = "end"
    stats.margin = (0, 50, -16, 0)
    return [stats] + children


# PHASE_5_4 stage 2 (7.1): a list editor's title stops before the popup button that lies over its right end
_LIST_TITLE_CSS = ("label{display:block;margin-right:44px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}")


def _listTitleRow(widget, popup, stats=None):
    """PHASE_5_4 stage 2 (7.1): as _titleRow for a slider: the popup button lies over the right end of the editor's
    title line (the text query has none: over the top right corner of its field), so the control is no taller."""
    if isinstance(widget, TextAreaInput):
        # the text query's field: in a row with the button, so that it fills the height of its row of controls as it
        # did alone, and grows when its reason line is shown (PHASE_5 Group 6c); the button, after it, lies over its
        # top right corner (a negative left margin as wide as the button)
        popup.align = "start"
        popup.margin = (5, 5, 0, -45)
        if stats is not None:            # stage 3: the numbers at the right of the field, after the button
            stats.margin = (5, 5, 0, 0)
        return row([widget, popup] + ([stats] if stats is not None else []), sizing_mode=widget.sizing_mode or "stretch_width")
    widget.stylesheets = list(widget.stylesheets) + [InlineStyleSheet(css=_LIST_TITLE_CSS)]
    if stats is not None:
        widget.stylesheets = list(widget.stylesheets) + [InlineStyleSheet(css=f"label{{margin-right:{_STATS_TITLE_MARGIN}px}}")]
    widget.margin = (0, 5, 0, 5)
    popup.align = "end"
    popup.margin = (0, 5, -16, 0)
    popup.stylesheets = list(popup.stylesheets) + [InlineStyleSheet(css=_POPUP_OVER_CSS)]
    return column(_withStats(stats, [popup, widget]), sizing_mode="stretch_width", margin=(5, 0, 5, 0))


def _makeControlPopup(label, popupState, widgetFilter, widgets, name="", texts=None):
    from RootInteractive.InteractiveDrawing.bokeh.PopupButton import PopupButton
    texts = texts or _POPUP_TEXTS
    values = ["off", "on", "¬"] if popupState[4] else ["off", "+∅", "−∅", "¬+∅", "¬−∅", "∅"]
    popup = PopupButton(label=label, menu=[(texts[v], v) for v in values], width=40, height=16,
                        sizing_mode="fixed", align="start", margin=(0, 5, 0, 0), name=f"popup:{name}",
                        stylesheets=[InlineStyleSheet(css=_POPUP_CSS)])
    popup.js_on_event("menu_item_click", CustomJS(args={"filter": widgetFilter, "widgets": list(widgets), "popup": popup},
                                                  code=_POPUP_JS))
    return popup


_SPINNER_JS = """
const v = this.value, r = filter.range
if (v == null || !((v - v) === 0)) {           // not a finite number: keep the previous value
  if (this.value !== r[index]) this.value = r[index]
  return
}
const lo = index === 0 ? v : r[0], hi = index === 0 ? r[1] : v
if (lo === r[0] && hi === r[1]) return
const s = (hi - lo) * relative_step
if (s > 0 && isFinite(s)) { this.step = Math.max(s, 1e-16); other.step = Math.max(s, 1e-16) }   // else the last positive step
const crossed = lo > hi
for (const w of [this, other]) {
  const c = (w.css_classes || []).filter(x => x !== 'ri-problem')
  w.css_classes = crossed ? [...c, 'ri-problem'] : c
}
filter.range = [lo, hi]
"""


def _listColumnName(column: str, authorList) -> str:
    """PHASE_5_4 stage 2 (7.2): the derived code column of a list control: one per column and list of choices (a
    `select` and a `multiSelect` on one column share it, with the same codes); another list gets another name."""
    if authorList is None:
        return column + ".factor()"
    import hashlib
    # PHASE_5_4 iteration 2b (stage 2 item 3): the type of each choice is part of the key: [1] and ['1'] select other
    # rows and must not share (and overwrite) one column
    key = hashlib.sha1(repr([(type(x).__name__, str(x)) for x in authorList]).encode()).hexdigest()[:8]
    return f"{column}.factor({key})"


def makeBokehSelectWidget(df: pd.DataFrame, params: list, paramDict: dict, default=None, **kwargs):
    options = {'size': 10}
    options.update(kwargs)
    if options['callback'] == 'parameter':
        optionsPlot = [str(i) for i in paramDict[params[0]]["options"]]
        if isinstance(default, int):
            if not 0 <= default < len(optionsPlot):
                raise IndexError("Default value out of range for select widget.")
            value = optionsPlot[default]
        elif default is None:
            value = str(paramDict[params[0]]["value"])
        else:
            value = optionsPlot[optionsPlot.index(str(default))]
        return Select(title=params[0], value=value, options=optionsPlot, sizing_mode="stretch_width"), None, None
    # PHASE_5_4 stage 2 (7.2): the entries and codes from the original values; missing values are no entry
    name = options.get("name", params[0])
    authorList = list(params[1:]) if len(params) > 1 else None
    labels, codes, miss = _listEncoding(df[params[0]], authorList)
    onlyMissing = False
    if isinstance(default, int):
        if not 0 <= default < len(labels):
            raise IndexError(f"select control {name!r}: default={default} is out of the range of its "
                             f"{len(labels)} entries")
        value = labels[default]
    elif default is None:
        # PHASE_5_4 iteration 2b (stage 2 item 4): with the author's list, the first entry that the column holds (as
        # before stage 2b); the first entry when none is present
        present = [k for k in range(len(labels)) if (codes == k).any()] if authorList is not None else []
        value = labels[present[0]] if present else (labels[0] if labels else "")
    elif str(default) in labels:
        value = str(default)
    elif str(default) == "nan" and miss.any():
        # the old pseudo-entry "nan" (the missing values): the control starts at "only the missing rows"
        logging.getLogger(__name__).info("select control %r: default='nan' is translated to the state '∅' (only "
                                         "the rows with missing values)", name)
        value, onlyMissing = "", True
    else:
        raise ValueError(f"select control {name!r}: default={default!r} is not one of its entries {labels[:10]}")
    widget_local = Select(title=params[0], value=value, options=labels, sizing_mode="stretch_width")
    mapping = {label: i for i, label in enumerate(labels)}
    field = _listColumnName(params[0], authorList)
    # PHASE_5_4 iteration 2b (stage 2 item 1): the empty text "" is an entry like any other; a select selects nothing
    # only when its value is not one of its entries (a column without entries, or the old "nan" default)
    filterLocal = MultiSelectFilter(selected=[value] if value in mapping else [], field=field, how="whitelist",
                                    mapping=mapping, missing_code=-1)
    filterLocal._ri_only_missing = onlyMissing
    widget_local.js_on_change("value", CustomJS(args={"target": filterLocal}, code="""
        const m = target.mapping
        const known = m instanceof Map ? m.has(this.value) : Object.prototype.hasOwnProperty.call(m, this.value)
        target.selected = known ? [this.value] : []
    """))
    newColumn = {"name": field, "type": "server_derived_column", "value": codes}
    return widget_local, filterLocal, newColumn


def makeBokehMultiSelectWidget(df: pd.DataFrame, params: list, paramDict: dict, **kwargs):
    options = {'size': 4}
    options.update(kwargs)
    if options['callback'] == 'parameter':
        optionsPlot = [str(i) for i in paramDict[params[0]]["options"]]
        optionsSelected = [str(i) for i in paramDict[params[0]]["value"]]
        widget_local = MultiSelect(title=params[0], value=optionsSelected, options=optionsPlot, size=options['size'],
                                   sizing_mode="stretch_width")
        return widget_local, None, None
    # PHASE_5_4 stage 2 (7.2): one encoding for every list (codes; -1 missing, -2 off the author's list), read by a
    # whitelist through a lookup table: no synthetic "nan" entry, and a select on the same column shares the codes
    authorList = list(params[1:]) if len(params) > 1 else None
    labels, codes, _ = _listEncoding(df[params[0]], authorList)
    widget_local = MultiSelect(title=params[0], value=list(labels), options=labels, size=options['size'],
                               sizing_mode="stretch_width")
    field = _listColumnName(params[0], authorList)
    mapping = {label: i for i, label in enumerate(labels)}
    filterLocal = MultiSelectFilter(selected=list(labels), field=field, how="whitelist", mapping=mapping,
                                    missing_code=-1)
    widget_local.js_link("value", filterLocal, "selected")
    newColumn = {"name": field, "type": "server_derived_column", "value": codes}
    return widget_local, filterLocal, newColumn


def makeBokehMultiSelectBitmaskWidget(column: dict, title: str, mapping: dict, **kwargs):
    options = {'size': 4, "how": "all"}
    options.update(kwargs)
    keys = list(mapping.keys())
    if options["how"] in ["any", "whitelist"]:
        multiselect_value = keys
    else:
        multiselect_value = []
    widget_local = MultiSelect(title=title, value=multiselect_value, options=keys, size=options["size"], sizing_mode="stretch_width")
    filter_local = MultiSelectFilter(selected=multiselect_value, field=column["name"], how=options["how"], mapping=mapping)
    widget_local.js_link("value", filter_local, "selected")
    return widget_local, filter_local


def connectWidgetCallbacks(widgetParams: list, widgetArray: list, paramDict: dict, defaultCallback: CustomJS):
    for iDesc, iWidget in zip(widgetParams, widgetArray):
        optionLocal = {}
        params = iDesc[1]
        callback = None
        if len(iDesc) == 3:
            optionLocal = iDesc[2].copy()
        if "callback" not in optionLocal:
            if params[0] in paramDict:
                optionLocal["callback"] = "parameter"
            else:
                optionLocal["callback"] = "selection"
        if optionLocal["callback"] == "selection":
            callback = defaultCallback
        elif optionLocal["callback"] == "parameter":
            paramControlled = paramDict[iDesc[1][0]]
            for iEvent in paramControlled["subscribed_events"]:
                if len(iEvent) == 2:
                    iWidget.js_on_change(*iEvent)
                else:
                    if isinstance(iWidget, Toggle):
                        iEvent[0] = "active"
                    iWidget.js_link(*iEvent)
            continue
        if callback is not None:
            if isinstance(iWidget, Slider) or isinstance(iWidget, RangeSlider):
                iWidget.js_on_change("value", callback)
            else:
                iWidget.js_on_change("value", callback)
            iWidget.js_on_event("value", callback)


def defaultNDProfileTooltips(profDescription, varNames):
    axis_idx = profDescription.get("axis", profDescription.get("axis_idx", 0))
    quantiles = profDescription.get("quantiles", [])
    sumRanges = profDescription.get("sumRanges", [])
    tooltips = []
    for i, iAxis in enumerate(varNames):
        if i != axis_idx:
            tooltips.append((iAxis, "[@{bin_bottom_" + str(i) + "}, @{bin_top_" + str(i) + "}]"))
    tooltips.append(("Mean " + varNames[axis_idx], "@mean"))
    tooltips.append(("Std. " + varNames[axis_idx], "@std"))
    for i, iQuantile in enumerate(quantiles):
        tooltips.append((f"Quantile {iQuantile} {varNames[axis_idx]}", "@quantile_" + str(i)))
    for i, iRange in enumerate(sumRanges):
        tooltips.append((f"Sum_normed {varNames[axis_idx]} in [{iRange[0]}, {iRange[1]}]", "@sum_normed_" + str(i)))
    return tooltips

def getTooltipColumns(tooltips):
    if isinstance(tooltips, str):
        return {}
    result = set()
    tooltip_regex = re.compile(r'@(?:\w+|\{[^\}]*\})')
    for iTooltip in tooltips:
        for iField in tooltip_regex.findall(iTooltip[1]):
            if iField[1] == '{':
                result.add(iField[2:-1])
            else:
                result.add(iField[1:])
    return result

def errorBarWidthTwoSided(varError: dict, paramDict: dict, transform=None):
    if varError["type"] == "constant":
        return {"value": varError["value"]*2}
    if transform is None:
        transform = CustomJSTransform(v_func="return xs.map((x)=>2*x)")
    if varError["type"] == "parameter":
        return {"field": paramDict[varError["name"]]["value"], "transform": transform}
    return {"field": varError["name"], "transform": transform}

def _errorBarFunction(option: dict, sign: str, orientation: int) -> str:
    """PHASE_5 group 8 revision 1 (TF-D2): the body of an error bar's end under an axis transform. A function of one
    value gets the plotted value plus or minus the error; a function of both coordinates (a lambda x,y) gets the
    point's (X, Y) in this order, as the points themselves (make_transform), with the error on the bar's own axis:
    orientation 1 (a bar along Y) f(X, Y +- err), orientation 0 (a bar along X) f(X +- err, Y). Before, it got one
    value, its y was undefined, and no bar was drawn."""
    implementation = option["implementation"]
    if option.get("n_args", 1) == 2:
        point = f"(other[i], x{sign}xs[i])" if orientation == 1 else f"(x{sign}xs[i], other[i])"
        return f"""
                const column = [...source.get_column(key)]
                const other = source.get_column(other_key)
                return column.map((x, i) => ({implementation}){point})
            """
    return f"""
                const column = [...source.get_column(key)]
                return column.map((x, i) => {implementation}(x{sign}xs[i]))
            """


def errorBarWidthAsymmetric(varError: tuple, varX: dict, data_source, transform=None, paramDict = None, varOther=None,
                            orientation=1):
    """The two ends of an error bar around the plotted column varX. varOther: the column of the other axis (the
    point's other coordinate), needed by a transform of both coordinates; orientation: 1 for a bar along Y, 0 along X
    (group 8 revision 1)."""
    varNameX = varX["name"]
    other_key = varOther["name"] if varOther is not None else None
    # This JS callback can be optimized if needed
    if paramDict is None:
        paramDict = {}
    if transform is None:
        transform_lower = CustomJSTransform(args={"source":data_source, "key":varNameX}, v_func="""
            const column = [...source.get_column(key)]
            return column.map((x, i) => x-xs[i])
        """)
        transform_upper = CustomJSTransform(args={"source":data_source, "key":varNameX}, v_func="""
            const column = [...source.get_column(key)]
            return column.map((x, i) => x+xs[i])
        """)
    elif transform["type"] == "parameter":
        options_lower = {}
        options_upper = {}
        transform_upper = CustomJSTransform(args={"current":transform["default"]}, v_func="return options[current].v_compute(xs)")
        transform_lower = CustomJSTransform(args={"current":transform["default"]}, v_func="return options[current].v_compute(xs)")
        for i, iOption in transform["options"].items():
            if iOption is None:
                continue
            iParameters = iOption.get("parameters", {})
            transform_lower_i = CustomJSTransform(args={"source":data_source, "key":varNameX, "other_key":other_key,
                                                        **iParameters}, v_func=_errorBarFunction(iOption, "-", orientation))
            options_lower[i] = transform_lower_i
            transform_upper_i = CustomJSTransform(args={"source":data_source, "key":varNameX, "other_key":other_key,
                                                        **iParameters}, v_func=_errorBarFunction(iOption, "+", orientation))
            options_upper[i] = transform_upper_i
            for j in iParameters:
                paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper_lower":transform_lower_i, "mapper_upper":transform_upper_i,
                "parent_lower":transform_lower, "parent_upper": transform_upper, "param":j}, code="""
        mapper_lower.args[param] = this.value
        mapper_lower.change.emit()
        mapper_upper.args[param] = this.value
        mapper_upper.change.emit()
        parent_lower.change.emit()
        parent_upper.change.emit()
                """)])
        options_lower["null"] = options_lower["None"] = CustomJSTransform(args={"source":data_source, "key":varNameX}, v_func="""
            const column = [...source.get_column(key)]
            return column.map((x, i) => (x-xs[i]))
        """)
        options_upper["null"] = options_upper["None"] = CustomJSTransform(args={"source":data_source, "key":varNameX}, v_func="""
            const column = [...source.get_column(key)]
            return column.map((x, i) => (x+xs[i]))
        """)
        transform_lower.args["options"] = options_lower
        transform_upper.args["options"] = options_upper
        paramDict[transform["name"]]["subscribed_events"].append(["value", CustomJS(args={"mapper_lower":transform_lower, "mapper_upper":transform_upper}, code="""
            mapper_lower.args.current = this.value
            mapper_upper.args.current = this.value
            mapper_lower.change.emit()
            mapper_upper.change.emit()
        """)])
    else:
        args = transform["parameters"].copy()
        args.update({"source":data_source, "key":varNameX, "other_key":other_key})
        transform_lower = CustomJSTransform(args=args, v_func=_errorBarFunction(transform, "-", orientation))
        transform_upper = CustomJSTransform(args=args, v_func=_errorBarFunction(transform, "+", orientation))
        for j in transform["parameters"]:
            if j in paramDict:
                paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform_lower, "param":j}, code="""
                    mapper.args[param] = this.value
                    mapper.change.emit()
                            """)])
                paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform_upper, "param":j}, code="""
                    mapper.args[param] = this.value
                    mapper.change.emit()
                            """)])
            else:
                raise KeyError("Parameter "+j+" not found")
    return ({"field":varError[0]["name"], "transform":transform_lower}, {"field":varError[1]["name"], "transform":transform_upper})

def getHistogramAxisTitle(cdsDict, varName, cdsName, removeCdsName=True):
    if isinstance(varName, tuple):
        return getHistogramAxisTitle(cdsDict, varName[0], cdsName, removeCdsName)
    if cdsName is None:
        return f"{{{varName}}}"
    if cdsName in cdsDict:
        if cdsDict[cdsName]["type"] in ["join", "stack"]:
            return f"{{{varName}}}"
        prefix = ""
        if not removeCdsName:
            prefix =  cdsName+"."
        if varName.startswith(cdsName+"."):
            varName = varName[len(cdsName)+1:]
        if '_' in varName:
            if varName == "bin_count":
                return "entries"
            x = varName.split("_")
            if x[0] == "bin":
                if "variables" in cdsDict[cdsName]:
                    variables = cdsDict[cdsName]["variables"]
                else:
                    variables = cdsDict[cdsDict[cdsName]["source"]]["variables"]
                if len(x) == 2:
                    return f"{{{variables[0]}}}"
                return f"{{{variables[int(x[2])]}}}"
            if x[0] == "quantile" and len(x) == 2:
                quantile = cdsDict[cdsName]["quantiles"][int(x[-1])]
                if cdsDict[cdsName]["type"] == "projection":
                    cdsOrig = cdsDict[cdsName]["cdsOrig"]
                    cdsOrig = cdsOrig if isinstance(cdsOrig, HistoNdProfile) else cdsOrig.sources[0]
                    projectionIdx = cdsOrig.axis_idx
                    return f"quantile {quantile} {{{cdsDict[cdsDict[cdsName]['source']]['variables'][projectionIdx] }}}"
                return f"quantile {{{quantile}}}"
            if x[0] == "sum":
                range = cdsDict[cdsName]["sum_range"][int(x[-1])]
                if len(x) == 2:
                    if cdsDict[cdsName]["type"] == "projection":
                        cdsOrig = cdsDict[cdsName]["cdsOrig"]
                        cdsOrig = cdsOrig if isinstance(cdsOrig, HistoNdProfile) else cdsOrig.sources[0]
                        projectionIdx = cdsOrig.axis_idx
                        return f"sum {{{cdsDict[cdsDict[cdsName]['source']]['variables'][projectionIdx]}}} in [{range[0]}, {range[1]}]"
                    return f"sum in [{range[0]}, {range[1]}]"
                elif len(x) == 3:
                    if cdsDict[cdsName]["type"] == "projection":
                        cdsOrig = cdsDict[cdsName]["cdsOrig"]
                        cdsOrig = cdsOrig if isinstance(cdsOrig, HistoNdProfile) else cdsOrig.sources[0]
                        projectionIdx = cdsOrig.axis_idx
                        return f"p {{{cdsDict[cdsDict[cdsName]['source']]['variables'][projectionIdx]}}} in [{range[0]}, {range[1]}]"
                    return f"p in [{range[0]}, {range[1]}]"
        else:
            if cdsDict[cdsName]["type"] == "projection":
                cdsOrig = cdsDict[cdsName]["cdsOrig"]
                cdsOrig = cdsOrig if isinstance(cdsOrig, HistoNdProfile) else cdsOrig.sources[0]
                projectionIdx = cdsOrig.axis_idx
                return f"{varName} {{{cdsDict[cdsDict[cdsName]['source']]['variables'][projectionIdx]}}}"
    return prefix+varName

def makeCDSDict(sourceArray, paramDict, options={}):
    # Create the cdsDict - identify types from user input and make empty ColumnDataSources
    cdsDict = {}
    for i, iSource in enumerate(sourceArray):
        iSource = iSource.copy()
        # Detect the name, error on collision
        cds_name = "anonymous_"+str(i)
        if "name" in iSource:
            cds_name = iSource["name"]
        else:
            raise ValueError("Column data sources other than the main one must have a name")
        if cds_name in cdsDict:
            raise ValueError("Column data source IDs must be unique. Multiple data sources with name: "+ str(cds_name)+ " detected.")
        cdsDict[cds_name] = iSource
        iSource["meta"] = iSource.get("meta", None)

        # Detect the type
        if "type" not in iSource:
            if "data" in iSource:
                cdsType = "source"
                if "arrayCompression" not in iSource:
                    iSource["arrayCompression"] = None
            elif "variables" in iSource:
                nvars = len(iSource["variables"])
                if nvars == 1:
                    cdsType = "histogram"
                elif nvars == 2:
                    cdsType = "histo2d"
                else:
                    cdsType = "histoNd"
            elif "axis_idx" in iSource:
                cdsType = "projection"
            elif "left" in iSource or "right" in iSource:
                cdsType = "join"
            elif "sources" in iSource:
                cdsType = "stack"
            else:
                # Cannot determine type automatically
                raise ValueError(iSource)
            iSource["type"] = cdsType
        cdsType = iSource["type"]

        # Create cdsOrig
        if cdsType == "source":
            if iSource["meta"] is None:
                try:
                    iSource["meta"] = iSource["data"].meta.metaData.copy()
                except AttributeError:
                    iSource["meta"] = {}
        elif cdsType == "stack":
            sources = iSource["sources"]
            if isinstance(sources, str):
                if sources in paramDict:
                    if "mapping" in iSource:
                        iSource["sources_all"] = list(iSource["mapping"].values())
                        iSource["active"] = paramDict[sources]["value"]
                    else:
                        iSource["sources_all"] = paramDict[sources]["options"]
                        iSource["active"] = paramDict[sources]["value"]
            else:
                iSource["sources_all"] = sources
        if cdsType in ["histo2d", "histoNd"]:
            sample_variables = iSource["variables"]
            # PHASE_5_3 stage 2: the statistics of the profiles, and the kind of each weight series; checked once per
            # histogram, not once per projection (review R6)
            profile_options = None
            for j in range(len(sample_variables)):
                if f"{cds_name}_{str(j)}" not in cdsDict:
                    cdsDict[f"{cds_name}_{str(j)}"] = {"type": "projection", "name": f"{cds_name}_{str(j)}", "source":cds_name, "weights":iSource.get("weights", None), 
                            "quantiles": iSource.get("quantiles", []), "sum_range": iSource.get("sum_range", []), "axis":j,
                            "sources":iSource.get("sources", None), "unbinned":iSource.get("unbinned_projections", False),
                            "quantile_method": checkQuantileMethod(iSource)}
                    if profile_options is None:
                        profile_options = checkProfileStatistics(iSource, paramDict, cdsDict)
                    statistics, series_kind, method = profile_options
                    cdsDict[f"{cds_name}_{str(j)}"].update({"statistics": statistics, "series_kind": series_kind,
                                                            "quantile_method": method,
                                                            **checkQuantileAlgorithm(iSource, paramDict), **checkOneRow(iSource)})

    for cds_name, iSource in cdsDict.items():
        if iSource["type"] == "source":
            iSource["nPointRender"] = iSource.get("nPointRender", options.get("nPointRender", 1000))
        else:
            iSource["nPointRender"] = iSource.get("nPointRender", -1)
        if "tooltips" not in iSource:
            if iSource["type"] == "projection":
                iSource["tooltips"] = defaultNDProfileTooltips(iSource, cdsDict[iSource["source"]]["variables"])
            elif iSource["type"] == "histogram":
                iSource["tooltips"] = defaultHistoTooltips
            elif iSource["type"] in ["histo2d", "histoNd"]:
                iSource["tooltips"] = defaultHisto2DTooltips
    return cdsDict

def getOrMakeCdsOrig(cdsDict: dict, paramDict: dict, key: str):
    if key in cdsDict:
        iCds = cdsDict[key]
        if "cdsOrig" in iCds:
            return iCds["cdsOrig"]
        cdsName = iCds.get("name", key)
        if cdsName is None:
            cdsName = "cdsOrig"
        cdsType = iCds["type"]
        if cdsType == "source":
            if iCds.get("arrayCompression", None) is not None:
                iCds["cdsOrig"] = CDSCompress(name=cdsName)
                dither = iCds.get("enableDithering", False)
                if isinstance(dither, str) and dither in paramDict:
                    paramDict[dither]["subscribed_events"].append(["active", CustomJS(args={"cds":iCds["cdsOrig"]}, code="""
                        cds.enableDithering = this.active
                                                    """)])
                    if paramDict.get(dither, {}).get("value", False):
                        dither = True
                    else:
                        dither = False
                iCds["cdsOrig"].enableDithering = dither if isinstance(dither, bool) else False
            else:
                iCds["cdsOrig"] = ColumnDataSource(name=cdsName)
        elif cdsType == "projection":
            source = iCds.get("source", None)
            weightsOrig = cdsDict[source].get("weights", None)
            weightsNew = iCds.get("weights", None)
            unbinned = iCds.get("unbinned", False)
            quantile_method = iCds.get("quantile_method", "subbin")
            # PHASE_5_3 stage 2: the statistics of the profile and the kind of each weight series
            algorithm = iCds.get("quantile_algorithm", "automatic")
            profile_statistics = {"statistics": iCds.get("statistics", "classic"), "series_kind": iCds.get("series_kind", None),
                                  "quantile_algorithm": paramDict[algorithm]["value"] if algorithm in paramDict else algorithm,
                                  "quantile_steps": iCds.get("quantile_steps", 1000),
                                  "one_row_std": iCds.get("one_row_std", "missing")}
            quantiles = iCds.get("quantiles", [])
            sum_range = iCds.get("sum_range", [])
            axis_idx = iCds.get("axis", iCds.get("axis_idx", 0))
            if isinstance(axis_idx, list):
                axis_idx = axis_idx[0]
            cdsOrig = getOrMakeCdsOrig(cdsDict, paramDict, source)
            if isinstance(cdsOrig, CDSStack):
                projections = []
                # Query optimizer - eliminate join if not needed
                if weightsOrig in paramDict and isinstance(paramDict[weightsOrig]["value"], list):
                    weightsValue = paramDict[weightsOrig]["value"]
                    weightsLabels = getWeightsLabels(cdsDict, cdsDict[source].get("source", None),
                                                     paramDict[weightsOrig].get("options", weightsValue))
                    cdsProfile = HistoNdProfile(source=cdsOrig.sources[0], axis_idx=axis_idx, quantiles=quantiles, weights=weightsValue,
                            sum_range=sum_range, name=cdsName, unbinned=unbinned, weights_labels=weightsLabels,
                            quantile_method=quantile_method, **profile_statistics)
                    paramDict[weightsOrig]["subscribed_events"].append(["value", CustomJS(args={"cds":cdsProfile}, code="""
                        cds.weights=this.value.map(x => x === "None" ? null : x)
                                                                                          """)])
                    iCds["cdsOrig"] = cdsProfile
                    iCds["legend_field"] = "weights"
                    iCds["marker"] = "weights"
                    iCds["colorZvar"] = "weights"
                else:
                    for i in cdsOrig.sources:
                        weights = i.weights if weightsOrig == weightsNew else weightsNew
                        cdsProfile = HistoNdProfile(source=i, axis_idx=axis_idx, quantiles=quantiles, weights=weights,
                                                    sum_range=sum_range, name=f"{cdsName}_{i.name}", unbinned=unbinned,
                                                    quantile_method=quantile_method, **profile_statistics)
                        if weightsOrig == weightsNew:
                            i.js_link("weights", cdsProfile, "weights")
                        projections.append(cdsProfile)
                    cdsMultiProfile = CDSStack(sources=projections, mapping=cdsOrig.mapping, name=cdsName, activeSources=cdsOrig.activeSources)
                    cdsOrig.js_link("activeSources", cdsMultiProfile, "activeSources")
                    iCds["cdsOrig"] = cdsMultiProfile
                    iCds["sources"] = cdsDict[source]["sources"]
                    iCds["legend_field"] = "_source_index"
                    iCds["marker"] = "weights"
                    iCds["colorZvar"] = "weights"
            else:
                weightsValue = weightsNew if weightsNew not in paramDict else paramDict[weightsNew]["value"]
                cdsProfile = HistoNdProfile(source=cdsOrig, axis_idx=axis_idx, quantiles=quantiles, weights=weightsValue,
                                            sum_range=sum_range, name=cdsName, unbinned=unbinned,
                                            quantile_method=quantile_method, **profile_statistics)
                if weightsNew in paramDict:
                    paramDict[weightsNew]["subscribed_events"].append(("value", cdsProfile, "weights"))
                iCds["cdsOrig"] = cdsProfile
            if algorithm in paramDict:           # the menu on the page
                made = iCds["cdsOrig"]
                for profile in made.sources if isinstance(made, CDSStack) else [made]:
                    paramDict[algorithm]["subscribed_events"].append(["value", profile, "quantile_algorithm"])
        elif cdsType in ["histo2d", "histoNd"]:
            multi_axis = None
            weights = iCds.get("weights", None)
            sample_variables = iCds["variables"]
            source = getOrMakeCdsFull(cdsDict, paramDict, iCds.get("source", None))
            if "source" not in iCds:
                iCds["source"] = None
            if "tooltips" not in iCds:
                iCds["tooltips"] = defaultHisto2DTooltips
            nbins = iCds.get("nbins", 10)
            if isinstance(nbins, int):
                nbins = [nbins]*len(sample_variables)
            if isinstance(nbins, str):
                raise NotImplemented("Using ND binning as one parameter is not supported yet, please provide an array of parameters instead")
            nbins_value = [paramDict[i]["value"] if i in paramDict else i for i in nbins]
            histoRange = iCds.get("range", None)
            range_value = [paramDict[i]["value"] if isinstance(i, str) and i in paramDict else i for i in histoRange] if histoRange is not None else None
            sample_value = [sample if sample not in paramDict else paramDict[sample]["value"] for sample in sample_variables]
            weights_value = weights if weights is None or weights not in paramDict else paramDict[weights]["value"]
            if weights in paramDict:
                if isinstance(paramDict[weights]["value"], list):
                    if multi_axis is not None:
                        raise NotImplementedError("Multiple multiselect axes for histogram not supported yet")
                    else:
                       multi_axis = ("weights",)
            for i, iVar in enumerate(sample_variables):
                if iVar in paramDict:
                    if isinstance(paramDict[iVar]["value"], list):
                        if multi_axis is not None:
                            raise NotImplementedError("Multiple multiselect axes for histogram not supported yet")
                        else:
                            multi_axis = ("variables", i)
            if multi_axis is None:
                cdsOrig = HistoNdCDS(source=source, sample_variables=sample_value, weights=weights_value, name=cdsName, nbins=nbins_value, range=range_value)
                iCds["cdsOrig"] = cdsOrig
                histogramsLocal = [cdsOrig]
            else:
                histogramsLocal = []
                acc = iCds
                for i in multi_axis:
                    acc = acc[i]
                iCds["sources"] = acc
                histoOptions = paramDict[acc]["options"]
                for i in histoOptions:
                    if multi_axis[0] == "weights":
                        weights_value = i
                    else:
                        sample_value[multi_axis[1]] = i
                    cdsOrig = HistoNdCDS(source=source, sample_variables=sample_value.copy(), weights=weights_value, name=f"{cdsName}[{i}]", nbins=nbins_value, range=range_value)
                    histogramsLocal.append(cdsOrig)
                cdsOrig = CDSStack(sources=histogramsLocal, name=cdsName, activeSources=[str(i) for i in paramDict[acc]["value"]], mapping={str(value):i for (i, value) in enumerate(histoOptions)})
                iCds["cdsOrig"] = cdsOrig
                paramDict[acc]["subscribed_events"].append(["value", cdsOrig, "activeSources"])
            for binsIdx, iBins in enumerate(nbins):
                if isinstance(iBins, str) and iBins in paramDict:
                    paramDict[iBins]["subscribed_events"].append(["value", CustomJS(args={"histograms":histogramsLocal, "i": binsIdx}, code="""
                    for (const histogram of histograms){
                        if((this.value | 0) < 1) return          // no number of bins: the histogram keeps its own
                        histogram.nbins[i] = this.value | 0;
                        histogram.update_nbins();
                        histogram.invalidate_cached_bins();
                        histogram.change_selection();
                        }
                    """)])
            if histoRange is not None:
                for rangeIdx, iRange in enumerate(histoRange):
                    if isinstance(iRange, str) and iRange in paramDict:
                        paramDict[iRange]["subscribed_events"].append(["value", CustomJS(args={"histograms":histogramsLocal, "i": rangeIdx}, code="""
                        for (const histogram of histograms){
                            histogram.range[i] = this.value;
                            histogram.invalidate_cached_bins();
                            histogram.change_selection();
                            }
                        """)])
            if multi_axis != ("weights",) and weights in paramDict:
                for i in histogramsLocal:
                    paramDict[weights]["subscribed_events"].append(["value", i, "weights"])
            for i, sample in enumerate(sample_variables):
                if sample in paramDict and multi_axis != ("variables", i):
                    paramDict[sample]["subscribed_events"].append(["value", CustomJS(args={"histograms":histogramsLocal, "i":i}, code="""
                    for (const histogram of histograms){
                        histogram.sample_variables[i] = this.value;
                        histogram.invalidate_cached_bins();
                        histogram.change_selection();
                        }
                        """)])
        elif cdsType == "stack":
            iSource = iCds
            sources = iSource["sources"]
            sourcesObjs = [getOrMakeCdsFull(cdsDict, paramDict, i) for i in iSource["sources_all"]]
            mapping = iSource.get("mapping", None)
            if mapping is None:
                mappingNew = {value:i for (i, value) in enumerate(iSource["sources_all"])}
            elif isinstance(mapping, dict):
                sourcesInverse = {value:i for i,value in enumerate(iSource["sources_all"])}
                mappingNew = {i:sourcesInverse[value] for (i, value) in mapping.items()}
            iSource["cdsOrig"] = CDSStack(sources=sourcesObjs, mapping=mappingNew, name=cdsName, activeSources=iSource["active"])
            if "tooltips" not in iSource:
                tooltipsOrig = cdsDict[iSource["sources_all"][0]].get("tooltips", None)
                if tooltipsOrig is not None:
                    iSource["tooltips"] = tooltipsOrig
            if sources in paramDict:
                paramDict[sources]["subscribed_events"].append(("value", iSource["cdsOrig"], "activeSources"))
        elif cdsType == "join":
            iSource = iCds
            left = iSource.get("left", None)
            right = iSource.get("right", None)
            on_left = iSource.get("left_on", [])
            on_right = iSource.get("right_on", [])
            how = iSource.get("how", "inner")
            sourceLeft = getOrMakeCdsFull(cdsDict, paramDict, left)
            sourceRight = getOrMakeCdsFull(cdsDict, paramDict, right)
            iSource["cdsOrig"] = CDSJoin(left=sourceLeft, right=sourceRight, prefix_left=(left+'.') if left else "cdsFull.", prefix_right=(right+'.') if right else "csFull.", on_left=on_left, on_right=on_right, how=how, name=cdsName)
        elif cdsType == "histogram":
            iSource = iCds
            weights = iSource.get("weights", None)
            sample = iSource["variables"][0]
            multi_axis = None 
            sample_value = sample if sample not in paramDict else paramDict[sample]["value"]
            weights_value = weights if weights is None or weights not in paramDict else paramDict[weights]["value"]
            nbins = iSource.get("nbins", 10)
            nbins_value = nbins if isinstance(nbins, int) else paramDict[nbins]["value"] 
            histoRange = iSource.get("range", None)
            range_value = histoRange if not isinstance(histoRange, str) else paramDict[histoRange]["value"]
            source = getOrMakeCdsFull(cdsDict, paramDict, iSource.get("source", None))
            if weights in paramDict:
                if isinstance(paramDict[weights]["value"], list):
                    if multi_axis is not None:
                        raise NotImplementedError("Multiple multiselect axes for histogram not supported yet")
                    else:
                       multi_axis = ("weights",)
            if sample in paramDict:
                if isinstance(paramDict[sample]["value"], list):
                    if multi_axis is not None:
                        raise NotImplementedError("Multiple multiselect axes for histogram not supported yet")
                    else:
                        multi_axis = ("variables",0)
            if multi_axis is None:
                cdsOrig = HistogramCDS(source=source, sample=sample_value, weights=weights_value, name=cdsName, nbins=nbins_value, range=range_value)
                iSource["cdsOrig"] =cdsOrig 
                histogramsLocal = [cdsOrig]
            else:
                histogramsLocal = []
                acc = iSource
                for i in multi_axis:
                    acc = acc[i]
                iSource["sources"] = acc
                histoOptions = paramDict[acc]["options"]
                for i in histoOptions:
                    if multi_axis[0] == "weights":
                        weights_value = i
                    else:
                        sample_value = i
                    cdsOrig = HistogramCDS(source=source, sample=sample_value, weights=weights_value, name=f"{cdsName}_{i}", nbins=nbins_value, range=range_value)
                    histogramsLocal.append(cdsOrig)
                cdsOrig = CDSStack(sources=histogramsLocal, activeSources=paramDict[acc]["value"], name=cdsName, mapping={value:i for (i, value) in enumerate(histoOptions)})
                paramDict[acc]["subscribed_events"].append(["value", cdsOrig, "activeSources"])
                iSource["cdsOrig"] = cdsOrig
            if "source" not in iSource:
                iSource["source"] = None
            if "tooltips" not in iSource:
                iSource["tooltips"] = defaultHistoTooltips
            if nbins in paramDict:
                paramDict[nbins]["subscribed_events"].append(["value", CustomJS(args={"histograms":histogramsLocal}, code="""
                        for (const histogram of histograms){
                            if((this.value | 0) >= 1) histogram.nbins = this.value | 0;
                            histogram.change_selection();
                            }
                        """)])
            if isinstance(histoRange, str) and histoRange in paramDict:
                for i in histogramsLocal:
                    paramDict[histoRange]["subscribed_events"].append(["value", i, "range"])
            if multi_axis != ("weights",) and weights in paramDict:
                for i in histogramsLocal:
                    paramDict[weights]["subscribed_events"].append(["value", i, "weights"])
            if sample in paramDict and multi_axis != ("variables", 0):
                for i in histogramsLocal:
                    paramDict[sample]["subscribed_events"].append(["value", i, "sample"])
        return iCds["cdsOrig"]

def getOrMakeCdsFull(cdsDict: dict, paramDict: dict, key: str):
    if key in cdsDict:
        if "cdsFull" in cdsDict[key]:
            return cdsDict[key]["cdsFull"]
        name_full = "cdsFull"
        if key is not None:
            name_full = f"{key}_full"
        cdsDict[key]["cdsFull"] = CDSAlias(source=getOrMakeCdsOrig(cdsDict, paramDict, key), mapping={}, name=name_full)
        return cdsDict[key]["cdsFull"]

RE_TEX_SEGMENT = re.compile(r"\$\$.*?\$\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)


def splitTitleTemplate(template: str) -> list:
    """PHASE_5_2 stage 2 (FR-RI-4): a title or axis title, split into [text, name, text, name, ..., text].

    The rules (design D2 (a) of the PHASE_5_2 proposal, as in Python's str.format, plus TeX kept as written):
    - {name} is a name: a parameter's value (which follows its widget), else the name's AxisTitle from the metadata,
      else the name itself;
    - {{ and }} are one written brace each;
    - TeX ($$...$$, \\(...\\), \\[...\\]) is kept exactly as written, braces included;
    - a brace without a partner stays as written.
    Before, every {...} was replaced, so TeX lost its braces and a brace could not be written."""
    texts, names, text, i, n = [], [], [], 0, len(template)
    while i < n:
        tex = RE_TEX_SEGMENT.match(template, i)
        if tex:
            text.append(tex.group(0))
            i = tex.end()
        elif template.startswith("{{", i):
            text.append("{")
            i += 2
        elif template.startswith("}}", i):
            text.append("}")
            i += 2
        elif template[i] == "{":
            close, reopen = template.find("}", i + 1), template.find("{", i + 1)
            if close != -1 and (reopen == -1 or reopen > close):
                texts.append("".join(text))
                names.append(template[i + 1:close])
                text, i = [], close + 1
            else:
                text.append("{")
                i += 1
        else:
            text.append(template[i])
            i += 1
    texts.append("".join(text))
    out = [texts[0]]
    for name, after in zip(names, texts[1:]):
        out += [name, after]
    return out


def makeAxisLabelFromTemplate(template:str, paramDict:dict, meta: dict):
    components = splitTitleTemplate(template)
    label = ConcatenatedString()
    has_tex= True
    for i in range(1, len(components), 2):
        if components[i] in paramDict:
            if "options" in paramDict[components[i]]:
                options = {str(j):meta.get(f"{j}.AxisTitle", str(j)) for j in paramDict[components[i]]["options"]}
                if 'None' in options:
                    options["None"] = ''
                paramDict[components[i]]["subscribed_events"].append(["change", CustomJS(args={"i":i, "label":label, "options":options}, code="""
                    label.components[i] = options[this.value];
                    label.properties.components.change.emit();
                    label.change.emit();
                """)])
                for iOption in options.keys():
                    m = re.match(RE_MATHFORMULA, iOption)
                    has_tex = has_tex or m is not None
            else:
                paramDict[components[i]]["subscribed_events"].append(["change", CustomJS(args={"i":i, "label":label}, code="""
                    label.components[i] = this.value;
                    label.properties.components.change.emit();
                    label.change.emit();
                """)])
                has_tex = True
            components[i] = paramDict[components[i]]["value"]
        components[i] = str(components[i]) if components[i] is not None else ''
        components[i] = meta.get(f"{components[i]}.AxisTitle", components[i])
    #if has_tex:
    #    components.append(" $$1$$ ")
    label.components = components
    return label

def applyParametricAxisLabel(label, target, attr):
    if isinstance(label, ConcatenatedString):
        label.js_on_change("change", CustomJS(args={"target":target, "attr":attr}, code="target[attr] = this.value"))
        target.update(**{attr:''.join(label.components)})
    elif isinstance(label, str):
        target.update(**{attr:label})

def make_transform(transform, paramDict, aliasDict, cdsDict, jsFunctionDict, parent=None, orientation=0):
    if isinstance(transform, str):
        exprTree = ast.parse(transform, filename="<unknown>", mode="eval")
        evaluator = ColumnEvaluator(None, cdsDict, paramDict, jsFunctionDict, transform, aliasDict)
        transform_parsed = evaluator.visit(exprTree.body)
        transform_parameters = {i:paramDict[i]["value"] for i in evaluator.paramDependencies}
        transform_parsed["parameters"] = transform_parameters
        if transform_parsed["type"] == "js_lambda":
            # PHASE_5 group 8 (TF-D1): make_scalar_func gives the statements of a function body ending with
            # "return <the function>;" - run once to get the function, then map it over the values (before, the
            # statements were put inside xs.map(...): a syntax error on the page for every choice)
            make_function = f"""const $transform = (() => {{
                    {evaluator.make_scalar_func(transform_parsed["implementation"])}
                    }})();"""
            if transform_parsed["n_args"] == 1:
                transform_customjs = CustomJSTransform(args=transform_parameters, v_func=f"""
                    {make_function}
                    return xs.map((x) => $transform(x));
                """)
            elif transform_parsed["n_args"] == 2:
                # a function of the point's two coordinates (x, y): the values transformed are X (orientation 0) or
                # Y (orientation 1); ys is the other axis's column
                transform_customjs = CustomJSTransform(args=transform_parameters, v_func=f"""
                    {make_function}
                    const ys = data_source.get_column(varY);
                    return xs.map((x, i) => $transform{"(ys[i], x)" if orientation==1 else "(x, ys[i])"});
                """)
        elif transform_parsed["type"] == "parameter":
            if "options" not in paramDict[transform_parsed["name"]]:
                raise KeyError(transform_parsed["name"])
            js_transforms = {}
            parsed_options = {}
            default_func = paramDict[transform_parsed["name"]]["value"]
            if default_func is None:
                default_func = "None"
            transform_parsed["default"] = default_func
            transform_customjs = CustomJSTransform(args={"current":default_func}, v_func="return options[current].v_compute(xs)")
            for func_option in paramDict[transform_parsed["name"]]["options"]:
                if func_option is None:
                    option_customjs = CustomJSTransform(v_func="return xs")
                    js_transforms["None"] = option_customjs
                    parsed_options["None"] = None
                    continue
                option_parsed, option_customjs = make_transform(func_option, paramDict, aliasDict, cdsDict, jsFunctionDict, parent=transform_customjs, orientation=orientation)
                js_transforms[func_option] = option_customjs
                parsed_options[func_option] = option_parsed
            transform_parsed["options"] = parsed_options
            transform_customjs.args["options"] = js_transforms
            paramDict[transform_parsed["name"]]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform_customjs}, code="""
        mapper.args.current = this.value
        mapper.change.emit()
                """)])
        if transform_parameters is not None:
            for j in transform_parameters:
                paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform_customjs, "param":j}, code="""
        mapper.args[param] = this.value
        mapper.change.emit()
                """)])
        if parent is not None:
            transform_customjs.js_on_change("change", CustomJS(args={"parent":parent}, code="parent.change.emit()"))
        return (transform_parsed, transform_customjs)
    return (None, CustomJSTransform(v_func="return xs"))
        # Result has to be either lambda expression or parameter where all options are lambdas, signature must take 1 vector
        # later 2 vectors

def modify_2d_transform(transform_orig_parsed, transform_orig_js, varY, data_source):
    if transform_orig_parsed is None:
        return transform_orig_js
    if transform_orig_parsed["type"] == "js_lambda":
        if transform_orig_parsed["n_args"] == 1:
            return transform_orig_js
        # Reconstruct the callbacks for args
        transform_new = CustomJSTransform(args={"varY":varY, "data_source":data_source, **transform_orig_js.args}, v_func=transform_orig_js.v_func)
        transform_orig_js.js_on_change("change", CustomJS(args={"mapper_new": transform_new}, code="mapper_new.args = {...mapper_new.args, ...this.args}; mapper_new.change.emit()"))
        return transform_new
    if transform_orig_parsed["type"] == "parameter":
        transform_new = CustomJSTransform(args={"current":transform_orig_js.args["current"]}, v_func="return options[current].v_compute(xs)")
        options_new = {}
        for i, iOption in transform_orig_parsed["options"].items():
            options_new[i] = modify_2d_transform(iOption, transform_orig_js.args["options"][i], varY, data_source)
        transform_new.args["options"] = options_new
        transform_orig_js.js_on_change("change", CustomJS(args={"mapper_new": transform_new}, code="mapper_new.args.current = this.args.current; mapper_new.change.emit()"))
        return transform_new

def _hasFiniteValue(column):
    """True if a numeric column has at least one finite value; columns of other kinds are left to the caller."""
    values = np.asarray(column)
    if values.dtype.kind not in "fiub":
        return values.size > 0
    return bool(np.isfinite(values).any())


def _isTableColumn(cdsDict, table, name):
    """True if `name` is a column of the table's data (a DataFrame or a dict of columns) - PHASE_5 group 6."""
    data = (cdsDict.get(table) or {}).get("data", None)
    if data is None:
        return False
    try:
        return name in data
    except TypeError:
        return False


def _tableRowCount(sent_data, data):
    """The number of rows of a table sent with the page (PHASE_5 group 6): the length of its sent columns, which must
    agree, or the length of the table itself when no column is sent."""
    lengths = {len(np.asarray(column)) for column in sent_data.values()}
    if len(lengths) > 1:
        raise ValueError(f"the columns sent with the page have different lengths: {sorted(lengths)}")
    if lengths:
        return lengths.pop()
    return len(data) if isinstance(data, pd.DataFrame) else 0


QUANTILE_METHODS = ("subbin", "linear", "inverted_cdf")


def checkQuantileMethod(histogram):
    """PHASE_5_2 stage 3: the option quantile_method of a histogram, for the quantiles of its projections (profiles).
    "subbin" (the default) is RootInteractive's present method (DEC-10); "linear" and "inverted_cdf" are dfdraw's
    estimators over all the rows of a cell (NumPy's linear without weights; with weights the weighted linear and the
    weighted inverted_cdf), and need unbinned_projections, because they read the rows.
    PHASE_5_3 stage 2: also one method per weight series, {series: method} (proposal v0.9, section 4.1)."""
    name = histogram.get('name', '?')
    method = histogram.get("quantile_method", "subbin")
    accepted = ", ".join(repr(m) for m in QUANTILE_METHODS)
    methods = method.items() if isinstance(method, dict) else [(None, method)]
    for series, m in methods:
        if m not in QUANTILE_METHODS:
            where = "" if series is None else f" for the series {series!r}"
            raise ValueError(f"histogram {name!r}: unknown quantile_method {m!r}{where}; the accepted methods are "
                             f"{accepted}")
        if m != "subbin" and not histogram.get("unbinned_projections", False):
            raise ValueError(f"histogram {name!r}: quantile_method {m!r} reads the rows of a cell, so it needs "
                             f"\"unbinned_projections\": True")
    return dict(method) if isinstance(method, dict) else method


ONE_ROW = ("missing", "zero")


def checkOneRow(histogram):
    """PHASE_5_7 (the Architect, 2027-01-01): "one_row_std", the standard deviation and the error of the mean of a cell with one row:
    - "missing" (the default): no value, as in dfdraw, so that no formula divides by 0;
    - "zero": 0.
    Only the numbers differ that formulas, joins and tooltips read: an error bar is drawn for two rows or more in both cases."""
    given = histogram.get("one_row_std")
    if given is None:
        return {"one_row_std": "missing"}
    name = histogram.get("name", "?")
    if given not in ONE_ROW:
        raise ValueError(f"histogram {name!r}: unknown one_row_std {given!r}; the accepted values are " + ", ".join(repr(x) for x in ONE_ROW))
    if histogram.get("statistics", "classic") != "dfdraw":
        raise ValueError(f"histogram {name!r}: one_row_std belongs to the statistics 'dfdraw'; in the classic statistics one row has std 0")
    return {"one_row_std": given}


QUANTILE_ALGORITHMS = ("automatic", "exact", "counted")


def checkQuantileAlgorithm(histogram, paramDict):
    """PHASE_5_6, the memory work: how the browser finds the median and the quantiles of dfdraw's statistics.
    - "quantile_algorithm": one of
      - "automatic" (the default): always the exact numbers of dfdraw, with the smaller memory: whole numbers are counted,
        other values are put into a temporary buffer (8 bytes per row, 16 with a weight), given back after each calculation;
      - "exact": always the temporary buffer;
      - "counted": the rows are counted in "quantile_steps" steps of the range of Y (1000), without the buffer; a quantile is
        less than one step away from the exact one. Exact numbers where counting needs more memory than the buffer. The
        steps divide the range of Y, so give Y a range: one value far outside, such as -999, makes all steps wide;
      or the name of a parameter whose options are among these, for a menu on the page.
    Without a quantile that is drawn nothing of this is calculated or stored. Returns the two options."""
    name = histogram.get("name", "?")
    given = {k: histogram[k] for k in ("quantile_algorithm", "quantile_steps") if histogram.get(k) is not None}
    if given and histogram.get("statistics", "classic") != "dfdraw":
        raise ValueError(f"histogram {name!r}: {' and '.join(given)} belong to the statistics 'dfdraw'; the classic statistics "
                         f"find a median in the bins of Y (quantile_method 'subbin')")
    algorithm = given.get("quantile_algorithm", "automatic")
    if isinstance(algorithm, str) and algorithm in paramDict:
        values = list(paramDict[algorithm].get("options") or []) + [paramDict[algorithm]["value"]]
        where = f" of the parameter {algorithm!r}"
    else:
        values, where = [algorithm], ""
    for value in values:
        if value not in QUANTILE_ALGORITHMS:
            raise ValueError(f"histogram {name!r}: unknown quantile_algorithm {value!r}{where}; the accepted values are "
                             + ", ".join(repr(x) for x in QUANTILE_ALGORITHMS))
    steps = given.get("quantile_steps", 1000)
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or not 2 <= steps <= 1000000:
        raise ValueError(f"histogram {name!r}: quantile_steps {steps!r} is not a whole number from 2 to 1000000")
    return {"quantile_algorithm": algorithm, "quantile_steps": int(steps)}


PROFILE_STATISTICS = ("classic", "dfdraw")
SERIES_KINDS = ("unweighted", "weighted")


def checkProfileStatistics(histogram, paramDict, cdsDict):
    """PHASE_5_3 stage 2 (proposal v0.9, sections 2, 3.3, 4.1, 4.9): the statistics of a histogram's profiles.
    - "statistics": "classic" (the default: RootInteractive's numbers, existing pages unchanged) or "dfdraw"
      (dfdraw's statistics; unbinned projections only, as they read the rows);
    - the weight series of the histogram: its "weights" (one column, an alias, or None), or every option of the
      parameter it names (all the series the page can show, not only the ones selected at load; review R5), and the
      value it starts with when that value is not among the options (focused review C1); a list of weights is refused
      by name (a name belongs there), and so is an empty list of series;
    - "series_kind": {series: "unweighted" | "weighted"}: every series listed, no other series, known kinds;
    - "quantile_method": one rule, or one per series of the histogram; with dfdraw's statistics: no "subbin" (the
      Architect's decision of 2026-12-06 on review R3: dfdraw means exact statistics), and no weighted "inverted_cdf"
      for an unweighted series however given (review R5); with the classic statistics, as before, only an explicit
      unweighted kind refuses "inverted_cdf" in a rule per series;
    - a weight column of the table (not an alias, which only the browser computes) given as "unweighted" holds only
      0 and 1; with dfdraw's statistics and a median asked for (quantiles given), a weighted column must have no
      negative value (dfdraw's weighted quantile needs weights >= 0; decision F5 a). The columns are read only for
      these two checks (review R6).
    Each wrong option is refused by name. Returns (statistics, series_kind or None, quantile_method): with dfdraw's
    statistics, the median rule of every series ({series: rule}): the one given, else its kind's (dfdraw's numpy
    "linear" for an unweighted series, "inverted_cdf" for a weighted one)."""
    name = histogram.get("name", "?")
    statistics = histogram.get("statistics", "classic")
    if statistics not in PROFILE_STATISTICS:
        raise ValueError(f"histogram {name!r}: unknown statistics {statistics!r}; the accepted values are "
                         + ", ".join(repr(x) for x in PROFILE_STATISTICS))
    if statistics == "dfdraw" and not histogram.get("unbinned_projections", False):
        raise ValueError(f"histogram {name!r}: statistics 'dfdraw' reads the rows of a cell, so it needs "
                         f"\"unbinned_projections\": True")
    weights = histogram.get("weights", None)
    if isinstance(weights, (list, tuple)):
        raise ValueError(f"histogram {name!r}: weights {weights!r} is a list; give one weight column, an alias or a "
                         f"parameter name (a parameter whose value is a list gives several weight series, the curves)")
    if isinstance(weights, str) and weights in paramDict:
        value = paramDict[weights]["value"]
        selected = list(value) if isinstance(value, list) else [value]
        if not selected:
            raise ValueError(f"histogram {name!r}: the list of weight series (curves) in the parameter {weights!r} is "
                             f"empty; give at least one series")
        options = list(paramDict[weights].get("options", None) or [])
        # focused review C1: the starting value too, when the options do not list it
        series = options + [s for s in selected if s not in options]
    else:
        series = [weights]
    keys = list(dict.fromkeys("None" if s is None or s == "None" else s for s in series))
    series_kind = histogram.get("series_kind", None)
    if series_kind is not None:
        if not isinstance(series_kind, dict):
            raise ValueError(f"histogram {name!r}: series_kind must be a dict {{series: kind}}, not {series_kind!r}")
        missing = [k for k in keys if k not in series_kind]
        if missing:
            raise ValueError(f"histogram {name!r}: series_kind has no kind for the weight series {missing}; each "
                             f"series is " + " or ".join(repr(x) for x in SERIES_KINDS))
        extra = [k for k in series_kind if k not in keys]
        if extra:
            raise ValueError(f"histogram {name!r}: series_kind names {extra}, which are not weight series of this "
                             f"histogram; its series are {keys}")
        for k, kind in series_kind.items():
            if kind not in SERIES_KINDS:
                raise ValueError(f"histogram {name!r}: series_kind {kind!r} of the series {k!r} is unknown; the "
                                 f"accepted kinds are " + ", ".join(repr(x) for x in SERIES_KINDS))
    kinds = {k: (series_kind or {}).get(k, "unweighted" if k == "None" else "weighted") for k in keys}
    given = histogram.get("quantile_method", None)
    if isinstance(given, dict):
        extra = [k for k in given if k not in keys]
        if extra:
            raise ValueError(f"histogram {name!r}: quantile_method names {extra}, which are not weight series of this "
                             f"histogram; its series are {keys}")
        for k, m in given.items():
            if m == "inverted_cdf" and series_kind is not None and series_kind.get(k) == "unweighted":
                raise ValueError(f"histogram {name!r}: quantile_method 'inverted_cdf' for the series {k!r}, which is "
                                 f"unweighted (series_kind): an unweighted series takes 'linear' (numpy's median) or "
                                 f"'subbin'")
    method = given if given is not None else "subbin"
    if statistics == "dfdraw":
        def rule(k):
            if isinstance(given, dict) and k in given:
                return given[k]
            if isinstance(given, str):
                return given
            return "linear" if kinds[k] == "unweighted" else "inverted_cdf"
        method = {k: rule(k) for k in keys}
        for k, m in method.items():
            if m == "subbin":
                raise ValueError(f"histogram {name!r}: quantile_method 'subbin' (the median from the sub-bins) for the "
                                 f"series {k!r} with statistics 'dfdraw', which are exact; give 'linear' or "
                                 f"'inverted_cdf', or the classic statistics")
            if m == "inverted_cdf" and kinds[k] == "unweighted":
                raise ValueError(f"histogram {name!r}: quantile_method 'inverted_cdf' for the series {k!r}, which is "
                                 f"unweighted: with statistics 'dfdraw' an unweighted series takes 'linear' (numpy's "
                                 f"median)")
    source = cdsDict.get(histogram.get("source", None), {})
    df = source.get("data", None) if isinstance(source, dict) else None
    columns = getattr(df, "columns", ())
    median = statistics == "dfdraw" and bool(histogram.get("quantiles", []))
    for k in keys:
        if k == "None" or k not in columns:
            continue
        check_binary = series_kind is not None and series_kind.get(k) == "unweighted"
        check_negative = median and kinds[k] == "weighted"
        if not (check_binary or check_negative):
            continue
        values = np.asarray(df[k])
        if values.dtype.kind not in "biuf":
            values = values.astype(np.float64)
        if check_binary and (np.isfinite(values) & (values != 0) & (values != 1)).any():
            raise ValueError(f"histogram {name!r}: the weight column {k!r} is given as unweighted (series_kind), but "
                             f"holds values other than 0 and 1; give it as \"weighted\"")
        if check_negative and (np.isfinite(values) & (values < 0)).any():
            raise ValueError(f"histogram {name!r}: the weight column {k!r} has negative values; a weighted median "
                             f"(quantiles {histogram.get('quantiles')}) needs weights >= 0 (dfdraw); without quantiles, "
                             f"mean, std and sem accept signed weights")
    return statistics, series_kind, method


def checkHistogramType(visualization_type, accepted, dimension, histoHandle):
    """PHASE_5_2 stage 1 (BR-RI-1): an unknown type of a histogram figure is refused by name, before anything is drawn
    (it used to fail with an error that did not name it, or to build a page without the histogram)."""
    if visualization_type not in accepted:
        raise ValueError(f"Histogram figure of {histoHandle.get('name', '?')!r}: visualization_type {visualization_type!r} "
                         f"is not supported; a {dimension} histogram accepts " + " or ".join(repr(t) for t in accepted))


def checkLineStyle(style):
    """PHASE_5_2 stage 1 (FR-RI-1): the option line_style of a figure entry, checked; every wrong key or value is
    refused by name. Returns the style with its defaults (dash solid, width 1, the series' colour, alpha 1)."""
    if style is None:
        style = {}
    if not isinstance(style, dict):
        raise ValueError(f"line_style must be a dict with the keys " + ", ".join(repr(k) for k in LINE_STYLE_DEFAULTS)
                         + f"; got {style!r}")
    for key in style:
        if key not in LINE_STYLE_DEFAULTS:
            raise ValueError(f"line_style: unknown key {key!r}; the accepted keys are "
                             + ", ".join(repr(k) for k in LINE_STYLE_DEFAULTS))
    out = {**LINE_STYLE_DEFAULTS, **style}
    if out["dash"] not in LINE_DASHES:
        raise ValueError(f"line_style: unknown dash {out['dash']!r}; the accepted dashes are "
                         + ", ".join(repr(d) for d in LINE_DASHES))
    width = out["width"]
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not np.isfinite(width) or width <= 0:
        raise ValueError(f"line_style: the width must be a number above 0; got {width!r}")
    alpha = out["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1:
        raise ValueError(f"line_style: the alpha must be a number from 0 to 1; got {alpha!r}")
    if out["color"] is not None and not isinstance(out["color"], str):
        raise ValueError(f"line_style: the color must be a colour name or code; got {out['color']!r}")
    if out["legend_label"] is not None and not isinstance(out["legend_label"], str):
        raise ValueError(f"line_style: the legend_label must be a text; got {out['legend_label']!r}")
    return out


def perColumn(value, i):
    """PHASE_5_2 stage 3: an option given as a list holds one value per Y column of the figure entry (cycled)."""
    return value[i % len(value)] if isinstance(value, list) and len(value) > 0 else value


def checkBandStyle(style):
    """PHASE_5_2 stage 3 (FR-RI-2): the option band_style of a band, checked; every wrong key or value is refused by
    name. Returns it with its defaults (the series' colour, alpha 0.25 as dfdraw's band, no legend entry)."""
    if style is None:
        style = {}
    if not isinstance(style, dict):
        raise ValueError("band_style must be a dict with the keys " + ", ".join(repr(k) for k in BAND_STYLE_DEFAULTS)
                         + f"; got {style!r}")
    for key in style:
        if key not in BAND_STYLE_DEFAULTS:
            raise ValueError(f"band_style: unknown key {key!r}; the accepted keys are "
                             + ", ".join(repr(k) for k in BAND_STYLE_DEFAULTS))
    out = {**BAND_STYLE_DEFAULTS, **style}
    alpha = out["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1:
        raise ValueError(f"band_style: the alpha must be a number from 0 to 1; got {alpha!r}")
    if out["color"] is not None and not isinstance(out["color"], str):
        raise ValueError(f"band_style: the color must be a colour name or code; got {out['color']!r}")
    if out["legend_label"] is not None and not isinstance(out["legend_label"], str):
        raise ValueError(f"band_style: the legend_label must be a text; got {out['legend_label']!r}")
    return out


def isWeightSeries(cdsDict, cds_name):
    """True for a profile of several weights: its series are row blocks told apart by the column "weights"."""
    cdsOrig = (cdsDict.get(cds_name) or {}).get("cdsOrig")
    return isinstance(cdsOrig, HistoNdProfile) and isinstance(cdsOrig.weights, list)


def checkLineSeries(cdsDict, cds_name, visualization_type, legend_field, style):
    """PHASE_5_2 stage 1b (FR-RI-1 item 2): a line is split into series only by the weights of a profile (the way
    the compiler gives its groups). Groups told apart by another legend_field column would be joined by one line, so
    they are refused by name; a legend label of one's own is for a single line (the series take their weights'
    labels)."""
    series = isWeightSeries(cdsDict, cds_name)
    if legend_field is not None and not (series and legend_field in ("weights", "weights_label")):
        raise ValueError(f"visualization_type {visualization_type!r}: the groups of legend_field {legend_field!r} "
                         f"would be joined by one line; lines are split only by the weights of a profile "
                         f"(give each group as a weight), or use 'scatter' for markers alone")
    if series and style["legend_label"] is not None:
        raise ValueError(f"visualization_type {visualization_type!r}: a legend_label of one's own (line_style, "
                         f"band_style) is for a single line or band; each weight series takes its weight's label "
                         f"(the weight column's AxisTitle)")


def checkLineSource(cdsDict, cds_name, visualization_type):
    """PHASE_5_2 stage 1 (FR-RI-1): a line is drawn only through the rows of a histogram projection (a profile): its
    rows are the bins in order and are never downsampled. The rows of a table are downsampled when drawn, so a line
    through them would silently skip rows."""
    kind = (cdsDict.get(cds_name) or {}).get("type")
    if kind != "projection":
        name = "the main table" if cds_name is None else repr(cds_name)
        raise ValueError(f"visualization_type {visualization_type!r}: a line or a band is drawn only on a histogram projection "
                         f"(a profile, whose rows are the bins in order); the source {name} is of type {kind!r}, "
                         f"whose rows are downsampled when drawn, so a line through them would skip rows")


QUANTILE_LINES_DEFAULTS = {"levels": None, "method": "default", "text": "none", "color": None, "legend": True,
                           "width": 1.5}
QUANTILE_CURVES_DEFAULTS = {"levels": None, "method": "default", "colors": None, "dashes": None, "labels": "boxed",
                            "label_x": 0.4, "legend": True, "width": 1.5}
QUANTILE_CURVES_COLORS = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
                          "#17becf"]             # Matplotlib's tab10 from its 2nd colour, as dfdraw's curves
QUANTILE_CURVES_DASHES = ["dashed", "dashdot", "dotted"]      # dfdraw's cycle


def _percent(q):
    return f"{float(f'{q * 100:.6g}'):g}%"


def addQuantileCurves(fig, histoHandle, options, figure_options):
    """PHASE_5_2 stage 7 (the Architect's option (y)): on a 2-D histogram drawn as a heatmap, a curve per level: the
    level's quantile of the second variable in each bin of the first (a profile, HistoNdProfile, with these levels),
    over the selected rows, as dfdraw draws a heatmap with quantile curves; a boxed label per curve ("5%", "50%") in
    its colour, all at the X bin nearest label_x of the shown X range; a legend entry per level ("q=5%", "median").
    Option keys: levels (required), method ("default": the histogram's quantile_method; "subbin"; "linear" and
    "inverted_cdf" need unbinned_projections), colors, dashes (dfdraw's: tab10 from orange, and the cycle dashed,
    dashdot, dotted), labels ("boxed" or "none"), label_x (0 to 1), legend, width. A heatmap only; a histogram of
    several curves (a list of weights) is refused by name. Returns the line renderers."""
    if not isinstance(options, dict):
        raise ValueError("quantile_curves must be a dict with the keys "
                         + ", ".join(repr(k) for k in QUANTILE_CURVES_DEFAULTS))
    for key in options:
        if key not in QUANTILE_CURVES_DEFAULTS:
            raise ValueError(f"quantile_curves: unknown key {key!r}; the accepted keys are "
                             + ", ".join(repr(k) for k in QUANTILE_CURVES_DEFAULTS))
    o = {**QUANTILE_CURVES_DEFAULTS, **options}
    levels = o["levels"]
    if not isinstance(levels, (list, tuple)) or len(levels) == 0 or \
            not all(isinstance(q, (int, float)) and not isinstance(q, bool) and 0 <= q <= 1 for q in levels):
        raise ValueError(f"quantile_curves: levels must be a list of numbers from 0 to 1; got {levels!r}")
    name = histoHandle.get("name", "?")
    method = checkQuantileMethod(histoHandle) if o["method"] == "default" else o["method"]
    if method not in QUANTILE_METHODS:
        raise ValueError(f"quantile_curves: unknown method {method!r}; the accepted methods are 'default', "
                         + ", ".join(repr(m) for m in QUANTILE_METHODS))
    if method != "subbin" and not histoHandle.get("unbinned_projections", False):
        raise ValueError(f"quantile_curves: the method {method!r} reads the rows of a cell, so the histogram {name!r} "
                         f"needs \"unbinned_projections\": True")
    if o["labels"] not in ("boxed", "none"):
        raise ValueError(f"quantile_curves: unknown labels {o['labels']!r}; the accepted values are 'boxed', 'none'")
    if not isinstance(o["label_x"], (int, float)) or isinstance(o["label_x"], bool) or not 0 <= o["label_x"] <= 1:
        raise ValueError(f"quantile_curves: label_x must be a number from 0 to 1; got {o['label_x']!r}")
    for key in ("colors", "dashes"):
        if o[key] is not None and (not isinstance(o[key], list) or len(o[key]) != len(levels)):
            raise ValueError(f"quantile_curves: {key} must be a list of {len(levels)} values, one per level; "
                             f"got {o[key]!r}")
    visualization_type = figure_options.get("visualization_type", "heatmap")
    if visualization_type != "heatmap":
        raise ValueError(f"quantile_curves are drawn on a heatmap; the figure's visualization_type is "
                         f"{visualization_type!r}")
    histogram = histoHandle["cdsOrig"]
    if not isinstance(histogram, HistoNdCDS):
        raise ValueError(f"quantile_curves: the histogram {name!r} has several curves; quantile curves are drawn on "
                         f"a heatmap of one curve")
    colors = o["colors"] or [QUANTILE_CURVES_COLORS[k % len(QUANTILE_CURVES_COLORS)] for k in range(len(levels))]
    dashes = o["dashes"] or [QUANTILE_CURVES_DASHES[k % len(QUANTILE_CURVES_DASHES)] for k in range(len(levels))]
    profile = HistoNdProfile(source=histogram, axis_idx=1, quantiles=[float(q) for q in levels], sum_range=[],
                             weights=histogram.weights, unbinned=histoHandle.get("unbinned_projections", False),
                             quantile_method=method, name=f"{histogram.name}#quantile_curves")
    histogram.js_link("weights", profile, "weights")
    # a renderer's source needs Bokeh's data property, which a profile does not have: drawn through a DownsamplerCDS
    # of all its rows, as RootInteractive draws every profile
    drawn = DownsamplerCDS(source=profile, nPoints=-1, name=f"{histogram.name}#quantile_curves_drawn")
    renderers = []
    for k, q in enumerate(levels):
        legend = {"legend_label": "median" if q == 0.5 else f"q={_percent(q)}"} if o["legend"] else {}
        renderers.append(fig.line(x="bin_center_0", y=f"quantile_{k}", source=drawn, line_color=colors[k],
                                  line_dash=dashes[k], line_width=o["width"], **legend))
    if o["labels"] == "boxed":
        source = QuantileCurveLabels(source=profile, x="bin_center_0", curves=[f"quantile_{k}" for k in range(len(levels))],
                                     texts=[_percent(q) for q in levels], colors=list(colors),
                                     levels=[float(q) for q in levels], x_range=fig.x_range,
                                     fraction=float(o["label_x"]), name=f"{histogram.name}#quantile_curve_labels")
        fig.add_layout(LabelSet(x="x", y="y", text="text", source=source, text_color={"field": "color"},
                                text_font_size="8pt", text_font_style="bold", text_align="center",
                                text_baseline="middle", background_fill_color="white", background_fill_alpha=0.9))
    return renderers


def addQuantileLines(fig, histoHandle, options, colour, flipped):
    """PHASE_5_2 stage 4 (FR-RI-3): vertical lines at the exact quantiles of a 1-D histogram's column over its
    selected rows (HistogramQuantiles), drawn only when the value lies inside the shown range; a horizontal line
    with flipped axes. The median solid, the other levels dashed, in the curve's colour; a legend entry per level
    ("median", "q=10%") and an optional text at the top ("10%: 0.2899"). Option keys: levels (required), method
    ("default": linear without weights, inverted_cdf with weights; or "linear", "inverted_cdf"), text ("none",
    "level", "value", "both"), color, legend, width.
    Stage 6 (FR-RI-3 (c)): a histogram of several curves (a stack, one histogram per weight or variable chosen by a
    multiSelect) gets the lines of each curve, from its own rows, never of the pooled rows: one HistogramQuantiles per
    curve, its labels and texts starting with the curve ("wa, median"), with no row while the curve is not selected;
    its colour the option's color, else the figure's colour mapper on "_source_index" (the curve), else the
    histogram's colour; a legend entry of its own per curve. Returns the renderers."""
    if not isinstance(options, dict):
        raise ValueError("quantile_lines must be a dict with the keys " + ", ".join(repr(k) for k in QUANTILE_LINES_DEFAULTS))
    for key in options:
        if key not in QUANTILE_LINES_DEFAULTS:
            raise ValueError(f"quantile_lines: unknown key {key!r}; the accepted keys are "
                             + ", ".join(repr(k) for k in QUANTILE_LINES_DEFAULTS))
    o = {**QUANTILE_LINES_DEFAULTS, **options}
    levels = o["levels"]
    if not isinstance(levels, (list, tuple)) or len(levels) == 0 or \
            not all(isinstance(q, (int, float)) and not isinstance(q, bool) and 0 <= q <= 1 for q in levels):
        raise ValueError(f"quantile_lines: levels must be a list of numbers from 0 to 1; got {levels!r}")
    if o["method"] not in ("default", "linear", "inverted_cdf"):
        raise ValueError(f"quantile_lines: unknown method {o['method']!r}; the accepted methods are 'default', "
                         f"'linear', 'inverted_cdf'")
    if o["text"] not in ("none", "level", "value", "both"):
        raise ValueError(f"quantile_lines: unknown text {o['text']!r}; the accepted texts are 'none', 'level', "
                         f"'value', 'both'")
    histogram = histoHandle["cdsOrig"]
    if isinstance(histogram, HistogramCDS):
        curves = [("", histogram)]
    elif isinstance(histogram, CDSStack) and all(isinstance(h, HistogramCDS) for h in histogram.sources):
        by_index = {i: key for key, i in histogram.mapping.items()}
        curves = [(str(by_index[i]), h) for i, h in enumerate(histogram.sources)]
    else:
        raise ValueError(f"quantile_lines: the histogram {histoHandle.get('name', '?')!r} is not a 1-D histogram "
                         f"or a stack of 1-D histograms")
    mapper = None                                    # the figure's colour mapper on the curves ("_source_index")
    try:                                             # a dict or Bokeh's Field (what factor_cmap returns)
        if colour["field"] == "_source_index" and isinstance(colour["transform"], CategoricalColorMapper):
            mapper = colour["transform"]
    except (TypeError, KeyError, IndexError):
        pass
    renderers = []
    for prefix, h in curves:
        if o["color"]:
            curve_colour = o["color"]
        elif mapper is not None:
            factors = [str(f) for f in mapper.factors]
            j = factors.index(prefix) if prefix in factors else -1
            curve_colour = mapper.palette[j] if 0 <= j < len(mapper.palette) else mapper.nan_color
        else:
            curve_colour = colour if isinstance(colour, str) else "black"
        source = HistogramQuantiles(histogram=h, levels=[float(q) for q in levels], method=o["method"],
                                    text=o["text"], x_range=fig.y_range if flipped else fig.x_range, prefix=prefix,
                                    active=prefix == "" or prefix in [str(a) for a in histogram.activeSources],
                                    edge_range=fig.x_range if flipped else fig.y_range, name=f"{h.name}#quantiles")
        legend = {"legend_field": "label"} if o["legend"] else {}
        if flipped:
            renderer = fig.hspan(y="x", source=source, line_color=curve_colour, line_dash="dash",
                                 line_width=o["width"], **legend)
        else:
            renderer = fig.vspan(x="x", source=source, line_color=curve_colour, line_dash="dash",
                                 line_width=o["width"], **legend)
        renderers.append(renderer)
        if o["text"] != "none":
            if flipped:      # above the horizontal line, ending at the right edge
                labels = LabelSet(y="x", x="edge", text="text", source=source, text_color=curve_colour,
                                  text_font_size="9pt", text_align="right", text_baseline="bottom", x_offset=-4,
                                  y_offset=2)
            else:            # left of the vertical line, read upwards, ending at the top
                labels = LabelSet(x="x", y="edge", text="text", source=source, text_color=curve_colour,
                                  text_font_size="9pt", angle=90, angle_units="deg", text_align="right",
                                  text_baseline="bottom", x_offset=-2, y_offset=-4)
            fig.add_layout(labels)
    if len(curves) > 1:
        # a curve is selected or not: its lines follow (no row while it is not selected)
        histogram.js_on_change("activeSources", CustomJS(args={"sources": [r.data_source for r in renderers]}, code="""
            const active = this.activeSources.map(String)
            for (const s of sources) s.active = active.includes(s.prefix)
        """))
        if o["legend"]:
            # Bokeh puts every renderer with legend_field "label" in one entry, which lists only its first renderer's
            # rows: each curve gets an entry of its own, in its colour
            from bokeh.models import LegendItem
            for legend in fig.legend:
                for item in list(legend.items):
                    ours = [r for r in item.renderers if r in renderers]
                    if not ours or len(item.renderers) == 1:
                        continue
                    rest = [r for r in item.renderers if r not in ours]
                    item.renderers = rest or ours[:1]
                    legend.items.extend(LegendItem(label=item.label, renderers=[r]) for r in (ours if rest else ours[1:]))
    return renderers


def addLines(fig, cdsDict, paramDict, cds_name, cds_used, dataSpecX, dataSpecY, style, color, palette, legend_label,
             figure_color=None):
    """PHASE_5_2 stage 1 (FR-RI-1): the line(s) of a figure entry, through the rows of `cds_used` in row order.
    One line per weight series of a profile (see addSeriesGlyphs). `legend_label` is None when the figure has markers
    too: the markers' legend stands. Returns the renderers."""
    kw = {"line_dash": style["dash"], "line_width": style["width"], "line_alpha": style["alpha"]}
    return addSeriesGlyphs(fig, "line", ["line_color"], {"x": dataSpecX, "y": dataSpecY}, kw, style["color"],
                           cdsDict, paramDict, cds_name, cds_used, color, palette, legend_label, figure_color)


def addBands(fig, cdsDict, paramDict, cds_name, cds_used, dataSpecX, dataSpecLower, dataSpecUpper, style, color,
             palette, figure_color=None):
    """PHASE_5_2 stage 3 (FR-RI-2): the filled band(s) of a figure entry between a lower and an upper column, at the X
    of its rows in row order; one band per weight series of a profile (see addSeriesGlyphs). Bands are drawn in the
    order of the figure entries, so nested bands are given outer first; a NaN in either edge breaks a band: the band is
    drawn as polygons (BandPolygons, Patches), because Bokeh 3.3.2's VArea joins the neighbours of a NaN. Returns
    the renderers."""
    kw = {"fill_alpha": style["alpha"], "line_alpha": 0}
    make_source = lambda rows: BandPolygons(source=rows, x=dataSpecX, lower=dataSpecLower, upper=dataSpecUpper,
                                            name=f"{rows.name}#band")
    return addSeriesGlyphs(fig, "patches", ["fill_color"], {"xs": "xs", "ys": "ys"}, kw, style["color"], cdsDict,
                           paramDict, cds_name, cds_used, color, palette, style["legend_label"], figure_color,
                           make_source)


def addSeriesGlyphs(fig, method, colour_props, specs, kw, fixed, cdsDict, paramDict, cds_name, cds_used, color,
                    palette, legend_label, figure_color, make_source=lambda rows: rows):
    """PHASE_5_2: glyphs of a connected kind (a line, a band) through the rows of `cds_used` in row order.

    A profile of several weights holds its series as consecutive row blocks in one source; Bokeh 3.3.2 refuses a
    filtered view on a line (validation error 1024), so each weight option gets its own small source: a
    DownsamplerCDS that keeps all rows of `cds_used` (already filtered by the figure's filter) whose "weights" column
    is that option (ColumnFilter with a value). The glyphs follow the weight selection: shown while their weight is
    selected, in the colour its markers get, unless the style gives a colour (`fixed`):
    - with the figure option color given as a colour mapper on "weights" (the compiler's fixed factor_cmap), or
      without it the profile's default colour map (stage 10, one colour per weight, see _weightLooks), the weight's
      colour in that mapper, the same whatever is selected (stage 1b);
    - otherwise RootInteractive's own order: the k-th selected weight takes the k-th colour of the palette.
    Without weight series there is one glyph, in `fixed` or `color`. With a `legend_label`, a single glyph gets that
    legend entry and each series its weight's label; the entries of hidden series are hidden."""
    draw = getattr(fig, method)
    colours = lambda c: {prop: c for prop in colour_props}
    cdsOrig = cdsDict[cds_name]["cdsOrig"]
    if not (isinstance(cdsOrig, HistoNdProfile) and isinstance(cdsOrig.weights, list)):
        legend = {} if legend_label is None else {"legend_label": legend_label}
        return [draw(source=make_source(cds_used), **specs, **colours(fixed or color), **kw, **legend)]
    param = paramDict[cdsDict[cds_name]["weights"]]
    series = [str(w) for w in param.get("options", param["value"])]
    selected = [str(w) for w in param["value"]]
    labels = cdsOrig.weights_labels or {}
    nan_color = "gray"                                           # factor_cmap's colour of a factor beyond the palette
    mapper = None                                                # the figure's own fixed colour mapper on "weights"
    try:                                                         # a dict or Bokeh's Field (what factor_cmap returns)
        field, transform = figure_color["field"], figure_color["transform"]
    except (TypeError, KeyError, IndexError):
        field, transform = None, None
    if field == "weights" and isinstance(transform, CategoricalColorMapper):
        mapper = transform
        nan_color = mapper.nan_color
    renderers = []
    for w in series:
        k = selected.index(w) if w in selected else -1
        source = DownsamplerCDS(source=cds_used, nPoints=-1, name=f"{cds_used.name}#{method} {w}",
                                filter=ColumnFilter(source=cds_used, field="weights", value=w))
        legend = {} if legend_label is None else {"legend_label": labels.get(w, w)}
        if mapper is not None:
            factors = [str(f) for f in mapper.factors]
            j = factors.index(w) if w in factors else -1
            colour = fixed or (mapper.palette[j] if 0 <= j < len(mapper.palette) else nan_color)
        else:
            colour = fixed or (palette[k] if 0 <= k < len(palette) else nan_color)
        renderers.append(draw(source=make_source(source), **specs, **colours(colour), visible=k >= 0, **kw, **legend))
    items = [None] * len(renderers)
    if legend_label is not None:
        for legend in fig.legend:
            for item in legend.items:
                for j, r in enumerate(renderers):
                    if r in item.renderers:
                        items[j] = item
        for item in {id(it): it for it in items if it is not None}.values():
            item.visible = any(r.visible for r in item.renderers)
    param["subscribed_events"].append(["value", CustomJS(
        args={"renderers": renderers, "series": series, "palette": palette, "fixed": fixed, "nan_color": nan_color,
              "items": items, "mapper": mapper, "colour_props": colour_props}, code="""
        // PHASE_5_2: the glyph of each weight series follows the weight selection, in its markers' colour
        const selected = this.value.map(String)
        const shown = new Map()
        for (let k = 0; k < renderers.length; k++) {
            const j = selected.indexOf(series[k])
            renderers[k].visible = j >= 0
            if (fixed == null && j >= 0 && mapper == null) {
                for (const prop of colour_props) renderers[k].glyph[prop] = j < palette.length ? palette[j] : nan_color
            }
            const item = items[k]
            if (item != null) shown.set(item, (shown.get(item) ?? false) || j >= 0)
        }
        for (const [item, visible] of shown) item.visible = visible
    """)])
    return renderers


def declareLegendColumn(cds, column):
    """A legend on a column that the page computes only when it draws (a profile's "weights", a stack's
    "_source_index") is declared to the downsampler that the glyph draws from, so that Bokeh's legend checks find it
    when the page is built and when it loads (DownsamplerCDS.column_names)."""
    if isinstance(cds, DownsamplerCDS) and column not in cds.column_names:
        cds.column_names = [*cds.column_names, column]


def getWeightsLabels(cdsDict, table, weights):
    """The display text of each weight column that has one in its table's metadata (<column>.AxisTitle, the text that
    axis titles use too), as {column: text}; None when no weight column has one, so that the legend shows the column
    names as before."""
    meta = (cdsDict.get(table) or {}).get("meta") or {}
    labels = {str(w): str(meta[f"{w}.AxisTitle"]) for w in weights if w is not None and f"{w}.AxisTitle" in meta}
    return labels or None


def makeCdsSel(cdsDict, paramDict, key, filter=None):
    cds_used = cdsDict[key]
    if "cdsSel" in cds_used:
        if filter in cds_used["cdsSel"]:
            return cds_used["cdsSel"][filter]
    else:
        cds_used["cdsSel"] = {}
        cds_used["filters"] = {}
    cds_name = key if key is not None else "default cds"
    if filter is not None:
        cds_name = cds_name + "#" + filter
    nPoints = cds_used.get("nPointRender",-1)
    if nPoints in paramDict:
        nPoints = paramDict[cds_used["nPointRender"]]["value"]
    cdsOrig = getOrMakeCdsFull(cdsDict, paramDict, key)
    cdsSel = DownsamplerCDS(source=cdsOrig, nPoints=nPoints, name=cds_name)
    if cds_used["nPointRender"] in paramDict:
        paramDict[cds_used["nPointRender"]]["subscribed_events"].append(["value", CustomJS(args={"downsampler": cdsSel}, code="""
                        downsampler.nPoints = this.value | 0
                    """)])
    cds_used["cdsSel"][filter] = cdsSel
    if filter is not None:
        cds_used["filters"][filter] = ColumnFilter(source=cdsOrig, field=filter)
    return cdsSel

def makeDescriptionTable(cdsDict, cdsName, fields, meta_fields, **kwargs):
    cds = ColumnDataSource()
    new_dict = {}
    columns = []
    new_dict["name"] = [] 
    for j in fields:
        new_dict["name"].append(str(j))
    columns.append(TableColumn(field="name", title="name"))
    for i in meta_fields:
        column = []
        for j in fields:
            value = cdsDict[cdsName]["meta"].get(f"{j}.{i}", "")
            column.append(value)
        new_dict[i] = column
        columns.append(TableColumn(field=i, title=i))
    cds.data = new_dict
    return DataTable(source=cds, columns=columns, sizing_mode=kwargs.get("sizing_mode", "inherit"))
