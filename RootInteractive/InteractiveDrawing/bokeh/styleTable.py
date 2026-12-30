"""PHASE_5_6 step 1.1: the style table of the native N-dimensional grid.

In plain words.
- The native facet and group grid (the ND grid: one figure entry with facet_by and group_by, drawn from one shared
  N-dimensional histogram) reads its visual values and its limits from this one table, not from numbers written into
  the drawing code (the Architect's decision of 2026-12-23: style from the beginning, with dfdraw's logic and key
  names, step by step, first for the ND grid).
- The keys and default values are dfdraw's (dfdraw's style.py, DEFAULT_STYLE). They are copied here so that
  RootInteractive works without dfdraw; test_styleTable.py compares the copy with dfdraw wherever dfdraw is
  installed, so the two cannot drift apart unnoticed.
- RootInteractive adds only keys that dfdraw does not have: the safeguards grid.max_cells (at most 100 cells in one
  grid, the Architect's decision) and grid.max_lines (lines in one page; no limit until the PHASE_5_6 measurement).
- Where dfdraw sets no value of its own and matplotlib's default draws (the width of a profile's line and of its
  error bars), the table holds matplotlib's value under matplotlib's name (PHASE_5_6 group B); test_styleTable.py
  compares it with matplotlib.
- The order of priority is dfdraw's: a value given explicitly (in the declaration, or bound to a slider or menu),
  then the entry's or the page's style, then the default. None, 0 and False given explicitly count as given; only a
  value that is left out falls through to the style.
- Sizes in dfdraw are in points; Bokeh draws in CSS pixels. They are converted once, here: 1 pt = 4/3 CSS px.
- dfdraw names markers and line styles as matplotlib does ("o", "--"); they are mapped to Bokeh's names here. Where
  Bokeh has no exact equivalent, the table says so.
Step 1.1 added the table and the grid's default colours. Group B (error bars, markers joined by lines, the minimum
number of entries, colours and markers by group rank) draws with its markers, sizes and widths. Other figure types
keep their fixed values until the separate proposal "RootInteractive style" is approved. Group B v0.2 adds the
option colors.many_groups (the colours of more than 10 groups), and refuses a marker that is not a text by name.
Author: Claude10.RI, 2026-12-23; group B v0.2 2026-12-24.
"""
import copy
import math
import numbers

from RootInteractive.InteractiveDrawing.bokeh.styleSettings import (OLD_NAMES, SETTINGS, USED, checkStyle, cssColor,  # noqa: F401
                                                                      fontPoints, newName, paletteOf)

# PHASE_5_7: all names, their defaults and their allowed values are in one table, styleSettings.py. STYLE_DEFAULTS holds the
# defaults; an old name has the default of its new name
STYLE_DEFAULTS = {n: copy.deepcopy(s["default"]) for n, s in SETTINGS.items()}
STYLE_DEFAULTS.update({old: copy.deepcopy(STYLE_DEFAULTS[new]) for old, new in OLD_NAMES.items()})
AXES_TITLESIZE = STYLE_DEFAULTS["axes.titlesize"]       # dfdraw's normal font of a title over facets in pt
MANY_GROUPS = ("tab20", "repeat")

# the keys of the layout around the cells; giving one asks for the grid's layout by dfdraw's common rule
LOOK_KEYS = ("figure.facecolor", "font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "axes.grid", "grid.alpha",
             "grid.linestyle", "text_fit.min_fontsize", "page.min_fontsize")
LAYOUT_KEYS = LOOK_KEYS + tuple(k for k, s in SETTINGS.items() if k.split(".")[0] in ("auto_title", "legend", "facet") and s["state"] == USED) + (
    "page.max_cells",)

PT_TO_PX = 4.0 / 3.0           # 1 pt = 1/72 inch, 1 CSS px = 1/96 inch


class _NotGiven:
    """The marker of a value that is left out (None, 0 and False are values that are given)."""

    def __repr__(self):
        return "<not given>"


NOT_GIVEN = _NotGiven()


def checkLayoutValue(name, option, value):
    """A value of the layout (PHASE_5_6 group C): `option` is the last part of a style key (fontsize, max_rows, ...),
    `name` how the caller calls it in the message. dfdraw's allowed ranges (specification v0.8, section 3); a wrong
    value is refused by name. Returns the value."""
    option = option.replace("sel_", "").replace("inside_", "")
    number = isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)
    if option in ("fontsize", "min_fontsize", "facet_fontsize", "facet_figure_fontsize", "title_fontsize"):
        none_too = option in ("facet_fontsize", "title_fontsize") and name != "legend.facet_fontsize"
        if not (number and value >= 1) and not (none_too and value is None):
            raise ValueError(f"{name} must be a number >= 1{' or None' if none_too else ''} (points); got {value!r}")
    elif option in ("max_rows", "ncol", "max_chars", "max_cells"):
        least, none_too = 20 if option == "max_chars" else 1, option != "max_cells"
        if not (number and float(value).is_integer() and value >= least) and not (none_too and value is None):
            raise ValueError(f"{name} must be a whole number >= {least}{' or None' if none_too else ''}; got {value!r}")
    elif option == "max_height_fraction":
        if not (number and 0 < value <= 1) and value is not None:
            raise ValueError(f"{name} must be a number above 0, up to 1, or None; got {value!r}")
    elif option == "min_plot_fraction":
        if not (number and 0 <= value <= 0.9):
            raise ValueError(f"{name} must be a number from 0 to 0.9; got {value!r}")
    elif option in ("subplot_spacing", "figure_margins"):
        n = 2 if option == "subplot_spacing" else 4
        ok = value is None or (isinstance(value, (list, tuple)) and len(value) == n and all(
            isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in value))
        if ok and value is not None and n == 4:
            left, right, top, bottom = value
            ok = left < right <= 1 and bottom < top <= 1
        if not ok:
            raise ValueError(f"{name} must be None or " + (
                "[between columns, between rows], two numbers >= 0 (parts of a plot's width and height)" if n == 2 else
                "[left, right, top, bottom], numbers from 0 to 1 with left < right and bottom < top (parts of the grid's "
                "width and height)") + f"; got {value!r}")
    elif option == "scroll":
        if value not in ("auto", "never"):
            raise ValueError(f"{name} must be 'auto' (a tab of figures scrolls as the last resort) or 'never'; got {value!r}")
    elif option in ("min_plot_height", "max_plot_height"):
        if not (number and value >= 10):
            raise ValueError(f"{name} must be a number >= 10 (px); got {value!r}")
    return value


def styleValue(key, given=NOT_GIVEN, *styles):
    """The value of one style key: `given` when it is given; else the first of `styles` (the most specific first,
    e.g. the entry's style, then the page's) that has the key; else the default. An unknown key is refused by name.
    The value returned is a copy, a given value too, so changing it changes neither the caller's value, nor a style,
    nor the defaults."""
    if key not in STYLE_DEFAULTS:
        raise ValueError(f"unknown style key {key!r}; all names are in doc/RootInteractive_STYLE_SETTINGS.md")
    if given is not NOT_GIVEN:
        return copy.deepcopy(given)
    names = [key, newName(key), *(old for old, new in OLD_NAMES.items() if new == key)]          # a style may have the old name
    for style in styles:
        for name in names:
            if style and name in style:
                return copy.deepcopy(style[name])
    return copy.deepcopy(STYLE_DEFAULTS[key])


# ---------------------------------------------------------------- the look of the grid (PHASE_5_7, delivery 2)
LOW_PLOT = 200                 # px: in lower plots the texts become smaller, in proportion to the height
GRID_LINE_COLOR = "#b0b0b0"    # matplotlib's grid.color; its lines, frames and ticks are 0.8 pt wide


def textSize(points, smallest, plot):
    """The size in points of a text beside a plot of this height in px (the Architect's decision of 2026-12-30): dfdraw's size, smaller
    in plots lower than LOW_PLOT, not smaller than `smallest`; a size given below that stays. FitGrid.ts has the same rule."""
    return max(min(points, smallest), points * min(1., plot / LOW_PLOT))


def gridLook(style, facets):
    """What the frames, axes and texts of a grid look like, from its style: dfdraw's defaults as its figures have them (sizes in pt).
    With two facet variables dfdraw's headings are 10 pt, 10/14 of axes.titlesize; the common names of the axes are 1.2 of font.size."""
    def value(key):
        return styleValue(key, NOT_GIVEN, style)
    base = value("font.size")
    code = value("grid.linestyle")
    return {"x": fontPoints(value("xtick.labelsize"), base), "y": fontPoints(value("ytick.labelsize"), base),
            "heading": fontPoints(value("axes.titlesize"), base) * (10 / 14 if facets == 2 else 1), "label": 1.2 * base,
            "own_label": fontPoints(value("axes.labelsize"), base), "smallest": value("page.min_fontsize"),
            "fit_smallest": value("text_fit.min_fontsize"), "background": cssColor(value("figure.facecolor")),
            "lines": value("axes.grid") and code not in ("none", "None", "", " "), "alpha": value("grid.alpha"),
            "dash": lineDash(code, .8) if code in LINE_STYLES else "solid"}


def entryValue(entry, option, key, *styles):
    """The value of style key `key` for a figure entry: the entry's option `option` when the entry has it (whatever
    its value), else as styleValue."""
    return styleValue(key, entry[option] if option in entry else NOT_GIVEN, *styles)


# ---------------------------------------------------------------- units

def ptToPx(pt):
    """A length in points as CSS pixels (1 pt = 4/3 px). A negative, infinite or non-numeric length is refused."""
    if isinstance(pt, bool) or not isinstance(pt, numbers.Real) or not math.isfinite(pt) or pt < 0:
        raise ValueError(f"a length in points must be a finite number >= 0, not {pt!r}")
    return float(pt) * PT_TO_PX


def fontSize(pt):
    """A font size in points as a CSS size in pixels, e.g. 9 pt -> '12px', 10 pt -> '13.33px'."""
    return f"{round(ptToPx(pt), 2):g}px"


def scatterSize(area_pt2):
    """matplotlib's scatter size (an area in pt^2) as Bokeh's marker size (a diameter in px): 50 pt^2 -> 9.43 px."""
    if isinstance(area_pt2, bool) or not isinstance(area_pt2, numbers.Real) or not math.isfinite(area_pt2) \
            or area_pt2 < 0:
        raise ValueError(f"a marker area in pt^2 must be a finite number >= 0, not {area_pt2!r}")
    return ptToPx(math.sqrt(area_pt2))


# ---------------------------------------------------------------- colours

def paletteColors(value, n=10):
    """The colours of colors.palette: the name of one of matplotlib's palettes (of a colour scale such as "viridis" n colours), or a
    non-empty list of colour strings."""
    if isinstance(value, str):
        colors = paletteOf(value, n)
        if colors is None:
            raise ValueError(f"colors.palette {value!r}: the name of a palette, such as 'tab10' or 'Dark2', or a list of colours")
        return colors
    if isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(c, str) for c in value):
        return [cssColor(c) or "transparent" for c in value]
    raise ValueError(f"colors.palette: a palette name or a non-empty list of colour strings, not {value!r}")


def groupColors(value, n_groups, many="tab20"):
    """The colours of n_groups groups by rank, from colors.palette. The Architect's decisions of 2026-12-23 and D2 of
    2026-12-24: with more than 10 groups and many "tab20", the palette tab10 becomes tab20 (Category20), so that 20
    groups have 20 colours; with many "repeat" it stays tab10. Beyond the palette's length the colours repeat. Another
    palette, or a list, is used as it is."""
    if many not in MANY_GROUPS:
        raise ValueError(f"colors.many_groups {many!r}: one of {list(MANY_GROUPS)}")
    if value == "tab10" and n_groups > len(paletteColors("tab10")) and many == "tab20":
        value = "tab20"
    return paletteColors(value, n_groups)


# ---------------------------------------------------------------- markers and line styles

# matplotlib's marker code -> (Bokeh marker, angle in radians, how close). Bokeh turns a marker counter-clockwise by
# a positive angle (its AngleSpec). Every code of dfdraw's two marker lists is here. Checked in the browser by both
# reviewers of step 1.1 (every direction right); X and the triangles' notes from their review summary.
MARKERS = {
    "o": ("circle", 0.0, "exact"),
    "s": ("square", 0.0, "exact"),
    "^": ("triangle", 0.0, "nearest: the same direction, a little lower"),
    "v": ("inverted_triangle", 0.0, "nearest: the same direction, a little lower"),
    "<": ("triangle", math.pi / 2, "nearest: the triangle turned to point left, the same direction"),
    ">": ("triangle", -math.pi / 2, "nearest: the triangle turned to point right, the same direction"),
    "D": ("square", math.pi / 4, "exact: matplotlib's diamond is a square turned by 45 degrees"),
    "h": ("hex", math.pi / 6, "exact: Bokeh's hexagon has flat top and bottom, matplotlib's 'h' a point on top"),
    "P": ("plus", 0.0, "the same shape (filled plus)"),
    "X": ("plus", math.pi / 4, "the same shape: Bokeh's filled plus turned by 45 degrees (90 % common area with "
                               "matplotlib's X, measured by the reviewers)"),
    "p": ("hex", 0.0, "nearest: Bokeh has no pentagon, so a hexagon is drawn"),
}


def bokehMarker(code):
    """(Bokeh marker name, angle) of a matplotlib marker code, or of a Bokeh marker name (angle 0); anything else is
    refused by name."""
    if isinstance(code, str) and code in MARKERS:
        name, angle, _ = MARKERS[code]
        return name, angle
    from bokeh.core.enums import MarkerType
    if isinstance(code, str) and code in MarkerType:
        return code, 0.0
    raise ValueError(f"marker {code!r}: one of dfdraw's (matplotlib's) codes {sorted(MARKERS)}, or a Bokeh marker name")


LINE_STYLES = {"-": "solid", "--": "dashed", "-.": "dashdot", ":": "dotted",
               "solid": "solid", "dashed": "dashed", "dashdot": "dashdot", "dotted": "dotted"}

# matplotlib's default dash patterns, in multiples of the line width (rcParams lines.dashed_pattern,
# lines.dashdot_pattern, lines.dotted_pattern, with lines.scale_dashes on)
MPL_DASH_PATTERNS = {"dashed": (3.7, 1.6), "dashdot": (6.4, 1.6, 1.0, 1.6), "dotted": (1.0, 1.65)}


def lineDash(code, width_pt=1.0):
    """Bokeh's line_dash for a matplotlib line style and line width in points: "solid", or matplotlib's dash
    pattern in whole CSS pixels (at least 1 px each), so that the lines look as in dfdraw."""
    if code not in LINE_STYLES:
        raise ValueError(f"line style {code!r}: one of {sorted(LINE_STYLES)}")
    name = LINE_STYLES[code]
    if name == "solid":
        return "solid"
    scale = ptToPx(width_pt)
    return [max(1, int(round(v * scale))) for v in MPL_DASH_PATTERNS[name]]
