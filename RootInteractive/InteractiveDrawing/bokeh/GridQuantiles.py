"""PHASE_5_7: quantiles of Y in the plots of a grid (proposal v0.3 of Claude20.RI, chapters 4 and 6; official review summary, correction 8).

In plain words. For each bin of X, each group and each curve the quantiles of the asked levels are drawn, by the rules of dfdraw:
- "discrete": a line for each level, dashed in another way for each; the default of RootInteractive;
- "band": areas between levels that belong together, 0.16 and 0.84 for example; several pairs lie in each other, the inner one is darker;
- "error_bars": for one pair, bars from the lower to the upper level; with groups an area, as in dfdraw;
- "auto": dfdraw's choice from the levels: one pair error bars, one pair with 0.5 a band, two or more pairs bands in each other, else lines.
A form that does not fit its levels (one level has no area) is drawn as "auto", and the page says it.
The legend names the levels as dfdraw: q=16%, median.
- GridQuantiles: what is drawn, one for a grid. QuantileCurves: the drawing in one plot.
- quantileLayout and quantileEntries exist here for the legend of Python, and in GridQuantiles.ts for the page; a test compares them."""
from bokeh.core.properties import Any, Bool, Float, List, String
from bokeh.model import Model

FORMS = ("auto", "band", "nested_band", "discrete", "error_bars")
MOST_LEVELS = 9
MOST_PAIRS = 3                                         # areas in each other: dfdraw's limit
NEAR = 1e-12                                           # levels closer than this are one level, on the page too


def checkLevels(levels):
    """The levels as a list of numbers between 0 and 1; anything else is refused."""
    good = isinstance(levels, (list, tuple)) and all(isinstance(q, (int, float)) and not isinstance(q, bool) and 0 < q < 1 for q in levels)
    if not good or len(levels) > MOST_LEVELS:
        raise ValueError(f"quantiles {levels!r}: a list of at most {MOST_LEVELS} numbers between 0 and 1, for example [0.16, 0.5, 0.84]")
    out = []
    for q in sorted(.5 if abs(q - .5) < NEAR else float(q) for q in levels):      # so close to the median: the median
        if not out or q - out[-1] >= NEAR:
            out.append(q)
    return out


def quantileLayout(levels, mode, grouped):
    """{"form", "fits", "lines": the levels drawn as lines, "pairs": those of the areas or bars, the outer pair first,
    "left_out": the inner pairs that are not drawn}."""
    qs = sorted(levels)
    rest = [q for q in qs if abs(q - .5) >= NEAR]
    lower, upper = [q for q in rest if q < .5], [q for q in rest if q > .5][::-1]
    symmetric = len(lower) == len(upper) and all(abs(a + b - 1) < 1e-9 for a, b in zip(lower, upper))
    pairs = [list(p) for p in zip(lower, upper)] if symmetric or len(lower) == len(upper) == 1 else []
    auto = "discrete" if not symmetric or not pairs else "band" if len(pairs) > 1 or len(qs) == 3 else "error_bars"
    fits = {"discrete": True, "auto": True, "error_bars": len(pairs) == 1}.get(mode, len(pairs) > 0)
    form = auto if mode == "auto" or not fits else "band" if mode == "nested_band" else mode
    if form == "error_bars" and grouped:
        form = "band"
    return {"form": form, "fits": fits, "lines": qs if form == "discrete" else [], "pairs": [] if form == "discrete" else pairs[:MOST_PAIRS],
            "left_out": [] if form == "discrete" else pairs[MOST_PAIRS:]}


def _percents(levels):
    """The levels as texts in percent: as short as in dfdraw, longer where two of them would have the same text."""
    short = [f"{100 * q:.6g}" for q in levels]
    return dict(zip(levels, short if len(set(short)) == len(short) else [f"{100 * q:.12g}" for q in levels]))


def _levelName(q, percent):
    return "median" if abs(q - .5) < NEAR else f"q={percent}%"


def quantileEntries(levels, mode, grouped, dashes, line_width):
    """The entries of the legend of the quantiles; `dashes`: the patterns in units of the line width."""
    out = quantileLayout(levels, mode, grouped)
    percent = _percents(levels)
    pattern = lambda i: [max(1, int(v * line_width + .5)) for v in dashes[i % len(dashes)]]
    lines = [{"label": _levelName(q, percent[q]), "color": "gray", "dash": pattern(i), "marker": None, "angle": 0.0} for i, q in enumerate(out["lines"])]
    # of several areas the outer one is lighter, as in the plots
    grey = lambda i: "#" + f"{128 + int(90 * (1 - (i + 1) / len(out['pairs'])) + .5):02x}" * 3
    return lines + [{"label": f"{_levelName(a, percent[a])} to {percent[b]}%", "color": grey(i), "dash": "none" if out["form"] == "band" else "solid",
                     "marker": "square" if out["form"] == "band" else None, "angle": 0.0} for i, (a, b) in enumerate(out["pairs"])]


class GridQuantiles(Model):
    __implementation__ = "GridQuantiles.ts"

    levels = List(Float, help="the levels; none: nothing is drawn or calculated")
    mode = String(default="discrete", help="one of FORMS")
    grouped = Bool(default=False, help="whether the plots have groups: thinner lines, no error bars")
    alpha = Float(default=.25, help="the opacity of an area, of the inner one of several")
    line_width = Float(default=2, help="px, that of the curves")
    capsize = Float(default=4, help="px, half the width of the caps of the form error_bars")
    dashes = List(List(Float), help="the patterns of the lines in units of the line width")
    colors = Any(help="[group][curve]")
    profiles = List(Any, help="the profile of each curve; its quantiles have the levels")
    counted = Bool(default=False, help="whether the first plot says it when quantiles are counted in steps")
