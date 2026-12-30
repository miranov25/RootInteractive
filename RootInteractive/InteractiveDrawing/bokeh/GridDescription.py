from bokeh.core.properties import Any, Float, Instance, List, Nullable
from bokeh.models import Div, Plot, Title


class GridDescription(Div):
    """PHASE_5_6 group C: the texts above the native facet and group grid: title, selection and legend, by dfdraw's common
    rule (specification v0.8, sections 2 to 4). The fonts, lines and rows are calculated in the browser, because the
    width is known only there, and again when the width or the height of the cells changes."""
    __implementation__ = "GridDescription.ts"

    texts = List(Any, help="title and selection: role, text, fontsize, min_fontsize (pt), max_rows, max_chars")
    legends = List(Any, help="the legends: title, title_fontsize, fontsize, min_fontsize (pt), max_rows, ncol, and entries "
                             "with label, color, marker (or None), angle, dash")
    to_legend = Float(default=6, help="the gap between the title and the legend in pt")
    min_plot_fraction = Float(default=0.55, help="the smallest share of the plots in the height of the grid; 0: off")
    rows = List(Instance(Plot), help="one cell of each row of the grid, for the height of the plots")
    rest = Float(default=0, help="the height in px of what stands below the cells (the X label)")
    headings = List(Instance(Title), help="the headings of the cells: they become smaller with the texts")
    heading_px = Float(default=13, help="the normal font of the headings in px")
    heading_min = Float(default=8, help="the smallest font of the headings in px; a smaller heading_px stays")
    marker_size = Float(default=8, help="the size of the cells' markers in px")
    plot = Nullable(Float, default=None, help="the height in px from the top of the highest plot to the bottom of the "
                                              "lowest one, when the page sets it (FitGrid); None: from the cells")
