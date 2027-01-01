from bokeh.core.properties import Any, Float, List, Nullable
from bokeh.models import GridBox


class FitGrid(GridBox):
    """PHASE_5_6 group C, the page layout: a facet grid whose plots all get their height at once, from the one CSS
    variable --ri-plot in its row heights. The model PageFit sets it from the height of the window."""
    __implementation__ = "FitGrid.ts"

    description = Any(default=None, help="the GridDescription above the cells, or None")
    borders = List(List(Float), help="for each row of cells the room above and below its plots in px")
    texts_height = Float(default=0, help="the height in px of the other texts of the grid (X label, title, footer)")
    row_space = Float(default=0, help="the distance of two rows as a part of a plot's height (subplot_spacing)")
    margin_top = Nullable(Float, default=None, help="the plots end at this part of the grid's height (figure_margins)")
    margin_bottom = Nullable(Float, default=None, help="the plots begin at this part of the grid's height")
    plot_height = Nullable(Float, default=None, help="the height of a plot before the page has calculated it")
    max_plot_height = Nullable(Float, default=None, help="the largest height of a plot, when the grid was given one")
    inside = Any(default=None, help="the legends inside the cells: legends, rows, ncol, labels, title, title_fontsize, "
                                    "fontsize, min_fontsize (pt), max_height_fraction, and above, the legends above the "
                                    "cells where they do not fit")
    look = Any(default=None, help="PHASE_5_7: the texts that become smaller with the plots: their fonts in pt (x, y, heading, label, "
                                  "own_label, row_font), the smallest ones, for each row whether it has a heading, X numbers and axis "
                                  "titles (rows), the cells, and the texts of the headings and of the common axis names")
    columns = Any(default=None, help="the columns of cells: n, the px left of the first plot, right of the last one and "
                                     "between two plots, and the spacing and margins that were asked for")
