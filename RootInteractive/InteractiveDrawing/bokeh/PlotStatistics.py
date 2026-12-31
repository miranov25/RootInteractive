"""PHASE_5_7: the statistics box of the plots of a grid (proposal v0.3 of Claude20.RI, chapter 6; official review summary, chapter 3).

In plain words. The box is a small frame in a plot with the number of rows, the mean and the spread. The rules are dfdraw's:
- the numbers come from the rows, not from the bins: the selected rows of the plot with a valid X and Y, also those outside the drawn
  range; all groups together. The spread is divided by n, as in dfdraw (np.std);
- weights are not used, and then the box says "without weights". A row with weight 0 does not count;
- several Y, selections or weights: each has its own numbers under its own name; they are never added;
- the minimum of entries has no effect.
On the page the numbers follow the cuts and the groups that are shown.
Nothing is calculated while the box is hidden, or while the tab of the plot is closed: the numbers are made when the plot is painted."""
from bokeh.core.properties import Any, Bool, Int, List, String
from bokeh.model import Model


class PlotStatistics(Model):
    """The numbers of all plots of one grid."""
    __implementation__ = "PlotStatistics.ts"

    curves = List(Any, help="{profile, x: the axis of X, weight: its column, or None for that of the profile, name, renderers: one per group}")
    facets = List(Int, help="the axes of the facets: the rows, then the columns")
    groups = List(Int, help="the axes of the groups")
    fields = List(String, default=["n", "mean", "std"], help="which numbers: dfdraw's names (styleSettings.STATS_FIELDS); mean of a profile is that of Y")
    show = Bool(default=False)
    watched = Bool(default=True, help="whether the tab of the plots is open; the tabs set it (LazyTabs)")
