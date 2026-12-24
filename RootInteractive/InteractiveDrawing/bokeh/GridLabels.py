from bokeh.core.properties import Bool, Float, Instance, Nullable
from bokeh.models import LabelingPolicy, Plot


class GridLabels(LabelingPolicy):
    """PHASE_5_6 group C, the page layout: the numbers of an axis that are written. A number that would touch the one
    before it, or reach beyond its own cell, is left out; the ticks and the grid lines stay."""
    __implementation__ = "GridLabels.ts"

    plot = Nullable(Instance(Plot), default=None, help="the cell; None: numbers are left out only where they touch")
    vertical = Bool(default=False, help="whether the axis is a Y axis")
    min_distance = Float(default=3, help="the smallest distance between two numbers in px")
