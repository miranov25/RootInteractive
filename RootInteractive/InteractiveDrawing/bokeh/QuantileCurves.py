from bokeh.core.properties import Any, Bool, Instance, List
from bokeh.models import Annotation

from RootInteractive.InteractiveDrawing.bokeh.GridQuantiles import GridQuantiles


class QuantileCurves(Annotation):
    """PHASE_5_7: the quantiles of all curves in one plot of a grid, under the curves; see GridQuantiles."""
    __implementation__ = "QuantileCurves.ts"

    quantiles = Instance(GridQuantiles)
    curves = List(Any, help="{renderer: the curve, source: its rows, x: the column of X, group, curve}")
    first = Bool(default=False, help="the first plot: it says when quantiles are counted")
