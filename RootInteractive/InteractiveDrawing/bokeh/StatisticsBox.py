from bokeh.core.properties import Float, Instance, Int, String
from bokeh.models import Annotation

from RootInteractive.InteractiveDrawing.bokeh.PlotStatistics import PlotStatistics


class StatisticsBox(Annotation):
    """PHASE_5_7: the frame with the statistics in one plot; PlotStatistics holds the numbers of all plots of the grid."""
    __implementation__ = "StatisticsBox.ts"

    statistics = Instance(PlotStatistics, help="the numbers of the grid. (Not Any: Bokeh puts only models of an Instance into the page)")
    cell = Int(help="the number of the plot: row * columns + column")
    position = String(default="upper right")
    fontsize = Float(default=10, help="in pt; smaller in plots lower than 200 px, as the numbers of the axes")
    smallest = Float(default=7, help="the smallest font in pt")
    alpha = Float(default=.8)
