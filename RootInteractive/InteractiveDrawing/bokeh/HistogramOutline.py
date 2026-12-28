from bokeh.core.properties import Bool, Instance, List, String
from bokeh.model import Model
from bokeh.models import ColumnarDataSource


class HistogramOutline(ColumnarDataSource):
    """PHASE_5_6 delivery 2: the points of a histogram's line, as matplotlib's histtype "step": from the base up to the height
    of the first bin, along its top, down or up to the next bin, and at the end back to the base."""

    __implementation__ = "HistogramOutline.ts"

    source = Instance(Model, help="the bins of one curve, one row per bin")
    left = String(help="the column of the bins' lower edges")
    right = String(help="the column of the bins' upper edges")
    height = String(help="the column of the heights")
    bars = Bool(default=False, help="each bin a bar of its own (histtype bar)")
    log = Bool(default=False, help="a logarithmic axis, which has no 0: the base is half of the smallest height above 0")
    # declared for Bokeh's check of column names
    column_names = List(String, default=["x", "y", "base"])
