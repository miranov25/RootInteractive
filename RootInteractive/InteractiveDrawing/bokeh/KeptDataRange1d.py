from bokeh.core.properties import Any, Bool, List
from bokeh.models import DataRange1d


class KeptDataRange1d(DataRange1d):
    """Bokeh's automatic range that keeps its last numbers while nothing is drawn: a cut, or a curve without rows, leaves the
    axis as it was, instead of an axis without numbers (PHASE_5_6 delivery 2, review of Claude20.RI). Before anything was
    drawn, as in a tab that was never opened, the axis goes from 0 to 1."""

    __implementation__ = "KeptDataRange1d.ts"

    counts = Bool(default=False, help="a histogram: a bin without rows is no point")
    keep = Bool(default=True, help="False (ordinary figures): as Bokeh's range after the first drawing")
    from_zero = Bool(default=False, help="the axis begins at 0 if nothing is below it")
    also = List(Any, help="other models whose numbers the range must contain: each has extent()")
