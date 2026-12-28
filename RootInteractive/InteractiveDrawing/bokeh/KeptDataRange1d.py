from bokeh.models import DataRange1d


class KeptDataRange1d(DataRange1d):
    """Bokeh's automatic range that keeps its last numbers while nothing is drawn: a cut, or a curve without rows, leaves the
    axis as it was, instead of an axis without numbers (PHASE_5_6 delivery 2, review of Claude20.RI)."""

    __implementation__ = "KeptDataRange1d.ts"
