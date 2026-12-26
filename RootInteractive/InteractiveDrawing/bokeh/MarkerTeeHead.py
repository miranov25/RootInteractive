from bokeh.core.properties import Float
from bokeh.models import TeeHead


class MarkerTeeHead(TeeHead):
    """PHASE_5_6 delivery 2 v0.2: the cap of an error bar at a marker. Where the bar ends inside the marker, the cap is not
    drawn: it would stick out at the marker's corners, and a circle would look like a square."""
    __implementation__ = "MarkerTeeHead.ts"

    marker_size = Float(default=0, help="the size of the marker in px")
