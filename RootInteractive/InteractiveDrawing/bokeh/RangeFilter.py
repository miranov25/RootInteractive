from RootInteractive.InteractiveDrawing.bokeh.RIFilter import RIFilter
from bokeh.core.properties import Instance, String, Tuple, Float, Enum, Bool, List, Int
from bokeh.model import Model
from bokeh.models.sources import ColumnarDataSource

class RangeFilter(RIFilter):
    __implementation__ = "RangeFilter.ts"

    source = Instance(ColumnarDataSource, help="Column data source to select from")
    field = String(help="The field to check") # May change it to a formula instead
    range = Tuple(Float(), Float(), help="The range to use - default options are [-Infinity, Infinity]")
    missing = Enum("include", "reject", "only", default="include",
                   help="Rows whose value is not a finite number (NaN, +inf, -inf): kept, removed, or kept alone")
    outside = Bool(False, help="Keep the finite values outside the range instead of inside")
    limits_from_data = Bool(False, help="A column computed in the browser: take the finite limits at the first load")
    display = List(Instance(Model), default=[], help="The widgets that show the limits (with limits_from_data)")
    display_kind = String("", help="'range', 'slider' or 'spinner' (with limits_from_data)")
    bins = Int(30, help="The number of slider positions (with limits_from_data)")
    limits_type = Enum("auto", "minmax", "unique", default="auto",
                       help="The automatic type of the limits taken in the browser (with limits_from_data)")
    single = Bool(False, help="The column holds 32-bit numbers: the limits are rounded to 32 bits, too")
    degenerate = Bool(False, help="The column has no two distinct finite values (or too wide a span): the editors "
                                  "cannot be moved; set by Python, and by the browser with limits_from_data")
