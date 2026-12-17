from RootInteractive.InteractiveDrawing.bokeh.RIFilter import RIFilter
from bokeh.core.properties import Bool, Dict, Enum, Instance, Int, List, Nullable, String
from bokeh.models.sources import ColumnarDataSource

class MultiSelectFilter(RIFilter):
    __implementation__ = "MultiSelectFilter.ts"

    source = Instance(ColumnarDataSource, help="Column data source to select from")
    selected = List(String, help="Selected values")
    mapping = Dict(String, Int, help="Dictionary converting labels to values to use")
    mask = Int(default=-1, help="AND mask to apply before using multiselect")
    field = String(help="The field to check")
    how = String(default="any", help="The operation to use for bitmask - supportedo ptions so far are any and all")
    # PHASE_5_4 stage 2 (proposal v0.4, 7.2, 7.3): the popup's states, as for the range filter
    missing = Enum("include", "reject", "only", default="include",
                   help="Rows with a missing value (code missing_code): kept, removed, or kept alone")
    outside = Bool(default=False, help="Keep the rows that are not selected instead (missing rows follow `missing`)")
    missing_code = Nullable(Int, default=None,
                            help="The code of a missing value in the field (None: no row is missing, raw bit masks)")
