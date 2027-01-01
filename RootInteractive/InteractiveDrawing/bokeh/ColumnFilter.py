from RootInteractive.InteractiveDrawing.bokeh.RIFilter import RIFilter
from bokeh.core.properties import Bool, Float, Instance, Nullable, String
from bokeh.models.sources import ColumnarDataSource

class ColumnFilter(RIFilter):
    __implementation__ = "ColumnFilter.ts"

    source = Instance(ColumnarDataSource, help="Column data source to select from")
    field = String(help="The field to check")
    # PHASE_5_2 stage 1: one line per weight series. With a value, a row passes when its field, as text, equals it.
    value = Nullable(String, default=None, help="If set, a row passes when str(field) == value; else when field is true")
    # PHASE_5_4 stage 2 (proposal v0.4, 7.3): the text query's "¬": the rows where the condition is false
    outside = Bool(default=False, help="Keep the rows that do not pass instead")
    # PHASE_5_7: the minimum of entries that the page's tab "Statistics" changes
    count_field = Nullable(String, default=None, help="With minimum above 0: a row passes only when this column has at least minimum")
    minimum = Float(default=0)
