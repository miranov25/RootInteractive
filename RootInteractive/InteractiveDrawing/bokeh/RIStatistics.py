from bokeh.core.properties import Bool, Enum, Int, List, String
from bokeh.model import Model


class RIStatistics(Model):
    """PHASE_5_4 stage 3 (proposal v0.4, section 8): how many rows each control and each table keeps, read from each
    table's intersection of filters; written on the controls' title rows, on one line per table and in the selection
    table. The lists per control (control_names, control_tables, filters, popups, texts, table_rows) have one entry
    per control; the lists per table (table_names, intersections, table_lines, all_rows) one entry per table.

    The models read and written are given by their ids ("" for none), not as references: a reference would make the
    whole page reachable from any element that shows a number (Bokeh's `select` on a part of the layout would return
    the controls of every other part)."""
    __implementation__ = "RIStatistics.ts"

    table_names = List(String, help="the name of each table ('main' for the main table)")
    intersections = List(String, help="the id of each table's intersection of its controls' filters")
    table_lines = List(String, help="the id of each table's line 'name: selected / all selected', or ''")
    all_rows = List(Int, help="each table's row 'all controls' in the selection table, -1 when none")
    control_names = List(String, help="each control's name")
    control_tables = List(Int, help="each control's table (an index into table_names)")
    filters = List(String, help="the id of each control's filter")
    popups = List(String, help="the id of each control's popup button (its label is the state), or ''")
    texts = List(String, help="the id of each control's title-row numbers, or ''")
    table_rows = List(Int, help="each control's row in the selection table, -1 when none")
    table_source = String("", help="the id of the selection table's data, or ''")
    only_here = Bool(False, help="compute 'only here' (needed only by a selection table)")
    check_mode = Enum("basic", "off", "full", help="the self-consistency checks (stage 4): 'basic' (default) reuses what "
                      "is computed anyway, 'full' counts everything again (debugging, tests), 'off' checks nothing")
    extra_lines = List(String, help="PHASE_5_4 iteration 2c: the ids of more views of the table lines, one in every other "
                       "tab that holds a control of the line's table")
    extra_line_tables = List(Int, help="the table of each extra line view (an index into table_names)")
