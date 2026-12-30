import ast
import json
import numpy as np

from RootInteractive.InteractiveDrawing.bokeh.CustomJSNAryFunction import CustomJSNAryFunction
from bokeh.models.callbacks import CustomJS

JAVASCRIPT_GLOBALS = {
    "sin": "Math.sin",
    "cos": "Math.cos",
    "arcsin": "Math.asin",
    "arccos": "Math.acos",
    "arctan": "Math.atan",
    "exp": "Math.exp",
    "log": "Math.log",
    "log2": "Math.log2",
    "log10": "Math.log10",
    "sqrt": "Math.sqrt",
    "abs": "Math.abs",
    "sinh": "Math.sinh",
    "cosh": "Math.cosh",
    "arctan2": "Math.atan2",
    "arccosh": "Math.acosh",
    "arcsinh": "Math.asinh",
    "arctanh": "Math.atanh",
    "parseInt": "parseInt",
}

JAVASCRIPT_N_ARGS = {
    "sin": 1,
    "cos": 1,
    "arcsin": 1,
    "arccos": 1,
    "arctan": 1,
    "exp": 1,
    "log": 1,
    "log2": 1,
    "log10": 1,
    "sqrt": 1,
    "abs": 1,
    "sinh": 1,
    "cosh": 1,
    "arctan2": 2,
    "arccosh": 1,
    "arcsinh": 1,
    "arctanh": 1,
    "parseInt": 1
}

math_functions = {
    "sin": np.sin,
    "cos": np.cos,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "exp": np.exp,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.absolute,
    "sinh": np.sinh,
    "cosh": np.cosh,                 # PHASE_5 Batch 3 (A-D9): was np.sinh
    "arctan2": np.arctan2,
    "arccosh": np.arccosh,
    "arcsinh": np.arcsinh,
    "arctanh": np.arctanh
}

resize_out_boilerplate = """
"use strict";
const len = data_source.get_length();
if($output == null || $output.length !== len){
    $output = new Array(len).fill(0, len);
}
"""

def evaluateRows(code, data, names=None):
    """The value of an expression for all rows of a table in Python. PHASE_5_6 delivery 2 v0.2: whole numbers of less than
    64 bits are calculated with 64 bits where their own size gives a wrong result (nCl - nShared of 8 bits: 10 - 30 was
    236). A right result keeps its type, so an old page gets the same numbers in the same size.
    code: compiled; data: {column: values}; names: the globals (default: Python's own)."""
    values = {**data, **math_functions}
    names = {} if names is None else names
    small = {}
    for c in code.co_names:
        v = data[c] if c in data and c not in math_functions else None
        if isinstance(getattr(v, "dtype", None), np.dtype) and v.dtype.kind in "iu" and (       # an array or a pandas column
                v.dtype.itemsize < 8 or v.dtype.kind == "u" and (v.size == 0 or v.max() <= np.iinfo(np.int64).max)):
            small[c] = v.astype(np.int64)
    if not small:
        return eval(code, names, values)
    wide = eval(code, names, {**values, **small})
    try:
        today = eval(code, names, values)
    except OverflowError:                    # numpy 2 refuses a number that the small type cannot hold
        today = None
    if isinstance(getattr(today, "dtype", None), np.dtype) and np.shape(today) == np.shape(wide):
        if today.dtype.kind not in "biuf" or wide.dtype.kind not in "biuf":
            return today
        if "f" in today.dtype.kind + wide.dtype.kind:
            # equal within the rounding of single precision, where it is used; half precision (sqrt of 8 bits) is not kept
            single = np.float32 if np.float32 in (today.dtype, wide.dtype) else np.float64
            same = np.allclose(today, wide, rtol=4 * np.finfo(single).eps, atol=0, equal_nan=True)
        else:
            same = np.array_equal(today, wide)
        if same:
            return today
    if getattr(wide, "size", 0) and wide.dtype.kind == "i":                          # as few bytes as the numbers need
        return wide.astype(np.result_type(np.min_scalar_type(wide.min()), np.min_scalar_type(wide.max())))
    return wide


# PHASE_5_6 delivery 2 v0.2: "%" and "//" with Python's rules, written as numpy calculates them (npy_divmod). JavaScript's
# own "%" has the sign of the first number (-3 % 2 is -1), and (a / b) | 0 cuts towards 0 and holds only 32 bits
JAVASCRIPT_REMAINDER = "($l, $r) => {const $m = $l % $r; return $m !== 0 && ($m < 0) !== ($r < 0) ? $m + $r : $m}"
JAVASCRIPT_FLOOR_DIVIDE = ("($l, $r) => {const $m = $l % $r; if ($r == 0) return $l / $r; "
                           "const $d = ($l - $m) / $r - ($m !== 0 && ($m < 0) !== ($r < 0) ? 1 : 0), $f = Math.floor($d); "
                           "return $d - $f > 0.5 ? $f + 1 : $f}")

# PHASE_5_6 delivery 2, review of GPT43.RI: bits of whole numbers. JavaScript's own operators know 32 bits with a sign:
# x & 2147483648 is negative, and 1 << 40 is 256. These give Python's result for whole numbers up to 2^53, negative ones
# too: the lower 32 bits and the rest are calculated one after the other. A missing value counts as 0, as before.
JAVASCRIPT_BITS = ("($l, $r) => {{if (($l | 0) === $l && ($r | 0) === $r) return $l {0} $r; "
                   "const $a = Math.trunc($l) || 0, $b = Math.trunc($r) || 0, $h = 4294967296; "
                   "return (Math.floor($a / $h) {0} Math.floor($b / $h)) * $h + (($a {0} $b) >>> 0)}}")
JAVASCRIPT_SHIFT = {"<<": "($l, $r) => (Math.trunc($l) || 0) * 2 ** $r", ">>": "($l, $r) => Math.floor((Math.trunc($l) || 0) / 2 ** $r)"}


def _fewBits(node, part):
    """Whether JavaScript's own operators are right for this part: true or false, 8 or 16 bits, or a small constant."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int) and abs(node.value) < 2 ** 31
    return bool(part.get("is_boolean")) or part.get("size") == "small"


# PHASE_5_6 delivery 2 v0.3: comparisons with 32-bit numbers. numpy calculates a 32-bit column with a number, or with whole
# numbers of 8 or 16 bits, in 32 bits: r > 0.3 rounds 0.3 to 32 bits, too. JavaScript knows only 64 bits, in which the
# column's 0.3 is 0.300000012, more than 0.3. So each part of an expression carries its "size":
# - "single": numpy's result has 32 bits; "single" then holds the JavaScript that rounds as numpy does;
# - "small": whole numbers of 8 or 16 bits, or true and false; "number": one number (a constant, a slider);
# - none: everything else, calculated with 64 bits.
# Only comparisons use the rounded form. The values that an expression gives keep their 64 bits, as before.
def sizeOfColumn(dtype):
    """The size of a table's column."""
    if not isinstance(dtype, np.dtype):
        return None
    if dtype.kind == "f" and dtype.itemsize <= 4:
        return "single"
    return "small" if dtype.kind == "b" or (dtype.kind in "iu" and dtype.itemsize <= 2) else None


def sizeTogether(a, b):
    """The size of the result of two parts, by numpy's rule."""
    sizes = {a.get("size"), b.get("size")}
    if None in sizes:
        return None
    if "single" in sizes:
        return "single"
    if sizes == {"small", "number"}:                         # q + 1 stays small, q * 0.1 has 64 bits
        number = a if a["size"] == "number" else b
        return "small" if isinstance(number.get("value"), int) else None
    return "small" if "small" in sizes else "number"


def asSingle(part):
    """The JavaScript of a part as numpy uses it together with 32-bit numbers."""
    if part["size"] == "single":
        return part["single"]
    return f"Math.fround({part['implementation']})" if part["size"] == "number" else part["implementation"]


def withSize(result, size, single=None):
    """The part with its size; `single`: its JavaScript before the rounding to 32 bits."""
    if size is not None:
        result["size"] = size
    if size == "single":
        result["single"] = f"Math.fround({single})"
    return result


class ColumnEvaluator:
    # This class walks the Python abstract syntax tree of the expressions to detect its dependencies
    def __init__(self, context, cdsDict, paramDict, funcDict, code, aliasDict, firstGeneratedID=0):
        self.cdsDict = cdsDict
        self.paramDict = paramDict
        self.funcDict = funcDict
        self.context = context
        self.dependencies = set()
        self.dependencies_table = {}
        self.paramDependencies = set()
        self.aliasDependencies = {}
        self.firstGeneratedID = firstGeneratedID
        self.code = code
        self.isSource = True 
        self.aliasDict = aliasDict
        self.isAuto = False
        self.locals = []
        self.helper_idx = 0

    def visit(self, node):
        if isinstance(node, ast.Attribute):
            return self.visit_Attribute(node)
        elif isinstance(node, ast.Call):
            return self.visit_Call(node)
        elif isinstance(node, ast.Name):
            return self.visit_Name(node)
        elif isinstance(node, ast.Num) or isinstance(node, ast.Constant):
            return self.visit_Num(node)
        elif isinstance(node, ast.BinOp):
            return self.visit_BinOp(node)
        elif isinstance(node, ast.UnaryOp):
            return self.visit_UnaryOp(node)
        elif isinstance(node, ast.Compare):
            return self.visit_Compare(node)
        elif isinstance(node, ast.BoolOp):
            return self.visit_BoolOp(node)
        elif isinstance(node, ast.IfExp):
            return self.visit_IfExp(node)
        elif isinstance(node, ast.Subscript):
            return self.visit_Subscript(node)
        elif isinstance(node, ast.Lambda):
            return self.visit_Lambda(node)
        else:
            return self.eval_fallback(node)

    def visit_Call(self, node: ast.Call):
        left = self.visit(node.func)
        if left["type"] == "parameter":
            # TODO: Make a parameter unswitcher - should help improve performance - but same can also apply to other scalars?
            pass
        args = []
        implementation = left['implementation'] + '('
        for iArg in node.args:
            args.append(self.visit(iArg))
        implementation += ", ".join([i["implementation"] for i in args])
        implementation += ')'
        result = {
            "implementation": implementation,
            "type": "javascript",
            "name": self.code,
            "is_customjs_func": left.get("is_customjs", False)
        }
        sizes = {i.get("size") for i in args}
        if isinstance(node.func, ast.Name) and left["implementation"] == JAVASCRIPT_GLOBALS.get(node.func.id) \
                and node.func.id in math_functions and "single" in sizes and sizes <= {"single", "number"}:
            withSize(result, "single", f"{left['implementation']}({', '.join(asSingle(i) for i in args)})")
        return result

    def visit_Num(self, node: ast.Constant):
        if isinstance(node.value, bool):
            return {
            "name": str(node.n),
            "implementation": "true" if node.n else "false",
            "type": "constant",
            "value": node.n,
            "is_boolean": True,
            "size": "small"
            }
        # Kept for compatibility with old Python
        return {
            "name": str(node.n),
            # PHASE_5_6 delivery 2 v0.2: a text with its quotes; before, det == 'TPC' read a variable TPC
            "implementation": json.dumps(node.value) if isinstance(node.value, str) else str(node.n),
            "type": "constant",
            "value": node.n,
            "is_text": isinstance(node.value, str),
            "size": "number" if isinstance(node.value, (int, float)) else None
        }
    
    def visit_Subscript(self, node: ast.Subscript):
        value = self.visit(node.value)
        sliceValue = self.visit(node.slice)
        if value["type"] == "parameter":
            self.isSource = False
            param_name = value["name"]
            index = sliceValue["value"]
            self.paramDependencies.add(param_name)
            return {
                "name": self.code,
                "implementation": f"{param_name}[{index}]",
                "type": "parameter_element",
                "size": "number",
                "table": sliceValue.get("table", None)
            }
        self.isSource = False
        slice_index = sliceValue["implementation"]
        implementation = f"{value['implementation'].replace('{index_suffix}', '')}[{slice_index}]"
        return withSize({
            "name": self.code,
            "implementation": implementation,
            "type": "javascript",
            "table": sliceValue.get("table", None)
            }, value.get("size"), implementation)

    def visit_Attribute(self, node: ast.Attribute):
        value_n = self.visit_Name(node.value, before_a_dot=True) if isinstance(node.value, ast.Name) else self.visit(node.value)
        if value_n.get("type", None) != "table":
            raise NotImplementedError("Attribute access is only supported on data sources and joins")
        value = value_n["attrChain"][0]
        if value == "self":
            value = self.context
        else:
            if value not in self.cdsDict:
                raise KeyError("Data source not found: " + node.value.id)
        if self.cdsDict[value]["type"] == "join":
            if node.attr in [self.cdsDict[value]["left"], self.cdsDict[value]["right"]]:
                return {
                    "name": value,
                    "implementation": value,
                    "type": "table",
                    "attrChain": value_n["attrChain"] + [node.attr]
                }
        if value != self.context:
            tmp_name = f"$tmp_{self.helper_idx}"
            self.dependencies_table[(value, node.attr)] = tmp_name
            self.helper_idx += 1
            if self.cdsDict[self.context]["type"] == "join" and value in [self.cdsDict[self.context]["left"], self.cdsDict[self.context]["right"]]:
                value = self.context
        else:
            tmp_name = node.attr
        if value in self.aliasDict and node.attr in self.aliasDict[value]:
            # We have an alias in aliasDict
            self.isSource = False
            if "expr" in self.aliasDict[value][node.attr]:
                self.dependencies.add((value, self.aliasDict[value][node.attr]["expr"]))
                return {
                    "name": node.attr,
                    "implementation": tmp_name,
                    "type": "alias",
                    "table": value
                }
            elif self.aliasDict[value][node.attr].get("fields", None) is not None:
                if isinstance(self.aliasDict[value][node.attr]["fields"], list):
                    for i in self.aliasDict[value][node.attr]["fields"]:
                        self.dependencies.add((value, i))
                elif isinstance(self.aliasDict[value][node.attr]["fields"], dict):
                    for i in self.aliasDict[value][node.attr]["fields"].values():
                        if isinstance(i, list):
                            for j in i:
                                self.dependencies.add((value, j))
                        else:
                            self.dependencies.add((value, i))
            # PHASE_5 Batch 3 (A-D4, A-D3): the columns the alias's expression reads in other tables, and the options of
            # its column selectors, recorded when the alias was compiled (bokehTools.py) - so they are sent to the page
            for i in getattr(self.aliasDict[value][node.attr].get("transform", None), "_ri_dependencies", ()):
                self.dependencies.add(tuple(i))
            if value == self.context:
                self.aliasDependencies[node.attr] = tmp_name
            else:
                # PHASE_5 Batch 3 (A-D5): an alias of another table is read from that table ($tmp_n, make_vfunc), not as a
                # column of this one
                self.dependencies.add((value, node.attr))
            return withSize({
                "name": node.attr,
                "implementation": tmp_name + "{index_suffix}",    # PHASE_5 Batch 3 (A-D1): the row's value, not the column
                "type": "alias",
                "table": value
            }, getattr(self.aliasDict[value][node.attr].get("transform", None), "_ri_size", None), tmp_name + "{index_suffix}")
        if self.cdsDict[value]["type"] == "join":
            if value != self.context:
                tmp_name = f"$tmp_{self.helper_idx}"
                self.dependencies_table[(value, node.attr)] = tmp_name
                self.helper_idx += 1
            else:
                tmp_name = node.attr
            # In this case, we can have chained attributes
            self.isSource = False
            cds = self.cdsDict[value]
            attrChain = value_n["attrChain"]
            # Joins always depend on the join key
            for i in cds["left_on"]:
                self.dependencies.add((cds["left"], i))
            for i in cds["right_on"]:
                self.dependencies.add((cds["right"], i))
            cds_used = 0
            if attrChain[0] == self.context:
                cds_used = 1
            if cds_used < len(attrChain) and attrChain[cds_used] in [cds["left"], cds["right"]]:
                self.dependencies.add((attrChain[cds_used], node.attr))
            else:
                # PHASE_5 Batch 4 (B1): a column read through the join without naming its side also depends on the
                # table that holds it, so that the column is sent to the page. Before, it arrived only if a figure or
                # a widget of its own table used it; without that the join was empty or refused.
                side = joinSideOfColumn(self.cdsDict, self.aliasDict, cds, node.attr)
                if side is not NO_TABLE:
                    self.dependencies.add((side, node.attr))
            if attrChain[0] == "self":
                attrChainStr = '.'.join(attrChain[1:] + [node.attr])
            else:
                attrChainStr = '.'.join(attrChain + [node.attr])
            if attrChainStr not in self.aliasDependencies:
                self.aliasDependencies[attrChainStr] = "$parameter_" + str(self.helper_idx)
                self.helper_idx += 1
            implementation = self.aliasDependencies[attrChainStr]+"{index_suffix}"
            return withSize({
                "name": node.attr,
                "implementation": implementation,
                "type": "column",
                "table": value
            }, self.sizeOfJoined(cds, attrChain, node.attr), implementation)
        if value in self.cdsDict and self.cdsDict[value]["type"] == "stack":
            self.isSource = False
            if node.attr != "$source_index":
                for i in self.cdsDict[value]["sources_all"]:
                    self.dependencies.add((i, node.attr))
        if self.cdsDict[value]["type"] in ["histogram", "histo2d", "histoNd"]:
            return self.visit_Name_histogram(node.attr, value)
        if self.cdsDict[value]["type"] == "projection":
            self.isSource = False
            projection = self.cdsDict[value]
            self.dependencies.add((projection["source"], "bin_count"))
        if "data" in self.cdsDict[value] and node.attr not in self.cdsDict[value]["data"]:
            raise KeyError("Column " + node.attr + " not found in data source " + str(self.cdsDict[value]["name"]))
            #return {
            #    "error": KeyError,
            #    "msg": "Column " + id + " not found in data source " + self.cdsDict[value]["name"]
            #}   
        if value == self.context:        
            self.aliasDependencies[node.attr] = tmp_name
        else:
            self.dependencies.add((value, node.attr))
        try:
            dtype = self.cdsDict[value]["data"][node.attr].dtype if "data" in self.cdsDict[value] else None
        except AttributeError:
            dtype = None
        kind = getattr(dtype, "kind", "")
        return withSize({
            "name": node.attr,
            "implementation": tmp_name+"{index_suffix}",
            "type": "column",
            "is_boolean": kind == "b",
            "is_text": kind in ("O", "U", "S"),
            "table": value
        }, sizeOfColumn(dtype), tmp_name+"{index_suffix}")

    def sizeOfJoined(self, join, chain, column):
        """The size of a column read through a join: that of the table which holds it (None: an alias, or not known)."""
        side = next((t for t in reversed(chain) if t in (join["left"], join["right"])), None)
        for table in (side,) if side is not None else (join["left"], join["right"]):
            held = self.cdsDict.get(table) or {}
            if held.get("type") == "join":
                found = self.sizeOfJoined(held, [], column)
                if found is not None:
                    return found
            elif column in self.aliasDict.get(table, {}):
                return None
            elif "data" in held and column in held["data"]:
                return sizeOfColumn(getattr(held["data"][column], "dtype", None))
        return None

    def _is_own_column(self, name):
        """The table in use has a column (or an alias) of this name."""
        table = self.cdsDict.get(self.context) or {}
        return name in (table["data"] if table.get("type") == "source" and "data" in table else ()) or name in (self.aliasDict or {}).get(self.context, {})

    def visit_Name(self, node: ast.Name, before_a_dot=False):
        # There are two cases, either we are selecting the namespace or the column from the current one
        # PHASE_5_6 (registered as P9 and P15): only the name before a dot, as in `ev.z`, must be a table. A bare name that is both
        # a table and a column of the table in use is the column; before, the column was not sent and the page stayed empty
        if node.id == "auto":
            self.isSource = False
            self.isAuto = True
            return {
                "name": node.id,
                "implementation": node.id,
                "type": "auto",
                "table": self.context
            }
        if self.locals and node.id in self.locals[-1]:
            return {
                "name": node.id,
                "implementation": node.id,
                "type": "auto"
            }            
        if node.id in JAVASCRIPT_GLOBALS:
            return {
                "name": node.id,
                "implementation": JAVASCRIPT_GLOBALS[node.id],
                "n_args": JAVASCRIPT_N_ARGS[node.id],
                "type": "js_lambda"
            }
        if node.id in self.funcDict:
            self.isSource = False
            return {
                "name": node.id,
                "implementation": node.id,
                "n_args": len(self.funcDict[node.id].parameters),
                "type": "js_lambda",
                "is_customjs": True
            }
        if node.id in self.paramDict:
            self.isSource = False
            if "options" in self.paramDict[node.id]:
                for iOption in self.paramDict[node.id]["options"]:
                    self.dependencies.add((self.context, iOption))
            self.paramDependencies.add(node.id)
            # Detect if parameter is a lambda here? 
            return {
                "name": node.id,
                "implementation": node.id if "options" not in self.paramDict[node.id] else node.id+"{index_suffix}",
                "type": "paramTensor" if isinstance(self.paramDict[node.id]["value"], list) else "parameter",
                "size": "number" if "options" not in self.paramDict[node.id] and isinstance(
                    self.paramDict[node.id]["value"], (int, float, np.number)) else None
            }
        column = not before_a_dot and node.id != "self" and self._is_own_column(node.id)
        if node.id in [self.context, "self"] and not column:
            return {
                "name": node.id,
                "type": "table",
                "attrChain": [node.id]
            }
        if node.id in self.cdsDict and not column:
                return {
                    "name": node.id,
                    "type": "table",
                    "attrChain": [node.id]
                }
        if self.cdsDict[self.context]["type"] == "join":
            if node.id in [self.cdsDict[self.context]["left"], self.cdsDict[self.context]["right"]]:
                return {
                    "name": node.id,
                    "type": "table",
                    "attrChain": [node.id]
                }
        attrNode = ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr=node.id)
        return self.visit_Attribute(attrNode)
    
    def visit_Name_histogram(self, id: str, context: str):
        self.isSource = False
        histogram = self.cdsDict[context]
        histoSource = histogram.get("source", None)
        for i in histogram["variables"]:
            self.dependencies.add((histoSource, i))
        if "weights" in histogram:
            self.dependencies.add((histoSource, histogram["weights"]))
        if "histograms" in histogram and id in histogram["histograms"] and histogram["histograms"][id] is not None and "weights" in histogram["histograms"][id]:
            self.dependencies.add((histoSource, histogram["histograms"][id]["weights"]))
        isOK = (id == "bin_count")
        if self.cdsDict[context]["type"] == "histogram":
            if id in ["bin_bottom", "bin_center", "bin_top"]:
                isOK = True
        else:
            if id in ["bin_bottom_{}".format(i) for i in range(len(histogram["variables"]))]:
                isOK = True
            if id in ["bin_center_{}".format(i) for i in range(len(histogram["variables"]))]:
                isOK = True
            if id in ["bin_top_{}".format(i) for i in range(len(histogram["variables"]))]:
                isOK = True         
        if "histograms" in histogram and id in histogram["histograms"]:
            isOK = True
        if not isOK:
            raise KeyError("Column " + id + " not found in histogram " + histogram["name"])
        self.aliasDependencies[id] = id
        return {
            "name": id,
            "implementation": id+"{index_suffix}",
            "type": "column",
            "is_boolean": False,
            "table": context
        }        

    def eval_fallback(self, node):
        if "data" not in self.cdsDict[self.context]:
            raise NotImplementedError("Feature not implemented for tables on client: " + self.code + ' ' + ast.dump(node))
        if self.isSource:
            column_id = self.code
        else:
            raise NotImplementedError("Automatically generated JS functions from server derived columns are not supported")
        code = compile(ast.Expression(body=node), self.code, "eval")
        value = evaluateRows(code, self.cdsDict[self.context]["data"])
        return {
            "name": column_id,
            "value": value,
            "type": "server_derived_column",
            "size": sizeOfColumn(getattr(value, "dtype", None))
            }

    def visit_BinOp(self, node):
        op = node.op
        left = self.visit(node.left)
        right = self.visit(node.right)
        is_boolean = False
        if isinstance(op, ast.Add):
            operator_infix = " + "
        elif isinstance(op, ast.Sub):
            operator_infix = " - "
        elif isinstance(op, ast.Mult):
            # PHASE_5_6 delivery 2 v0.2: only two conditions are joined by "and"; a condition times a number is a number,
            # 0 where the condition fails. Before, it was "false" there, and a histogram counted false as a row
            is_boolean = left.get("is_boolean", False) and right.get("is_boolean", False)
            operator_infix = " && " if is_boolean else " * "
        elif isinstance(op, ast.Div) or isinstance(op, ast.FloorDiv):
            operator_infix = " / "
        elif isinstance(op, ast.Mod):
            operator_infix = " % "
        elif isinstance(op, ast.LShift):
            operator_infix = " << "
        elif isinstance(op, ast.RShift):
            operator_infix = " >> "
        elif isinstance(op, ast.BitOr):
            operator_infix = " | "
        elif isinstance(op, ast.BitXor):
            operator_infix = " ^ "
        elif isinstance(op, ast.BitAnd):
            operator_infix = " & "
        elif isinstance(op, ast.Pow):
            operator_infix = "**"
        else:
            raise NotImplementedError(f"Binary operator {ast.dump(op)} not implemented for expressions on the client")
        implementation = f"({left['implementation']}){operator_infix}({right['implementation']})"
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            function = JAVASCRIPT_FLOOR_DIVIDE if isinstance(op, ast.FloorDiv) else JAVASCRIPT_REMAINDER
            implementation = f"({function})({left['implementation']}, {right['implementation']})"
        elif isinstance(op, (ast.LShift, ast.RShift)):
            implementation = f"({JAVASCRIPT_SHIFT[operator_infix.strip()]})({left['implementation']}, {right['implementation']})"
        elif isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and not (_fewBits(node.left, left) and _fewBits(node.right, right)):
            implementation = f"({JAVASCRIPT_BITS.format(operator_infix.strip())})({left['implementation']}, {right['implementation']})"
        size, single = sizeTogether(left, right), None
        if isinstance(op, ast.LShift) or (isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)) and size == "small"
                                          and not (_fewBits(node.left, left) and _fewBits(node.right, right))):
            size = None                                                    # the result may need more bits
        if size == "small" and isinstance(op, ast.Div):                    # whole numbers divided have 64 bits
            size = None
        if size == "single":
            if isinstance(op, (ast.FloorDiv, ast.Mod)):
                single = f"({function})({asSingle(left)}, {asSingle(right)})"
            else:
                single = f"({asSingle(left)}){operator_infix}({asSingle(right)})"
        return withSize({
            "name": self.code,
            "type": "javascript",
            "implementation": implementation,
            "is_boolean": is_boolean,
            "table": self.merge_cds(left.get("table", None), right.get("table", None))
        }, size, single)
        
    def visit_UnaryOp(self, node: ast.UnaryOp):
        op = node.op
        operand = self.visit(node.operand)
        if isinstance(op, ast.UAdd):
            operator_prefix = "+"
        elif isinstance(op, ast.USub):
            operator_prefix = "-"
        elif isinstance(op, ast.Not):
            operator_prefix = "!"
        elif isinstance(op, ast.Invert):
            operator_prefix = "~"
        implementation = f"{operator_prefix}({operand['implementation']})"
        if isinstance(op, ast.Invert):
            if operand.get("is_boolean"):                              # numpy: ~(a > 1) is "not"
                operator_prefix = "!"
                implementation = f"!({operand['implementation']})"
            elif not _fewBits(node.operand, operand):
                implementation = f"-1 - (Math.trunc({operand['implementation']}) || 0)"
        size = "small" if isinstance(op, ast.Not) else operand.get("size")
        return withSize({
            "name": self.code,
            "type": "javascript",
            "implementation": implementation,
            "table": operand.get("table", None)
        }, size, f"{operator_prefix}({asSingle(operand)})" if size == "single" else None)

    def visit_Compare(self, node:ast.Compare):
        # PHASE_5_6 delivery 2 v0.2: true equals 1 and false equals 0, as in Python: JavaScript's "==". With a text, "===":
        # the text "1" is not the number 1
        def equal(a, b):
            return "===" if a.get("is_text") or b.get("is_text") else "=="

        js_comparisons = []
        rhs_last = None    
        cds = None  
        for i, op in enumerate(node.ops): 
            if i==0:
                lhs = self.visit(node.left)
                cds = lhs.get("table", None)
            else:
                lhs = rhs_last
            rhs = self.visit(node.comparators[i])
            cds = self.merge_cds(cds, rhs.get("table", None))
            if isinstance(op, ast.Eq):
                op_infix = f" {equal(lhs, rhs)} "
            elif isinstance(op, ast.NotEq):
                op_infix = f" !{equal(lhs, rhs)[1:]} "
            elif isinstance(op, ast.Lt):
                op_infix = " < "
            elif isinstance(op, ast.LtE):
                op_infix = " <= "
            elif isinstance(op, ast.Gt):
                op_infix = " > "
            elif isinstance(op, ast.GtE):
                op_infix = " >= "
            else:
                raise NotImplementedError(f"Binary operator {ast.dump(op)} not implemented for expressions on the client")
            # v0.3: with 32-bit numbers both sides are rounded as numpy rounds them
            left_js, right_js = (asSingle(lhs), asSingle(rhs)) if sizeTogether(lhs, rhs) == "single" else \
                (lhs['implementation'], rhs['implementation'])
            js_comparisons.append(f"(({left_js}){op_infix}({right_js}))")
            rhs_last = rhs
        implementation = " && ".join(js_comparisons)
        return {
            "name": self.code,
            "type": "javascript",
            "implementation": implementation,
            "is_boolean": True,
            "size": "small",
            "table": cds
        }
    
    def visit_BoolOp(self, node:ast.BoolOp):
        js_values = [f"({self.visit(i)['implementation']})" for i in node.values]
        if isinstance(node.op, ast.And):
            op_infix = " && "
        elif isinstance(node.op, ast.Or):
            op_infix = " || "
        implementation = op_infix.join(js_values)
        return {
            "name": self.code,
            "type": "javascript",
            "implementation": implementation
        }

    def visit_IfExp(self, node:ast.IfExp):
        test = self.visit(node.test)
        body = self.visit(node.body)
        orelse = self.visit(node.orelse)

        implementation = f"({test['implementation']})?({body['implementation']}):({orelse['implementation']})"
        return {
            "name": self.code,
            "type": "javascript",
            "implementation": implementation,
            "table": self.merge_cds(body.get("table", None), orelse.get("table", None))
        }

    def visit_Lambda(self, node:ast.Lambda):
        args = [i.arg for i in node.args.args]
        impl_args = ', '.join([i.arg for i in node.args.args])
        if self.locals:
            self.locals.append(self.locals[-1] | set(args))
        else:
            self.locals.append(set(args))
        impl_body = self.visit(node.body)["implementation"]
        self.locals.pop()
        return {
            "name": self.code,
            "type": "js_lambda",
            "n_args": len(args),
            "implementation": f"(({impl_args})=>({impl_body}))"
        }
    
    def merge_cds(self, lhs, rhs):
        if lhs is None:
            return rhs
        if rhs is None:
            return lhs
        if lhs == rhs:
            return lhs
        raise NotImplementedError("Merging different CDS not implemented yet")

    def make_vfunc(self, body: str):
        a = resize_out_boilerplate
        a += "\n".join([f"const {self.dependencies_table[i]} = {i[0]}.get_column(\"{i[1]}\");" for i in self.dependencies_table.keys()])
        a += f"""
for(let $i=0; $i<$output.length; $i++){{
    $output[$i] = {body.replace("{index_suffix}", "[$i]")}
    }}
return $output;
            """
        return a
    
    def make_scalar_func(self, body: str):
        a = "\n".join([f"const {self.dependencies_table[i]} = {i[0]}.get_column(\"{i[1]}\");" for i in self.dependencies_table.keys()])
        a += f"""
        return {body.replace("{index_suffix}", "")};
            """
        return a
    
def checkColumn(columnKey, tableKey, cdsDict):
    return False

def defaultCdsFullGetter(cdsDict, _, key):
    return cdsDict.get(key, None)

NO_TABLE = object()    # "no table holds this column"; None cannot say it, because None names the main table


def tableHasColumn(cdsDict: dict, aliasDict: dict, table, name: str) -> bool:
    """Whether the table can give the column to the page: from its own data, as one of its aliases, or - a join -
    from either of its two sides."""
    cds = cdsDict.get(table)
    if cds is None:
        return False
    if cds["type"] == "join":
        return (tableHasColumn(cdsDict, aliasDict, cds["left"], name)
                or tableHasColumn(cdsDict, aliasDict, cds["right"], name))
    if aliasDict is not None and name in aliasDict.get(table, {}):
        return True
    data = cds.get("data")
    try:
        return data is not None and name in data
    except TypeError:
        return False


def joinSideOfColumn(cdsDict: dict, aliasDict: dict, join: dict, name: str):
    """The side of a join that holds a column read without naming the side: the left table first, then the right
    one - the order in which the page looks (CDSJoin.get_column). NO_TABLE if neither holds it."""
    for side in (join["left"], join["right"]):
        if tableHasColumn(cdsDict, aliasDict, side, name):
            return side
    return NO_TABLE


def getOrMakeColumns(variableNames, context = None, cdsDict: dict = {}, paramDict: dict = {}, funcDict: dict = {},
                     memoizedColumns: dict = None, aliasDict: dict = None, forbiddenColumns: set = set(), cdsFullGetter = defaultCdsFullGetter):
    if variableNames is None or len(variableNames) == 0:
        return variableNames, context, memoizedColumns, set()
    if not isinstance(variableNames, list):
        variableNames = [variableNames]
    if not isinstance(context, list):
        context = [context]
    nvars = len(variableNames)
    n_context = len(context)
    variables = []
    ctx_updated = []
    used_names = set()
    if memoizedColumns is None:
        memoizedColumns = {}
    if aliasDict is None:
        aliasDict = {}
    for i in range(max(len(variableNames), len(context))):
        variables_tuple = variableNames[i % nvars]
        i_context = context[i % n_context] 
        if i_context == "$IGNORE":
            variables.append(None)
            ctx_updated.append(i_context)
            continue
        if not isinstance(variables_tuple, tuple):
            variables_tuple = (variables_tuple,)
        columns = []
        for i_var in variables_tuple:
            if i_var is None:
                columns.append(None)
                continue
            if i_context in memoizedColumns and i_var in memoizedColumns[i_context]:
                columns.append(memoizedColumns[i_context][i_var])
                continue
            if (i_context, i_var) in forbiddenColumns:
                # Unresolvable cyclic dependency in table - stack trace should tell exactly what went wrong
                raise RuntimeError("Cyclic dependency detected")
            queryAST = ast.parse(i_var, mode="eval")
            evaluator = ColumnEvaluator(i_context, cdsDict, paramDict, funcDict, i_var, aliasDict)
            column = evaluator.visit(queryAST.body)
            i_context = column.get("table", i_context)
            if column["type"] == "javascript":
                # Make the column on the server if possible both on server and on client
                # Possibly only do this if lossy compression causes numerical instability?
                if evaluator.isSource:
                    column = evaluator.eval_fallback(queryAST.body)
                elif aliasDict is not None:
                    if i_context not in aliasDict:
                        aliasDict[i_context] = {}
                    columnName = column["name"]
                    variablesAlias = list(evaluator.aliasDependencies.keys())
                    fieldsAlias = list(evaluator.aliasDependencies.values())
                    parameters = {i:paramDict[i]["value"] for i in evaluator.paramDependencies if "options" not in paramDict[i]}
                    variablesParam = [i for i in evaluator.paramDependencies if "options" in paramDict[i]]
                    nvars_local = len(variablesAlias)
                    for j in variablesParam:
                        if "subscribed_events" not in paramDict[j]:
                            paramDict[j]["subscribed_events"] = []
                        paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"idx":nvars_local, "column_name":columnName, "table":cdsDict[i_context]["cdsFull"]}, code="""
                                            table.mapping[column_name].fields[idx] = this.value
                                            table.invalidate_column(column_name)
                                                    """)])
                        variablesAlias.append(paramDict[j]["value"])
                        fieldsAlias.append(j)
                        nvars_local = nvars_local+1
                    is_customjs_func = column.get("is_customjs_func", False)
                    if is_customjs_func:
                        transform = funcDict[queryAST.body.func.id]
                    else:
                        func = evaluator.make_vfunc(column["implementation"])
                        transform = CustomJSNAryFunction(parameters=parameters | {i[0]:cdsFullGetter(cdsDict, paramDict, i[0]) for i in evaluator.dependencies_table.keys()}, fields=fieldsAlias, v_func=func)
                    for j in parameters:
                        if "subscribed_events" not in paramDict[j]:
                            paramDict[j]["subscribed_events"] = []
                        paramDict[j]["subscribed_events"].append(["value", CustomJS(args={"mapper":transform, "param":j}, code="""
                                            mapper.parameters[param] = this.value
                                            mapper.update_args()
                                                    """)])
                    aliasDict[i_context][columnName] = {"transform": transform, "fields": variablesAlias}
                    newColumn = {
                        "type": "expr",
                        "name": columnName,
                        "is_boolean": column.get("is_boolean", False),
                        "size": column.get("size")
                    }
                    evaluator.dependencies.update({(evaluator.context, i) for i in evaluator.aliasDependencies})
                    column = newColumn
            if evaluator.isSource:
                used_names.update({(i_context, column["name"])})
            else:
                direct_dependencies = list(evaluator.dependencies)
                dependency_columns = [i[1] for i in direct_dependencies]
                dependency_tables = [i[0] for i in direct_dependencies]
                _, _, memoizedColumns, sources_local = getOrMakeColumns(dependency_columns, dependency_tables, cdsDict, paramDict, funcDict, 
                                                                        memoizedColumns, aliasDict, forbiddenColumns | {(i_context, i_var)}, cdsFullGetter=cdsFullGetter)
                used_names.update(sources_local)
            if i_context in memoizedColumns:
                memoizedColumns[i_context][i_var] = column
            else:
                memoizedColumns[i_context] = {i_var: column}
            columns.append(column)
        if len(columns) == 1:
            variables.append(columns[0])
        else:
            variables.append(tuple(columns))
        ctx_updated.append(i_context)
        
    return variables, ctx_updated, memoizedColumns, used_names
