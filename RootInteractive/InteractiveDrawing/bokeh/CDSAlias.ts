import {ColumnarDataSource} from "models/sources/columnar_data_source"
import * as p from "core/properties"
import {ri_debug} from "./RIDebug"

export namespace CDSAlias {
  export type Attrs = p.AttrsOf<Props>

  export type Props = ColumnarDataSource.Props & {
    source: p.Property<ColumnarDataSource>
    mapping: p.Property<Record<string, any>>
    includeOrigColumns: p.Property<boolean>
    columnDependencies: p.Property<any[]>
    wasmModule: p.Property<string>
  }
}

export interface CDSAlias extends CDSAlias.Attrs {}

function hasGetIntermediate(obj: any): obj is { get_intermediate_column: (key: string) => any } {
  return typeof obj.get_intermediate_column === "function";
}

// PHASE_5_6 delivery 2 v0.4 (review C1): a function that has no value for a row may return null (or nothing) or NaN. Both
// mean "missing". JavaScript counts null as 0, so a selection "not flag" took these rows; null becomes NaN here, once,
// for every reader of the column. A column of texts keeps its null.
function missing_as_nan(column: any): any {
  if(!Array.isArray(column)) return column            // a typed array cannot hold null
  let missing = false
  for(let i = 0; i < column.length; i++){
    const v = column[i]
    if(v == null) missing = true
    else if(typeof v !== "number" && typeof v !== "boolean") return column
  }
  return missing ? column.map((v: any) => v ?? NaN) : column
}

export class CDSAlias extends ColumnarDataSource {
  properties: CDSAlias.Props

  constructor(attrs?: Partial<CDSAlias.Attrs>) {
    super(attrs)
  }

  static __name__ = "CDSAlias"

  cached_columns: Set<string>

  _locked_columns: Set<string>

  _pending_columns: Set<string>

  wasm_memory: WebAssembly.Memory
  wasm_instance: WebAssembly.Instance

  static {
    this.define<CDSAlias.Props>(({Any, Boolean, Array, Ref,String})=>({
      source:  [Ref(ColumnarDataSource)],
      mapping:    [ Any, {} ],
      includeOrigColumns: [Boolean, true],
      columnDependencies: [Array(Any), []],
      wasmModule: [String, ""]
    }))
  }

  initialize(){
    super.initialize()
    this.cached_columns = new Set()
    this._locked_columns = new Set()
    this._pending_columns = new Set()
    this.data = {}
   // this.compute_functions()
  }

  connect_signals(): void {
    super.connect_signals()

    this.connect(this.source.change, () => {this.cached_columns.clear(); this.change.emit()})
    let changed_columns = new Map<string, any>()
    for( const key in this.mapping){
      const column = this.mapping[key]
      if(column != null && column.hasOwnProperty("transform")){
	if(changed_columns.has(column.transform.id)){
	  changed_columns.get(column.transform.id)[1].push(key)
	} else {
          changed_columns.set(column.transform.id, [column.transform, [key]])
	}
      }
    }
    for(const value of changed_columns.values()){
      this.connect(value[0].change, () => {
	this.invalidate_columns(value[1])
      })
    }
    // PHASE_5 Batch 3 (A-D6): a column that reads another table (a gather, ev.ex[evIdx]) is recomputed when that
    // table changes - the table is one of its transform's parameters
    const read_tables = new Map<string, [ColumnarDataSource, string[]]>()
    for(const key in this.mapping){
      const parameters = this.mapping[key]?.transform?.parameters
      if(parameters == null) continue
      for(const table of Object.values(parameters)){
        if(table instanceof ColumnarDataSource && table !== this){
          const entry = read_tables.get(table.id)
          if(entry == null) read_tables.set(table.id, [table, [key]])
          else if(!entry[1].includes(key)) entry[1].push(key)
        }
      }
    }
    for(const [table, keys] of read_tables.values()){
      this.connect(table.change, () => this.invalidate_columns(keys))
    }

    this.connect(this.selected.change, () => this.update_selection())
  }

  compute_function(key: string){
    const {source, mapping, data, cached_columns, _locked_columns} = this
    const column = mapping[key]
    const len = this.get_length()
    if(len == null) return
    if(column == null){
      let new_column = source.get_column(key)
      if(new_column == null){
        throw ReferenceError("Column not defined: "+ key + " in data source " + source.name)
      }
      /*else if (!Array.isArray(new_column)){
        data[key] = Array.from(new_column)
      } */else {
        data[key] = new_column
      }
      cached_columns.add(key)
      return
    }
    if(column.hasOwnProperty("field")){
        if(column.hasOwnProperty("transform")){
            let field = this.get_column(column.field)
            if(field == null){
              throw ReferenceError("Column not defined: "+ column.field + " in data source " + this.name)
            }
            const new_column = column.transform.v_compute(field)
            if(new_column){
                data[key] = new_column
            } else {
                data[key] = Array.from(field).map(column.transform.compute)
            }
        } else {
            data[key] = this.get_column(column.field) as any[]
        }
    } else if(column.hasOwnProperty("fields")){
        if(ri_debug()) console.time(key)   // PHASE_5 group 6: behind the debug switch (G4 b)
        if(_locked_columns.has(key)){
          return
        }
        _locked_columns.add(key)
        let field_names: string[] | Record<string, string | string[]>
        if (column.fields === "auto"){
          field_names = column.transform.get_fields()
        } else {
          field_names = column.fields
        }
        //let fields = field_names.map((x: string) => isNaN(Number(x)) ? this.get_column(x)! : Array(len).fill(Number(x)))
        let fields: any
        if(Array.isArray(field_names)){
          fields = field_names.map((x: string) => isNaN(Number(x)) ? this.get_column(x)! : Array(len).fill(Number(x)))
        } else {
          const field_names_obj = field_names as Record<string, string | string[]>
          fields = Object.keys(field_names_obj).reduce((acc: any, x: string) => {
            const single_field = field_names_obj[x]
            if(Array.isArray(single_field)){
              acc[x] = single_field.map((y: string) => isNaN(Number(y)) ? this.get_column(y)! : Array(len).fill(Number(y)))
              return acc
            } else {
               acc[x] = isNaN(Number(single_field)) ? this.get_column(single_field)! : Array(len).fill(Number(single_field))
            }
            return acc
          }, {})
        }
        let new_column
        if(column.hasOwnProperty("out")){
          const out = column.out
          new_column = column.transform.v_compute(fields, this.source, data[key], out)
        } else {
          new_column = column.transform.v_compute(fields, this.source, data[key])
        }
        if(!(new_column instanceof Promise)) new_column = missing_as_nan(new_column)
        if(new_column instanceof Promise){
          if(data[key] == null){
            data[key] = new Array(len).fill(.0)
          }
          new_column.then((new_column: any) => {
            data[key] = missing_as_nan(new_column)
            cached_columns.add(key)
            _locked_columns.delete(key)
            // Brute force invalidation of all columns that depend on this one
            const candidate_columns = Object.keys(this.mapping)
            for(const new_key of candidate_columns){
                const column = this.mapping[new_key]
                let should_invalidate = false
                if(column.hasOwnProperty("fields")){
                  const fields = this.field_names(column)      // PHASE_5 Batch 3 (A-D7)
                  for(let i=0; i < fields.length; i++){
                    if(key === fields[i]){
                      should_invalidate = true
                      break
                    }
                  }
                } else if(Object.prototype.toString.call(column) === '[object String]'){
                  if(key === column){
                    should_invalidate = true
                  }
                }
                if(should_invalidate){
                  this.invalidate_column(new_key, false)
                }
              }
              if(ri_debug()) console.timeEnd(key)
            this.change.emit()
          })
          return
        }
        if(new_column != null){
            data[key] = new_column
        } else {
            // PHASE_5 Group 6c (TQ-D4): computed row by row into a new array; the column changes only when every row
            // is computed. Before, the rows were written into the old column: an error on row k left rows 0 to k-1
            // with the new result and the rest with the old one, a mixed selection; a column of another length was
            // computed into an array that was then not used. Now an error keeps the previous column whole (the
            // Architect, 2026-11-21: keep the previous selection), or, with no previous column of this length, gives
            // NaN; the function shows the error on its text field (problem).
            const previous = data[key]
            const has_previous = previous != null && previous.length === len
            let result = new Array(len)
            const nvars = fields.length
            const row = new Array(nvars)
            let failed: unknown = null
            try {
              for (let i = 0; i < len; i++) {
                for(let j=0; j < nvars; j++){
                  row[j] = fields[j][i]
                }
                result[i] = column.transform.compute(row)
              }
            } catch (error) {
              failed = error
            }
            if(failed == null){
              result = missing_as_nan(result)
              if(has_previous && Array.isArray(previous)){
                for (let i = 0; i < len; i++) previous[i] = result[i]
              } else {
                data[key] = result
              }
            } else {
              console.error(failed)
              if(!has_previous) data[key] = new Array(len).fill(NaN)
            }
            column.transform.set_compute_problem?.(failed, has_previous)
        }
        if(ri_debug()) console.timeEnd(key)
    } else if(Object.prototype.toString.call(column) === '[object String]'){
      let new_column = this.get_column(column)
      if(new_column == null){
        _locked_columns.delete(key)
        throw ReferenceError("Column not defined: "+ column)
      }
      else if (!Array.isArray(new_column)){
        data[key] = Array.from(new_column)
      } else {
        data[key] = new_column
      }
    }
    cached_columns.add(key)
    _locked_columns.delete(key)
  }

  get_array(key: string) {
    let column = this.get_column(key)
    if (column == null)
        return []
    else if (!Array.isArray(column))
        return Array.from(column)
    return column;
  }

  get_column(key: string){
    if(this.cached_columns.has(key)){
      return this.data[key]
    }
    this.compute_function(key)
    if(this.data[key] != null){
      return this.data[key]
    }
    return null
  }

  get_intermediate_column(key: string) {
    if(hasGetIntermediate(this.source)){
      const r = this.source.get_intermediate_column(key)
      if(r != null){
        return r
      }
    }
    return this.get_column(key)
  }

  update_selection(){
    this.source.selected.indices = this.selected.indices
  }

  get_length(){
    return this.source.get_length()
  }

  columns(){
    const old_columns = this.source.columns().filter(x => this.mapping[x] == null)
    const new_columns = Object.keys(this.mapping)
    return old_columns.concat(new_columns)
  }

  field_names(column: any): string[]{
    // PHASE_5 Batch 3 (A-D7): the columns an alias reads. With automatic fields, `fields` is the text "auto" and the
    // transform knows them (as compute_function reads them); walking the text letter by letter missed every dependency
    if(column.fields === "auto"){
      return column.transform.get_fields()
    }
    if(Array.isArray(column.fields)){
      return column.fields
    }
    // PHASE_5 Batch 3 v0.2 (A-D11): inputs given as a dictionary, as an ONNX model alias has them
    // ({float_input: ["A", "B"]}): its values, each one name or a list of names; a number is a constant, not a column
    // (as compute_function reads them)
    const names: string[] = []
    if(column.fields != null && typeof column.fields === "object"){
      for(const value of Object.values(column.fields)){
        for(const name of (Array.isArray(value) ? value : [value])){
          if(typeof name === "string" && isNaN(Number(name))){
            names.push(name)
          }
        }
      }
    }
    return names
  }

  invalidate_columns(keys: string[], emit_change=true){
    let watched_changed = false
    for(const key of keys){
      const did_change = this.invalidate_column(key, false)
      watched_changed = watched_changed || did_change
    }
    if(watched_changed && emit_change){
      this.change.emit()
    }
  }

  invalidate_column(key: string, emit_change=true){
    if(!this.cached_columns.has(key)){
      return false
    }
    this.cached_columns.delete(key)
    // A bruteforce solution should work, there shouldn't be that many columns that it's problematic
    const candidate_columns = Object.keys(this.mapping)
    for(const new_key of candidate_columns){
      const column = this.mapping[new_key]
      let should_invalidate = false
      if(column.hasOwnProperty("fields")){
        const fields = this.field_names(column)                // PHASE_5 Batch 3 (A-D7)
        for(let i=0; i < fields.length; i++){
          if(key === fields[i]){
            should_invalidate = true
            break
          }
        }
      } else if(Object.prototype.toString.call(column) === '[object String]'){
        if(key === column){
          should_invalidate = true
        }
      }
      if(should_invalidate){
        this.invalidate_column(new_key, false)
      }
    }
    if(emit_change){
      this.change.emit()
    }
    return true
  }

}
