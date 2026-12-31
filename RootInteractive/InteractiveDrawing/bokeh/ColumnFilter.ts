import {ColumnarDataSource} from "models/sources/columnar_data_source"
import {RIFilter} from "./RIFilter"
import * as p from "core/properties"

export namespace ColumnFilter {
  export type Attrs = p.AttrsOf<Props>

  export type Props = RIFilter.Props & {
    source: p.Property<ColumnarDataSource>
    field:p.Property<string>
    value: p.Property<string | null>
    outside: p.Property<boolean>
    count_field: p.Property<string | null>
    minimum: p.Property<number>
  }
}

export interface ColumnFilter extends ColumnFilter.Attrs {}

export class ColumnFilter extends RIFilter {
  properties: ColumnFilter.Props

  constructor(attrs?: Partial<ColumnFilter.Attrs>) {
    super(attrs)
  }

  static __name__ = "ColumnFilter"

  static {
    this.define<ColumnFilter.Props>(({Ref, String, Nullable, Boolean, Number})=>({
      source:  [Ref(ColumnarDataSource)],
      field: [String, ""],               // "": no such condition, only the minimum below
      value: [Nullable(String), null],   // PHASE_5_2 stage 1: a row passes when String(column[i]) === value
      outside: [Boolean, false],         // PHASE_5_4 stage 2 (7.3): the opposite rows (the text query's ¬)
      count_field: [Nullable(String), null],   // PHASE_5_7: a row passes when this column has at least `minimum`, too
      minimum: [Number, 0],
    }))
  }

  private cached_vector: boolean[]
  private dirty_source: boolean
  private connected_source?: ColumnarDataSource | null

  initialize(){
    super.initialize()
    this.dirty_source = true
  }

  connect_signals(): void {
    super.connect_signals()

    // PHASE_5_4 iteration 2c (2C-01): the filter given another table (its source changed) drops its cached pass, follows
    // the new table's changes (only those of its current table) and tells the intersection; before, it kept the rows of
    // its old table (GPT48's compiled ColumnFilter, GPT44)
    this.connect(this.properties.source.change, () => { this.connect_source(); this.mark_dirty_source() })
    this.connect_source()
    this.connect(this.properties.value.change, this.mark_dirty_source)
    // PHASE_5_4 stage 2 (7.3): the rule's other properties invalidate the cache too; the change of the model itself
    // is the one signal the table's intersection hears
    this.connect(this.properties.outside.change, () => { this.dirty_source = true })
    this.connect(this.properties.minimum.change, () => { this.dirty_source = true })
    this.connect(this.properties.active.change, () => { this.dirty_source = true })
    this.connect(this.properties.field.change, () => { this.dirty_source = true })
  }

  private connect_source(): void {
    const s = this.source
    if (s == null || s === this.connected_source) return
    this.connected_source = s
    this.connect(s.change, () => { if (this.source === s) this.mark_dirty_source() })
  }

  mark_dirty_source(){
    this.dirty_source = true
    if(this.active){
      this.change.emit()
    }
  }

  public v_compute(): boolean[]{
    const {dirty_source, cached_vector, source, field} = this
    if (!dirty_source){
        return cached_vector
    }
    let len = source.get_length() ?? 0
    // a new array each time: a vector handed out is never changed afterwards (6.6)
    let new_vector: boolean[] = Array(len).fill(true)
    if(!this.active){
      return new_vector
    }
    const counts = this.count_field == null || !(this.minimum > 0) ? null : source.get_column(this.count_field)
    if(counts != null){
      for(let i=0; i<counts.length; i++){
        new_vector[i] = counts[i] >= this.minimum
      }
    }
    let col = field == "" ? null : source.get_column(field)
    if(col == null){
      this.dirty_source = false
      this.cached_vector = new_vector
      return new_vector
    }
    const {value, outside} = this
    if(value == null){
      for(let i=0; i<col.length; i++){
        new_vector[i] = new_vector[i] && !!col[i] !== outside
      }
    } else {
      for(let i=0; i<col.length; i++){
        new_vector[i] = new_vector[i] && (String(col[i]) === value) !== outside
      }
    }
    this.dirty_source = false
    this.cached_vector = new_vector
    return new_vector
  }
}
