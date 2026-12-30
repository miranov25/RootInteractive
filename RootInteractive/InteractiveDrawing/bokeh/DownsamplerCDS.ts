import {ColumnDataSource} from "models/sources/column_data_source"
import {Model} from "model"
import * as p from "core/properties"

export namespace DownsamplerCDS {
  export type Attrs = p.AttrsOf<Props>

  export type Props = ColumnDataSource.Props & {
    source: p.Property<any>
    nPoints: p.Property<number>
    watched: p.Property<boolean>
    filter: p.Property<any>
    column_names: p.Property<string[]>
  }
}

function nextpoweroftwo(x: number){
  let y=1; while(y<=x){y <<= 1} return y
}

function hash32(x: number) {
  x |= 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

function noise(seed: number, idx: number){
  return hash32(seed ^ Math.imul(idx, 0x9e3779b9)) >> 3 // Discarding the least significant 3 bits as they have low entropy
}

function seedFromString(s: string) {
  let h = 2166136261; 
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function shuffle(n: number, arrayOut: number[], seed: number){
  let j=0
  for(let i=0; i<n; j++){
    const x = (nextpoweroftwo(i) - 1) & noise(seed,j)
    if(x > i){
      continue
    }
    arrayOut[i] = i
    arrayOut[i] = arrayOut[x]
    arrayOut[x] = i
    i++
  }
}

export interface DownsamplerCDS extends DownsamplerCDS.Attrs {}

export class DownsamplerCDS extends ColumnDataSource {
  properties: DownsamplerCDS.Props

  constructor(attrs?: Partial<DownsamplerCDS.Attrs>) {
    super(attrs)
  }

  static __name__ = "DownsamplerCDS"

  static {
    this.define<DownsamplerCDS.Props>(({Ref, Int, Boolean, Nullable, Array, String})=>({
      source:  [Ref(Model)],
      nPoints:    [ Int, 300 ],
      watched: [Boolean, true],
      filter: [Nullable(Ref(Model)), null],
      column_names: [Array(String), []]
    }))
  }

  public booleans: number[] | null// This is a hack to avoid expensive validation
  public low: number
  public high: number

  private _indices: number[]

  private _downsampled_indices: number[]

  private _needs_update: boolean

  private _is_trivial: boolean

  private _cached_columns: Set<string>

  // PHASE_5 group 8 (WT-D15): what a plot of this table last received while it passed its source's rows through
  // (trivial): the length and the columns. A plot in a hidden tab keeps them until its tab is shown.
  private _served_length: number | null
  private _served: Map<string, any>

  initialize(){
    super.initialize()
    this.booleans = null
    this._indices = []
    this._downsampled_indices = []
    this.data = {}
    this.low = 0
    this.high = -1
    this._needs_update = true
    this._is_trivial = this.nPoints < 0 && this.filter == null
    this._cached_columns = new Set()
    this._served_length = null
    this._served = new Map()
  }

  // PHASE_5 group 8 (WT-D15): a table not watched (its plots in a hidden tab) whose source changed has not told its
  // plots (invalidate does not emit while not watched), so their row selection still has the old length. Something
  // else can still make such a plot read its data (the colour or marker mapper of a series list changes its factors:
  // Scatter.transformchange); it must then get columns of the old length, or Bokeh throws "Size mismatch" and stops
  // the other listeners of that change. The plot reads its current data when its tab is shown (toggle_watched emits).
  // The same holds while many controls are set together (hold).
  private _stale(): boolean {
    return this._is_trivial && !(this.watched && !this._held) && this._needs_update && this._served_length != null
  }

  // PHASE_5_6, the memory work: a selection of rows (not a table passed through) whose tab was not opened yet. Bokeh reads the
  // data of every plot when the page opens, also of plots in closed tabs. Such a plot has no rows until its tab is opened
  // (toggle_watched and on_visible_change emit then); its source is not asked either, so that nothing is calculated for it.
  private _not_opened(): boolean {
    if(this.watched || !this._needs_update) return false
    return this._is_trivial ? this._served_length == null : this._downsampled_indices.length === 0
  }

  private _stale_column(columnName: string){
    const n = this._served_length!
    const served = this._served.get(columnName)
    if(served != null && served.length === n){
      return served
    }
    const column = this.source.get_column(columnName)
    if(column == null){
      throw ReferenceError("Invalid column name " + columnName)
    }
    const out = Array(n).fill(NaN)
    for(let i=0; i < n && i < column.length; i++){
      out[i] = column[i]
    }
    return out
  }

  // The columns the page builder declared (column_names) are listed too, before they are computed: a legend on a
  // column that the chain computes later (a profile's "weights", a stack's "_source_index") is checked by BokehJS
  // when the page loads, while this.data is still empty.
  columns(): string[] {
    const known = super.columns()
    return known.concat(this.column_names.filter((name: string) => !known.includes(name)))
  }

  shuffle_indices(){
    const {_indices, source, name} = this
    _indices.length = source.get_length()!
    // Fisher-Yates random permutation
    const seed = seedFromString(name ?? "default")
    shuffle(_indices.length, _indices, seed)
  }

  connect_signals(): void {
    super.connect_signals()

    this.connect(this.selected.change, () => this.update_selection())
    // PHASE_5_3 stage 2 (review G1): an active ColumnFilter on this view's own table already passes each change of
    // the table on (ColumnFilter.mark_dirty_source); hearing the table too would invalidate this view twice per
    // change, and a chain of such views (the facet grid's lines) twice per level: 2^depth events per line
    this.connect(this.source.change, () => {
      // compared by the model's type name: in the page's bundle `instanceof` of the imported class is false for the
      // registered model (seen in the Node harness)
      const f = this.filter
      if(!(f != null && f.type === "ColumnFilter" && f.source === this.source && f.active)){
        this.invalidate()
      }
    })
    if(this.filter != null){
      this.connect(this.filter.change, () => {this.invalidate()})
    }
    this.connect(this.properties.watched.change, () => {this.toggle_watched()})
    this.connect(this.properties.nPoints.change, () => {this.invalidate()})
  }

  update(){
    const {source, nPoints, selected, filter, _indices} = this
    const l = source.length
    if(filter == null && (nPoints < 0 || nPoints >= l)){
      this._is_trivial = true
      this._needs_update = false
      return
    }
    this._is_trivial = false                        // also after a larger nPoints, when all rows were passed through
    if(nPoints < 0 || nPoints >= l){
      this._downsampled_indices = []
      const booleans = filter!.v_compute()
      this._downsampled_indices = []
      for(let i=0; i < l; i++){
        if (booleans[i]){
          this._downsampled_indices.push(i)
        }
      }      
    } else {
      if(this._indices.length < l){
        this.shuffle_indices()
      }
      // Maybe add different downsampling strategies for small or large nPoints?
      // This is only efficient if the downsampling isn't too aggressive.
      const low = this.low
      const high = this.high >= 0 && this.high < l ? this.high : l
      //const booleans = this.booleans
      const booleans = filter != null ? filter.v_compute() : null
      this._downsampled_indices = []
      for(let i=0; i < _indices.length && this._downsampled_indices.length < nPoints; i++){
        if (_indices[i] <= high && _indices[i] >= low && (booleans == null || booleans[_indices[i]])){
          this._downsampled_indices.push(_indices[i])
        }
      }
      this._downsampled_indices.sort((a,b)=>a-b)
    }
    const selected_indices: number[] = []
    const original_indices = this.source.selected.indices
    let j=0
    for(let i=0; i < original_indices.length; i++){
      // TODO: Maybe do binary search, this won't assume selected indices are sorted and might be more performant
      while(this._downsampled_indices[j] < original_indices[i]){
        j++
      }
      if(this._downsampled_indices[j] === original_indices[i]){
        selected_indices.push(j)
        j++
      }
    }
    selected.indices = selected_indices
    this._needs_update = false
  }


  update_selection(){
    if(this._is_trivial) return
    // PHASE_5_6 (registered as P2): the rows of this view. Before, its column "index" was read, which exists only when a tooltip
    // or a figure asked for it: a box selection over the markers of a grid was an error of the page
    const downsampled_indices = this._downsampled_indices
    const selected_indices = Array.from(this.selected.indices).map((x:number)=>downsampled_indices[x])
    selected_indices.sort((a,b)=>a-b)
    const original_indices = this.source.selected.indices
    // TODO: Change original CDS selection indices
    const old_indices: number[] = []
    let iDownsampled=0
    for(let i=0; i < original_indices.length; i++){
      // TODO: Maybe do binary search, this won't assume selected indices are sorted and might be more performant
      while(downsampled_indices[iDownsampled] < original_indices[i]){
        iDownsampled++
      }
      if(iDownsampled == downsampled_indices.length || downsampled_indices[iDownsampled] > original_indices[i]){
        old_indices.push(original_indices[i])
      } 
    }
    // Mergesort - the arrays are guaranteed to be disjoint and values in each to be unique
    const merged_indices = []
    let iSelected = 0
    let iOld = 0
    while(iOld < old_indices.length || iSelected < selected_indices.length){
      if (iOld < old_indices.length){
        if(iSelected < selected_indices.length && selected_indices[iSelected] < old_indices[iOld]){
          merged_indices.push(selected_indices[iSelected])
          iSelected++
        } else {
          merged_indices.push(old_indices[iOld])
          iOld++
        }
      } else {
        merged_indices.push(selected_indices[iSelected])
        iSelected++
      }
    }
    this.source.selected.indices = merged_indices
        
  }

  // PHASE_5_6_1 (rule 7 of the snapshots): while many controls are set together, the plots read nothing new, as in a tab
  // that is not open; then everything is calculated once. A tab opened or left in between is respected.
  private _held?: boolean

  hold(): void {
    this._held = true
  }

  release(): void {
    if(!this._held) return
    this._held = false
    this.on_visible_change()
  }

  get_column(columnName: string){
    if(this.watched && !this._held && this._needs_update){
      this.update()
    }
    if(this._not_opened()){
      return []
    }
    const {data, source, _downsampled_indices, _is_trivial, _cached_columns} = this
    if(_is_trivial){
      if(this._stale()){
        return this._stale_column(columnName)
      }
      const column = source.get_column(columnName)
      this._served.set(columnName, column)
      return column
    }
    if(_cached_columns.has(columnName)){
      return data[columnName]
    }
    const column_orig = source.get_column(columnName)
    if (column_orig == null){
      throw ReferenceError("Invalid column name " + columnName)
    }
    let new_column = data[columnName] as any[]
    if(new_column == null){
      new_column = Array(_downsampled_indices.length)
    }
    new_column.length = _downsampled_indices.length      // PHASE_5 Batch 1 (DS-D1): also shorten after the selection shrinks
    for(let i=0; i <_downsampled_indices.length; i++){
      new_column[i] = column_orig[_downsampled_indices[i]]
    }
    data[columnName] = new_column
    return data[columnName]
  }

  get_length(){
    if(this.watched && !this._held && this._needs_update){
      this.update()
    }
    if(this._not_opened()){
      return 0
    }
    if(this._is_trivial){
      if(this._stale()){
        return this._served_length
      }
      const n = this.source.get_length()
      if(n !== this._served_length){
        this._served.clear()
      }
      this._served_length = n ?? null
      return n
    }
    return this._downsampled_indices.length
  }

  invalidate(){
    this._needs_update = true
    this._cached_columns.clear()
    if(this.watched && !this._held){
      this.change.emit()
    }
  }

  toggle_watched(){
    if(this.watched && !this._held && this._needs_update){
      this.change.emit()
    }
  }

  on_visible_change(){
    if(this.watched && !this._held && this._needs_update){
      this.change.emit()
    }   
  }
}
