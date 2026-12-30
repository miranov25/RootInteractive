import {RIFilter} from "./RIFilter"
import * as p from "core/properties"

export namespace LazyIntersectionFilter {
  export type Attrs = p.AttrsOf<Props>

  export type Props = RIFilter.Props & {
    filters: p.Property<RIFilter[]>
  }
}

export interface LazyIntersectionFilter extends LazyIntersectionFilter.Attrs {}

export function spread_nibble(x: number): number {
  let y = x & 1
  y |= (x & 2) << 7
  y |= (x & 4) << 14
  y |= (x & 8) << 21
  return y
}

let nibble_lut = new Int32Array(16)
for(let i=0; i<16; i++){
  nibble_lut[i] = spread_nibble(i)
}

function from_bits_8(front: Int32Array | null, back: Int32Array | null, counter: Int32Array): boolean{
  let changed = false
  const len = front ? front.length : back ? back.length : 0
  for(let i=0; i<len; i++){
    let front_i32 = front ? front[i] : -1
    let back_i32 = back ? back[i] : -1
    changed ||= front_i32 !== back_i32
    for(let j=0; j<8; j++){
      const front_nibble = front_i32 & 15
      const back_nibble = back_i32 & 15
      const delta = nibble_lut[front_nibble] - nibble_lut[back_nibble]
      counter[i*8+j] += delta
      front_i32 >>>= 4
      back_i32 >>>= 4
    }
  }
  return changed
}

// PHASE_5_4 stage 2 (B1, 7.4): one 32-bit count per row; front and back are the effective passes before and after
// (null: every row passes); the count of a row is the number of filters that reject it
function from_bits_32(front: Int32Array | null, back: Int32Array | null, counter: Int32Array): boolean{
  let changed = false
  const len = front ? front.length : back ? back.length : 0
  for(let i=0; i<len; i++){
    const f = front ? front[i] : -1
    const b = back ? back[i] : -1
    if(f === b) continue
    changed = true
    for(let j=0; j<32; j++){
      counter[i*32+j] += ((f >>> j) & 1) - ((b >>> j) & 1)
    }
  }
  return changed
}

// the effective pass of an inverted filter: its own bits complemented, in a new array (its own stay as they are)
function complement(bits: Int32Array): Int32Array{
  const out = new Int32Array(bits.length)
  for(let i=0; i<bits.length; i++){
    out[i] = ~bits[i]
  }
  return out
}

function decode_8(counter: Int32Array, out: any[]){
  for(let i=0; i<counter.length; i++){
    let c = counter[i]
    for(let j=0; j<4; j++){
      out[4*i+j] = (c & 0xff) === 0
      c >>>= 8
    }
  }
}

// Adapt booleans from old interface
function pack_booleans(values: any[], out: Int32Array | null){
  // PHASE_5 group 8 (WG-D3): as many words of 32 rows as the other filters give, ceil(n / 32); before, n / 32 + 1
  // words, one more when n is a multiple of 32
  const words = Math.ceil(values.length / 32)
  if(out == null || out.length !== words){
    out = new Int32Array(words)
  } else {
    out.fill(0)
  }
  for(let i=0; i<values.length; i++){
    if(values[i]){
      out[Math.floor(i / 32)] |= (1 << (i % 32))
    }
  }
  return out
}

// PHASE_5_4 iteration 2c (review item 2C-02): the packed lengths a filter's pass may have for a table of n rows:
// ceil(n/32) words, as every filter of the page makes it, and floor(n/32) + 1, the length a text query's pass had before
// PHASE_5 WG-D3 (one word more when n is a multiple of 32; the same length otherwise). The statistics checks admit
// exactly the same lengths (RIStatistics.ts). Any other length is not counted: the filter stays pending.
export function admitted_words(words: number, n: number): boolean {
  return words === Math.ceil(n / 32) || words === Math.floor(n / 32) + 1
}

export class LazyIntersectionFilter extends RIFilter {
  properties: LazyIntersectionFilter.Props

  constructor(attrs?: Partial<LazyIntersectionFilter.Attrs>) {
    super(attrs)
  }

  static __name__ = "LazyIntersectionFilter"

  static {
    this.define<LazyIntersectionFilter.Props>(({Ref, Array})=>({
      filters:  [Array(Ref(RIFilter)), []],
    }))
  }

  changed: Set<number>
  counts: Int32Array
  cached_vector: boolean[]
  old_values: (Int32Array | null)[]
  cached_indices: number[]
  changed_indices: boolean
  changed_booleans: boolean
  _changed_values: boolean
  _vectorize: boolean
  // PHASE_5_4 stage 2 (W1, 7.4): the number of rows the counts were made for; when the table's length changes they
  // are made again from every filter
  counted_rows: number | null
  pending_filters: number = 0      // filters not counted yet: their pass does not cover the table (iteration 2b)
  // PHASE_5_4 iteration 2c (2C-01): which filters are pending (their index in `filters`); while any is, the selection is
  // incomplete: RIStatistics marks the table and names the filters, also in its basic mode
  pending_indices: number[] = []
  private _ri_sources?: Set<any>

  initialize(){
    super.initialize()
    this.changed = new Set()
    for(let i=0; i < this.filters.length; i++){
        this.changed.add(i)
    }
    this._vectorize = this.filters.length < 256
    this.changed_booleans = true
    this.changed_indices = true
    this.old_values = []
  }

  connect_signals(): void {
    super.connect_signals()

    for (let i=0; i < this.filters.length; i++) {
        this.connect(this.filters[i].change, ()=>this.change_filter(i))
    }
    // PHASE_5_4 stage 2 (W1, 7.4): a table replaced or changed in length, also while every filter is off; the filters
    // are read again later (lazily), after they have seen the change themselves
    this.connect_sources()
  }

  // PHASE_5_4 iteration 2c (2C-01): every table a filter reads, also one a filter is given later (its source changed):
  // connected once each, when the filter changes
  connect_sources(): void {
    if (this._ri_sources == null) this._ri_sources = new Set<any>()
    for (const f of this.filters as any[]) {
      const s = f.source
      if (s == null || this._ri_sources.has(s)) continue
      this._ri_sources.add(s)
      this.connect(s.change, () => this.change_source())
    }
  }

  // PHASE_5_6_1 (rule 7 of the snapshots): while many controls are set together, the changes are collected and told once.
  // Whoever reads the selection in between gets the right one: nothing cached is used after a held change
  private _held?: boolean
  private _held_change?: boolean

  hold(): void {
    this._held = true
  }

  release(): void {
    if(!this._held) return
    this._held = false
    if(!this._held_change) return
    this._held_change = false
    const was_pending = (this.pending_filters ?? 0) > 0 || this._gave_no_rows === true
    this.update_counts()
    this._gave_no_rows = (this.pending_filters ?? 0) > 0
    this.changed_indices = true
    this.changed_booleans = true
    if(this._changed_values || this._changed_while_held || was_pending || (this.pending_filters ?? 0) > 0) this.change.emit()
    this._changed_while_held = false
  }

  // a read while held has counted some of the changes already
  private _changed_while_held?: boolean

  change_source(){
    for(let i=0; i < this.filters.length; i++){
      this.changed.add(i)
    }
    this.changed_indices = true
    this.changed_booleans = true
    if(this._held){
      this._held_change = true
      this._changed_while_held = true          // whatever the filters say, the table is another one
      return
    }
    this.change.emit()
  }

  // the counts for n rows, empty, and every filter to be counted again
  rebuild(n: number){
    const words = Math.ceil(n / 32)
    this.counts = new Int32Array(this._vectorize ? words * 8 : words * 32)
    this.old_values = []
    for(let i=0; i < this.filters.length; i++){
      this.changed.add(i)
    }
    this.counted_rows = n
  }

  // PHASE_5_6 group B (the PHASE_5_4 follow-up N1, found by Claude3.RI with his draft fix): the last selection given
  // out had no rows because a filter was pending. A read in between (the statistics refresh) may count the recovered
  // filter before the filter announces its change; the change must still be passed on, or the figures stay empty
  private _gave_no_rows?: boolean

  change_filter(i: number){
    // Until we add dependency trees, just eagerly compute the values, if all equal don't emit change
    this.connect_sources()
    this.changed.add(i)
    if(this._held){
      this._held_change = true
      this.changed_indices = true
      this.changed_booleans = true
      return
    }
    const was_pending = (this.pending_filters ?? 0) > 0 || this._gave_no_rows === true
    this.update_counts()
    this._gave_no_rows = (this.pending_filters ?? 0) > 0
    // iteration 4: a filter that becomes pending, or stops being pending, changes the selection (no rows while pending)
    // even when no count changed
    if(!this._changed_values && !was_pending && !((this.pending_filters ?? 0) > 0)){
      return
    }
    this.changed_indices = true
    this.changed_booleans = true
    this.change.emit()
  }

  resize_counts(new_length: number){
    // PHASE_5 group 8 (WG-D3): the counts grow keeping what the filters already counted; before, they were replaced
    // by new, empty ones, so a filter with more words than the others (a text query switched on after other cuts)
    // dropped those cuts, and removing them later lost rows
    const size = this._vectorize ? new_length*8 : new_length*32
    if(this.counts == null || this.counts.length < size){
      const grown = new Int32Array(size)
      if(this.counts != null){
        grown.set(this.counts)
      }
      this.counts = grown
    }
    return this.counts
  }

  update_counts(){
    // PHASE_5_4 stage 2 (B1, 7.4): for each filter the intersection keeps a snapshot of its effective pass (null: every
    // row passes - the filter is off, whatever `invert` says; else its own rows, complemented once when `invert` is
    // set). A change of any kind moves each row's count by (old pass - new pass), so any history of `active` and
    // `invert` gives the right counts; a filter's own bits are never changed.
    const {filters} = this
    this._changed_values = false
    const n = this.row_count()
    const rebuilt = n != null && n !== this.counted_rows
    if(rebuilt){
      this.rebuild(n!)
    }
    // PHASE_5_4 iteration 2b (stage 2 item 5, Claude20's case): a filter whose pass does not cover the table's rows has
    // not seen the table's new length yet (its own change comes later); it is counted then, not now with a pass of
    // another table
    const words_expected = n == null ? null : Math.ceil(n / 32)
    const pending: number[] = []
    for(const x of this.changed){
      const f = filters[x]
      let effective: Int32Array | null = null
      if(f.active){
        // PHASE_5 Batch 1 (WG-D2): no shared output buffer - a filter caches the array it returns
        let values_bits = f.as_bits(null)
        if(values_bits == null){
          values_bits = pack_booleans(f.v_compute(), null)
        }
        effective = f.invert ? complement(values_bits) : values_bits
      }
      // iteration 2c (2C-02): only the admitted lengths are counted (admitted_words); the statistics checks admit the same
      if(effective != null && words_expected != null && !admitted_words(effective.length, n!)){
        pending.push(x)
        continue
      }
      const old = this.old_values[x] ?? null
      if(old == null && effective == null){
        continue
      }
      const words = effective != null ? effective.length : old!.length
      const counts = this.resize_counts(words)
      // PHASE_5 Batch 1 (B1): every filter is counted, also after an earlier one has changed
      this._changed_values = (this._vectorize ? from_bits_8(old, effective, counts) : from_bits_32(old, effective, counts)) || this._changed_values;
      if(this.old_values.length <= x){
        this.old_values.length = x+1
      }
      this.old_values[x] = effective; // PHASE_5 Batch 1 v0.2 (review C2): the filter's array is kept, never written
    }
    this.changed.clear()
    for(const x of pending){
      this.changed.add(x)
    }
    this.pending_filters = pending.length
    this.pending_indices = pending
    // counts made again for a new length: the selection changed, whatever the filters say
    this._changed_values ||= rebuilt
    if(this._held && this._changed_values) this._changed_while_held = true
  }

  public v_compute(): boolean[]{
    let {cached_vector} = this
    if (!this.changed_booleans){
        return cached_vector
    }
    this.update_counts()
    const n_rows = this.row_count()
    if(this.counts == null){
      // PHASE_5 Batch 1 (WG-D1): no filter is active yet (a toggleable range alone, disabled): every row is selected
      this.resize_counts(Math.ceil((n_rows ?? 0) / 32))
    }
    let new_vector: boolean[] = this.cached_vector
    if (new_vector == null){
        new_vector = this._vectorize ? Array(this.counts.length * 4).fill(false) : Array(this.counts.length).fill(false)
    } else {
        new_vector.length = this._vectorize ? this.counts.length * 4: this.counts.length
    }
    if (this._vectorize){
      decode_8(this.counts, new_vector)
    } else{
      for(let i=0; i < this.counts.length; i++){
          new_vector[i] = !this.counts[i]
      }
    }
    if(n_rows != null){
      // PHASE_5 Batch 1 v0.2 (review C1): the counts have room for a multiple of 32 rows; the room after the last row
      // is not a row (it was selected when no filter, or only an inverted filter, excluded it)
      for(let i=n_rows; i < new_vector.length; i++){
        new_vector[i] = false
      }
    }
    // PHASE_5_4 iteration 3 (2C-01) and iteration 4 (final review, GPT49 finding 1): while any filter is pending (its
    // pass does not cover the table), the table gives no rows. Keeping its last pass would combine it with the other
    // filters' later changes into a selection that never existed. RIStatistics marks the table as not available, so
    // this is told apart from a valid empty selection
    if(this.pending_indices.length > 0){
      this._gave_no_rows = true
      new_vector.fill(false)
    }
    this.cached_vector = new_vector
    this.changed_booleans = this.pending_filters > 0      // read again until every filter has been counted
    return new_vector
  }

  // PHASE_5 Batch 1 v0.2 (review C1): the number of rows of the table the filters select from (null: not known);
  // filters on tables of different lengths cannot be intersected
  public row_count(): number | null {
    let n: number | null = null
    for(const f of this.filters as any[]){
      const m = f.source != null ? f.source.get_length() : (typeof f.row_count === "function" ? f.row_count() : null)
      if(m == null){
        continue
      }
      if(n != null && m !== n){
        throw new Error("LazyIntersectionFilter: its filters select from tables of different lengths (" + n + " and " + m + " rows)")
      }
      n = m
    }
    return n
  }

  public get_indices(): number[] {
    if(!this.changed_indices){
      return this.cached_indices
    }
    const first = 0
    const isSelected = this.v_compute()
    const last = isSelected.length
    const indicesAll = this.cached_indices ?? []
    indicesAll.length = 0
    for (let i = first; i < last; i++){
      if (isSelected[i]){
          indicesAll.push(i);
      }
    }    
    this.cached_indices = indicesAll
    this.changed_indices = this.pending_filters > 0
    return indicesAll
  }
}
