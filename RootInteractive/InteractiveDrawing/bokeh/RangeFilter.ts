import {ColumnarDataSource} from "models/sources/columnar_data_source"
import {RIFilter} from "./RIFilter"
import * as p from "core/properties"

// PHASE_5_4 stage 1 (proposal v0.4, sections 6.1, 6.5, 6.6): a range control keeps, in each state,
//   missing="include", outside=false  (+∅)  finite values inside the range, and missing values
//   missing="reject",  outside=false  (−∅)  finite values inside the range
//   missing="include", outside=true   (¬+∅) finite values outside the range, and missing values
//   missing="reject",  outside=true   (¬−∅) finite values outside the range
//   missing="only"                    (∅)   missing values only
// "missing" is a value that is not a finite number (NaN, +inf, -inf): (x - x) !== 0. "inside" is low <= x <= high.
// Off (active=false) is handled by the table's intersection, as before.

export namespace RangeFilter {
  export type Attrs = p.AttrsOf<Props>

  export type Props = RIFilter.Props & {
    source: p.Property<ColumnarDataSource>
    field: p.Property<string>
    range: p.Property<number[]>
    missing: p.Property<string>
    outside: p.Property<boolean>
    limits_from_data: p.Property<boolean>
    display: p.Property<any[]>
    display_kind: p.Property<string>
    bins: p.Property<number>
  }
}

export interface RangeFilter extends RangeFilter.Attrs {}

export class RangeFilter extends RIFilter {
  properties: RangeFilter.Props

  constructor(attrs?: Partial<RangeFilter.Attrs>) {
    super(attrs)
  }

  static __name__ = "RangeFilter"

  static {
    this.define<RangeFilter.Props>(({Ref, Number, String, Array, Boolean, AnyRef, Int})=>({
      source:  [Ref(ColumnarDataSource)],
      field: [String],
      range: [Array(Number)],
      missing: [String, "include"],
      outside: [Boolean, false],
      limits_from_data: [Boolean, false],
      display: [Array(AnyRef()), []],
      display_kind: [String, ""],
      bins: [Int, 30],
    }))
  }

  // two caches, each with its own validity (6.6): the bits for the intersection, the true/false vector
  private cached_vector: boolean[] | null
  private cached_values: Int32Array | null
  private valid_bits: boolean
  private valid_vector: boolean

  public index_low: number
  public index_high: number

  initialize(){
    super.initialize()
    this.cached_vector = null
    this.cached_values = null
    this.valid_bits = false
    this.valid_vector = false
    this.index_low = 0
    this.index_high = -1
  }

  connect_signals(): void {
    super.connect_signals()
    // the range keeps its connection as before (the fault "update never triggered" of the headless suite removes
    // exactly this line); the new properties connect the same way
    this.connect(this.properties.range.change, this.mark_dirty_widget);
    const {missing, outside, field, active, source} = this.properties
    for (const prop of [missing, outside, field, active]) {
      this.connect(prop.change, () => this.mark_dirty_widget())
    }
    this.connect(source.change, () => { this.mark_dirty_source(); this.connect_source() })
    this.connect_source()
  }

  private connected_source: ColumnarDataSource | null = null

  private connect_source(): void {
    const s = this.source
    if (s == null || s === this.connected_source) return
    this.connected_source = s
    this.connect(s.change, () => { if (this.source === s) { this.mark_dirty_source(); this.follow_data() } })
    const data = (s.properties as any).data
    if (data != null) this.connect(data.change, () => { if (this.source === s) { this.mark_dirty_source(); this.follow_data() } })
  }

  // PHASE_5_4 6.7 (C31): a control on a column computed in the browser takes the column's finite limits at the first
  // load, before the first selection, as Python's values would be used; after a revision the display follows and
  // no cut moves.
  private limits_done = false

  private ensure_limits(): void {
    if (this.limits_from_data && !this.limits_done) {
      this.limits_done = true
      this.apply_data_limits(true)
    }
  }

  private follow_data(): void {
    if (this.limits_from_data && this.limits_done) this.apply_data_limits(false)
  }

  private apply_data_limits(first: boolean): void {
    const col = this.source.get_column(this.field) as number[] | null
    if (col == null) return
    let lo = Infinity, hi = -Infinity
    for (let i = 0; i < col.length; i++) {
      const x = col[i]
      if ((x - x) === 0) { if (x < lo) lo = x; if (x > hi) hi = x }
    }
    let start: number, end: number, degenerate = false
    if (!(lo <= hi)) { start = 0; end = 1; degenerate = true }
    else if (lo === hi) {
      start = lo - 0.5; end = lo + 0.5; degenerate = true
      if (!(start < end) || !isFinite(start) || !isFinite(end)) {
        const d = 8 * Math.max(Math.abs(lo) * 2.220446049250313e-16, 5e-324)
        start = isFinite(lo - d) ? lo - d : lo; end = isFinite(lo + d) ? lo + d : lo
      }
    } else { start = lo; end = hi }
    let step = (end - start) / this.bins
    if (!(step > 0)) step = end - start
    const kind = this.display_kind
    if (kind === "slider" || kind === "range") {
      for (const w of this.display) {
        const attrs: any = {start, end, step, disabled: degenerate || w.disabled}
        if (first) attrs.value = kind === "slider" ? start / 2 + end / 2 : [start, end]
        w.setv(attrs)
      }
    }
    if (first && kind === "slider") {
      const v = start / 2 + end / 2
      this.setv({range: [v - 0.5 * step, v + 0.5 * step]}, {silent: true})
    }
    if (first && kind === "spinner") {
      this.setv({range: [start, end]}, {silent: true})
      const [a, b] = this.display
      const s = Math.max(step, 1e-16)
      a.setv({value: start, step: s, disabled: degenerate || a.disabled})
      b.setv({value: end, step: s, disabled: degenerate || b.disabled})
    }
  }

  mark_dirty_widget(){
    this.valid_bits = false
    this.valid_vector = false
  }

  mark_dirty_source(){
    this.valid_bits = false
    this.valid_vector = false
  }

  // the rule of one row, for the current state (6.5)
  private keep_rule(): (x: number) => boolean {
    const [low, high] = this.range
    const outside = this.outside
    const missing = this.missing
    if (missing === "only") return (x) => (x - x) !== 0
    if (missing === "reject") {
      if (!outside) return (x) => (x - x) === 0 && x >= low && x <= high
      return (x) => (x - x) === 0 && !(x >= low && x <= high)
    }
    if (!outside) return (x) => (x - x) !== 0 || (x >= low && x <= high)
    return (x) => (x - x) !== 0 || !(x >= low && x <= high)
  }

  public as_bits(_arrOut: Int32Array | null = null): Int32Array | null {
    this.ensure_limits()
    if (this.valid_bits) {
      return this.cached_values
    }
    const col = this.source.get_column(this.field) as number[]
    const n = this.source.get_length()!
    // new bits always go into a new buffer: bits handed out earlier are never changed (6.6)
    const out = new Int32Array(Math.ceil(n / 32))
    const keep = this.keep_rule()
    const index_low = this.index_low
    const index_high = this.index_high === -1 ? n : this.index_high
    let has_element = false
    for (let i = index_low; i < index_high; i++) {
      if (keep(col[i])) {
        has_element = true
        out[i >> 5] |= (1 << (i & 31))
      }
    }
    if (!has_element) {
      console.warn("Range empty: " + this.field)
    }
    this.cached_values = out
    this.valid_bits = true
    return out
  }

  public v_compute(): boolean[] {
    this.ensure_limits()
    if (this.valid_vector && this.cached_vector != null) {
      return this.cached_vector
    }
    const col = this.source.get_column(this.field) as number[]
    const n = this.source.get_length()!
    const out: boolean[] = Array(n).fill(false)
    const keep = this.keep_rule()
    const index_low = this.index_low
    const index_high = this.index_high === -1 ? n : this.index_high
    let has_element = false
    for (let i = index_low; i < index_high; i++) {
      const a = keep(col[i])
      out[i] = a
      has_element ||= a
    }
    if (!has_element) {
      console.warn("Range empty: " + this.field)
    }
    this.cached_vector = out
    this.valid_vector = true
    return out
  }
}
