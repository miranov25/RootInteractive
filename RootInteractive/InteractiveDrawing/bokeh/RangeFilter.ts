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
    limits_type: p.Property<string>
    degenerate: p.Property<boolean>
    single: p.Property<boolean>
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
      limits_type: [String, "auto"],
      degenerate: [Boolean, false],
      // PHASE_5_6 delivery 2 v0.4 (the Architect: "a safety margin, <= value + rounding"): a column of 32-bit numbers holds
      // 0.3 as 0.300000012. The limits are rounded in the same way, so that a slider at 0.3 keeps the rows with 0.3
      single: [Boolean, false],
    }))
  }

  // review H05: only these three values; anything else is refused with an error naming it, before any change
  static readonly MISSING_VALUES = ["include", "reject", "only"]

  private static check_missing(value: unknown): void {
    if (!RangeFilter.MISSING_VALUES.includes(value as string))
      throw new Error(`RangeFilter: missing=${JSON.stringify(value)} is not one of 'include', 'reject', 'only'`)
  }

  override setv(changed: any, options: any = {}): void {
    // iteration 3 (R03): an option given with the value undefined is checked too, before anything changes (before, it
    // was let through to the base class, which refused it after setting the other options of the same call)
    let v: unknown = undefined, given = false
    if (changed instanceof Map) {
      for (const [k, x] of changed) if (k === "missing" || (k as any)?.attr === "missing") { v = x; given = true }
    } else if (changed != null && typeof changed === "object" && "missing" in changed) { v = changed.missing; given = true }
    if (given) RangeFilter.check_missing(v)
    super.setv(changed, options)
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
    RangeFilter.check_missing(this.missing)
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
    // a new table (review H06): one live connection, to the new table only, and its limits shown
    this.connect(source.change, () => { this.mark_dirty_source(); this.connect_source(); this.follow_data() })
    // iteration 3 (R04, stage 1b review): a new column - the editors take the new column's limits and whether they can
    // be moved (a constant column: they cannot); the saved cut does not move
    this.connect(field.change, () => { this.mark_dirty_source(); this.follow_column() })
    this.connect_source()
  }

  // no field initializers: connect_signals() runs inside the base constructor, before they would run (and they would
  // then reset what it set)
  private connected_source?: ColumnarDataSource | null
  private source_slots?: [any, () => void][]

  private connect_source(): void {
    const s = this.source
    if (s === this.connected_source) return
    for (const [signal, slot] of this.source_slots ?? []) this.disconnect(signal, slot)
    this.source_slots = []
    this.connected_source = s
    if (s == null) return
    const slot = () => { this.mark_dirty_source(); this.follow_data() }
    this.connect(s.change, slot)
    this.source_slots.push([s.change, slot])
    const data = (s.properties as any).data
    if (data != null) {
      this.connect(data.change, slot)
      this.source_slots.push([data.change, slot])
    }
  }

  // PHASE_5_4 6.7 (C31): a control on a column computed in the browser takes the column's finite limits at the first
  // load, before the first selection, as Python's values would be used; after a revision the display follows and
  // no cut moves. Review H01, H02, H06 (stage 1b v0.2): the same rule as Python's sliderLimits and _padConstant (a
  // constant keeps its rows, the single slider stands on it; `unique` divides the span by the distinct values; a
  // span wider than the largest double is not cut and not editable); the limits are taken only once the column is
  // there; whether the editors can be moved follows the data at every revision.
  private limits_done?: boolean

  private ensure_limits(): void {
    if (this.limits_from_data && !this.limits_done && this.apply_data_limits(true)) this.limits_done = true
  }

  private follow_column(): void {
    if (this.source?.get_column(this.field) == null) return
    if (this.apply_data_limits(false)) this.limits_done = true
  }

  private follow_data(): void {
    if (this.limits_from_data && this.limits_done) this.apply_data_limits(false)
  }

  // the float spacing next to a >= 0 (the smallest step from a to the next larger double)
  private static spacing_up(a: number): number {
    const f = new Float64Array([a]), u = new Uint32Array(f.buffer)      // little-endian: u[0] low word, u[1] high
    if (u[0] === 0xFFFFFFFF) { u[0] = 0; u[1] += 1 } else u[0] += 1
    return f[0] - a
  }

  // Python's _padConstant: [v - 0.5, v + 0.5] when those differ; else 4 float spacings on each side, one-sided at
  // the largest double (the midpoint is then not v: the single slider stands on v itself)
  static pad_constant(v: number): [number, number] {
    let lo = v - 0.5, hi = v + 0.5
    if (lo !== hi && isFinite(lo) && isFinite(hi)) return [lo, hi]
    const a = Math.abs(v)
    let spacing = RangeFilter.spacing_up(a)
    if (!isFinite(spacing)) {                     // at the largest double: the spacing below it
      const f = new Float64Array([a]), u = new Uint32Array(f.buffer)
      if (u[0] === 0) { u[0] = 0xFFFFFFFF; u[1] -= 1 } else u[0] -= 1
      spacing = a - f[0]
    }
    const d = 4 * spacing
    lo = v - d; hi = v + d
    if (!isFinite(hi)) { lo = v - 2 * d; hi = v }
    if (!isFinite(lo)) { lo = v; hi = v + 2 * d }
    return [lo, hi]
  }

  // start, end, step, where a single slider stands, and whether the editors cannot be moved; null without the column
  public data_limits(): {start: number, end: number, step: number, centre: number, degenerate: boolean,
                         refused: boolean} | null {
    const col = this.source.get_column(this.field) as ArrayLike<number> | null
    if (col == null) return null
    const seen = this.limits_type === "unique" ? new Set<number>() : null
    let lo = Infinity, hi = -Infinity
    for (let i = 0; i < col.length; i++) {
      const x = col[i]
      if ((x - x) === 0) { if (x < lo) lo = x; if (x > hi) hi = x; if (seen != null) seen.add(x) }
    }
    const bins = this.bins
    if (!(lo <= hi)) return {start: 0, end: 1, step: 1 / bins, centre: 0.5, degenerate: true, refused: false}
    if (lo === hi) {
      const [start, end] = RangeFilter.pad_constant(lo)
      return {start, end, step: (end - start) / bins, centre: lo, degenerate: true, refused: false}
    }
    const span = hi - lo
    if (!isFinite(span)) {
      // wider than the largest double (Python refuses such a column by name): the true ends, a finite step, no cut
      // and no editing
      console.warn(`RangeFilter: the span of '${this.field}' (${lo} to ${hi}) is wider than the largest double; ` +
                   `the control keeps every row and cannot be edited`)
      // iteration 3 (R01): with one bin, hi/bins - lo/bins is itself wider than the largest double: the largest one
      let wide = hi / bins - lo / bins
      if (!isFinite(wide)) wide = Number.MAX_VALUE
      return {start: lo, end: hi, step: wide, centre: lo / 2 + hi / 2, degenerate: true, refused: true}
    }
    let step = seen != null && seen.size > 1 ? span / (seen.size - 1) : span / bins
    if (!(step > 0)) step = Math.min(span, 5e-324)
    return {start: lo, end: hi, step, centre: lo / 2 + hi / 2, degenerate: false, refused: false}
  }

  private apply_data_limits(first: boolean): boolean {
    const g = this.data_limits()
    if (g == null) return false
    const {start, end, step, centre, degenerate, refused} = g
    const disabled = degenerate || !this.active      // off stays off; on, the data decide
    this.setv({degenerate}, {silent: true})
    const kind = this.display_kind
    if (kind === "slider" || kind === "range") {
      for (const w of this.display) {
        const attrs: any = {start, end, step, disabled}
        if (first) attrs.value = kind === "slider" ? centre : [start, end]
        w.setv(attrs)
      }
      if (first && kind === "slider") {
        const lo = centre - 0.5 * step, hi = centre + 0.5 * step
        this.setv({range: refused ? [start, end] : [isFinite(lo) ? lo : start, isFinite(hi) ? hi : end]},
                  {silent: true})
      }
    }
    if (kind === "spinner") {
      const [a, b] = this.display
      if (first) {
        this.setv({range: [start, end]}, {silent: true})
        const s = Math.max(step, 1e-16)
        a.setv({value: start, step: s, disabled})
        b.setv({value: end, step: s, disabled})
      } else {
        a.setv({disabled}); b.setv({disabled})        // the entered cut and its step stay (approved rule)
      }
    }
    return true
  }

  private column_or_error(): ArrayLike<number> {
    const col = this.source.get_column(this.field) as ArrayLike<number> | null
    if (col == null)
      throw new Error(`RangeFilter ${this.name ?? ""}: the column '${this.field}' is not in its table`)
    return col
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
    if (this.single) {
      const keep = this.rule_of(Math.fround(this.range[0]), Math.fround(this.range[1]))
      return (x) => keep(Math.fround(x))
    }
    return this.rule_of(this.range[0], this.range[1])
  }

  private rule_of(low: number, high: number): (x: number) => boolean {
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
    const col = this.column_or_error()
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
    const col = this.column_or_error()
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
