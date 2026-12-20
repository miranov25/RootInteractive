import {ColumnarDataSource} from "models/sources/columnar_data_source"
import {RIFilter} from "./RIFilter"
import * as p from "core/properties"

export namespace MultiSelectFilter {
  export type Attrs = p.AttrsOf<Props>

  export type Props = RIFilter.Props & {
    source: p.Property<ColumnarDataSource>
    selected: p.Property<string[]>
    mapping: p.Property<Record<string, number>>
    mask: p.Property<number>
    field:p.Property<string>
    how: p.Property<string>
    missing: p.Property<string>
    outside: p.Property<boolean>
    missing_code: p.Property<number | null>
  }
}

export interface MultiSelectFilter extends MultiSelectFilter.Attrs {}

// PHASE_5_4 stage 2 (proposal v0.4, 7.2, 7.3): a list control's rule. The modes (`how`) decide which rows are
// "selected"; `outside` keeps the other rows instead; a row whose code is `missing_code` is missing and follows
// `missing` ("include": kept, "reject": removed, "only": the missing rows alone). Without `missing_code` (raw bit
// masks) no row is missing. Every rule property invalidates both caches; the bits and vectors handed out are new
// arrays, never changed afterwards.
// PHASE_5_4 iteration 3 (R04 b): the entries of a list control (its `mapping` and the codes of its column) are made in
// Python at build; changing its `field` to another column in the page is not supported (the codes would be the
// other column's numbers, not entries). Its caches are invalidated, as for any property, but no entry is made again.
export class MultiSelectFilter extends RIFilter {
  properties: MultiSelectFilter.Props

  constructor(attrs?: Partial<MultiSelectFilter.Attrs>) {
    super(attrs)
  }

  static __name__ = "MultiSelectFilter"

  static {
    this.define<MultiSelectFilter.Props>(({Ref, Int, Array, String, Any, Boolean, Nullable})=>({
      source:  [Ref(ColumnarDataSource)],
      selected:    [ Array(String), [] ],
      mapping:    [Any],
      mask: [Int, -1],
      field: [String],
      how: [String, "any"],
      missing: [String, "include"],
      outside: [Boolean, false],
      missing_code: [Nullable(Int), null],
    }))
  }

  static MISSING_VALUES = ["include", "reject", "only"]

  private cached_vector: boolean[] | null
  private cached_bits: Int32Array | null
  private connected_source?: ColumnarDataSource | null

  initialize(){
    super.initialize()
    MultiSelectFilter.check_missing(this.missing)
    this.cached_vector = null
    this.cached_bits = null
  }

  static check_missing(value: unknown): void {
    if (!MultiSelectFilter.MISSING_VALUES.includes(value as string)) {
      throw new Error("MultiSelectFilter: missing=" + String(value) + " is not one of 'include', 'reject', 'only'")
    }
  }

  // an invalid `missing` is refused before anything changes, also when it is given as undefined (review R03)
  override setv(changed: any, options?: any): void {
    const has = changed instanceof Map ? changed.has("missing") : (changed != null && Object.prototype.hasOwnProperty.call(changed, "missing"))
    if (has) MultiSelectFilter.check_missing(changed instanceof Map ? changed.get("missing") : changed.missing)
    super.setv(changed, options)
  }

  connect_signals(): void {
    super.connect_signals()
    const {selected, mapping, mask, field, how, missing, outside, missing_code, active, source} = this.properties
    for (const prop of [selected, mapping, mask, field, how, missing, outside, missing_code, active]) {
      this.connect(prop.change, () => this.invalidate())
    }
    this.connect(source.change, () => { this.invalidate(); this.connect_source() })
    this.connect_source()
  }

  private connect_source(): void {
    const s = this.source
    if (s === this.connected_source) return
    this.connected_source = s
    if (s != null) this.connect(s.change, () => { if (this.source === s) this.invalidate() })
  }

  private invalidate(): void {
    this.cached_vector = null
    this.cached_bits = null
  }

  mark_dirty_widget(){
    this.invalidate()
  }

  mark_dirty_source(){
    this.invalidate()
  }

  // the rule, one function per row: 1 kept, 0 not
  private rule(): (x: number) => boolean {
    const {selected, mapping, how, missing, outside, missing_code} = this
    const mask = this.mask
    let sel: (x: number) => boolean
    if (how == "whitelist") {
      const codes = selected.map((a: string) => mapping[a]).filter((c: number) => c != null)
      if (missing_code == null) {
        // PHASE_5_4 iteration 2b (stage 2 item 2): raw values (a bit-mask control): every integer is valid, signed or
        // sparse: exact membership, no table indexed by the value (selecting -1 kept no row; 2**30 asked for 1 GiB)
        const set = new Set<number>(codes)
        sel = (x: number) => set.has(x)
      } else {
        // codes of a list control: 0 .. entries - 1
        const dense = codes.filter((c: number) => c >= 0)
        const top = dense.length ? Math.max(...dense) : -1
        const lut = new Uint8Array(top + 1)
        for (const c of dense) lut[c] = 1
        sel = (x: number) => x >= 0 && x <= top && lut[x] === 1
      }
    } else {
      const m = selected.map((a: string) => mapping[a]).reduce((acc: number, cur: number) => acc | cur, 0) & mask
      if (how == "any") sel = (x: number) => (x & m) != 0
      else if (how == "all") sel = (x: number) => (x & m) == m
      else if (how == "neither") sel = (x: number) => (x & m) == 0
      else if (how == "eq") sel = (x: number) => x == m
      else sel = (_x: number) => false
    }
    if (missing_code == null) {
      return outside ? (x: number) => !sel(x) : sel
    }
    const keepMissing = missing !== "reject"
    const only = missing === "only"
    return (x: number) => {
      if (x === missing_code) return keepMissing
      if (only) return false
      return outside ? !sel(x) : sel(x)
    }
  }

  // PHASE_5_4 iteration 3 (stage 2 item 9): a list control's codes are few (-2 outside the author's list, the code of
  // missing values, 0 .. entries - 1): the rule is decided once per code, and each row is a bounded table lookup instead
  // of a call of the rule (9.3 ms instead of 2.9 ms per million rows before PHASE_5_4); null for raw bit masks
  private code_table(keep: (x: number) => boolean): {lut: Uint8Array, low: number} | null {
    const {missing_code, mapping} = this
    if (missing_code == null) return null
    let top = -1
    for (const k in mapping) { const c = mapping[k]; if (Number.isInteger(c) && c > top) top = c }
    const low = Math.min(-2, missing_code)
    if (top - low > 1 << 20) return null
    const lut = new Uint8Array(top - low + 1)
    for (let c = low; c <= top; c++) lut[c - low] = keep(c) ? 1 : 0
    return {lut, low}
  }

  private column(): ArrayLike<number> {
    const col = this.source.get_column(this.field)
    if (col == null) throw new Error("MultiSelectFilter " + (this.name ?? "") + ": the column '" + this.field + "' is not in its table")
    return col as ArrayLike<number>
  }

  public as_bits(_arrOut: Int32Array | null): Int32Array | null {
    if (this.cached_bits != null && _arrOut == null) return this.cached_bits
    const col = this.column()
    const n = col.length
    const out = new Int32Array(Math.ceil(n / 32))
    const keep = this.rule()
    const table = this.code_table(keep)
    if (table != null) {
      const {lut, low} = table, size = lut.length
      for (let i = 0; i < n; i++) {
        const x = col[i], k = x - low
        if (k >= 0 && k < size ? lut[k] === 1 : keep(x)) out[i >> 5] |= (1 << (i & 31))
      }
    } else {
      for (let i = 0; i < n; i++) {
        if (keep(col[i])) out[i >> 5] |= (1 << (i & 31))
      }
    }
    if (_arrOut != null && _arrOut.length === out.length) { _arrOut.set(out); return _arrOut }
    this.cached_bits = out
    return out
  }

  public v_compute(): boolean[]{
    if (this.cached_vector != null) return this.cached_vector
    const col = this.column()
    const keep = this.rule()
    const out: boolean[] = Array(col.length)
    const table = this.code_table(keep)
    if (table != null) {
      const {lut, low} = table, size = lut.length
      for (let i = 0; i < col.length; i++) { const x = col[i], k = x - low; out[i] = k >= 0 && k < size ? lut[k] === 1 : keep(x) }
    } else {
      for (let i = 0; i < col.length; i++) out[i] = keep(col[i])
    }
    this.cached_vector = out
    return out
  }
}
