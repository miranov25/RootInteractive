// PHASE_5_4 stage 3 (proposal v0.4, section 8; Claude10.RI 2026-12-18): how many rows each control and each table
// keeps, read from what each table's intersection of filters already holds - no second scan of the rules.
//
// In plain words. For a table of N rows the intersection keeps, per row i, r(i) = the number of its filters that
// reject row i, and per filter its effective pass (null when the filter is off; complemented when `invert` is set).
// From these, for each table and each of its controls j:
//   selected (table) = the rows with r(i) = 0                      (the table line, exact)
//   selected j       = the rows control j keeps by its whole rule   (N when off)
//   rejected j       = N - selected j
//   missing j        = the rows whose value in its column is missing, whatever the state ("n/a" for the text query
//                      and raw bit masks)
//   only here j      = the rows with r(i) = 1 that control j rejects: what comes back when j alone is switched off
//                      (computed only when a selection table shows it: `only_here`)
// The numbers are written after every change of a filter, of a popup's state, of an intersection or of a table's data
// (also when the intersection emits nothing: 8.2), once per burst of changes (a microtask), and only where a text
// differs.
//
// The model holds the ids of the models it reads and writes, not references to them, and finds them in its document
// at the first refresh: a reference would make every control, popup and table reachable from any element that shows
// a number, and `select` on a part of the layout would then return models of the whole page.
import {Model} from "model"
import type * as p from "core/properties"

export namespace RIStatistics {
  export type Attrs = p.AttrsOf<Props>

  export type Props = Model.Props & {
    table_names: p.Property<string[]>
    intersections: p.Property<string[]>
    table_lines: p.Property<string[]>
    all_rows: p.Property<number[]>
    control_names: p.Property<string[]>
    control_tables: p.Property<number[]>
    filters: p.Property<string[]>
    popups: p.Property<string[]>
    texts: p.Property<string[]>
    table_rows: p.Property<number[]>
    table_source: p.Property<string>
    only_here: p.Property<boolean>
  }
}

export interface RIStatistics extends RIStatistics.Attrs {}

function popcount(x: number): number {
  x = x - ((x >>> 1) & 0x55555555)
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333)
  return Math.imul((x + (x >>> 4)) & 0x0F0F0F0F, 0x01010101) >>> 24
}

// the low `rest` bits of a word (rest = 1 .. 31)
function low_bits(rest: number): number {
  return rest === 0 ? -1 : ((1 << rest) - 1) | 0
}

// the number of set bits among the first n rows of a packed array (rows past its end count as not set)
function count_bits(bits: Int32Array, n: number): number {
  const full = Math.min(n >>> 5, bits.length), rest = n & 31
  let c = 0
  for (let i = 0; i < full; i++) c += popcount(bits[i])
  if (rest && full < bits.length && full === n >>> 5) c += popcount(bits[full] & low_bits(rest))
  return c
}

// the number of rows i < n set in `one` and not set in `pass`
function count_rejected(one: Int32Array, pass: Int32Array, n: number): number {
  const words = Math.ceil(n / 32)
  let c = 0
  for (let i = 0; i < words; i++) {
    let w = one[i] & ~(i < pass.length ? pass[i] : 0)
    if (i === words - 1 && (n & 31)) w &= low_bits(n & 31)
    c += popcount(w)
  }
  return c
}

// digits grouped by three with a narrow no-break space (8.3: "789 400 / 1 000 000")
function grouped(n: number): string {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f")
}

type MissingCache = {column: any, length: number, value: number | null}

export class RIStatistics extends Model {
  properties: RIStatistics.Props

  constructor(attrs?: Partial<RIStatistics.Attrs>) {
    super(attrs)
  }

  static __name__ = "RIStatistics"

  static {
    // the model ids of what is read and written ("" for none)
    this.define<RIStatistics.Props>(({Array, String, Int, Boolean}) => ({
      table_names:    [Array(String), []],
      intersections:  [Array(String), []],
      table_lines:    [Array(String), []],
      all_rows:       [Array(Int), []],
      control_names:  [Array(String), []],
      control_tables: [Array(Int), []],
      filters:        [Array(String), []],
      popups:         [Array(String), []],
      texts:          [Array(String), []],
      table_rows:     [Array(Int), []],
      table_source:   [String, ""],
      only_here:      [Boolean, false],
    }))
  }

  // 8.3: below 1000 the exact number; from 1000 three significant digits, rounded half up on the integer, with k, M
  // or G chosen after rounding (999 500 -> 1M), trailing zeros dropped (812 400 -> 812k, 3 100 -> 3.1k)
  static format_count(count: number): string {
    const n = Math.round(count)
    if (!(n >= 1000)) return String(n)
    const drop = String(n).length - 3
    const scale_drop = 10 ** drop
    let q = Math.floor(n / scale_drop)
    if (2 * (n - q * scale_drop) >= scale_drop) q += 1
    const kept = q * scale_drop
    const units: [string, number][] = [["k", 1e3], ["M", 1e6], ["G", 1e9]]
    let k = 0
    while (k < units.length - 1 && kept >= units[k][1] * 1000) k++
    const [unit, scale] = units[k]
    const whole = Math.floor(kept / scale)
    const tail = String(kept - whole * scale).padStart(String(scale).length - 1, "0").replace(/0+$/, "")
    return String(whole) + (tail ? "." + tail : "") + unit
  }

  // the title-row numbers of a control (8.3): "sel 812k ∅3.1k"; off: only "∅3.1k"; no "∅" when nothing is missing
  static title_text(selected: number, missing: number | null, off: boolean): string {
    const parts: string[] = off ? [] : ["sel " + RIStatistics.format_count(selected)]
    if (missing) parts.push("\u2205" + RIStatistics.format_count(missing))
    return parts.join(" ")
  }

  // no field initializers: connect_signals() runs inside the base constructor, before they would run
  private _ri_pending?: boolean
  private _ri_sources?: Set<any>
  private _ri_missing?: Map<any, MissingCache>
  // the models found by their ids (null: not in the document)
  private _ri_m?: {filters: any[], popups: any[], texts: any[], lines: any[], intersections: any[], source: any}

  connect_signals(): void {
    super.connect_signals()
    this._ri_sources = new Set()
    this._ri_missing = new Map()
    this.schedule()                      // the first load (8.2), also with every control off
  }

  // the models by their ids, once the model is in its document; then the connections (8.2)
  private resolve(): boolean {
    if (this._ri_m != null) return true
    const doc = this.document
    if (doc == null) return false
    const get = (id: string) => id ? doc.get_model_by_id(id) : null
    const m = {filters: this.filters.map(get), popups: this.popups.map(get), texts: this.texts.map(get),
               lines: this.table_lines.map(get), intersections: this.intersections.map(get), source: get(this.table_source)}
    this._ri_m = m
    const schedule = () => this.schedule()
    for (const f of m.filters) {
      if (f != null) this.connect(f.change, () => { this.connect_sources(); this.schedule() })
    }
    for (const pp of m.popups) {
      const label = pp?.properties?.label
      if (label != null) this.connect(label.change, schedule)
    }
    for (const x of m.intersections) {
      if (x != null) this.connect(x.change, schedule)
    }
    this.connect_sources()
    return true
  }

  // every table a filter reads (a table replaced later is connected when its filter changes)
  private connect_sources(): void {
    for (const f of this._ri_m!.filters) {
      const s = f?.source
      if (s == null || this._ri_sources!.has(s)) continue
      this._ri_sources!.add(s)
      const slot = () => { this._ri_missing!.clear(); this.schedule() }
      this.connect(s.change, slot)
      const data = s.properties?.data
      if (data != null) this.connect(data.change, slot)
      if (s.streaming != null) this.connect(s.streaming, slot)
      if (s.patching != null) this.connect(s.patching, slot)
    }
  }

  // once per burst of changes, after every listener of the change (the intersection's own) has run
  schedule(): void {
    if (this._ri_pending) return
    this._ri_pending = true
    Promise.resolve().then(() => {
      this._ri_pending = false
      if (!this.resolve()) {             // not yet in a document: a little later
        setTimeout(() => this.schedule(), 10)
        return
      }
      try {
        this.refresh()
      } catch (e) {
        console.warn("RIStatistics: the numbers could not be computed: " + String((e as any)?.message ?? e))
      }
    })
  }

  // the missing values of a control's column, whatever its state (null: "n/a")
  private missing_of(f: any): number | null {
    const coded = "missing_code" in f.properties
    if (coded ? f.missing_code == null : !("range" in f.properties)) return null
    const col = f.source?.get_column(f.field)
    if (col == null) return null
    const cached = this._ri_missing!.get(f)
    if (cached != null && cached.column === col && cached.length === col.length) return cached.value
    let c = 0
    if (coded) {
      const code = f.missing_code
      for (let i = 0; i < col.length; i++) if (col[i] === code) c++
    } else {
      for (let i = 0; i < col.length; i++) { const x = col[i]; if ((x - x) !== 0) c++ }
    }
    this._ri_missing!.set(f, {column: col, length: col.length, value: c})
    return c
  }

  private static set_text(m: any, text: string): void {
    if (m != null && (m as any).text !== text) (m as any).text = text
  }

  refresh(): void {
    const {control_tables} = this
    const {filters, intersections, popups, texts, lines} = this._ri_m!
    const sel: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const rej: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const only: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const miss: (number | null)[] = filters.map((f) => f == null ? null : this.missing_of(f))
    const table_sel: (number | null)[] = [], table_all: (number | null)[] = []
    for (let t = 0; t < intersections.length; t++) {
      const x = intersections[t]
      if (x == null) { table_sel.push(null); table_all.push(null); continue }
      x.v_compute()                       // the counts and the effective passes, brought up to date
      const n: number | null = x.row_count()
      table_sel.push(null); table_all.push(n)
      if (n == null) continue
      const counts: Int32Array | null = x.counts ?? null
      const r: Uint8Array | Int32Array | null = counts == null ? null
        : x._vectorize ? new Uint8Array(counts.buffer, counts.byteOffset, counts.length * 4) : counts
      let selected = 0
      const one = this.only_here ? new Int32Array(Math.ceil(n / 32)) : null
      if (r == null) {
        selected = n
      } else {
        const m = Math.min(n, r.length)
        for (let i = 0; i < m; i++) {
          const c = r[i]
          if (c === 0) selected++
          else if (c === 1 && one != null) one[i >> 5] |= 1 << (i & 31)
        }
        selected += n - m                 // rows no filter has counted yet are kept
      }
      table_sel[t] = selected
      for (let k = 0; k < filters.length; k++) {
        if (control_tables[k] !== t || filters[k] == null) continue
        const j = x.filters.indexOf(filters[k])
        const pass: Int32Array | null = j >= 0 ? (x.old_values[j] ?? null) : null
        sel[k] = pass == null ? n : count_bits(pass, n)
        rej[k] = n - sel[k]!
        if (one != null) only[k] = pass == null ? 0 : count_rejected(one, pass, n)
      }
    }
    // the title rows and the table lines
    for (let k = 0; k < filters.length; k++) {
      if (sel[k] == null) continue
      RIStatistics.set_text(texts[k], RIStatistics.title_text(sel[k]!, miss[k], !filters[k].active))
    }
    for (let t = 0; t < intersections.length; t++) {
      if (table_sel[t] == null) continue
      RIStatistics.set_text(lines[t],
                            `${this.table_names[t]}: ${grouped(table_sel[t]!)} / ${grouped(table_all[t]!)} selected`)
    }
    // the selection table: exact numbers, the popup's state, and one row "all controls" per table
    const source = this._ri_m!.source
    if (source == null) return
    const data = source.data as any
    const names = ["state", "missing", "selected", "rejected", "only_here"]
    const cols: {[k: string]: any[]} = {}
    for (const name of names) cols[name] = globalThis.Array.from(data[name] ?? [])
    const put = (row: number, values: {[k: string]: string}) => {
      if (row < 0) return
      for (const name of names) if (name in values) cols[name][row] = values[name]
    }
    const exact = (v: number | null) => v == null ? "n/a" : String(v)
    for (let k = 0; k < filters.length; k++) {
      if (sel[k] == null) continue
      const pp = popups[k]
      put(this.table_rows[k], {state: pp != null ? String(pp.label) : (filters[k].active ? "on" : "off"),
                               missing: exact(miss[k]), selected: exact(sel[k]), rejected: exact(rej[k]),
                               only_here: this.only_here ? exact(only[k]) : "n/a"})
    }
    for (let t = 0; t < intersections.length; t++) {
      if (table_sel[t] == null) continue
      put(this.all_rows[t], {selected: String(table_sel[t]), rejected: String(table_all[t]! - table_sel[t]!)})
    }
    let changed = false
    for (const name of names) {
      const old = data[name]
      if (old == null || old.length !== cols[name].length || cols[name].some((v, i) => v !== old[i])) changed = true
    }
    if (changed) source.data = {...data, ...cols}
  }
}
