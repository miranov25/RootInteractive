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
//
// Self-consistency checks (PHASE_5_4 stage 4; Claude10.RI 2026-12-18; the stage 3 review, section 5). The numbers
// can be computed in two independent ways; after each refresh they are compared. `check_mode`, or a value of
// `RI_STATISTICS_CHECK` set in the browser's console ("off", "basic", "full"), chooses the level:
//   off   no count is checked; the association is (below);
//   basic (the default) what the refresh has computed anyway, in the same pass over the rows:
//         - every model id names a model of the page (a control without its filter is a named problem);
//         - shapes and bounds: each pass has one word per 32 rows; 0 <= selected <= N; only here <= rejected; an off
//           control keeps N; the table keeps no more rows than any of its controls;
//         - [1] the sum of r(i) over the rows equals the sum of the filters' rejected rows;
//         - [2] the rows with r(i) = 0 are the rows of the table's selection vector (cached_vector);
//         - [3] the "only here" counts add up to the rows with r(i) = 1;
//         - [6] a control set to "missing only", on, not inverted and not "outside", keeps as many rows as are
//           missing;
//   full  (debug, and in the test harness) also, with new arrays, never the intersection's own:
//         - [4] r(i) counted again, row by row, from each filter's current pass;
//         - [5] the pass the intersection remembers for each filter equals the filter's current pass;
//         - "only here" counted again row by row; the missing count scanned again without the cache.
// The unused rows of the last 32-row word never count. A check never changes a count, a pass or a selection.
//
// PHASE_5_4 iteration 3 (S4-09: what each mode relies on, and when a number is not shown):
// - In every mode, also "off": every control's filter and every table's intersection must be in the page, each
//   control's filter must be the one its popup sets (the filter given to the popup's menu callback at build: the one
//   identity that does not depend on this model's ids), each control's filter must be in its table's intersection,
//   and every filter's pass must cover the table. Otherwise the affected numbers show "⚠ n/a" (a control: its title
//   and its row of the selection table; a table: its line, every title and row of its controls, and its "all
//   controls" row) and a problem names the cause; an intersection that fails when computed makes its table n/a, not
//   the whole page. A table whose selection is incomplete gives no rows until it is complete (LazyIntersectionFilter;
//   iteration 4), never a partial one.
// - basic relies on the intersection's own counts r(i) and remembered passes; it is independent of the filters' rules
//   (it never runs a rule) but not of the counts, so a count and a pass that are wrong together in the same way pass.
//   Each remembered pass is counted once per refresh (the count of a control's pass is reused for [1]).
// - full is independent of the intersection's state: it makes every pass again from the filter ([4], [5]), counts
//   r(i) again into a new array, and scans the missing values without the cache; it still uses the filters' own rules
//   (a wrong rule gives the same wrong rows both ways: the invariance tests compare with numpy for that).
// - [3] ("only here") is checked only when the selection table shows it (`only_here`) and every filter of the table
//   is a control of this model (a filter without a control has no "only here" count).
// - The counts r(i) have two layouts (LazyIntersectionFilter._vectorize): one byte per row for fewer than 256
//   filters, else one 32-bit integer per row; both are read the same way here.
// - A table is not instrumented (no line, no numbers) when it has no control of its own: a joined view has none.
// - Test pages run the full mode, except the speed tests (basic, as users' pages) and the tests that put faults in on
//   purpose (off, or the mode their fault needs, named in the test).
// - `missing_scans` counts the scans that filled the cache of missing counts (not the full mode's extra scans);
//   `RIStatistics.bit_counts` counts every count of a pass's bits.
// A problem is written once to the console ("RIStatistics check failed: ..."), kept in `ri_problems` (the test
// harness fails a test on it) and marked by "⚠" on the table's line; all of this is cleared when a later refresh
// finds no problem.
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
    check_mode: p.Property<string>
    extra_lines: p.Property<string[]>
    extra_line_tables: p.Property<number[]>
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

// PHASE_5_4 iteration 3 (S4-07): how often a pass's bits were counted (read by the tests through
// RIStatistics.bit_counts: the basic check counts each remembered pass once per refresh)
let bit_counts = 0

// the number of set bits among the first n rows of a packed array (rows past its end count as not set)
function count_bits(bits: Int32Array, n: number): number {
  bit_counts++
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

// what was counted in one column: its length when counted, and the count per rule ("range": not finite; "code:-1": the
// list code of missing values)
type MissingCounts = {length: number, counts: Map<string, number>}

const CHECK_PREFIX = "RIStatistics check failed: "

// PHASE_5_4 iteration 2c (review item 2C-02): the packed lengths of a filter's pass for n rows that the intersection
// counts (LazyIntersectionFilter.admitted_words, the same rule): ceil(n/32) or floor(n/32) + 1 words
function admitted_words(words: number, n: number): boolean {
  return words === Math.ceil(n / 32) || words === Math.floor(n / 32) + 1
}

export class RIStatistics extends Model {
  properties: RIStatistics.Props

  constructor(attrs?: Partial<RIStatistics.Attrs>) {
    super(attrs)
  }

  static __name__ = "RIStatistics"

  static get bit_counts(): number { return bit_counts }

  // PHASE_5_4 iteration 3 (2C-11): the filter a control's popup sets - the filter given to the popup's menu callback
  // at build, the one source of a control's identity that does not depend on this model's ids (null: no popup, or a
  // popup without such a callback)
  private static popup_filter(pp: any): any {
    const cbs = pp?.js_event_callbacks?.["menu_item_click"] ?? []
    for (const cb of cbs) {
      const args = cb?.args
      const f = args instanceof Map ? args.get("filter") : args?.filter
      if (f != null) return f
    }
    return null
  }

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
      check_mode:     [String, "basic"],
      // PHASE_5_4 iteration 2c (2C-12): more views of a table's line, one in every other tab that holds a control of
      // the table (the line itself is in the first); each shows the same text
      extra_lines:       [Array(String), []],
      extra_line_tables: [Array(Int), []],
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
  // stage 4 (the stage 3 review, items 1 and 6): the missing counts per column array and rule; a column shared by
  // two controls is scanned once; a table's change forgets only that table's columns
  private _ri_missing?: WeakMap<any, MissingCounts>
  private _ri_columns_of?: Map<any, Map<string, any>>
  // the models found by their ids (null: not in the document)
  private _ri_m?: {filters: any[], popups: any[], texts: any[], lines: any[], intersections: any[], source: any, extra: any[]}
  private _ri_reported?: string
  // what the last check found (empty: nothing), how often the checks ran, how often a column was scanned for its
  // missing values (read by the tests)
  ri_problems: string[]
  check_runs: number
  missing_scans: number

  connect_signals(): void {
    super.connect_signals()
    this._ri_sources = new Set()
    this._ri_missing = new WeakMap()
    this._ri_columns_of = new Map()
    this.ri_problems = []
    this.check_runs = 0
    this.missing_scans = 0
    // PHASE_5_4 iteration 2c (2C-11): the model's ids changed (a table's intersection, a control's filter, ...): the
    // models are found again, and the association is checked again at the next refresh
    for (const prop of ["intersections", "filters", "table_lines", "popups", "texts", "table_source", "control_tables", "extra_lines"]) {
      const q = (this.properties as any)[prop]
      if (q != null) this.connect(q.change, () => { this._ri_m = undefined; this.schedule() })
    }
    this.schedule()                      // the first load (8.2), also with every control off
  }

  // the models by their ids, once the model is in its document; then the connections (8.2)
  private resolve(): boolean {
    if (this._ri_m != null) return true
    const doc = this.document
    if (doc == null) return false
    const get = (id: string) => id ? doc.get_model_by_id(id) : null
    const m = {filters: this.filters.map(get), popups: this.popups.map(get), texts: this.texts.map(get),
               lines: this.table_lines.map(get), intersections: this.intersections.map(get), source: get(this.table_source),
               extra: this.extra_lines.map(get)}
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
      const slot = () => { this.forget_columns(s); this.schedule() }
      // PHASE_5_4 iteration 2b (S4-01): also the tables it reads through (an alias table reads its source's columns):
      // a change notified on the table that holds the arrays forgets the counts of the filter's own table
      for (let m = s, depth = 0; m != null && depth < 8; m = m.source, depth++) {
        this.connect(m.change, slot)
        const data = m.properties?.data
        if (data != null) this.connect(data.change, slot)
        if (m.streaming != null) this.connect(m.streaming, slot)
        if (m.patching != null) this.connect(m.patching, slot)
      }
    }
  }

  // a table changed (its data revised, streamed, patched, or changed in place): its columns are counted again
  private forget_columns(s: any): void {
    const columns = this._ri_columns_of!.get(s)
    if (columns == null) return
    for (const col of columns.values()) this._ri_missing!.delete(col)
    columns.clear()
  }

  // once per burst of changes, after every listener of the change (the intersection's own) has run
  // PHASE_5_6_1 (rule 7 of the snapshots): while many controls are set together, the numbers wait for the last one
  private _ri_held?: boolean
  private _ri_waiting?: boolean

  hold(): void {
    this._ri_held = true
  }

  release(): void {
    this._ri_held = false
    if (this._ri_waiting) this.schedule()
    this._ri_waiting = false
  }

  schedule(): void {
    if (this._ri_held) {
      this._ri_waiting = true
      return
    }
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
        // never swallowed: a refresh that fails is a problem the test harness sees, and every table line says so;
        // iteration 3 (2C-11): no number is left standing either - every control shows that it is not available
        this.publish([`refresh: the numbers could not be computed: ${String((e as any)?.message ?? e)}`])
        for (const line of [...this._ri_m!.lines, ...this._ri_m!.extra]) {
          if (line != null && !String(line.text).startsWith("\u26a0")) line.text = "\u26a0 " + line.text
        }
        for (const t of this._ri_m!.texts) RIStatistics.set_text(t, "\u26a0 n/a")
        this.publish_unavailable()          // iteration 4 (GPT49 finding 2): and every number of the selection table
      }
    })
  }

  // the level of the checks: the console's RI_STATISTICS_CHECK, else the page's check_mode
  mode(): string {
    const g = (globalThis as any).RI_STATISTICS_CHECK
    return g === "off" || g === "basic" || g === "full" ? g : this.check_mode
  }

  // the rule of a control's missing values ("range", "code:<code>"), or null: "n/a"
  private static missing_rule(f: any): string | null {
    if ("missing_code" in f.properties) return f.missing_code == null ? null : "code:" + f.missing_code
    return "range" in f.properties ? "range" : null
  }

  private static count_missing(col: any, rule: string): number {
    let c = 0
    if (rule === "range") {
      for (let i = 0; i < col.length; i++) { const x = col[i]; if ((x - x) !== 0) c++ }
    } else {
      const code = Number(rule.slice(5))
      for (let i = 0; i < col.length; i++) if (col[i] === code) c++
    }
    return c
  }

  // the missing values of a control's column, whatever its state (null: "n/a"). Cached per column array and rule:
  // a new code of missing values (the stage 3 review, item 1) or a new column array is counted again; a slider move
  // is not. `fresh` scans without the cache (the full check).
  private missing_of(f: any, fresh: boolean = false): number | null {
    const rule = RIStatistics.missing_rule(f)
    if (rule == null) return null
    const col = f.source?.get_column(f.field)
    if (col == null) return null
    if (fresh) return RIStatistics.count_missing(col, rule)
    // PHASE_5_4 iteration 2b (S4-01): every table that reads a column array is registered with it on every use, not
    // only by the table that counted it first: a change of any of them forgets the count (two tables reading one array
    // changed in place, the second one notified, kept the old count). One array per field and table is held: a field's
    // new array replaces the old one, which is forgotten (no old arrays kept alive)
    let columns = this._ri_columns_of!.get(f.source)
    if (columns == null) this._ri_columns_of!.set(f.source, columns = new Map())
    const held = columns.get(f.field)
    if (held !== col) {
      if (held != null) this._ri_missing!.delete(held)
      columns.set(f.field, col)
    }
    let entry = this._ri_missing!.get(col)
    if (entry == null || entry.length !== col.length) {
      entry = {length: col.length, counts: new Map()}
      this._ri_missing!.set(col, entry)
    }
    let c = entry.counts.get(rule)
    if (c == null) {
      c = RIStatistics.count_missing(col, rule)
      this.missing_scans++
      entry.counts.set(rule, c)
    }
    return c
  }

  private static set_text(m: any, text: string): void {
    if (m != null && (m as any).text !== text) (m as any).text = text
  }

  // a filter's current effective pass, made again from the filter (full check): null when every row passes
  private static fresh_pass(f: any, words: number): Int32Array | null {
    if (!f.active) return null
    let bits: Int32Array | null = f.as_bits(null)
    if (bits == null) {
      const v = f.v_compute()
      bits = new Int32Array(words)
      for (let i = 0; i < v.length && (i >> 5) < words; i++) if (v[i]) bits[i >> 5] |= 1 << (i & 31)
    }
    if (!f.invert) return bits
    const out = new Int32Array(bits.length)
    for (let i = 0; i < bits.length; i++) out[i] = ~bits[i]
    return out
  }

  // does row i pass (rows past the array's end do not)?
  private static passes(pass: Int32Array | null, i: number): boolean {
    if (pass == null) return true
    const w = i >> 5
    return w < pass.length && ((pass[w] >>> (i & 31)) & 1) === 1
  }

  refresh(): void {
    const {control_tables} = this
    const {filters, intersections, popups, texts, lines} = this._ri_m!
    const mode = this.mode()
    const checking = mode !== "off", full = mode === "full"
    const problems: string[] = []
    const bad_tables = new Set<number>()
    const problem = (t: number, text: string) => { problems.push(text); if (t >= 0) bad_tables.add(t) }
    const cname = (k: number) => `table ${this.table_names[control_tables[k]]}, control ${this.control_names[k]}`
    const sel: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const rej: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const only: (number | null)[] = new globalThis.Array(filters.length).fill(null)
    const table_sel: (number | null)[] = [], table_all: (number | null)[] = []
    // PHASE_5_4 iteration 3 (2C-11): controls whose numbers are not available (their filter is not in the page, or is
    // not the filter their popup sets); they show "n/a", never old or another control's numbers
    const unavailable = new Set<number>()
    // iteration 4 (GPT49 finding 2): a count of missing values that fails makes its control not available, as a failure
    // in a table does; it no longer escapes to the outer handler
    const miss: (number | null)[] = filters.map((f, k) => {
      if (f == null) return null
      try { return this.missing_of(f) } catch (e) {
        problem(control_tables[k], `refresh: ${cname(k)}: the missing values could not be counted: ${String((e as any)?.message ?? e)}`)
        unavailable.add(k)
        return null
      }
    })
    // the association of the controls and tables with their models, checked in every mode (also "off"): a wrong one
    // would show another control's or table's numbers as this one's
    for (let k = 0; k < filters.length; k++) {
      if (filters[k] == null) {
        problem(control_tables[k], `ids: ${cname(k)}: its filter (model ${this.filters[k]}) is not in the page`)
        unavailable.add(k)
        continue
      }
      const set_by_popup = RIStatistics.popup_filter(popups[k])
      if (set_by_popup != null && set_by_popup !== filters[k]) {
        problem(control_tables[k], `association: ${cname(k)}: its filter (model ${this.filters[k]}) is not the filter its popup sets (model ${set_by_popup.id})`)
        unavailable.add(k)
      }
    }
    for (let t = 0; t < intersections.length; t++) {
      if (intersections[t] == null) problem(t, `ids: table ${this.table_names[t]}: its intersection (model ${this.intersections[t]}) is not in the page`)
    }
    if (checking) {
      this.check_runs++
      // every id names a model of the page (the stage 3 review, item 4)
      for (let k = 0; k < filters.length; k++) {
        if (this.texts[k] && texts[k] == null) problem(control_tables[k], `ids: ${cname(k)}: its numbers (model ${this.texts[k]}) are not in the page`)
        if (this.popups[k] && popups[k] == null) problem(control_tables[k], `ids: ${cname(k)}: its popup (model ${this.popups[k]}) is not in the page`)
      }
      for (let t = 0; t < intersections.length; t++) {
        if (this.table_lines[t] && lines[t] == null) problem(t, `ids: table ${this.table_names[t]}: its line (model ${this.table_lines[t]}) is not in the page`)
      }
      if (this.table_source && this._ri_m!.source == null) problem(-1, `ids: the selection table's data (model ${this.table_source}) is not in the page`)
    }
    for (let t = 0; t < intersections.length; t++) {
     table_sel[t] = null; table_all[t] = null
     const tname = `table ${this.table_names[t]}`
     // PHASE_5_4 iteration 3 (2C-11): a table whose numbers cannot be computed (its intersection fails) is not
     // available; the other tables are still counted
     try {
      const x = intersections[t]
      if (x == null) continue
      // PHASE_5_4 iteration 2c (2C-11): the model named as the table's intersection must be one, and every control of the
      // table must be one of its filters; otherwise the numbers would be those of another table (two tables of the same
      // length exchanged gave each other's counts without a problem): the table is not available. Checked in every mode.
      if (x.type !== "LazyIntersectionFilter" || !globalThis.Array.isArray(x.filters)) {
        problem(t, `association: ${tname}: its intersection (model ${this.intersections[t]}) is a ${x.type}, not an intersection of filters`)
        continue
      }
      const foreign: string[] = []
      for (let k = 0; k < filters.length; k++) {
        if (control_tables[k] === t && filters[k] != null && x.filters.indexOf(filters[k]) < 0) foreign.push(this.control_names[k])
      }
      if (foreign.length) {
        problem(t, `association: ${tname}: the filters of ${foreign.join(", ")} are not in its intersection (model ${this.intersections[t]})`)
        continue
      }
      const vec: boolean[] = x.v_compute()     // the counts and the effective passes, brought up to date
      const n: number | null = x.row_count()
      table_all[t] = n
      if (n == null) continue
      // PHASE_5_4 iteration 2c (2C-01): a filter whose pass does not cover the table is not counted (pending); the
      // selection is then incomplete - the remembered pass of that filter, or none after a change of length. It is never
      // shown as valid: the table is marked and the filters are named, in every mode
      const pending: number[] = x.pending_indices ?? []
      // iteration 3 (2C-01): while it is incomplete, none of its numbers is shown (titles, selection table, line: n/a)
      if ((x.pending_filters ?? 0) > 0) {
        problem(t, `incomplete: ${tname}: ${x.pending_filters} filters not counted, their pass does not cover the ${n} rows: ` +
                pending.map((j: number) => x.filters[j]?.name ?? String(j)).join(", "))
        continue
      }
      const words = Math.ceil(n / 32)
      const counts: Int32Array | null = x.counts ?? null
      const r: Uint8Array | Int32Array | null = counts == null ? null
        : x._vectorize ? new Uint8Array(counts.buffer, counts.byteOffset, counts.length * 4) : counts
      let selected = 0, sum_r = 0, ones = 0, vec_wrong = 0, vec_first = -1, over = 0
      const one = this.only_here ? new Int32Array(words) : null
      // PHASE_5_4 iteration 2b (S4-02): the representations must cover the table (padding past it is legal): a selection
      // vector or counts shorter than the table were not seen before (a vector cut to half its length, no problem)
      if (checking && (vec == null || vec.length < n))
        problem(t, `shape: ${tname}: the selection vector has ${vec == null ? "no" : vec.length} values for ${n} rows`)
      // iteration 2c (2C-02): also with every control off (the counts were cut short without any pass remembered)
      if (checking && r != null && r.length < n)
        problem(t, `shape: ${tname}: the counts cover ${r.length} of ${n} rows`)
      if (r == null) {
        selected = n
      } else {
        const m = Math.min(n, r.length)
        // iteration 4 (the speed gate; Claude3.RI's measured change): the loop's invariants in locals - the number of
        // filters is a Bokeh property behind a getter and was read once per row. The same checks and counts
        const chk = checking, nf = x.filters.length, cv: boolean[] | null = checking && vec != null ? vec : null
        const lv = cv != null ? Math.min(m, cv.length) : 0
        for (let i = 0; i < m; i++) {
          const c = r[i]
          if (c === 0) selected++
          else {
            sum_r += c
            if (c === 1) { ones++; if (one != null) one[i >> 5] |= 1 << (i & 31) }
          }
          if (chk) {
            if (c > nf) over++
            if (i < lv && (cv![i] ? 1 : 0) !== (c === 0 ? 1 : 0)) { if (vec_wrong++ === 0) vec_first = i }
          }
        }
        selected += n - m                 // rows no filter has counted yet are kept
      }
      // iteration 2c (2C-02): the rows the counts do not cover are compared with the vector too (they count as kept)
      if (checking && vec != null) {
        for (let i = r == null ? 0 : Math.min(n, r.length); i < n && i < vec.length; i++) {
          if (!vec[i]) { if (vec_wrong++ === 0) vec_first = i }
        }
      }
      table_sel[t] = selected
      // iteration 3 (S4-07): each remembered pass is counted once; the count of a control's pass is reused for [1]
      const passed_of = new Map<number, number>()
      for (let k = 0; k < filters.length; k++) {
        if (control_tables[k] !== t || filters[k] == null) continue
        const j = x.filters.indexOf(filters[k])
        const pass: Int32Array | null = j >= 0 ? (x.old_values[j] ?? null) : null
        if (pass != null && !passed_of.has(j)) passed_of.set(j, count_bits(pass, n))
        sel[k] = pass == null ? n : passed_of.get(j)!
        rej[k] = n - sel[k]!
        if (one != null) only[k] = pass == null ? 0 : count_rejected(one, pass, n)
      }
      if (!checking) continue
      // basic checks of this table
      let rejected_sum = 0
      for (let j = 0; j < x.filters.length; j++) {
        const pass: Int32Array | null = x.old_values[j] ?? null
        if (pass == null) continue
        if (!admitted_words(pass.length, n)) {
          problem(t, `shape: ${tname}: the pass of filter ${x.filters[j]?.name ?? j} has ${pass.length} words for ${n} rows (${words} expected)`)
          continue
        }
        rejected_sum += n - (passed_of.get(j) ?? count_bits(pass, n))
      }
      if (rejected_sum !== sum_r)
        problem(t, `[1] rejections: ${tname}: the rows' counts add up to ${sum_r}, the filters reject ${rejected_sum}`)
      if (vec_wrong)
        problem(t, `[2] selection: ${tname}: ${vec_wrong} rows differ between the counts and the selection vector (first row ${vec_first})`)
      if (over)
        problem(t, `bounds: ${tname}: ${over} rows are rejected by more filters than the table has (${x.filters.length})`)
      let only_sum = 0, only_all = this.only_here
      for (let k = 0; k < filters.length; k++) {
        if (control_tables[k] !== t || filters[k] == null || sel[k] == null) { if (control_tables[k] === t) only_all = false; continue }
        const f = filters[k]
        const s = sel[k]!
        if (!(Number.isInteger(s) && s >= 0 && s <= n)) problem(t, `bounds: ${cname(k)}: selected ${s} is not within 0 .. ${n}`)
        if (!f.active && s !== n) problem(t, `bounds: ${cname(k)}: the control is off but keeps ${s} of ${n} rows`)
        if (f.active && selected > s) problem(t, `bounds: ${cname(k)}: the table keeps ${selected} rows, more than this control (${s})`)
        if (only[k] != null) {
          if (only[k]! > rej[k]!) problem(t, `bounds: ${cname(k)}: only here ${only[k]} is more than rejected ${rej[k]}`)
          only_sum += only[k]!
        }
        if (f.active && !f.invert && !f.outside && f.missing === "only" && miss[k] != null && s !== miss[k])
          problem(t, `[6] missing only: ${cname(k)}: keeps ${s} rows, ${miss[k]} are missing`)
      }
      if (only_all && x.filters.length === filters.filter((f, k) => f != null && control_tables[k] === t).length && only_sum !== ones)
        problem(t, `[3] only here: ${tname}: the controls' only-here counts add up to ${only_sum}, ${ones} rows are rejected by one control`)
      if (!full) continue
      // iteration 2c (2C-02): the cached list of selected rows, when it is current: increasing (so no row twice), within
      // the table, and exactly the rows with no rejection
      if (x.changed_indices === false && x.cached_indices != null) {
        const ci = x.cached_indices
        let bad_i = -1, why = ""
        for (let q = 0; q < ci.length && bad_i < 0; q++) {
          const i = ci[q]
          if (!(Number.isInteger(i) && i >= 0 && i < n)) { bad_i = q; why = `row ${i} is not a row of the table` }
          else if (q > 0 && i <= ci[q - 1]) { bad_i = q; why = `row ${i} follows row ${ci[q - 1]} (a repeated or unordered row)` }
          else if (r != null && i < r.length && r[i] !== 0) { bad_i = q; why = `row ${i} is rejected by ${r[i]} filters` }
        }
        if (bad_i >= 0) problem(t, `indices: ${tname}: the cached list of selected rows is wrong at position ${bad_i}: ${why}`)
        else if (ci.length !== selected) problem(t, `indices: ${tname}: the cached list holds ${ci.length} rows, ${selected} are selected`)
      }
      // full checks: everything counted again with new arrays
      const recount = new Int32Array(n)
      for (let j = 0; j < x.filters.length; j++) {
        const f = x.filters[j]
        const fresh = RIStatistics.fresh_pass(f, words)
        const kept: Int32Array | null = x.old_values[j] ?? null
        let differ = 0, first = -1
        for (let i = 0; i < n; i++) {
          const p = RIStatistics.passes(fresh, i)
          if (!p) recount[i]++
          if (p !== RIStatistics.passes(kept, i)) { if (differ++ === 0) first = i }
        }
        if (differ)
          problem(t, `[5] snapshot: ${tname}: filter ${f?.name ?? j}: the remembered pass differs from the current one in ${differ} rows (first row ${first})`)
      }
      let wrong = 0, first = -1, got = 0, want = 0
      for (let i = 0; i < n; i++) {
        const c = r == null || i >= r.length ? 0 : r[i]
        if (c !== recount[i]) { if (wrong++ === 0) { first = i; got = c; want = recount[i] } }
      }
      if (wrong)
        problem(t, `[4] recount: ${tname}: ${wrong} rows have a wrong count (first row ${first}: ${got}, counted again ${want})`)
      for (let k = 0; k < filters.length; k++) {
        if (control_tables[k] !== t || filters[k] == null) continue
        const j = x.filters.indexOf(filters[k])
        const fresh = j >= 0 ? RIStatistics.fresh_pass(filters[k], words) : null
        if (only[k] != null) {
          let c = 0
          for (let i = 0; i < n; i++) if (recount[i] === 1 && !RIStatistics.passes(fresh, i)) c++
          if (c !== only[k]) problem(t, `[3] only here: ${cname(k)}: ${only[k]} shown, ${c} counted again`)
        }
        const m = this.missing_of(filters[k], true)
        if (m !== miss[k]) problem(t, `[6] missing: ${cname(k)}: ${miss[k]} shown, ${m} counted again without the cache`)
      }
     } catch (e) {
      problem(t, `refresh: ${tname}: the numbers could not be computed: ${String((e as any)?.message ?? e)}`)
      table_sel[t] = null
     }
    }
    // the title rows and the table lines ("⚠" while a check finds a problem in the table)
    for (let k = 0; k < filters.length; k++) {
      if (sel[k] == null || unavailable.has(k) || table_sel[control_tables[k]] == null) continue
      RIStatistics.set_text(texts[k], RIStatistics.title_text(sel[k]!, miss[k], !filters[k].active))
    }
    const extra = this._ri_m!.extra
    const line_text = (t: number, text: string) => {
      RIStatistics.set_text(lines[t], text)
      for (let e = 0; e < extra.length; e++) if (this.extra_line_tables[e] === t) RIStatistics.set_text(extra[e], text)
    }
    // iteration 2c (2C-11): the controls of a table that cannot be counted show that too, never their old numbers
    for (let k = 0; k < filters.length; k++) {
      if (table_sel[control_tables[k]] == null || unavailable.has(k)) RIStatistics.set_text(texts[k], "\u26a0 n/a")
    }
    for (let t = 0; t < intersections.length; t++) {
      if (table_sel[t] == null) {
        // PHASE_5_4 iteration 2b (S4-04): a table that cannot be counted (its intersection is not in the page, its
        // length is unknown) shows that, marked; its old count is never left standing
        line_text(t, `\u26a0 ${this.table_names[t]}: not available`)
        continue
      }
      line_text(t, (bad_tables.has(t) ? "\u26a0 " : "") +
                `${this.table_names[t]}: ${grouped(table_sel[t]!)} / ${grouped(table_all[t]!)} selected`)
    }
    this.publish(problems)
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
      if (table_sel[control_tables[k]] == null || unavailable.has(k)) {   // iteration 2c (2C-11): not available, not the old numbers
        put(this.table_rows[k], {missing: "n/a", selected: "n/a", rejected: "n/a", only_here: "n/a"})   // iteration 4: every number
        continue
      }
      if (sel[k] == null) continue
      const pp = popups[k]
      put(this.table_rows[k], {state: pp != null ? String(pp.label) : (filters[k].active ? "on" : "off"),
                               missing: exact(miss[k]), selected: exact(sel[k]), rejected: exact(rej[k]),
                               only_here: this.only_here ? exact(only[k]) : "n/a"})
    }
    for (let t = 0; t < intersections.length; t++) {
      if (table_sel[t] == null) { put(this.all_rows[t], {selected: "n/a", rejected: "n/a"}); continue }
      put(this.all_rows[t], {selected: String(table_sel[t]), rejected: String(table_all[t]! - table_sel[t]!)})
    }
    let changed = false
    for (const name of names) {
      const old = data[name]
      if (old == null || old.length !== cols[name].length || cols[name].some((v, i) => v !== old[i])) changed = true
    }
    if (changed) source.data = {...data, ...cols}
  }

  // iteration 4 (GPT49 finding 2): after a refresh that failed as a whole, every number of the selection table is
  // "n/a" (each control's missing, selected, rejected and only here; each table's selected and rejected)
  private publish_unavailable(): void {
    const source = this._ri_m?.source
    if (source == null) return
    const data = source.data as any, cols: {[k: string]: any[]} = {}
    const names = ["missing", "selected", "rejected", "only_here"]
    for (const name of names) cols[name] = globalThis.Array.from(data[name] ?? [])
    for (const row of this.table_rows) if (row >= 0) for (const name of names) cols[name][row] = "n/a"
    for (const row of this.all_rows) if (row >= 0) { cols.selected[row] = "n/a"; cols.rejected[row] = "n/a" }
    source.data = {...data, ...cols}
  }

  // the problems of this refresh: written to the console when they change, kept for the test harness and the console
  private publish(problems: string[]): void {
    this.ri_problems = problems
    const key = problems.join("\n")
    if (key !== (this._ri_reported ?? "")) {
      for (const p of problems) console.error(CHECK_PREFIX + p)
      this._ri_reported = key
    }
    const g = globalThis as any
    if (problems.length) g.__RI_STATISTICS_PROBLEMS = problems
    else if (g.__RI_STATISTICS_PROBLEMS != null) g.__RI_STATISTICS_PROBLEMS = []
    // PHASE_5_4 iteration 2b (S4-05): every problem found is also kept until someone reads it (the test harness does,
    // after each step), so a problem that a later refresh clears is not lost; a test that puts a fault in on purpose
    // empties this list itself after taking the fault out (its acknowledgement). At most 50 are kept.
    if (problems.length) {
      const seen: string[] = g.__RI_STATISTICS_SEEN ?? (g.__RI_STATISTICS_SEEN = [])
      for (const p of problems) if (seen.length < 50 && !seen.includes(p)) seen.push(p)
    }
  }
}
