// PHASE_5_6_1, part 2 (Claude10.RI, 2026-12-29): the time and the memory of a page.
// - Time of a change: from the moment when the page begins to react until all calculations are done ("calculated": the page does
//   nothing else in this time, so it is the CPU time of the page's program), and until the result is on the screen
//   ("shown": the browser draws at most every 16 ms and two pictures are awaited, so less than about 33 ms cannot be seen).
// - Memory: the arrays that the tables, histograms, filters and figures of the page hold, each counted once. The browser itself
//   needs more: its program, the drawing and copies made for a moment. A page cannot ask for those; page_monitor.py can.
import {Model} from "model"
import {Signal0} from "core/signaling"
import * as p from "core/properties"
import {PageLog} from "./PageLog"

export type Change = {calculated_ms: number, shown_ms: number}
export type Measured = {name: string, changed: number, ms: number[], ms_median: number, calculated_ms: number[], calculated_ms_median: number,
                        memory_MB: number, not_restored: string[]}
const FORMAT = "RootInteractive performance log", VERSION = 1

const pause = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms))
const round = (x: number, digits: number = 1): number => Number(x.toFixed(digits))
export function median(x: number[]): number {
  const s = [...x].sort((a, b) => a - b), m = s.length >> 1
  return s.length == 0 ? NaN : s.length % 2 == 1 ? s[m] : (s[m - 1] + s[m]) / 2
}

export namespace PagePerformance {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Model.Props & {
    page_states: p.Property<any>
  }
}

export interface PagePerformance extends PagePerformance.Attrs {}

export class PagePerformance extends Model {
  properties: PagePerformance.Props

  updated: Signal0<this>
  opened_ms: number | null               // from the start of loading until the page was drawn
  last: Change | null                    // the last change by the user
  memory_bytes: number | null
  measured: any                          // the result of "Measure", in the format of the file
  measuring: string                      // the state that is being measured
  log: PageLog                           // what the user does, with time and memory
  private _restored: string | null       // the name of the state that was restored
  private _since: number | null
  private _running: boolean

  constructor(attrs?: Partial<PagePerformance.Attrs>) {
    super(attrs)
  }

  static __name__ = "PagePerformance"

  static {
    this.define<PagePerformance.Props>(({AnyRef}) => ({
      page_states: [AnyRef<any>()],
    }))
  }

  initialize(): void {
    super.initialize()
    this.updated = new Signal0(this, "updated")
    this.opened_ms = null
    this.last = null
    this.memory_bytes = null
    this.measured = null
    this.measuring = ""
    this._since = null
    this._restored = null
    this._running = false
    this.log = new PageLog(this)
    void this._open()
  }

  private async _open(): Promise<void> {
    const drawn = (doc: any) => doc != null && doc.roots().length > 0 && doc.is_idle
    do await pause(20)
    while (!drawn(this.document))
    await this._screen()
    this.opened_ms = performance.now()
    if (this.page_states != null) this.connect(this.page_states.began, () => this.changed(true))
    for (const c of this.page_states?.resolve() ?? []) {
      for (const m of [...c.models, c.popup, c.toggle]) {
        if (m == null) continue
        for (const k of ["value", "active", "label"]) if (m.properties[k] != null) this.connect(m.properties[k].change, () => this.changed())
      }
    }
    this.log.start()
    this._count()
  }

  // a control was moved. How long the action waited before, because the page was busy, is not counted: the browser does not tell
  // it for the controls of Bokeh (measured 2026-12-30: no event for keys, the time of the picture while a slider is dragged)
  changed(restore: boolean = false): void {
    if (this.measuring != "" || (this.page_states?.busy && !restore)) return
    this._since = performance.now()
    if (restore) this._restored = this.page_states.asked
    if (!this._running) void this._follow()
  }

  private async _follow(): Promise<void> {
    this._running = true
    try {
      while (this._since != null) {
        const since = this._since, restored = this._restored
        this._since = null
        this._restored = null
        this.last = await this.until_shown(since)
        this.updated.emit()
        // a restore that has begun meanwhile has set the controls, not yet the figures: both go into the next step
        if (!this.page_states?.busy) this.log.step(this.last, restored)
      }
    } finally {
      this._running = false
    }
    this._count()
  }

  async until_shown(since: number): Promise<Change> {
    await pause(0)
    while (this.page_states?.busy) await pause(1)
    const calculated_ms = performance.now() - since
    await this._screen()
    return {calculated_ms, shown_ms: performance.now() - since}
  }

  // until the browser has drawn; a window in the background draws nothing
  private async _screen(): Promise<void> {
    const doc: any = this.document
    if (document.visibilityState == "visible") {
      await new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done())))
    }
    while (doc != null && !doc.is_idle) await pause(1)
  }

  private _count(): void {
    this.memory_bytes = this.memory()
    this.log.memory(this.memory_bytes)
    this.updated.emit()
  }

  // bytes of all arrays that the models of the page hold. A plain array of numbers takes 8 bytes for each number with a
  // fraction, else 4 (Chromium)
  memory(): number {
    const doc: any = this.document
    if (doc == null) return 0
    const seen = new Set<any>(), models = [...doc._all_models.values()]
    for (const m of models) seen.add(m)
    let bytes = 0
    const look = (x: any, depth: number): void => {
      if (x == null || typeof x != "object" || seen.has(x)) return
      if (ArrayBuffer.isView(x) || x instanceof ArrayBuffer) {
        const buffer: any = x instanceof ArrayBuffer ? x : x.buffer
        if (!seen.has(buffer)) bytes += buffer.byteLength
        seen.add(buffer)
      } else if (Array.isArray(x)) {
        seen.add(x)
        if (x.length >= 1000 || depth > 4) {
          let wide = false
          for (let i = 0; i < x.length && i < 100; i++) wide ||= typeof x[i] == "number" && !Number.isInteger(x[i])
          bytes += x.length * (wide ? 8 : 4)
          if (depth <= 4 && ArrayBuffer.isView(x[0])) for (const v of x) look(v, depth + 1)
        } else for (const v of x) look(v, depth + 1)
      } else if (depth <= 4 && x instanceof Map) {
        seen.add(x)
        for (const v of x.values()) look(v, depth + 1)
      } else if (depth <= 4 && (Object.getPrototypeOf(x) === Object.prototype || x.cells != null)) {
        seen.add(x)
        for (const v of Object.values(x)) look(v, depth + 1)
      }
    }
    for (const m of models) {
      for (const k of Object.getOwnPropertyNames(m)) if (k != "document" && k != "properties" && k != "log") look((m as any)[k], 0)
      const data = m.properties?.data
      if (data != null && !data.is_unset) look(m.data, 0)
    }
    return bytes
  }

  get rows(): number {
    return this.page_states?.data?.rows ?? 0
  }

  // the title of the open tabs with figures
  open_tab(): string {
    const titles: string[] = []
    for (const m of (this.document as any)._all_models.values()) {
      if (m.type == "LazyTabs" && m.renderers.some((r: any[]) => r.length > 0) && m.watched) titles.push(m.tabs[m.active]?.title ?? "")
    }
    return titles.join(" / ")
  }

  // restores one state and takes the time (for "Measure" and for the monitor)
  async play(state: any): Promise<{changed: number, problems: string[], missing: string[], texts: [string, string][], calculated_ms: number, shown_ms: number}> {
    const was = this.measuring
    if (was == "") this.measuring = state.name ?? "a state"
    try {
      const since = performance.now(), result = await this.page_states.restore(state), time = await this.until_shown(since)
      return {changed: result.changed, problems: result.problems, missing: result.missing, texts: result.texts, ...time}
    } finally {
      this.measuring = was
    }
  }

  // plays the state in the code and all saved states, each `rounds` times, always from the state in the code; then the page is
  // as it was before
  async measure(rounds: number = 3): Promise<any> {
    const s = this.page_states
    if (s == null || this.measuring != "") return null
    const before = s.capture(), start = s.state("start"), list: any[] = [...s.snapshots.values()]
    const measured: Measured[] = []
    try {
      for (const state of list) {
        this.measuring = state.name
        this.updated.emit()
        const ms: number[] = [], calculated: number[] = [], not = new Set<string>()
        let changed = 0
        for (let i = 0; i < rounds; i++) {
          await this.play(start)
          const time = await this.play(state)
          ms.push(round(time.shown_ms))
          calculated.push(round(time.calculated_ms))
          changed = time.changed
          for (const x of time.problems) not.add(x)
        }
        measured.push({name: state.name, changed, ms, ms_median: round(median(ms)), calculated_ms: calculated, calculated_ms_median: round(median(calculated)),
                       memory_MB: round(this.memory() / 1e6), not_restored: [...not]})
      }
    } finally {
      await s.restore(before)
      await this._screen()
      this.measuring = ""
    }
    this.measured = {format: FORMAT, version: VERSION, made_by: "page", date: new Date().toISOString(), page: s.page,
                     rootinteractive: s.rootinteractive, data: s.data, rows: this.rows, browser: navigator.userAgent, cores: navigator.hardwareConcurrency,
                     open_s: this.opened_ms != null ? round(this.opened_ms / 1000, 2) : null, open_tab: this.open_tab(), snapshots: measured}
    this._count()
    return this.measured
  }
}
