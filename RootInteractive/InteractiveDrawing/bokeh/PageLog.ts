// PHASE_5_6_1 (Claude10.RI, 2026-12-29): the log of what the user does on a page, with the time and the memory of each step, and its
// replay. PagePerformance writes it, always, on every page; the tab "Snapshots" saves, loads and replays it; page_monitor.py plays it.
// - A step holds only what is another one than before, so the whole state after each step is known: `first`, then the steps.
// - Replayed: controls, their small buttons, restored states, opened tabs, zoom, curves hidden with the legend. Written down only:
//   points selected with the mouse, errors on the page.
// - Each step holds how many rows are selected and a check number of all drawn values: the replay compares both.
import {same} from "./PageStates"
import type {Controls} from "./PageStates"

export type Zoom = {[figure: string]: "reset" | {x?: [number, number], y?: [number, number]}}
export type Place = {controls: Controls, parameters?: any, tabs: {[bar: string]: string}, zoom: Zoom, curves: {[curve: string]: boolean}}
export type Step = {at_s: number, action: string, state?: string, changed?: Controls, opened?: {[bar: string]: string}, zoom?: Zoom,
                    curves?: {[curve: string]: boolean}, points?: any, error?: string, tab?: string, rows?: (number | null)[],
                    drawn?: [number, number, number], calculated_ms?: number, shown_ms?: number, data_MB?: number}
export type Log = {format: string, version: number, page: string, data: any, first: Place, steps: Step[], [k: string]: any}
type Played = {calculated_ms: number, shown_ms: number, differs: string[], problems: string[], texts: [string, string][]}

const FORMAT = "RootInteractive interaction log", VERSION = 1
const KEEP = 1000                        // steps
const QUIET_MS = 300                     // a zoom with the wheel is many events, one step
const round = (x: number, digits: number): number => Number(x.toFixed(digits))
const isObject = (x: any): boolean => x != null && typeof x == "object" && !Array.isArray(x)
const controls = (x: any): boolean => isObject(x) && Object.values(x).every(isObject)
const pair = (r: any): [number, number] => [r.start, r.end]

// a log as it comes from a file; a text says why it is refused
export function checkLog(content: string): Log | string {
  let f: any
  try { f = JSON.parse(content) } catch (e) { return "it is no JSON file" }
  if (!isObject(f) || f.format !== FORMAT) return "it is no log of RootInteractive"
  if (f.version !== VERSION) return `its version is ${JSON.stringify(f.version ?? null)}, this page reads version ${VERSION}`
  const texts = (x: any, what: string) => x === undefined || (isObject(x) && Object.values(x).every((v) => typeof v == what))
  const zoom = (x: any) => x === undefined || (isObject(x) && Object.values(x).every((v: any) => v === "reset" || (isObject(v) &&
    [v.x, v.y].every((r) => r === undefined || (Array.isArray(r) && r.length == 2 && r.every(Number.isFinite))))))
  const {first, steps} = f
  if (!isObject(first) || !Array.isArray(steps)) return "its steps are missing"
  if (!controls(first.controls) || !texts(first.tabs, "string") || !zoom(first.zoom) || !texts(first.curves, "boolean")) return "its first state is damaged"
  for (let i = 0; i < steps.length; i++) {
    const s = steps[i]
    if (!isObject(s) || typeof s.action != "string" || (s.changed !== undefined && !controls(s.changed)) || !texts(s.opened, "string") || !zoom(s.zoom) ||
        !texts(s.curves, "boolean")) return `its step ${i + 1} is damaged`
  }
  return {...f, first: {tabs: {}, zoom: {}, curves: {}, ...first}}
}

export class PageLog {
  steps: Step[] = []
  first: Place
  dropped = 0                                // steps no longer kept; `first` is the state after them
  loaded: Log | null = null                  // a log from a file
  foreign = false                            // it has program text that the user has not allowed yet
  playing: {step: number, of: number, text: string} | null = null
  private _bars: {name: string, model: any, figures: boolean}[] = []
  private _figures: {name: string, model: any, tabs: [any, number][]}[] = []
  private _curves = new Map<string, any>()
  private _now: Place
  private _zoom: Zoom = {}
  private _timer = 0
  private _touched = false                   // the mouse button goes up over a figure
  private _touch = 0
  private _stop = false
  private _script: Log | null = null
  private _place: Place
  private _before: Place                     // where this page's own log was when the replay began

  constructor(readonly performance: any) {}

  private get states(): any {
    return this.performance.page_states
  }

  // ---------------------------------------------------------------- the parts of the page and their names

  start(): void {
    const names = new Set<string>(), unique = (name: string): string => {
      let one = name
      for (let i = 2; names.has(one); i++) one = `${name} (${i})`
      names.add(one)
      return one
    }
    const count = new Map<string, number>()
    const walk = (m: any, path: string, tabs: [any, number][]): boolean => {
      if (m == null || typeof m != "object") return false
      if (m.type == "Figure") {
        const n = (count.get(path) ?? 0) + 1
        count.set(path, n)
        this._figures.push({name: unique(`${path != "" ? `${path} / ` : ""}figure ${n}`), model: m, tabs})
        return true
      }
      let any = false
      if (Array.isArray(m.tabs) && typeof m.active == "number") {
        m.tabs.forEach((t: any, i: number) => { if (walk(t.child, path != "" ? `${path} / ${t.title}` : t.title, [...tabs, [m, i]])) any = true })
        this._bars.push({name: unique(`${path != "" ? `${path} / ` : ""}${any ? "tabs" : "control tabs"}`), model: m, figures: any})
      } else for (const c of Array.isArray(m.children) ? m.children : []) if (walk(Array.isArray(c) ? c[0] : c, path, tabs)) any = true
      return any
    }
    for (const root of this.performance.document.roots()) walk(root, "", [])
    for (const {name, model} of this._figures) {
      const seen = model.trigger_event.bind(model)
      model.trigger_event = (e: any) => { seen(e); this._figure_event(name, model, e) }
      for (const legend of [...model.center, ...model.left, ...model.right, ...model.above, ...model.below]) {
        if (legend.type != "Legend" || legend.click_policy != "hide") continue
        for (const r of new Set<any>(legend.items.flatMap((x: any) => x.renderers))) {
          const curve = unique(`${name} / ${r.name ?? "curve"}`)
          this._curves.set(curve, r)
          this.performance.connect(r.properties.visible.change, () => { if (this._touched) this._add({action: "legend", curves: {[curve]: r.visible}}) })
        }
      }
    }
    for (const bar of this._bars) {
      if (bar.figures && typeof bar.model.on_active_change == "function") {
        // the figures of the new tab calculate inside this function: the time starts before it
        const open = bar.model.on_active_change.bind(bar.model)
        bar.model.on_active_change = () => { this.performance.changed(); open() }
      } else this.performance.connect(bar.model.properties.active.change, () => { if (bar.figures) this.performance.changed(); else if (!this._silent) this.step(null) })
    }
    window.addEventListener("pointerup", (e) => {
      if (!e.composedPath().some((x: any) => x.tagName == "CANVAS" || x.classList?.contains("bk-Canvas") || x.classList?.contains("bk-events"))) return
      this._touched = true
      clearTimeout(this._touch)
      this._touch = window.setTimeout(() => { this._touched = false }, 700)       // Bokeh first waits whether it becomes a double click
    }, true)
    window.addEventListener("error", (e) => {
      if (/^ResizeObserver loop/.test(e.message)) return                  // a notice of the browser when the layout changes; harmless
      this._add({action: "error", error: String(e.message).slice(0, 300)})
    })
    window.addEventListener("unhandledrejection", (e) => this._add({action: "error", error: String(e.reason?.message ?? e.reason).slice(0, 300)}))
    this._now = this._capture()
    this.first = {...this._now, zoom: {}, curves: {}}
  }

  private _capture(): Place {
    const {controls, parameters} = this.states?.capture() ?? {controls: {}, parameters: {}}, tabs: {[bar: string]: string} = {}
    for (const {name, model} of this._bars) tabs[name] = PageLog._title(model, model.active)
    return {controls, parameters, tabs, zoom: {}, curves: {}}
  }

  // two tabs of a bar with the same title are told apart by their number
  private static _title(bar: any, i: number): string {
    const title = bar.tabs[i]?.title ?? "", before = bar.tabs.slice(0, i).filter((t: any) => t.title == title).length
    return before > 0 ? `${title} (${before + 1})` : title
  }

  private get _silent(): boolean {
    return this.performance.measuring != "" || this.playing != null || this.first == null
  }

  // ---------------------------------------------------------------- writing

  // after a change: what is another one now, with its time
  step(time: {calculated_ms: number, shown_ms: number} | null, restored: string | null = null, replayed: boolean = false): void {
    if (this._silent) return
    this._flush()
    const now = this._capture(), old = this._now, changed: Controls = {}, opened: {[bar: string]: string} = {}
    for (const [k, v] of Object.entries(now.controls)) if (!same(v, old.controls[k])) changed[k] = v
    for (const [k, v] of Object.entries(now.tabs)) if (v !== old.tabs[k]) opened[k] = v
    this._now = now
    const any = Object.keys(changed).length > 0, tab = Object.keys(opened).length > 0
    if (!any && !tab && restored == null) return
    this._add({action: replayed ? "replay" : restored != null ? "restore" : any ? "control" : "tab", ...(restored != null ? {state: restored} : {}),
               ...(any ? {changed} : {}), ...(tab ? {opened} : {}), tab: this.performance.open_tab(), rows: this.rows(), drawn: this.drawn(),
               ...(time != null ? {calculated_ms: round(time.calculated_ms, 1), shown_ms: round(time.shown_ms, 1)} : {})})
  }

  private _add(step: Omit<Step, "at_s">): void {
    if (this._silent) return
    this.steps.push({at_s: round(performance.now() / 1000, 2), ...step})
    if (this.steps.length > KEEP) {
      this.first = PageLog._after(this.first, this.steps.shift()!)
      this.dropped++
    }
    this.performance.updated.emit()
  }

  // the memory is counted when nothing else waits
  memory(bytes: number): void {
    const last = this.steps[this.steps.length - 1]
    if (last?.calculated_ms != null && last.data_MB == null) last.data_MB = round(bytes / 1e6, 1)
  }

  private _figure_event(name: string, figure: any, e: any): void {
    if (this._silent) return
    if (e.event_name == "rangesupdate") {
      // plots with a common range are told together; a range that the user has not moved follows its data
      const known = new Set(Object.keys(this._zoom).flatMap((n) => { const m = this._figure(n); return n != name && m != null ? [m.x_range, m.y_range] : [] }))
      const moved = (r: any) => r.have_updated_interactively === true && !known.has(r) && [r.start, r.end].every(Number.isFinite)
      const {x_range, y_range} = figure
      if (!moved(x_range) && !moved(y_range)) return
      this._zoom[name] = {...(moved(x_range) ? {x: pair(x_range)} : {}), ...(moved(y_range) ? {y: pair(y_range)} : {})}
    } else if (e.event_name == "reset") {
      for (const n of Object.keys(this._zoom)) {
        const m = this._figure(n)
        if (m == null || m.x_range === figure.x_range || m.y_range === figure.y_range) delete this._zoom[n]
      }
      this._zoom[name] = "reset"
    } else if (e.event_name == "selectiongeometry" && e.final) {
      const {type, x0, x1, y0, y1, x, y} = e.geometry, short = (v: any) => Array.isArray(v) || ArrayBuffer.isView(v) ? `${(v as any).length} points` : v
      setTimeout(() => this._add({action: "points", points: {figure: name, type, ...(type == "rect" ? {x: [x0, x1], y: [y0, y1]} : {x: short(x), y: short(y)}),
        selected: figure.renderers.reduce((n: number, r: any) => n + (r.data_source?.selected?.indices.length ?? 0), 0)}}), 0)
      return
    } else return
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => this._flush(), QUIET_MS)
  }

  private _flush(): void {
    clearTimeout(this._timer)
    const zoom = this._zoom
    if (Object.keys(zoom).length == 0) return
    this._zoom = {}
    this._add({action: "zoom", zoom})
  }

  private _figure(name: string): any {
    return this._figures.find((f) => f.name == name)?.model
  }

  // ---------------------------------------------------------------- the numbers of a step

  // the selected rows of each table with filters; null: not counted yet. Nothing is calculated for it
  rows(): (number | null)[] {
    const out: (number | null)[] = []
    for (const m of this.performance.document._all_models.values()) {
      if (m.type != "LazyIntersectionFilter") continue
      const n = m.row_count()
      if (m.changed.size > 0 || m.pending_filters > 0 || n == null) { out.push(null); continue }
      if (m.counts == null) { out.push(n); continue }
      const c: Uint8Array | Int32Array = m._vectorize ? new Uint8Array(m.counts.buffer, m.counts.byteOffset, m.counts.length * 4) : m.counts, end = Math.min(n, c.length)
      let selected = n - end
      for (let i = 0; i < end; i++) if (c[i] === 0) selected++
      out.push(selected)
    }
    return out
  }

  // all numbers drawn in the open tabs: how many, a check number (each number times its place) and its scale
  drawn(): [number, number, number] {
    let n = 0, check = 0, scale = 0, place = 0
    for (const {model, tabs} of this._figures) {
      if (!tabs.every(([m, i]) => m.active == i)) continue
      for (const r of model.renderers) {
        if (r.type != "GlyphRenderer" || !r.visible) continue
        for (const v of Object.values(r.glyph.attributes) as any[]) {
          const column = typeof v?.field == "string" ? r.data_source.get_column(v.field) : null
          if (column == null) continue
          place++
          for (let i = 0; i < column.length; i++) {
            const x = column[i]
            if (typeof x != "number" || !Number.isFinite(x)) continue
            const w = 1 + (31 * place + i) % 97, y = w * x
            n++
            check += y
            scale += Math.abs(y)
          }
        }
      }
    }
    return [n, Number(check.toPrecision(15)), Number(scale.toPrecision(3))]
  }

  // ---------------------------------------------------------------- the file

  file(): Log {
    this._flush()
    const s = this.states
    return {format: FORMAT, version: VERSION, date: new Date().toISOString(), page: s?.page ?? "", rootinteractive: s?.rootinteractive ?? "", data: s?.data ?? {},
            browser: navigator.userAgent, cores: navigator.hardwareConcurrency, window: [window.innerWidth, window.innerHeight],
            open_s: this.performance.opened_ms != null ? round(this.performance.opened_ms / 1000, 2) : null, dropped: this.dropped, first: this.first, steps: this.steps}
  }

  // a text says why the file is refused
  load(content: string): string | null {
    const f = checkLog(content)
    if (typeof f == "string") return f
    this.loaded = f
    this.foreign = this.texts().length > 0
    this.performance.updated.emit()
    return null
  }

  // the program texts of the loaded log: they run only after the user has read them
  texts(): [string, string][] {
    const code = new Set((this.states?.resolve() ?? []).filter((c: any) => c.models[0].type == "TextAreaInput").map((c: any) => c.spec.name)), out: [string, string][] = []
    const look = (controls?: Controls) => { for (const [k, v] of Object.entries(controls ?? {})) {
      if (code.has(k) && !same(v.value, this.states.start[k]?.value) && !out.some(([a, b]) => a == k && b === String(v.value))) out.push([k, String(v.value)])
    } }
    if (this.loaded != null) for (const c of [this.loaded.first.controls, ...this.loaded.steps.map((x) => x.changed)]) look(c)
    return out
  }

  // ---------------------------------------------------------------- the replay

  static _after(p: Place, s: Step): Place {
    return {...p, controls: {...p.controls, ...s.changed}, tabs: {...p.tabs, ...s.opened}, zoom: {...p.zoom, ...s.zoom}, curves: {...p.curves, ...s.curves}}
  }

  private _open(tabs: {[bar: string]: string}, problems: string[]): boolean {
    let any = false
    for (const [bar, title] of Object.entries(tabs)) {
      const m = this._bars.find((b) => b.name == bar)?.model, i = m == null ? -1 : m.tabs.findIndex((_: any, k: number) => PageLog._title(m, k) == title)
      if (i < 0) problems.push(`no tab ${title} here`)
      else if (m.active != i) {
        m.active = i
        any = true
      }
    }
    return any
  }

  private _look(p: {zoom?: Zoom, curves?: {[curve: string]: boolean}}, problems: string[]): void {
    for (const [name, to] of Object.entries(p.zoom ?? {})) {
      const m = this._figure(name)
      if (m == null) problems.push(`no ${name} here`)
      else if (to === "reset") m.reset.emit()
      else for (const [r, v] of [[m.x_range, to.x], [m.y_range, to.y]] as [any, [number, number] | undefined][]) {
        if (v == null) continue
        r.have_updated_interactively = true
        r.setv({start: v[0], end: v[1]})
      }
    }
    for (const [name, visible] of Object.entries(p.curves ?? {})) {
      const r = this._curves.get(name)
      if (r == null) problems.push(`no ${name} here`)
      else r.visible = visible
    }
  }

  // the state before the first step; the log of a file if one is loaded, else that of this page
  async begin(log: Log | null = null): Promise<Played & {of: number}> {
    this._flush()
    this._script = JSON.parse(JSON.stringify(log ?? this.loaded ?? this.file())) as Log
    const {first, steps} = this._script, problems: string[] = []
    this._before = this.steps.reduce(PageLog._after, this.first)
    this._place = first
    this.playing = {step: 0, of: steps.length, text: "the first state"}
    this.performance.updated.emit()
    // back to the look of the page: what was zoomed or hidden here, and what the log will change
    const zoomed = this._figures.filter(({model}) => [model.x_range, model.y_range].some((r) => r.have_updated_interactively === true))
    this._look({zoom: Object.fromEntries(zoomed.map(({name}) => [name, "reset" as const])), curves: Object.fromEntries([...this._curves.keys()].map((k) => [k, true]))}, problems)
    this._open(first.tabs, problems)
    const played = await this._set(first.controls, first.parameters)
    this._look(first, problems)
    return {...played, problems: [...problems, ...played.problems], differs: [], of: steps.length}
  }

  private async _set(controls: Controls, parameters: any): Promise<Played> {
    const {calculated_ms, shown_ms, problems, texts} = await this.performance.play({name: "log", controls, parameters, ...(this.loaded != null && this.foreign ? {foreign: true} : {})})
    return {calculated_ms, shown_ms, problems, texts: texts ?? [], differs: []}
  }

  // one step, and how it differs from what was written down
  async play(i: number): Promise<Played> {
    const s = this._script!.steps[i], problems: string[] = [], since = performance.now()
    let played: Played = {calculated_ms: 0, shown_ms: 0, problems: [], texts: [], differs: []}
    this.playing = {step: i + 1, of: this._script!.steps.length, text: stepText(s)}
    this.performance.updated.emit()
    this._place = PageLog._after(this._place, s)
    this._look(s, problems)
    const opened = this._open(s.opened ?? {}, problems)
    if (s.changed != null || s.action == "restore") played = await this._set(this._place.controls, this._place.parameters)
    else if (opened) played = {...played, ...await this.performance.until_shown(since)}
    if (s.action == "points") problems.push("points selected with the mouse are not replayed")
    const differs: string[] = []
    if (s.rows != null) {
      const rows = this.rows()
      if (rows.length != s.rows.length || rows.some((n, k) => n != null && s.rows![k] != null && n != s.rows![k])) differs.push(`${rows.join(", ")} rows selected, ${s.rows.join(", ")} in the log`)
    }
    if (s.drawn != null) {
      const [n, check, scale] = this.drawn(), [n0, check0, scale0] = s.drawn
      if (n != n0) differs.push(`${n} numbers drawn, ${n0} in the log`)
      else if (Math.abs(check - check0) > 1e-9 * Math.max(scale, scale0)) differs.push("other numbers are drawn than in the log")
    }
    return {...played, problems: [...problems, ...played.problems], differs}
  }

  end(): void {
    this.playing = null
    this._script = null
    // the page is in another state now; this page's own log gets it as one step, so that it stays complete
    const {zoom, curves} = this._place, was = this._before, other: {zoom: Zoom, curves: {[curve: string]: boolean}} = {zoom: {}, curves: {}}
    for (const k of new Set([...Object.keys(was.zoom), ...Object.keys(zoom)])) if (!same(zoom[k] ?? "reset", was.zoom[k] ?? "reset")) other.zoom[k] = zoom[k] ?? "reset"
    for (const k of new Set([...Object.keys(was.curves), ...Object.keys(curves)])) if ((curves[k] ?? true) != (was.curves[k] ?? true)) other.curves[k] = curves[k] ?? true
    if (Object.keys(other.zoom).length + Object.keys(other.curves).length > 0) this._add({action: "replay", ...other})
    this.step(null, null, true)
    this.performance.updated.emit()
  }

  stop(): void {
    this._stop = true
  }

  // the whole log; `pause_ms`: after each step, so that the user sees it. The page stays in the last state
  result: {steps: number, of: number, differs: string[], problems: string[], calculated_ms: number, recorded_ms: number} | null = null

  async replay(pause_ms: number = 400): Promise<any> {
    if (this._silent) return null
    this._stop = false
    this.result = null
    const differs: string[] = [], problems: string[] = [], result = {steps: 0, of: 0, differs, problems, calculated_ms: 0, recorded_ms: 0}
    const note = (where: string, p: Played) => {
      for (const x of p.differs) differs.push(`${where}: ${x}`)
      for (const x of [...p.problems, ...p.texts.map(([k]) => `${k}: program text of a file, not used`)]) if (!problems.some((y) => y.endsWith(x))) problems.push(`${where}: ${x}`)
    }
    try {
      const first = await this.begin(), {steps} = this._script!
      result.of = first.of
      note("first state", first)
      for (let i = 0; i < steps.length && !this._stop; i++) {
        const played = await this.play(i)
        note(`step ${i + 1} (${stepText(steps[i])})`, played)
        result.steps++
        if (steps[i].calculated_ms != null) {
          result.calculated_ms += played.calculated_ms
          result.recorded_ms += steps[i].calculated_ms!
        }
        if (pause_ms > 0) await new Promise((done) => setTimeout(done, pause_ms))
      }
      this.result = result
      return result
    } finally {
      this.end()
    }
  }
}

const number = (x: any): string => typeof x == "number" ? String(Number(x.toPrecision(4))) : String(x)

// a step as the user reads it
export function stepText(s: Step): string {
  const parts: string[] = []
  if (s.state != null) parts.push(`state ${s.state}`)
  else for (const [k, v] of Object.entries(s.changed ?? {})) {
    const range = Array.isArray(v.value) && v.value.length == 2 && v.value.some((x: any) => typeof x == "number")
    parts.push(`${k} = ${Array.isArray(v.value) ? v.value.map(number).join(range ? " ... " : ", ") || "nothing" : number(v.value)}`)
  }
  for (const v of Object.values(s.opened ?? {})) parts.push(`tab ${v}`)
  for (const [k, v] of Object.entries(s.zoom ?? {})) parts.push(`${v === "reset" ? "reset" : "zoom"} ${k}`)
  for (const [k, v] of Object.entries(s.curves ?? {})) parts.push(`${k} ${v ? "shown" : "hidden"}`)
  if (s.points != null) parts.push(`points selected in ${s.points.figure}`)
  if (s.error != null) parts.push(`error: ${s.error}`)
  const text = parts.join("; ")
  return text.length > 90 ? `${text.slice(0, 89)}\u2026` : text
}
