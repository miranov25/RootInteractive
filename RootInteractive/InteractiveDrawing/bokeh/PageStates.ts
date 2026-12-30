// PHASE_5_6_1 (Claude10.RI, 2026-12-28; proposal v0.4 of Claude3.RI, chapter 4): the state of a page - the values of all controls
// and parameters, never a picture - is read, checked, restored, kept by the browser and written into a file or a new page.
// - One function restores a state (restore), for the user, the tests and a monitor, also on pages without the tab.
// - First everything is checked, then the page is changed; then every control is looked at again. What does not fit is
//   reported, never passed over. After an error the state before comes back.
// - The result does not depend on what was on the page before: a value that is not in a state is the one in the code.
// - First all controls are set, then the open figures calculate once.
// - An end of a range is kept as "min" or "max", all entries of a list as "all": with other data the control still keeps
//   everything there. The limits in the code are never changed.
// - A text of a file is never run without a click of the user ("Use text").
// - For each name the newest action counts, also "Delete": in the page, in the browser and in another window.
import {Model} from "model"
import {MenuItemClick} from "core/bokeh_events"
import {Signal0} from "core/signaling"
import * as p from "core/properties"

export type Entry = {value?: any, state?: string}
export type Controls = {[name: string]: Entry}
export type Snapshot = {name: string, time?: string, made?: string, data?: any, foreign?: boolean, controls: Controls,
                        parameters?: {[name: string]: any}}
export type Result = {changed: number, problems: string[], missing: string[], texts: [string, string][], failed: boolean}
type Spec = {name: string, kind: string, models: string[], popup: string, toggle: string, filter: string,
             limits: number[] | null, integer: boolean}
type Control = {spec: Spec, models: any[], popup: any, toggle: any, filter: any}
type Fitted = {raw: any, state: string | null, notes: string[]}
type Node_ = {el: Element, attributes: [string, string][], children: (Node_ | Text)[]}

export const START = "start"
const FORMAT = "RootInteractive snapshots", VERSION = 1, SCRIPT_ID = "ri-snapshots", WAIT_MS = 5000

const has = (o: any, k: string): boolean => o != null && Object.prototype.hasOwnProperty.call(o, k)
const isObject = (x: any): boolean => typeof x == "object" && x != null && !Array.isArray(x)
const isNumber = (x: any): boolean => typeof x == "number" && Number.isFinite(x)
const text = (x: any): string => JSON.stringify(x) ?? String(x)
const pause = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms))
// the same content, whatever the order of the keys
function canonical(x: any): string {
  if (Array.isArray(x)) return `[${x.map(canonical).join(",")}]`
  if (isObject(x)) return `{${Object.keys(x).sort().filter((k) => x[k] !== undefined).map((k) => `${JSON.stringify(k)}:${canonical(x[k])}`).join(",")}}`
  return text(x)
}
export const same = (a: any, b: any): boolean => canonical(a) == canonical(b)
const copy = (x: any): any => x === undefined ? undefined : JSON.parse(JSON.stringify(x))

// the content of a file, or a text that says why it cannot be used (as checkFile in PageStates.py)
export function checkFile(content: string): any | string {
  let f: any
  try {
    f = JSON.parse(content)
  } catch (e) {
    return "this is no JSON file"
  }
  if (!isObject(f) || f.format !== FORMAT) return "this is no file with RootInteractive snapshots"
  if (f.version !== VERSION) return `the file has version ${text(f.version)}, this page knows version ${VERSION}`
  if (!Array.isArray(f.snapshots)) return "the file has no list of snapshots"
  const names = new Set<string>()
  for (const s of f.snapshots) {
    if (!isObject(s) || typeof s.name != "string" || s.name.trim() == "" || !isObject(s.controls)
        || Object.values(s.controls).some((c) => !isObject(c)) || !(s.parameters === undefined || isObject(s.parameters))) {
      return "a snapshot in the file has no name or no controls"
    }
    if (s.name == START) return `the name ${START} belongs to the state in the code`
    if (names.has(s.name)) return `two snapshots in the file have the name ${s.name}`
    names.add(s.name)
    for (const k of ["time", "made"]) if (typeof s[k] != "string") delete s[k]
  }
  if (!isObject(f.deleted)) f.deleted = {}
  for (const k of Object.keys(f.deleted)) if (typeof f.deleted[k] != "string") delete f.deleted[k]
  if (typeof f.default != "string") f.default = null
  if (typeof f.default_time != "string") f.default_time = ""
  return f
}

export namespace PageStates {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Model.Props & {
    page: p.Property<string>
    named: p.Property<boolean>
    active: p.Property<boolean>
    controls: p.Property<Spec[]>
    start: p.Property<any>
    parameters: p.Property<any>
    not_saved: p.Property<string[]>
    data: p.Property<any>
    definition: p.Property<any>
    states: p.Property<any>
    rootinteractive: p.Property<string>
    menu_above: p.Property<number>
  }
}

export interface PageStates extends PageStates.Attrs {}

export class PageStates extends Model {
  properties: PageStates.Props

  updated: Signal0<this>                 // a control was moved, or the list of states is another one
  chosen: string | null                  // the state restored or saved last; null: none
  began: Signal0<this>                   // a restore was asked for (PagePerformance takes the time)
  asked: string | null                   // the name of the state that is restored; null: it has none
  busy: boolean                          // a restore is running
  opened: boolean                        // the default state is restored: the page is ready for the user
  last: Result | null
  message: string                        // what the user has to know about the last action
  done: string                           // what the last action did, in a few words
  snapshots: Map<string, Snapshot>
  default_name: string | null
  private _own: Set<string>              // states that do not come from the code of the page: the browser keeps them
  private _gone: Map<string, string>     // deleted names, with the time
  private _default_time: string
  private _base: string
  private _controls: Control[] | null
  private _queue: Promise<any>
  private _waiting: number
  private _timer: number
  private _page: Node_ | null
  private _browser_problem: string
  private _on_storage: ((e: StorageEvent) => void) | null

  constructor(attrs?: Partial<PageStates.Attrs>) {
    super(attrs)
  }

  static __name__ = "PageStates"

  static {
    this.define<PageStates.Props>(({Any, Array, Boolean, Int, String}) => ({
      page: [String, ""],
      named: [Boolean, false],
      active: [Boolean, false],
      controls: [Array(Any), []],
      start: [Any, {}],
      parameters: [Any, {}],
      not_saved: [Array(String), []],
      data: [Any, {}],
      definition: [Any, {}],
      states: [Any, {}],
      rootinteractive: [String, ""],
      menu_above: [Int, 6],
    }))
  }

  initialize(): void {
    super.initialize()
    this.updated = new Signal0(this, "updated")
    this.began = new Signal0(this, "began")
    this.busy = false
    this.asked = null
    this._waiting = 0
    this.chosen = START
    this.opened = false
    this.last = null
    this.message = ""
    this.done = ""
    this.snapshots = new Map()
    this.default_name = null
    this._own = new Set()
    this._gone = new Map()
    this._default_time = ""
    this._base = ""
    this._controls = null
    this._queue = Promise.resolve()
    this._timer = 0
    this._page = null
    this._browser_problem = ""
    this._on_storage = null
    for (const k of ["start", "parameters", "data", "definition", "states"]) {      // Bokeh reads a dictionary as a Map or an object
      this.setv({[k]: plainObject((this as any)[k])} as any, {silent: true})
    }
    this.setv({controls: this.controls.map((c) => plainObject(c))} as any, {silent: true})
    if (!this.active) return
    this._page = remember(document.documentElement)        // before anything is drawn: the page as it was written
    this._open().catch((e) => {
      this.opened = true                     // the page can be used; the user has to know it
      this._say(`the saved states could not be opened: ${e?.message ?? e}`)
      throw e
    })
  }

  // ---------------------------------------------------------------- the controls

  // the controls on the page. The models are given by their ids, as in RIStatistics
  resolve(): Control[] {
    if (this._controls != null) return this._controls
    const doc: any = this.document
    if (doc == null) throw new Error("PageStates: the page is not built yet")
    const get = (id: string) => id != "" ? doc.get_model_by_id(id) : null
    this._controls = this.controls.map((spec) => ({spec, models: spec.models.map(get), popup: get(spec.popup), toggle: get(spec.toggle),
                                                   filter: get(spec.filter)})).filter((c) => c.models.every((m) => m != null))
    return this._controls
  }

  // the ends of a range or a pair of fields; those of a column computed in the browser are known only there
  private _ends(c: Control): [number, number] {
    if (c.filter != null) c.filter.ensure_limits?.()
    if (c.spec.kind != "spinnerRange") return [c.models[0].start, c.models[0].end]
    const g = c.filter?.data_limits?.()
    return g != null ? [g.start, g.end] : c.spec.limits as [number, number]
  }

  private _middle(c: Control): number | null {
    return c.filter?.data_limits?.()?.centre ?? null
  }

  private static _attribute(c: Control): string {
    return c.models[0].type == "Toggle" ? "active" : "value"
  }

  private static _entries(c: Control): string[] {
    return c.models[0].options.map((o: any) => Array.isArray(o) ? o[0] : o)
  }

  private static _states(c: Control): string[] | null {
    if (c.popup != null) return c.popup.menu.filter((x: any) => x != null).map((x: any) => Array.isArray(x) ? x[1] : x)
    return c.toggle != null ? ["off", "on"] : null
  }

  // what the models hold now
  private _raw(c: Control): any {
    return c.spec.kind == "spinnerRange" ? c.models.map((m) => m.value) : copy(c.models[0][PageStates._attribute(c)])
  }

  private _state(c: Control): string | null {
    return c.popup != null ? c.popup.label : c.toggle != null ? (c.toggle.active ? "off" : "on") : null
  }

  // the value in the form of the file
  private _value(c: Control): any {
    const raw = this._raw(c), type = c.models[0].type
    if (type == "RangeSlider" || c.spec.kind == "spinnerRange") {
      const [lo, hi] = this._ends(c)
      // the slider's own rule: a value nearer to an end than half a step is this end (the arrow keys stop a little before it)
      const [near_lo, near_hi] = type == "RangeSlider" ? atEnds(c.models[0]) : [raw[0] === lo, raw[1] === hi]
      return [near_lo ? "min" : raw[0], near_hi ? "max" : raw[1]]
    }
    if (type == "Slider") return c.filter != null && raw === this._middle(c) ? "middle" : raw
    if (type == "MultiSelect" || type == "MultiChoice") {
      const all = PageStates._entries(c)
      return all.length > 0 && all.every((x) => raw.includes(x)) ? "all" : raw
    }
    return raw
  }

  capture(): {controls: Controls, parameters: any} {
    const controls: Controls = {}
    for (const c of this.resolve()) {
      const state = this._state(c)
      controls[c.spec.name] = {value: copy(this._value(c)), ...(state != null ? {state} : {})}
    }
    return {controls, parameters: copy(this.parameters)}
  }

  // a value of a state for this control: {raw} as the models take it, with notes; or a text that says why it does not fit
  private _fit_value(c: Control, v: any): {raw: any, notes: string[]} | string {
    const {kind, integer} = c.spec, m = c.models[0], type = m.type, notes: string[] = []
    if (type == "RangeSlider" || kind == "spinnerRange") {
      if (!Array.isArray(v) || v.length != 2 || !(v[0] === "min" || isNumber(v[0])) || !(v[1] === "max" || isNumber(v[1]))) {
        return `${text(v)} is no range`
      }
      const [lo, hi] = this._ends(c)
      let a: number = v[0] === "min" ? lo : v[0], b: number = v[1] === "max" ? hi : v[1]
      if (kind == "spinnerRange") return {raw: [a, b], notes}           // the two fields take every number, also crossed ones
      if (a > b || a > hi || b < lo) return `the range ${a} to ${b} is empty here (${lo} to ${hi})`
      if (a < lo) { notes.push(`${a} is below the control, ${lo} is used`); a = lo }
      if (b > hi) { notes.push(`${b} is above the control, ${hi} is used`); b = hi }
      return {raw: [a, b], notes}
    }
    if (type == "Slider" || type == "Spinner") {
      if (type == "Slider" && v === "middle") return {raw: this._middle(c) ?? m.value, notes}
      if (!isNumber(v)) return `${text(v)} is no number`
      if (integer && !Number.isInteger(v)) return `${v} is no whole number`
      const lo = type == "Slider" ? m.start : m.low, hi = type == "Slider" ? m.end : m.high
      if ((lo != null && v < lo) || (hi != null && v > hi)) return `${v} is not between ${lo ?? "-∞"} and ${hi ?? "∞"}`
      return {raw: v, notes}
    }
    if (type == "MultiSelect" || type == "MultiChoice") {
      const all = PageStates._entries(c)
      if (v === "all") return {raw: all, notes}
      if (!Array.isArray(v) || v.some((x) => typeof x != "string")) return `${text(v)} is no list of entries`
      const here = [...new Set(v as string[])].filter((x) => all.includes(x)), gone = v.filter((x: string) => !all.includes(x))
      if (gone.length > 0 && here.length == 0) return `no entry ${gone.join(", ")} here`
      if (gone.length > 0) notes.push(`no entry ${gone.join(", ")} here, used ${here.join(", ")}`)
      return {raw: here, notes}
    }
    if (type == "Select") {
      if (typeof v != "string") return `${text(v)} is no entry`
      return PageStates._entries(c).includes(v) ? {raw: v, notes} : `no entry ${v} here`
    }
    if (type == "Toggle") return typeof v == "boolean" ? {raw: v, notes} : `${text(v)} is not true or false`
    return typeof v == "string" ? {raw: v, notes} : `${text(v)} is no text`
  }

  private _fit(c: Control, entry: Entry): Fitted {
    const start = this.start[c.spec.name], notes: string[] = [], states = PageStates._states(c)
    let state: string | null = states == null ? null : entry.state ?? null
    if (states != null && !states.includes(state as any)) {
      notes.push(`no state ${text(state)} of its button, ${start.state} is used`)
      state = start.state
    }
    let fitted = this._fit_value(c, entry.value)
    if (typeof fitted == "string") {
      notes.push(`${fitted}; the value of the code is used`)
      const own = this._fit_value(c, start.value)
      fitted = typeof own == "string" ? {raw: this._raw(c), notes: [own]} : {raw: own.raw, notes: []}
    }
    return {raw: fitted.raw, state, notes: [...notes, ...fitted.notes]}
  }

  private _write(c: Control, raw: any): boolean {
    if (same(this._raw(c), raw)) return false
    if (c.spec.kind == "spinnerRange") c.models.forEach((m, i) => { if (m.value !== raw[i]) m.value = raw[i] })
    else c.models[0][PageStates._attribute(c)] = copy(raw)
    return true
  }

  private _press(c: Control, state: string | null): boolean {
    if (state == null || this._state(c) == state) return false
    if (c.popup != null) c.popup.trigger_event(new MenuItemClick(state))
    else c.toggle.active = state == "off"
    return true
  }

  // the programs of the controls run a moment after the change; a window in the background draws nothing, so no frame is awaited
  private async _until(ready: () => boolean): Promise<boolean> {
    const end = Date.now() + WAIT_MS
    await pause(0)
    while (!ready()) {
      if (Date.now() > end) return false
      await pause(5)
    }
    return true
  }

  // ---------------------------------------------------------------- restore

  // two restores never overlap
  restore(state: Snapshot | {controls: Controls, parameters?: any, foreign?: boolean}): Promise<Result> {
    this._waiting++
    this.asked = (state as any).name ?? null
    this.busy = true
    this.began.emit()
    const next = this._queue.then(() => this._restore(state as any)).finally(() => { this.busy = --this._waiting > 0 })
    this._queue = next.catch(() => {})
    return next
  }

  private async _restore(state: {controls: Controls, parameters?: any, foreign?: boolean}): Promise<Result> {
    const problems: string[] = [], missing: string[] = [], texts: [string, string][] = []
    const controls = this.resolve(), names = new Set(controls.map((c) => c.spec.name)), given = state.parameters ?? {}
    // first check everything
    for (const name of Object.keys(state.controls)) {
      if (names.has(name)) continue
      if (has(this.parameters, name)) {
        if (!same(this.parameters[name], state.controls[name].value)) problems.push(this._fixed(name, state.controls[name].value))
      } else problems.push(`${name}: not on this page`)
    }
    for (const name of Object.keys(given)) {
      if (names.has(name) || has(state.controls, name)) continue
      if (!has(this.parameters, name)) problems.push(`${name}: not on this page`)
      else if (!same(this.parameters[name], given[name])) problems.push(this._fixed(name, given[name]))
    }
    const plan: {c: Control, to: Fitted}[] = []
    for (const c of controls) {
      const {name} = c.spec, start: Entry = this.start[name]
      const entry: Entry = {...(has(state.controls, name) ? state.controls[name] : has(given, name) ? {value: given[name]} : {})}
      if (entry.value === undefined) {
        entry.value = start.value
        missing.push(name)
      }
      if (start.state != null && entry.state == null) {
        entry.state = start.state
        if (!missing.includes(name)) missing.push(`${name} (button)`)
      }
      if (state.foreign === true && c.models[0].type == "TextAreaInput" && entry.value !== start.value) {
        texts.push([name, String(entry.value)])
        entry.value = start.value
      }
      const to = this._fit(c, entry)
      for (const note of to.notes) problems.push(`${name}: ${note}`)
      plan.push({c, to})
    }
    // then change the page: the parameters first, because a column or a range may follow them
    plan.sort((a, b) => Number(b.c.popup == null) - Number(a.c.popup == null))
    const before = plan.map(({c}) => ({c, raw: this._raw(c), state: this._state(c)}))
    const reached = (list: {c: Control, state: string | null}[]) => list.every((x) => this._state(x.c) == x.state)
    let changed = 0
    const release = this._hold()
    try {
      for (const {c, to} of plan) {
        const value = this._write(c, to.raw), button = this._press(c, to.state)
        if (value || button) changed++
      }
    } catch (e) {
      await this._until(() => true)
      for (const b of before) {
        try { this._write(b.c, b.raw) } catch (_) { /* the control that failed */ }
        try { this._press(b.c, b.state) } catch (_) { /* its button */ }
      }
      await this._until(() => reached(before))
      await release()
      return {changed: 0, problems: [`stopped, the state before is back: ${(e as any)?.message ?? e}`], missing: [], texts: [], failed: true}
    }
    await this._until(() => reached(plan.map(({c, to}) => ({c, state: to.state}))))
    await release()
    // and look at every control again
    let failed = false
    for (const {c, to} of plan) {
      if (!same(this._raw(c), to.raw)) {
        problems.push(`${c.spec.name}: is ${text(this._raw(c))}, not ${text(to.raw)}`)
        failed = true
      }
      if (this._state(c) != to.state) {
        problems.push(`${c.spec.name}: its button is ${this._state(c)}, not ${to.state}`)
        failed = true
      }
    }
    return {changed, problems, missing, texts, failed}
  }

  // The figures, the combined filters and the counts of rows wait, until the returned function is called: each calculates once
  private _hold(): () => Promise<void> {
    const held = [...(this.document as any)._all_models.values()].filter((m: any) => typeof m.hold == "function" && typeof m.release == "function")
    for (const m of held) m.hold()
    return async () => {
      await pause(0)                         // the programs of the controls have ended
      // from the filters to the figures, and a table after the table that it reads, so that each is told once
      const kinds = ["LazyIntersectionFilter", "HistogramCDS", "HistoNdCDS", "DownsamplerCDS"]
      const place = (m: any) => kinds.includes(m.type) ? kinds.indexOf(m.type) : kinds.length
      const depth = (m: any): number => m.source == null ? 0 : 1 + depth(m.source)
      const order = held.map((m: any) => ({m, place: place(m), depth: depth(m)})).sort((a, b) => a.place - b.place || a.depth - b.depth)
      for (const {m} of order) m.release()
    }
  }

  private _fixed(name: string, value: any): string {
    return `the parameter ${name} has no control: it is ${text(this.parameters[name])} here and ${text(value)} in the snapshot`
  }

  // wait until all open figures are drawn (for the tests and a monitor)
  async idle(): Promise<boolean> {
    await this._queue
    await pause(0)
    return this._until(() => (this.document as any)?.is_idle === true)
  }

  // ---------------------------------------------------------------- the list of states

  state(name: string): Snapshot | null {
    return name == START ? {name: START, controls: this.start, parameters: this.parameters} : this.snapshots.get(name) ?? null
  }

  get changed(): boolean {
    return this._controls != null && canonical(this.capture().controls) != this._base
  }

  // every action first reads what the browser holds now: another window may have saved a state meanwhile
  async go(name: string, use_text: boolean = false): Promise<Result | null> {
    this._sync()
    const s = this.state(name)
    if (s == null) {
      this._say(`there is no state ${name}`)
      return null
    }
    let kept = ""
    if (use_text && s.foreign) {
      const {foreign, ...rest} = s
      this._put({...rest, time: this._now(s.time)}, true)
      kept = this._keep()
    }
    const result = await this.restore(this.state(name)!)
    this.last = result
    this.chosen = name
    this._base = canonical(this.capture().controls)
    const parts = [
      s.data != null && !same(s.data, this.data) ? `made with other data: ${plainText(s.data)}; this page has ${plainText(this.data)}` : "",
      result.problems.length > 0 ? `${result.failed ? "Not restored" : "Does not fit"}: ${result.problems.join("; ")}` : "",
      result.missing.length > 0 ? `Not in this snapshot, the value of the code is used: ${result.missing.join(", ")}` : "",
      result.texts.length > 0 ? `Program text of a file, not used: ${result.texts.map(([k, v]) => `${k} = ${v}`).join("; ")}. Read it, then press "Use text"` : "",
      kept]
    this._say(parts.filter((x) => x != "").join(". "))
    return result
  }

  // the state now, under a name (empty: a free one); returns the name
  save(name: string = ""): string | null {
    this._sync()
    name = name.trim()
    if (name == START) {
      this._say(`the name ${START} belongs to the state in the code`)
      return null
    }
    for (let i = this.snapshots.size + 1; name == ""; i++) if (!this.snapshots.has(`snapshot ${i}`)) name = `snapshot ${i}`
    const now = this.capture(), old = this.snapshots.get(name)
    this._put({name, time: this._now(old?.time, this._gone.get(name)), data: copy(this.data), ...now}, true)
    this._gone.delete(name)
    this.chosen = name
    this._base = canonical(now.controls)
    const lost = this.not_saved.length > 0 ? `these parameters cannot be saved: ${this.not_saved.join(", ")}` : ""
    this._say([this._keep(), lost].filter((x) => x != "").join(". "), old != null ? `${name} is replaced` : "")
    return name
  }

  remove(name: string): boolean {
    this._sync()
    const s = this.snapshots.get(name)
    if (s == null) return false
    this._gone.set(name, this._now(s.time))
    this.snapshots.delete(name)
    this._own.delete(name)
    if (this.default_name == name) this._set_default(null)
    if (this.chosen == name) this.chosen = null
    this._say(this._keep(), `${name} is deleted`)
    return true
  }

  // null or "start": the page opens as in the code
  make_default(name: string | null): boolean {
    this._sync()
    if (name == START) name = null
    if (name != null && !this.snapshots.has(name)) return false
    this._set_default(name)
    this._say(this._keep(), `the page opens in ${name ?? START}`)
    return true
  }

  // the states of a file come to the own ones; the same name with another state gets another name
  load(content: string): boolean {
    this._sync()
    const f = checkFile(content)
    if (typeof f == "string") {
      this._say(`Not loaded: ${f}`)
      return false
    }
    const renamed: string[] = []
    let known = 0
    for (const s of f.snapshots as Snapshot[]) {
      const is_here = (n: string) => {
        const own = this.snapshots.get(n)
        return own != null && same([own.controls, own.parameters ?? {}], [s.controls, s.parameters ?? {}])
      }
      let name = s.name
      for (let i = 1; this.snapshots.has(name) && !is_here(name); i++) name = `${s.name} (file${i > 1 ? ` ${i}` : ""})`
      if (this.snapshots.has(name)) {
        known++
        continue
      }
      if (name != s.name) renamed.push(`${s.name} is now ${name}`)
      this._put({...s, name, time: this._now(this._gone.get(name)), made: s.made ?? s.time, data: s.data ?? f.data ?? "unknown", foreign: true}, true)
      this._gone.delete(name)
    }
    const n = f.snapshots.length - known
    this._say(this._keep(), [`${n} state${n == 1 ? "" : "s"} loaded${known > 0 ? `, ${known} already here` : ""}`, ...renamed,
                             n > 0 ? "click a name to restore it" : ""].filter((x) => x != "").join("; "))
    return true
  }

  // ---------------------------------------------------------------- the file, the new page, the browser

  file(own_only: boolean = false): string {
    const list = [...this.snapshots.values()].filter((s) => !own_only || this._own.has(s.name)).map((s) => {
      const {data, ...rest} = s
      return data == null || same(data, this.data) ? rest : {...rest, data}
    })
    return JSON.stringify({format: FORMAT, version: VERSION, rootinteractive: this.rootinteractive, page: this.page, data: this.data,
                           saved: new Date().toISOString(), default: this.default_name, default_time: this._default_time,
                           deleted: Object.fromEntries(this._gone), ...(own_only ? {} : {definition: this.definition}), snapshots: list}, null, 1)
  }

  // the page as it was written, with the states inside; null: this is no page of its own (a notebook)
  page_text(): string | null {
    const root = this._page
    if (root == null) return null
    let found = false
    const search = (n: Node_ | Text): void => {
      if (n instanceof Text || found) return
      if (n.el.tagName == "SCRIPT" && n.children.some((c) => c instanceof Text && c.data.includes(`"${this.id}"`))) found = true
      n.children.forEach(search)
    }
    search(root)
    if (!found) return null
    const build = (n: Node_ | Text): Node => {
      if (n instanceof Text) return n.cloneNode()
      const el = n.el.cloneNode(false) as Element
      for (const a of [...el.attributes]) el.removeAttribute(a.name)
      for (const [k, v] of n.attributes) el.setAttribute(k, v)
      for (const c of n.children) if (c instanceof Text || c.el.id != SCRIPT_ID) el.appendChild(build(c))
      return el
    }
    const html = build(root) as Element, script = document.createElement("script")
    script.setAttribute("type", "application/json")
    script.id = SCRIPT_ID
    script.textContent = this.file().replace(/</g, "\\u003c")
    const body = html.querySelector("body")!
    body.insertBefore(script, body.firstChild)
    return `<!DOCTYPE html>\n${html.outerHTML}\n`
  }

  get key(): string {
    // two pages without a name of their own do not share their states
    const names = this.named ? "" : `:${hash(this.controls.map((c) => c.name).join("|"))}`
    return `${FORMAT}:${this.page}${names}`
  }

  private _keep(): string {
    if (this._browser_problem != "") return this._browser_problem
    try {
      localStorage.setItem(this.key, this.file(true))
      return ""
    } catch (e) {
      return 'this browser cannot keep the states: use "Save page" or "Save to file"'
    }
  }

  private _sync(): void {
    let content: string | null = null
    try {
      content = localStorage.getItem(this.key)
    } catch (e) { /* _keep says it */ }
    this._browser_problem = ""
    if (content == null) return
    const f = checkFile(content)
    this._browser_problem = typeof f == "string" ? `the states kept by this browser cannot be read (${f}); they are left as they are: use "Save to file"` : ""
    if (typeof f != "string") this._merge(f, true)
  }

  // for each name the newest action counts, also "Delete"
  private _merge(f: any, own: boolean): void {
    const here = new Set([...this.controls.map((c) => c.name), ...Object.keys(this.parameters)])
    for (const [name, time] of Object.entries(f.deleted as {[k: string]: string})) if (time > (this._gone.get(name) ?? "")) this._gone.set(name, time)
    for (const s of f.snapshots as Snapshot[]) {
      const old = this.snapshots.get(s.name), names = Object.keys(s.controls)
      if (own && names.length > 0 && !names.some((n) => here.has(n))) continue            // of another page with this name
      if (old == null || (s.time ?? "") > (old.time ?? "")) this._put({...s, data: s.data ?? f.data}, own)
    }
    for (const [name, time] of [...this._gone]) {
      const s = this.snapshots.get(name)
      if (s != null && (s.time ?? "") > time) this._gone.delete(name)
      else if (s != null) {
        this.snapshots.delete(name)
        this._own.delete(name)
      }
    }
    if (f.default_time > this._default_time || (this._default_time == "" && f.default_time == "" && f.default != null)) {
      this.default_name = f.default
      this._default_time = f.default_time
    }
    if (this.default_name != null && !this.snapshots.has(this.default_name)) this.default_name = null
    if (this.chosen != null && this.chosen != START && !this.snapshots.has(this.chosen)) this.chosen = null
  }

  private _put(s: Snapshot, own: boolean): void {
    this.snapshots.set(s.name, s)
    if (own) this._own.add(s.name)
    else this._own.delete(s.name)
  }

  private _set_default(name: string | null): void {
    this.default_name = name
    this._default_time = this._now(this._default_time)
  }

  // now, and later than what is there: the clock of another computer may be ahead
  private _now(...after: (string | undefined)[]): string {
    const latest = Math.max(...after.map((t) => t != null ? Date.parse(t) + 1 : NaN).filter((t) => !Number.isNaN(t)), Date.now())
    return new Date(latest).toISOString()
  }

  private _say(problem: string, done: string = ""): void {
    this.message = problem
    this.done = done
    this.updated.emit()
  }

  // ---------------------------------------------------------------- the page opens

  private async _open(): Promise<void> {
    const drawn = (doc: any) => doc != null && doc.roots().length > 0 && doc.is_idle          // an empty document is idle, too
    do await pause(10)
    while (!drawn(this.document))
    const problems: string[] = [], add = (f: any | string, where: string, own: boolean) => {
      if (typeof f == "string") problems.push(`${where}: ${f}`)
      else this._merge(f, own)
    }
    if (isObject(this.states) && this.states.format != null) add(checkFile(JSON.stringify(this.states)), "The states of the code", false)
    const script = document.getElementById(SCRIPT_ID)?.textContent
    if (script != null) add(checkFile(script), "The states in this page", false)
    this._sync()
    if (this._browser_problem != "") problems.push(this._browser_problem)
    this._base = canonical(this.capture().controls)
    this._follow()
    if (this.default_name != null) {
      await this.go(this.default_name)
      await this.idle()
    }
    if (problems.length > 0) this._say([...problems, this.message].filter((x) => x != "").join(". "))
    this.opened = true
    this.updated.emit()
  }

  private _follow(): void {
    const moved = () => {
      clearTimeout(this._timer)
      this._timer = window.setTimeout(() => this.updated.emit(), 100)
    }
    for (const c of this.resolve()) {
      for (const m of [...c.models, c.popup, c.toggle]) {
        if (m == null) continue
        for (const k of ["value", "active", "label"]) if (m.properties[k] != null) this.connect(m.properties[k].change, moved)
      }
    }
    this._on_storage = (e) => {                      // another window of this page saved or deleted a state
      if (e.key != this.key) return
      this._sync()
      this.updated.emit()
    }
    window.addEventListener("storage", this._on_storage)
  }

  override destroy(): void {
    if (this._on_storage != null) window.removeEventListener("storage", this._on_storage)
    clearTimeout(this._timer)
    super.destroy()
  }
}

function plainObject(x: any): any {
  if (x instanceof Map) return Object.fromEntries([...x].map(([k, v]) => [k, plainObject(v)]))
  if (Array.isArray(x)) return x.map(plainObject)
  if (x != null && Object.getPrototypeOf(x) === Object.prototype) return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, plainObject(v)]))
  return x
}

// {"rows": 60000, "sum of dEdx": 60330.6} as "60000 rows, sum of dEdx 60330.6"
function plainText(data: any): string {
  if (!isObject(data)) return String(data)
  return Object.entries(data).map(([k, v]) => k == "rows" ? `${v} rows` : `${k} ${v}`).join(", ")
}

// which ends of a range slider its value stands at: the rule of the range controls in bokehTools.py
export function atEnds(w: any): [boolean, boolean] {
  const span = w.end - w.start, ulp = (x: number) => Math.max(Math.abs(x) * 2.220446049250313e-16, 5e-324)
  const s = w.step > 0 && w.step <= span ? w.step : span
  let gap = span - Math.floor(span / s) * s
  if (!(gap > 4 * ulp(w.end))) gap = s
  const lo = Math.max(0.5 * s, 4 * ulp(w.start)), hi = Math.max(0.5 * gap, 4 * ulp(w.end))
  return [w.value[0] <= w.start + lo, w.value[1] >= w.end - hi]
}

// the elements of the page before anything is drawn. Only references are kept: a large page is not copied
function remember(el: Element): Node_ {
  return {el, attributes: [...el.attributes].map((a) => [a.name, a.value]),
          children: [...el.childNodes].flatMap((c): (Node_ | Text)[] => c instanceof Element ? [remember(c)] : c instanceof Text ? [c] : [])}
}

function hash(t: string): string {
  let h = 2166136261
  for (let i = 0; i < t.length; i++) h = Math.imul(h ^ t.charCodeAt(i), 16777619)
  return (h >>> 0).toString(16)
}
