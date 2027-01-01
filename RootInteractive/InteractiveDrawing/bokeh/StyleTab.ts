// PHASE_5_7, delivery 3 (Claude10.RI, 2026-12-30): the control tab "Style" (proposal v0.3 of Claude20.RI, chapters 3 and 6; the
// semantics of his test page). StyleTab.py says what a figure is made of.
// - Every figure has a style of its own. A control changes all figures of the open tab.
// - The same value in all of them: the control shows it. Sizes with one common factor on Python's sizes: it shows the factor.
//   Otherwise it shows "different"; a chosen value then acts on all, for sizes a factor on the present ones.
// - The state (`value`) holds only what differs from Python, by the fixed name of the figure. A snapshot gets `complete()`: all
//   settings, so that the saved picture comes back, also when the style in Python is another one meanwhile.
// - check() reads a state before anything changes: a setting that does not fit is as in Python and is named, for the tab, for the
//   snapshots and for the replay of the log; never the setting that was there before.
import {Div, DivView} from "models/widgets/div"
import {Signal0} from "core/signaling"
import * as p from "core/properties"
import {distinct, quantileEntries, quantileLayout} from "./GridQuantiles"

const PT = 4 / 3
export type Style = {[name: string]: any}
export type State = {[figure: string]: Style}
export type Control = {kind: "slider" | "menu" | "number" | "numbers", most: number, examples: string[], text: string, range: [number, number, number], size: boolean, options: [string, any][], names: string[] | null,
                       limits: [number | null, number | null, boolean, boolean] | null, allowed: string}
// a state as it will be used, and what does not fit
export type Checked = {text: string, notes: string[]}
type Part = [any, string, number, number, string]                // model, what it is, group, curve, its Y column
// for the mean and the median: the column of Y, and the columns of the ends of the two kinds of error bars
type Choices = {[central: string]: {y: string, sem?: [string, string], std?: [string, string]}}
export type Figure = {name: string, tab: number, grid: any, start: Style, used: string[], parts: Part[],
                      colors: {[label: string]: {value: any, drawn: string[][], groups: string[], curves: string[]}}, pairs: number | null,
                      markers: {[label: string]: {value: any, groups: [string, number][]}} | null, dashes: {[code: string]: any}, patterns: number[][],
                      facets: number, counts: boolean, choices: Choices[] | null, statistics: any, boxes: any[], y_labels: {[central: string]: string},
                      quantiles: any, quantiles_legend: any, above: any[], filters: any[], hints: {[name: string]: string}, reads_quantile: boolean, description: any, texts: any[], legends: any[], inside: any, groups: number,
                      labels: {models: [any, string, string][], headings: {[key: string]: string}, legend: {[key: string]: string}, title: string, selection: string,
                               legend_keys: [string, string[]][], xlabel: string | null, ylabel: string | null}}
// the texts that the control tab "Labels" changed (LabelsTab.ts); headings and names of the legend by their bin or curve (gridLabels)
export type Labels = {title?: string, selection?: string, xlabel?: string, ylabel?: string, headings?: {[text: string]: string},
                      legend?: {[text: string]: string}}
export type Shown = {used: boolean, value: any, factor: number | null, different: boolean, zero?: boolean}

const ALGORITHM = "statistics.algorithm"
export const same = (a: any, b: any): boolean => JSON.stringify(a) === JSON.stringify(b)
const round = (x: number): number => Number(x.toPrecision(6))
const px = (pt: number): number => Math.round(1000 * pt * PT) / 1000
const PLACES: {[name: string]: string} = {"upper right": "top_right", "upper left": "top_left", "lower right": "bottom_right", "lower left": "bottom_left"}

export const list = (all: string[], most: number = 5): string => all.slice(0, most).join("; ") + (all.length > most ? `; and ${all.length - most} more` : "")

// a state from its text: a dictionary of dictionaries; what is no such thing is empty, with a note
export function parse(content: any, what: string): {given: {[figure: string]: any}, notes: string[]} {
  const plain = (x: any) => x != null && typeof x == "object" && !Array.isArray(x)
  let given = content
  if (typeof content == "string") try { given = JSON.parse(content) } catch { return {given: {}, notes: ["it is no JSON text; as in Python"]} }
  return plain(given) && Object.values(given).every(plain) ? {given, notes: []} : {given: {}, notes: [`it is no list of ${what}; as in Python`]}
}

// sets only what differs, so that nothing is drawn again without a reason; returns whether something did
function set(model: any, values: {[name: string]: any}): boolean {
  const next: {[name: string]: any} = {}
  for (const [name, v] of Object.entries(values)) {
    const now = model[name], plain = now != null && typeof now == "object" && "value" in now ? now.value : now
    if (!same(plain, v)) next[name] = now != null && typeof now == "object" && "value" in now ? {value: v} : v
  }
  if (Object.keys(next).length == 0) return false
  model.setv(next)
  return true
}

export class StyleTabView extends DivView {
  model: StyleTab
  private _open = 0

  // the tab "Statistics" shows other settings of the same figures (StatisticsTab.ts)
  get tab(): StyleTab { return this.model }
  get subtabs(): {[title: string]: string[]} { return this.model.subtabs }
  // what Reset and "Apply to all tabs" act on: the look, not the statistics
  get names(): string[] { return Object.keys(this.model.controls).filter((n) => !n.startsWith("statistics.")) }

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.tab.shown, () => this._draw())
  }

  override render(): void {
    super.render()
    this._draw()
  }

  private _button(text: string, title: string, action: () => void, pressed?: boolean): HTMLButtonElement {
    const b = document.createElement("button")
    b.type = "button"
    b.textContent = text
    b.title = title
    b.dataset.key = text
    if (pressed != null) b.setAttribute("aria-selected", String(pressed))
    b.addEventListener("click", action)
    return b
  }

  private _control(name: string): HTMLElement {
    const c = this.tab.controls[name] as Control, shown = this.tab.look_up(name)
    const cell = document.createElement("label"), text = document.createElement("span"), title = document.createElement("span"), value = document.createElement("b")
    cell.className = "ri-control"
    cell.title = shown.zero ? `${name}; a size 0 in Python stays 0` : name
    cell.dataset.name = name
    title.textContent = shown.factor != null ? `${c.text.replace(/, pt$/, "")}, factor: ` : `${c.text}: `
    text.append(title, value)
    cell.append(text)
    const typed = c.kind == "number" || c.kind == "numbers"
    const input: any = document.createElement(c.kind == "slider" || typed ? "input" : "select")
    // a value that a parameter of the page gives: its own control changes it
    const hint = shown.used ? "" : this.tab.open_figures().map((f) => f.hints[name]).find((t) => t != null) ?? ""
    input.setAttribute("aria-label", c.text)
    input.disabled = !shown.used
    if (c.kind == "slider") {
      input.type = "range"
      const [low, high, step] = shown.factor != null ? [0.2, 3, 0.05] : c.range, at = shown.factor ?? shown.value
      input.min = low; input.max = Math.max(high, at ?? low); input.step = step
      input.value = at ?? low
      const write = (x: number) => { value.textContent = shown.different && x == 1 ? "different" : String(round(x)) }
      if (shown.used) write(Number(at))
      // while the slider moves, the page draws once per picture of the browser, always the last value: 100 plots need about a second
      let waiting = false
      const now = () => { if (waiting) { waiting = false; this.tab.choose(name, Number(input.value), shown) } }
      input.addEventListener("input", () => {
        write(Number(input.value))
        if (!waiting) { waiting = true; requestAnimationFrame(now) }
      })
      input.addEventListener("change", () => { now(); this.tab.finish() })
    } else if (typed) {
      input.type = "text"
      title.textContent = c.text
      const text_of = (v: any) => Array.isArray(v) ? v.join(", ") : String(v)
      input.value = shown.used && !shown.different ? text_of(shown.value) : ""
      input.placeholder = shown.different ? "different" : hint != "" ? hint : c.kind == "numbers" && shown.used ? "none; 0.16, 0.84" : ""
      if (c.kind == "numbers") {
        const all = document.createElement("datalist")
        all.id = `ri-examples-${this.model.id}`
        all.append(...c.examples.map((t) => new Option(t, t)))
        input.setAttribute("list", all.id)
        cell.append(all)
      }
      input.addEventListener("change", () => {
        const value = this.tab.read_text(name, input.value)
        if (typeof value == "string") this.tab.tell(value)
        else { this.tab.choose(name, value, shown); this.tab.finish() }
      })
    } else {
      // a list from another page, which this menu does not have, is an entry of its own
      const new_list = shown.used && !shown.different && Array.isArray(shown.value) && !c.options.some(([, v]) => same(v, shown.value))
      const options: [string, any][] = new_list ? [[shown.value.join(" "), shown.value], ...c.options] : c.options
      const at = options.findIndex(([, v]) => same(v, shown.value))
      title.textContent = c.text
      if (shown.different || !shown.used) {
        const none = new Option(shown.different ? "different" : hint, "")
        none.disabled = true
        input.append(none)
      }
      options.forEach(([label], i) => input.append(new Option(label, String(i))))
      input.value = shown.different || !shown.used ? "" : String(at)
      input.addEventListener("change", () => { this.tab.choose(name, options[Number(input.value)][1], shown); this.tab.finish() })
    }
    if (!shown.used) cell.classList.add("ri-off")
    cell.append(input)
    return cell
  }

  private _draw(): void {
    if (this.markup_el == null) return
    const {tab: model, subtabs} = this, names = Object.keys(subtabs), root = this.markup_el.getRootNode() as any
    const was = root.activeElement as HTMLElement | null, focus = was?.closest?.("[data-name]")?.getAttribute("data-name") ?? null
    const all = document.createElement("div"), style = document.createElement("style"), left = document.createElement("div"), bar = document.createElement("div")
    const row = document.createElement("div"), right = document.createElement("div"), message = document.createElement("div")
    style.textContent = CSS
    all.className = `ri-style${this.model.type == "StyleTab" ? "" : " ri-statistics"}`
    left.className = "ri-left"
    bar.className = "ri-bar"
    bar.setAttribute("role", "tablist")
    names.forEach((n, i) => {
      const b = this._button(n, n, () => { this._open = i; this._draw() }, i == this._open)
      b.setAttribute("role", "tab")
      bar.append(b)
    })
    row.className = "ri-row"
    row.append(...subtabs[names[this._open]].map((n) => this._control(n)))
    left.append(...(names.length > 1 ? [bar] : []), row)
    right.className = "ri-right"
    const figures = model.open_figures().length > 0
    const reset = this._button("Reset", "the open tab as Python made it", () => model.reset(this.names))
    const apply = this._button("Apply to all tabs", "give the settings of the open tab to the figures of all tabs that use them", () => model.apply_to_all(this.names))
    reset.disabled = apply.disabled = !figures
    right.append(reset, apply)
    message.className = "ri-message"
    message.textContent = [model.message, model.remark()].filter((t) => t != "").join("; ")
    all.append(style, left, right)
    if (message.textContent != "") left.append(message)
    this.markup_el.style.display = "block"
    this.markup_el.replaceChildren(all)
    if (focus != null) (all.querySelector(`[data-name="${focus}"] input, [data-name="${focus}"] select`) as HTMLElement | null)?.focus()
  }
}

export const CSS = `
.ri-style{display:flex;gap:10px;font:12px/1.4 Helvetica,Arial,sans-serif;color:#222;padding:2px 5px}
.ri-style .ri-left{flex:1;min-width:0}
.ri-style .ri-bar{display:flex;flex-wrap:wrap;border-bottom:1px solid #ddd;margin-bottom:4px}
.ri-style button{font:inherit;cursor:pointer;background:#fff;color:inherit}
.ri-style .ri-bar button{border:1px solid transparent;border-bottom:0;padding:3px 9px;border-radius:4px 4px 0 0}
.ri-style .ri-bar button[aria-selected=true]{border-color:#ddd;border-top:3px solid #ddd;padding-top:1px}
.ri-style .ri-bar button:hover{background:#f2f2f2}
.ri-style .ri-row{display:flex;gap:12px;align-items:flex-start;min-height:44px}
.ri-style .ri-control{flex:1 1 0;min-width:0;max-width:240px;display:flex;flex-direction:column;gap:3px}
.ri-style .ri-control>span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ri-style .ri-off{opacity:.38}
.ri-style input[type=range]{width:100%;margin:2px 0}
.ri-style select,.ri-style input[type=text]{font:inherit;height:24px;width:100%;box-sizing:border-box;border:1px solid #bbb;border-radius:4px;background:#fff;color:inherit}
.ri-style .ri-right{display:flex;flex-direction:column;gap:4px;width:130px}
.ri-style .ri-right button{height:26px;border:1px solid #bbb;border-radius:4px}
.ri-style .ri-right button:hover:enabled{background:#eee}
.ri-style button:disabled,.ri-style select:disabled,.ri-style input:disabled{cursor:default}
.ri-style button:focus-visible,.ri-style select:focus-visible,.ri-style input:focus-visible{outline:2px solid #2171b5;outline-offset:1px}
.ri-style .ri-message{color:#8a4b00;overflow-wrap:anywhere}`

export namespace StyleTab {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props & {
    value: p.Property<string>
    figures: p.Property<any[]>
    controls: p.Property<any>
    subtabs: p.Property<any>
    tabs: p.Property<any>
  }
}

export interface StyleTab extends StyleTab.Attrs {}

export class StyleTab extends Div {
  properties: StyleTab.Props
  __view_type__: StyleTabView
  message = ""
  readonly shown = new Signal0(this, "shown")
  private _styles: Map<string, Style> = new Map()         // the complete style of each figure
  private _labels: Map<string, Labels> = new Map()        // only of figures whose texts were changed
  private _written = "{}"
  private _timer = 0

  constructor(attrs?: Partial<StyleTab.Attrs>) {
    super(attrs)
  }

  override initialize(): void {
    super.initialize()
    for (const f of this.figures as Figure[]) this._styles.set(f.name, {...f.start})
  }

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.properties.value.change, () => this._restore())
    if (this.tabs != null) this.connect(this.tabs.properties.active.change, () => { this.message = ""; this.shown.emit() })
    // what Python cannot draw at the start: hidden error bars; the rest is already as the style says
    for (const f of this.figures as Figure[]) this._apply(f)
  }

  open_figures(): Figure[] {
    const active = this.tabs?.active ?? 0
    return (this.figures as Figure[]).filter((f) => f.tab == active)
  }

  // what the user typed: its value, or the reason why it is none
  read_text(name: string, text: string): any {
    const c = this.controls[name] as Control, words = text.split(/[\s,;]+/).filter((w) => w != "")
    const value = c.kind == "number" ? Number(words.length == 1 ? words[0] : words.length == 0 ? 0 : NaN)
      : distinct(words.map(Number))
    return this._wrong(name, value) == null ? value : `"${text}": ${c.text} must be ${this._allowed(c)}`
  }

  tell(text: string): void {
    this.message = text
    this.shown.emit()
  }

  // a form of the quantiles that does not fit their levels (correction 8 of the review)
  remark(): string {
    const out: string[] = []
    for (const f of this.open_figures()) {
      const s = this._styles.get(f.name)!
      if (!f.used.includes("statistics.quantiles") || s["statistics.quantiles"].length == 0) continue
      const {form, fits, left_out} = quantileLayout(s["statistics.quantiles"], s["quantile.mode"], f.quantiles.grouped)
      const drawn: {[form: string]: string} = {discrete: "lines", band: "areas", error_bars: "error bars"}
      const texts = [!fits ? `quantiles ${s["statistics.quantiles"].join(", ")}: no levels that belong together, drawn as ${drawn[form]}`
        : s["quantile.mode"] == "error_bars" && form == "band" ? "with groups the quantiles are areas, not error bars" : "",
        left_out.length > 0 ? `only the three outer areas are drawn, not ${left_out.map((pair) => pair.join(" to ")).join(", ")}` : ""]
      for (const text of texts) if (text != "" && !out.includes(text)) out.push(text)
    }
    return out.join("; ")
  }

  style_of(name: string): Style { return {...this._styles.get(name)} }

  // whether the setting changes something that the figure shows now: a place for the legend only while it is inside
  private _acts(f: Figure, name: string, style: Style = this._styles.get(f.name)!): boolean {
    if (!f.used.includes(name)) return false
    if (["legend.loc", "legend.frameon", "legend.ncol"].includes(name)) return style["legend.position"] == "inside"
    if (name.startsWith("stats.") && name != "stats.show") return style["stats.show"] === true
    if (name == "statistics.error" || name == "profile.capsize") return style["profile.error_bars"] !== false
    if (name == "quantile.mode") return style["statistics.quantiles"].length > 0
    if (name.startsWith("quantile.band.")) return quantileLayout(style["statistics.quantiles"], style["quantile.mode"], f.quantiles.grouped).form == "band"
    if (name == "statistics.algorithm") return style["statistics.quantiles"].length > 0 || f.reads_quantile || style["statistics.central"] == "median"
    if (name.startsWith("legend.") && name != "legend.position") return style["legend.position"] != "none"
    if (name == "auto_title" || name == "auto_title.facet_fontsize") {
      return this._texts(f).length > 0 && (name == "auto_title" || style["auto_title"] !== false)
    }
    return true
  }

  // title and selection with the texts of the tab "Labels"
  private _texts(f: Figure): any[] {
    const own: any = this._labels.get(f.name) ?? {}
    return f.texts.map((t) => ({...t, text: own[t.role] ?? t.text})).filter((t) => t.text.trim() != "")
  }

  // the tab "Labels" gives a figure its texts
  set_labels(name: string, labels: Labels): void {
    const f = (this.figures as Figure[]).find((f) => f.name == name)
    if (f == null || same(labels, this._labels.get(name) ?? {})) return
    this._labels.set(name, labels)
    this._write_texts(f, labels)
    this._apply(f)
    this.shown.emit()
  }
  private _write_texts(f: Figure, labels: Labels, only?: string[]): void {
    const html = (text: string) => text.split("\n").map((l) => l.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")).join("<br>")
    for (const [model, what, own] of f.labels.models) {
      if (only != null && !only.includes(what)) continue
      if (what == "heading") set(model, {text: (labels.headings?.[own] ?? f.labels.headings[own]).trim() == "" ? " " : labels.headings?.[own] ?? f.labels.headings[own]})
      else if (what == "row") {
        if (!this._rows.has(model)) this._rows.set(model, model.text)                 // Python's own lines
        set(model, {text: labels.headings?.[own] == null ? this._rows.get(model)! : html(labels.headings[own])})
      } else {
        const text = (what == "xlabel" ? labels.xlabel ?? f.labels.xlabel : labels.ylabel ?? f.labels.ylabel) ?? ""
        set(model, model.axis_label !== undefined ? {axis_label: text} : {text: html(text)})
      }
    }
  }
  private _rows: Map<any, string> = new Map()

  // the Y title of Python says "mean" or "median": <y>, median(y). A text of the tab "Labels" stays
  private _central(f: Figure, s: Style): void {
    const from = f.y_labels[f.start["statistics.central"]], to = f.y_labels[s["statistics.central"]]
    if (f.choices == null || from == null || !(f.labels.ylabel ?? "").includes(this._median.get(f.name) ?? from)) return
    const now = f.labels.ylabel!.replace(this._median.get(f.name) ?? from, () => to)
    if (now == f.labels.ylabel) return
    this._median.set(f.name, to)
    f.labels.ylabel = now
    this._write_texts(f, this._labels.get(f.name) ?? {}, ["ylabel"])
  }
  private _median: Map<string, string> = new Map()        // the part of the Y title that was put in place of Python's

  // what a control shows for the figures of the open tab that use the setting
  look_up(name: string, figures: Figure[] = this.open_figures()): Shown {
    const users = figures.filter((f) => this._acts(f, name)), control = this.controls[name] as Control
    if (users.length == 0) return {used: false, value: null, factor: null, different: false}
    const values = users.map((f) => this._styles.get(f.name)![name]), starts = users.map((f) => f.start[name])
    if (values.every((v) => same(v, values[0]))) return {used: true, value: values[0], factor: null, different: false}
    if (control.size === true) {
      // a size 0 in Python has every factor: 0 / 0 does not count
      const zero = starts.some((x) => x == 0), factors = values.map((v, i) => v / starts[i]).filter((x) => !Number.isNaN(x))
      const common = factors.every((x) => Number.isFinite(x) && Math.abs(x - factors[0]) <= 1e-3 * factors[0])
      return {used: true, value: null, factor: common ? round(factors[0]) : 1, different: !common, ...(zero ? {zero} : {})}
    }
    return {used: true, value: null, factor: null, different: true}
  }

  // the user moves a control. `before`: what it showed when it was drawn, so that a factor always acts on the same sizes
  private _from: Map<string, number> | null = null
  choose(name: string, value: any, before: Shown): void {
    value = this._one(name, value)
    const users = this.open_figures().filter((f) => this._acts(f, name))
    if (before.factor != null) {
      if (this._from == null) this._from = new Map(users.map((f) => [f.name, before.different ? this._styles.get(f.name)![name] : f.start[name]]))
      for (const f of users) this._change(f, {[name]: round(value * this._from.get(f.name)!)})
    } else for (const f of users) this._change(f, {[name]: value})
    this.message = ""
    this._write()
  }

  // the control was released: the tab is drawn again, for the other control of the same setting
  finish(): void {
    this._from = null
    this.write_now()                       // a snapshot that is saved now has this change
    this.shown.emit()
  }

  reset(names: string[] = Object.keys(this.controls)): void {
    for (const f of this.open_figures()) this._change(f, Object.fromEntries(Object.entries(f.start).filter(([n]) => names.includes(n))))
    this.message = ""
    this.write_now()
    this.shown.emit()
  }

  // only settings that the open tab and the other figure use; a common factor acts on the sizes of Python; "different" is not copied
  apply_to_all(names: string[] = Object.keys(this.controls)): void {
    const open = this.open_figures(), left: string[] = []
    const shown = names.map((n): [string, Shown] => [n, this.look_up(n, open)])
    for (const f of this.figures as Figure[]) {
      if (open.includes(f)) continue
      const next: Style = {}
      for (const [name, s] of shown) {
        if (!s.used || !f.used.includes(name)) continue
        if (s.different) { if (!left.includes(name)) left.push(name) }
        else next[name] = s.factor != null ? round(s.factor * f.start[name]) : s.value
      }
      // what stays grey in the other figure stays as it is there, for example the place of a legend that is not inside
      const then = {...this._styles.get(f.name), ...next}
      this._change(f, Object.fromEntries(Object.entries(next).filter(([name]) => this._acts(f, name, then))))
    }
    this.message = left.length == 0 ? "" : `not copied, because the figures of this tab differ: ${left.map((n) => (this.controls[n] as Control).text).join(", ")}`
    this.write_now()
    this.shown.emit()
  }

  // the state: what differs from Python
  state(): State {
    const out: State = {}
    for (const f of this.figures as Figure[]) {
      const now = this._styles.get(f.name)!, own = Object.entries(now).filter(([n, v]) => !same(v, f.start[n]))
      if (own.length > 0) out[f.name] = Object.fromEntries(own)
    }
    return out
  }

  // written a moment after the last move of a slider, as one step of the log
  private _write(): void {
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => this.write_now(), 150)
  }

  write_now(): void {
    clearTimeout(this._timer)
    const text = JSON.stringify(this._ordered(this.state()))
    if (text == this.value) return
    this._checked = null
    this._written = text
    // no_change: the tab is not drawn again, so the field or slider that the user holds stays (Bokeh draws a Div after every change)
    this.setv({value: text}, {no_change: true})
  }

  // all settings of all figures that they use, for a snapshot
  complete(): string {
    this.write_now()
    return JSON.stringify(Object.fromEntries((this.figures as Figure[]).map((f) => {
      const now = this._styles.get(f.name)!
      return [f.name, Object.fromEntries(f.used.map((n) => [n, now[n]]))]
    })))
  }

  // why a value does not fit, or null: the rule of Python (styleSettings.py)
  private _wrong(name: string, v: any): string | null {
    // only the settings of the page: a name such as "constructor" is known to every object of JavaScript
    const c = Object.keys(this.controls).includes(name) ? this.controls[name] as Control : null
    if (c == null) return `there is no setting ${name}`
    if (c.kind == "slider") {
      const [low, high, above, whole] = c.limits ?? [null, null, false, false]
      const good = typeof v == "number" && Number.isFinite(v) && (low == null || (above ? v > low : v >= low)) && (high == null || v <= high)
        && (!whole || Number.isInteger(v))
      return good ? null : `${name} must be ${c.allowed}, not ${JSON.stringify(v)}`
    }
    if (c.kind == "number") return Number.isInteger(v) && v >= 0 ? null : `${name} must be ${this._allowed(c)}, not ${JSON.stringify(v)}`
    if (c.kind == "numbers") {
      const good = Array.isArray(v) && v.length <= c.most && v.every((x, i) => typeof x == "number" && x > 0 && x < 1 && (i == 0 || x > v[i - 1]))
      return good ? null : `${name} must be ${this._allowed(c)}, not ${JSON.stringify(v)}`
    }
    if (c.names != null && Array.isArray(v) && v.length > 0 && v.every((x) => c.names!.includes(x))) return null
    return c.options.some(([, o]) => same(o, v)) ? null : `${name} ${JSON.stringify(v)} is not among the choices of this page`
  }

  // quantiles that are almost equal are one
  private _one(name: string, v: any): any {
    return (this.controls[name] as Control).kind == "numbers" ? distinct(v) : v
  }

  private _allowed(c: Control): string {
    return c.kind == "number" ? "a whole number, 0 or more" : `at most ${c.most} numbers between 0 and 1, the smallest first`
  }

  // reads a state and changes nothing
  check(content: any): Checked {
    const {given, notes} = parse(content, "figures with their settings"), figures = this.figures as Figure[], out: State = {}
    const asked = new Map<Figure, string>()                 // exact or counted, where the state gives it
    const unknown = Object.keys(given).filter((name) => !figures.some((f) => f.name == name))
    if (unknown.length > 0) notes.push(`not on this page: ${list(unknown)}`)
    for (const f of figures) {
      const idle: string[] = [], own: Style = {}
      for (const [name, v] of Object.entries(given[f.name] ?? {})) {
        const why = this._wrong(name, v)
        if (why != null) notes.push(`${f.name}: ${why}; as in Python`)
        else if (!f.used.includes(name)) idle.push(name)
        else {
          const value = this._one(name, v)
          if (name == ALGORITHM) asked.set(f, value)
          else if (!same(value, f.start[name])) own[name] = value
        }
      }
      if (idle.length > 0) notes.push(`${f.name}: this figure does not use ${list(idle)}`)
      out[f.name] = own
    }
    // a histogram is calculated in one way: all figures that are connected by histograms follow the first of them that the state names
    const done = new Set<Figure>()
    for (const f of figures) {
      if (done.has(f) || !f.used.includes(ALGORITHM)) continue
      const connected = this._connected(f), first = connected.find((g) => asked.has(g))
      for (const g of connected) done.add(g)
      if (first == null) continue
      const value = asked.get(first), other = connected.filter((g) => !same(asked.get(g) ?? g.start[ALGORITHM], value))
      for (const g of connected) if (!same(value, g.start[ALGORITHM])) out[g.name][ALGORITHM] = value
      if (other.length > 0) notes.push(`${list(other.map((g) => g.name))}: ${value}, as ${first.name}, because they have common histograms`)
    }
    for (const f of figures) if (Object.keys(out[f.name]).length == 0) delete out[f.name]
    this._checked = {text: JSON.stringify(this._ordered(out)), notes}
    return this._checked
  }
  private _checked: Checked | null = null

  // always in the same order, so that the same style is the same text
  private _ordered(state: State): State {
    return Object.fromEntries((this.figures as Figure[]).filter((f) => state[f.name] != null)
      .map((f) => [f.name, Object.fromEntries(Object.keys(f.start).filter((n) => state[f.name][n] !== undefined).map((n) => [n, state[f.name][n]]))]))
  }

  // a saved state, a step of the log, or a text set by a program
  private _restore(): void {
    if (this.value == this._written) return
    clearTimeout(this._timer)
    const {text, notes} = this._checked?.text === this.value ? this._checked : this.check(this.value), given = JSON.parse(text) as State
    this._checked = null
    this._written = text
    for (const f of this.figures as Figure[]) this._change(f, {...f.start, ...given[f.name]})
    this.message = notes.length == 0 ? "" : `of the saved style: ${list(notes)}`
    if (this.message != "") console.warn(`RootInteractive style: ${this.message}`)
    if (this.value != text) this.value = text                       // what is saved next is what the page shows
    this.shown.emit()
  }

  private _change(f: Figure, values: Style): void {
    const now = this._styles.get(f.name)!
    if (Object.entries(values).every(([n, v]) => same(v, now[n]))) return
    this._styles.set(f.name, {...now, ...values})
    this._apply(f)
    if (f.used.includes(ALGORITHM)) for (const g of this._with_same_profile(f)) if (g !== f) this._change(g, {[ALGORITHM]: this._styles.get(f.name)![ALGORITHM]})
  }

  // the figures that are connected with this one by common profiles, also through other figures, in the order of the page
  private _connected(f: Figure): Figure[] {
    const found = new Set([f])
    for (const g of found) for (const h of this._with_same_profile(g)) found.add(h)          // the set grows while it is read
    return (this.figures as Figure[]).filter((g) => found.has(g))
  }

  // the figures whose quantiles are calculated by the same profile, in the order of the page
  private _with_same_profile(f: Figure): Figure[] {
    const uses = (g: Figure) => g.used.includes(ALGORITHM)
    return !uses(f) ? [f] : (this.figures as Figure[]).filter((g) => g === f || (uses(g) && g.quantiles.profiles.some((p: any) => f.quantiles.profiles.includes(p))))
  }

  // the levels of all figures that read a profile are its quantiles, after those of Python, whose columns keep their numbers
  private _given: Map<any, number[]> = new Map()
  private _quantiles(f: Figure, s: Style, colors: string[][]): void {
    const q = f.quantiles
    if (q == null) return
    for (const profile of new Set(q.profiles as any[])) {
      if (!this._given.has(profile)) this._given.set(profile, [...profile.quantiles])
      const levels = [...this._given.get(profile)!]
      for (const g of this.figures as Figure[]) if (g.quantiles?.profiles.includes(profile)) {
        for (const x of this._styles.get(g.name)!["statistics.quantiles"]) if (!levels.some((y) => Math.abs(x - y) < 1e-12)) levels.push(x)
      }
      if (!same(levels, profile.quantiles)) profile.quantiles = levels
      if (f.used.includes("statistics.algorithm")) set(profile, {quantile_algorithm: s["statistics.algorithm"]})
    }
    set(q, {levels: s["statistics.quantiles"], mode: s["quantile.mode"], alpha: s[q.grouped ? "quantile.band.alpha_grouped" : "quantile.band.alpha"], colors,
            ...(f.used.includes("lines.linewidth") ? {line_width: px(s["lines.linewidth"])} : {})})
  }

  // draws a figure with its complete style
  private _apply(f: Figure): void {
    const s = this._styles.get(f.name)!, {grid} = f, uses = (n: string) => f.used.includes(n)
    const of = <T extends {value: any}>(choices: {[label: string]: T}, v: any): T => Object.values(choices).find((c) => same(c.value, v)) ?? Object.values(choices)[0]
    const colors = of(f.colors, s["colors.palette"]), markers = f.markers == null ? null : of(f.markers, s["markers.cycle"]).groups
    const step = s["hist.histtype"] == "step", none = (c: string) => c == "none", bars = s["profile.error_bars"] !== false
    const dash = (now: any) => uses("lines.linewidth") ? this._dash(f, now, s["lines.linewidth"]) : now
    const colour = (k: number, v: number) => colors.drawn[f.pairs == null ? k : Math.floor(k / f.pairs)][v]
    const chosen = (v: number) => f.choices == null ? null : f.choices[v][s["statistics.central"]]
    this._central(f, s)
    for (const [model, what, k, v, of_python] of f.parts) {
      const at = chosen(v), y = at?.y ?? of_python, ends_at = at?.[s["statistics.error"] as "sem" | "std"]
      if (at != null && ["line", "markers", "points"].includes(what)) set(model.glyph, {y: {field: y}})
      const glyph = model.glyph ?? model, own = colour(k, v), paint = uses("colors.palette") ? {line_color: own} : {}
      const width = uses("lines.linewidth") ? {line_width: px(s["lines.linewidth"])} : {}
      if (what == "line") {
        if (!this._dashes.has(glyph)) this._dashes.set(glyph, glyph.line_dash?.value ?? glyph.line_dash)
        set(glyph, {...paint, ...width, line_dash: dash(this._dashes.get(glyph))})
      }
      else if (what == "markers" || what == "points") {
        set(glyph, {...paint, ...(uses("colors.palette") ? {fill_color: own} : {}), ...(uses("profile.markersize") ? {size: px(s["profile.markersize"])} : {}),
                    ...(markers == null ? {} : {marker: markers[k][0], angle: markers[k][1]})})
      } else if (what == "bars") {
        if (ends_at != null) set(model, {lower: {field: ends_at[0]}, upper: {field: ends_at[1]}})
        const thick = f.counts ? {} : width, cap = uses("profile.capsize") ? {size: 2 * px(s["profile.capsize"])} : {}, seen = {line_alpha: bars ? 1 : 0}
        let changed = false
        for (const head of [model.lower_head, model.upper_head]) {
          changed = set(head, {...paint, ...thick, ...cap, ...seen, ...(uses("profile.markersize") ? {marker_size: px(s["profile.markersize"])} : {})}) || changed
        }
        // Bokeh reads the caps again only when the error bars themselves tell a change
        if (!set(model, {...paint, ...thick, ...seen}) && changed) model.change.emit()
      } else if (what == "reach" && uses("profile.error_bars")) {
        // the ends of the error bars count for the range of Y only while they are shown
        const ends: any = ends_at != null ? {y0: {field: ends_at[0]}, y1: {field: ends_at[1]}} : this._ends.get(model) ?? {y0: glyph.y0, y1: glyph.y1}
        this._ends.set(model, ends)
        const want = bars ? ends : {y0: {field: y}, y1: {field: y}}
        if (!same(glyph.y0, want.y0) || !same(glyph.y1, want.y1)) glyph.setv(want)
      } else if (what == "outline") {
        const edge = s["hist.edgecolor"]
        set(glyph, {line_color: step ? own : none(edge) ? null : edge, line_width: px(s["hist.linewidth"]), line_alpha: s["hist.alpha"]})
      } else if (what == "area") set(glyph, {fill_color: own, fill_alpha: step ? 0 : s["hist.alpha"]})
    }
    if (f.statistics != null) {
      for (const box of f.boxes) set(box, {position: s["stats.position"], fontsize: s["stats.fontsize"], alpha: s["stats.alpha"], smallest: s["page.min_fontsize"]})
      set(f.statistics, {fields: s["stats.fields"], show: s["stats.show"]})
    }
    for (const filter of f.filters) set(filter, {minimum: s["statistics.min_entries"]})
    if (f.quantiles != null) this._quantiles(f, s, f.quantiles.colors.map((of: string[], k: number) => of.map((_c, v) => colour(k, v))))
    const {look} = grid
    for (const cell of look.cells.flat()) {
      const white = s["figure.facecolor"] == "white"
      if (!white || cell.border_fill_color != "white") set(cell, {border_fill_color: white ? "white" : s["figure.facecolor"]})
      for (const g of cell.center) {
        if (g.type == "Grid") set(g, {grid_line_color: s["axes.grid"] ? "#b0b0b0" : null, grid_line_alpha: s["grid.alpha"],
                                      grid_line_dash: f.dashes[s["grid.linestyle"]] ?? g.grid_line_dash})
        else if (g.type == "Legend" && f.inside != null) {
          const frame = s["legend.frameon"]
          set(g, {visible: s["legend.position"] == "inside", location: PLACES[s["legend.loc"]] ?? g.location, border_line_color: frame ? "#cccccc" : null,
                  background_fill_alpha: frame ? 0.8 : 0})
        }
      }
    }
    this._legends(f, s, colors, markers, step)
    const next = {...look, x: s["xtick.labelsize"], y: s["ytick.labelsize"], heading: s["axes.titlesize"] * (f.facets == 2 ? 10 / 14 : 1),
                  label: 1.2 * s["font.size"], own_label: s["axes.labelsize"], smallest: s["page.min_fontsize"],
                  background: s["figure.facecolor"]} as any
    const own = this._labels.get(f.name)
    if (own != null || this._median.has(f.name)) {                  // the page measures the texts, so that none is wider than its plot
      const name = (t: string) => own?.headings?.[t] ?? f.labels.headings[t]
      next.headings = f.labels.models.filter(([, what]) => what == "heading").map(([, , t]) => name(t))
      if (look.xlabel != null) next.xlabel = own?.xlabel ?? f.labels.xlabel
      if (look.ylabel != null) next.ylabel = own?.ylabel ?? f.labels.ylabel
      const rows = f.labels.models.filter(([, what]) => what == "row").map(([, , t]) => name(t).length)
      if (look.row_letters > 0) next.row_letters = Math.max(1, ...rows)
    }
    next.row_font = look.row_letters > 0 ? next.heading : Math.min(next.heading, 9)
    const fonts = (l: any) => [l.x, l.y, l.heading, l.label, l.own_label, l.smallest, l.background, l.headings, l.xlabel, l.ylabel, l.row_letters]
    if (!same(fonts(next), fonts(look))) grid.look = next
    // Python's own limit of the grid stays until the user moves the control
    if (!same(s["page.max_plot_height"], f.start["page.max_plot_height"]) || this._heights.has(f.name)) {
      if (!this._heights.has(f.name)) this._heights.set(f.name, grid.max_plot_height)
      const height = same(s["page.max_plot_height"], f.start["page.max_plot_height"]) ? this._heights.get(f.name)! : s["page.max_plot_height"]
      if (grid.max_plot_height !== height) grid.max_plot_height = height
    }
  }
  // the dashes are as long as the line is wide, as in dfdraw and in Python (styleTable.lineDash)
  private _dash(f: Figure, start: any, width: number): any {
    if (!Array.isArray(start) || same(width, f.start["lines.linewidth"])) return start
    const at = (pattern: number[], w: number) => pattern.map((v) => Math.max(1, Math.round(v * w * PT)))
    const pattern = f.patterns.find((x) => same(at(x, f.start["lines.linewidth"]), start))
    return pattern == null ? start : at(pattern, width)
  }
  private _dashes: Map<any, any> = new Map()
  private _ends: Map<any, any> = new Map()
  private _heights: Map<string, number | null> = new Map()

  // title and legend: above the plots (GridDescription) or inside them (FitGrid gives them their fonts)
  private _legends(f: Figure, s: Style, colors: {groups: string[], curves: string[]}, markers: [string, number][] | null, step: boolean): void {
    const {description, grid} = f
    if (description == null) return
    const names = this._labels.get(f.name)?.legend ?? {}, keys = f.labels.legend_keys
    const heading = (t: string | null, key: string | undefined) => t == null ? t : ((new_text) => new_text === "" ? null : new_text)(names[key!] ?? t)
    const entry = (e: any, group: number, curve: number, key: string | undefined): any => {
      const out = {...e, label: names[key!] ?? e.label, dash: f.used.includes("lines.linewidth") ? this._dash(f, e.dash, s["lines.linewidth"]) : e.dash}
      if (group >= 0) {
        if (f.used.includes("colors.palette")) out.color = colors.groups[group]
        if (markers != null && e.marker != null) [out.marker, out.angle] = markers[group]
        if (f.used.includes("hist.histtype")) {
          if (step) Object.assign(out, {dash: "solid", marker: null})
          else Object.assign(out, {dash: "none", marker: "square", angle: 0})
        }
      } else if (curve >= 0 && f.used.includes("colors.palette") && f.pairs == null) out.color = colors.curves[curve] ?? e.color
      return out
    }
    // without a size of its own the heading has in Python the size of the names; here it keeps the size that its control shows
    const as_built = ["legend.facet_fontsize", "legend.title_fontsize"].every((n) => same(s[n], f.start[n]))
    const sizes = {fontsize: s["legend.facet_fontsize"], title_fontsize: as_built ? f.legends[0]?.title_fontsize ?? null : s["legend.title_fontsize"]}
    const above = f.legends.map((g, i) => ({...g, ...sizes, title: heading(g.title, keys[i]?.[0]),
                                              entries: g.entries.map((e: any, k: number) => entry(e, i == 0 && f.groups > 0 ? k : -1, i == 0 && f.groups > 0 ? -1 : k, keys[i]?.[1][k]))}))
    const place = s["legend.position"], size = f.used.includes("profile.markersize") ? px(s["profile.markersize"]) : description.marker_size
    const texts = s["auto_title"] === false ? [] : this._texts(f).map((t) => same(s["auto_title.facet_fontsize"], f.start["auto_title.facet_fontsize"]) ? t
      : {...t, fontsize: s["auto_title.facet_fontsize"]})
    // the levels of the quantiles have their legend always above the plots
    const levels = f.quantiles_legend == null || (place == "none" && f.inside != null) || s["statistics.quantiles"].length == 0 ? [] : [{...f.quantiles_legend, ...(f.inside == null ? {} : sizes),
      entries: quantileEntries(s["statistics.quantiles"], s["quantile.mode"], f.quantiles.grouped, f.quantiles.dashes, f.quantiles.line_width)}]
    if (f.inside != null) {
      const flat = keys.flatMap(([, all]) => all)
      for (const legend of f.inside.legends) for (const [n, item] of legend.items.entries()) {
        const e = entry(f.legends.flatMap((g) => g.entries)[n] ?? {}, n < f.groups ? n : -1, n < f.groups ? -1 : n - f.groups, flat[n])
        if (e.label != null) set(item, {label: e.label})
        for (const r of item.renderers) {
          if (e.color != null) set(r.glyph, {line_color: e.color, ...(r.glyph.type == "Scatter" ? {fill_color: e.color} : {})})
          if (f.used.includes("hist.histtype")) {
            const shown = (r.glyph.type == "Line" ? e.dash != "none" : e.marker != null) ? 1 : 0
            set(r.glyph, {line_alpha: shown, ...(r.glyph.type == "Scatter" ? {fill_alpha: shown} : {})})
          }
          if (r.glyph.type == "Scatter" && e.marker != null) {
            const diamond = e.marker == "square" && e.angle != 0                      // Bokeh's legend does not turn a marker
            set(r.glyph, {marker: diamond ? "diamond" : e.marker, angle: diamond ? 0 : e.angle, ...(f.used.includes("profile.markersize") ? {size} : {})})
          }
          if (f.used.includes("lines.linewidth") && r.glyph.type == "Line") {
            set(r.glyph, {line_width: px(s["lines.linewidth"]), ...(e.dash != null && e.dash != "none" ? {line_dash: e.dash} : {})})
          }
        }
      }
      const lines = f.inside.labels.length
      // more columns than the number of its rows needs, as legend.ncol of the style in Python
      const ncol = !f.used.includes("legend.ncol") || same(s["legend.ncol"], f.start["legend.ncol"]) ? f.inside.ncol
        : Math.min(lines, Math.max(s["legend.ncol"], f.inside.least_ncol))
      for (const legend of f.inside.legends) if (legend.ncols !== ncol) legend.ncols = ncol
      const inside = place != "inside" ? null : {...f.inside, above, always: levels, ...sizes, frame: s["legend.frameon"], labels: f.inside.labels.map((t: string, n: number) => names[flat[n]] ?? t),
                                                 title: heading(f.inside.title, keys[0]?.[0]), ncol, rows: Math.ceil(lines / ncol)}
      if (!same(this._plain(grid.inside), this._plain(inside))) grid.inside = inside
    }
    const legends = f.inside == null ? [...f.above, ...levels] : place == "above" ? [...above, ...levels] : place == "none" ? [] : description.legends
    const values: any = {marker_size: Math.max(1, size)}
    if (!same(texts, description.texts)) values.texts = texts
    if (!same(legends, description.legends)) values.legends = legends
    description.setv(values)
  }

  private _plain(inside: any): any {
    if (inside == null) return null
    const {legends, ...rest} = inside
    return rest
  }

  static __name__ = "StyleTab"

  static {
    this.prototype.default_view = StyleTabView
    this.define<StyleTab.Props>(({Any, Array, String}) => ({
      value: [String, "{}"],
      figures: [Array(Any), []],
      controls: [Any, {}],
      subtabs: [Any, {}],
      tabs: [Any, null],
    }))
  }
}
