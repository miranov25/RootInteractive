// PHASE_5_7 (Claude10.RI, 2026-12-31): the control tab "Labels": the texts of the figures of the open tab. LabelsTab.py says what is
// saved; StyleTab.ts draws the texts, because their fonts and the room that they need belong to the look of a figure.
import {Div, DivView} from "models/widgets/div"
import {Signal0} from "core/signaling"
import * as p from "core/properties"
import {CSS, list, parse, same, type Checked, type Figure, type Labels, type StyleTab} from "./StyleTab"

export type State = {[figure: string]: Labels}
const LONGEST = 1000
// a text field has one line: a new line of the text is shown as \u21b5. Not as \\n, because that is a part of formulas such as $\\nu$
const NEW_LINE = "\u21b5"
const to_field = (text: string) => text.split("\n").join(NEW_LINE), from_field = (text: string) => text.split(NEW_LINE).join("\n")

// always in the same order, so that the same texts are the same state
function ordered(x: any): any {
  return x != null && typeof x == "object" ? Object.fromEntries(Object.keys(x).sort().map((k) => [k, ordered(x[k])])) : x
}

export class LabelsTabView extends DivView {
  model: LabelsTab
  private _figure: string | null = null
  private _chosen: {[list: string]: string} = {}

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.model.shown, () => this._draw())
  }

  override render(): void {
    super.render()
    this._draw()
  }

  private _cell(key: string, text: string, title: string, input: HTMLElement, off: boolean = false): HTMLElement {
    const cell = document.createElement("label"), head = document.createElement("span")
    cell.className = off ? "ri-control ri-off" : "ri-control"
    cell.dataset.name = key
    cell.title = title
    head.textContent = text
    input.setAttribute("aria-label", text)
    cell.append(head, input)
    return cell
  }

  private _field(value: string | null, change: (text: string) => void): HTMLInputElement {
    const input = document.createElement("input")
    input.type = "text"
    input.maxLength = LONGEST
    input.disabled = value == null
    input.value = to_field(value ?? "")
    input.addEventListener("input", () => change(from_field(input.value)))
    input.addEventListener("change", () => this.model.finish())
    input.addEventListener("keydown", (e) => {
      if (e.key != "Enter" || e.isComposing) return
      e.preventDefault()
      if (input.value.length >= LONGEST) return
      input.setRangeText(NEW_LINE, input.selectionStart ?? 0, input.selectionEnd ?? 0, "end")
      change(from_field(input.value))
    })
    return input
  }

  private _menu(options: string[], at: string, change: (text: string) => void, names: string[] = options): HTMLSelectElement {
    const select = document.createElement("select")
    options.forEach((o, i) => select.append(new Option(names[i], o)))
    select.disabled = options.length == 0
    if (options.length > 0) select.value = at
    select.addEventListener("change", () => change(select.value))
    return select
  }

  private _draw(): void {
    if (this.markup_el == null) return
    const {model} = this, figures = model.open_figures(), root = this.markup_el.getRootNode() as any
    const focus = (root.activeElement as HTMLElement | null)?.closest?.("[data-name]")?.getAttribute("data-name") ?? null
    const all = document.createElement("div"), style = document.createElement("style"), left = document.createElement("div")
    const row = document.createElement("div"), names = document.createElement("div"), right = document.createElement("div")
    style.textContent = `${CSS}
.ri-style .ri-row{min-height:0;margin-bottom:5px}
.ri-style input[type=text]{font:inherit;box-sizing:border-box;height:24px;width:100%;border:1px solid #bbb;border-radius:4px;padding:0 5px;background:#fff;color:inherit}
.ri-style .ri-control{max-width:none}`
    all.className = "ri-style ri-labels"
    left.className = "ri-left"
    row.className = names.className = "ri-row"
    right.className = "ri-right"
    const f = figures.find((x) => x.name == this._figure) ?? figures[0] ?? null
    this._figure = f?.name ?? null
    if (figures.length > 1) {
      const title = (x: Figure) => model.text_of(x, "title") || x.name
      const select = this._menu(figures.map((x) => x.name), f!.name, (name) => { this._figure = name; this._draw() })
      figures.forEach((x, i) => { select.options[i].textContent = title(x) })
      row.append(this._cell("figure", "figure", "the figure of this tab whose texts are changed", select))
    }
    for (const [key, text] of Object.entries(model.texts as {[key: string]: string})) {
      const value = f == null ? null : model.text_of(f, key)
      row.append(this._cell(key, text, `${key}; an empty text hides it; Enter begins a new line (${NEW_LINE})`, this._field(value, (t) => model.choose(f!, key, null, t)), value == null))
    }
    for (const [list, text] of Object.entries(model.lists as {[key: string]: string})) {
      const options: string[] = f == null ? [] : Object.keys((f.labels as any)[list])
      const at = options.includes(this._chosen[list]) ? this._chosen[list] : options[0]
      // the text of Python; where it does not say of which bin or curve it is, that comes after it
      const from: {[key: string]: string} = f == null ? {} : (f.labels as any)[list], told = (o: string) => o.endsWith(from[o]) && from[o].trim() != "" ? o
        : o.startsWith("heading of ") && options.filter((x) => x.startsWith("heading of ")).length == 1 ? from[o] : `${from[o]} (${o})`
      const select = this._menu(options, at, (o) => { this._chosen[list] = o; this._draw() }, options.map(told))
      names.append(this._cell(`${list} from`, text, "which text; this is the one that Python gave", select, options.length == 0))
      names.append(this._cell(list, "new text", list, this._field(options.length == 0 ? null : model.list_text(f!, list, at), (t) => model.choose(f!, list, at, t)),
                              options.length == 0))
    }
    left.append(row, names)
    if (model.message != "") {
      const message = document.createElement("div")
      message.className = "ri-message"
      message.textContent = model.message
      left.append(message)
    }
    const reset = document.createElement("button")
    reset.type = "button"
    reset.textContent = "Reset"
    reset.title = "the texts of the open tab as Python gave them"
    reset.disabled = f == null
    reset.addEventListener("click", () => model.reset())
    right.append(reset)
    all.append(style, left, right)
    this.markup_el.style.display = "block"
    this.markup_el.replaceChildren(all)
    if (focus != null) (all.querySelector(`[data-name="${focus}"] input, [data-name="${focus}"] select`) as HTMLElement | null)?.focus()
  }
}

export namespace LabelsTab {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props & {
    value: p.Property<string>
    style_tab: p.Property<any>
    texts: p.Property<any>
    lists: p.Property<any>
  }
}

export interface LabelsTab extends LabelsTab.Attrs {}

export class LabelsTab extends Div {
  properties: LabelsTab.Props
  __view_type__: LabelsTabView
  message = ""
  readonly shown = new Signal0(this, "shown")
  private _state: State = {}
  private _written = "{}"
  private _timer = 0

  constructor(attrs?: Partial<LabelsTab.Attrs>) {
    super(attrs)
  }

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.properties.value.change, () => this._restore())
    const {tabs} = this._style
    if (tabs != null) this.connect(tabs.properties.active.change, () => { this.message = ""; this.shown.emit() })
  }

  private get _style(): StyleTab { return this.style_tab as StyleTab }

  open_figures(): Figure[] { return this._style.open_figures() }

  // the text that the figure shows; null: it has no such text
  text_of(f: Figure, key: string): string | null { return (this._state[f.name] as any)?.[key] ?? (f.labels as any)[key] }

  list_text(f: Figure, list: string, from: string): string { return (this._state[f.name] as any)?.[list]?.[from] ?? (f.labels as any)[list][from] }

  // the user writes a text; `from`: the text of Python in one of the lists
  choose(f: Figure, key: string, from: string | null, text: string): void {
    const own: any = {...this._state[f.name]}, start = from == null ? (f.labels as any)[key] : (f.labels as any)[key][from]
    if (from == null) {
      if (text === start) delete own[key]
      else own[key] = text
    } else {
      own[key] = {...own[key], [from]: text}
      if (text === start) delete own[key][from]
      if (Object.keys(own[key]).length == 0) delete own[key]
    }
    this._put(f, own)
    this.message = ""
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => this.write_now(), 600)           // one step of the log for a text, not for each letter
  }

  finish(): void {
    this.write_now()
    this.shown.emit()
  }

  reset(): void {
    for (const f of this.open_figures()) this._put(f, {})
    this.message = ""
    this.finish()
  }

  private _put(f: Figure, labels: Labels): void {
    this._state = {...this._state, [f.name]: labels}
    if (Object.keys(labels).length == 0) delete this._state[f.name]
    this._style.set_labels(f.name, labels)
  }

  state(): State { return this._state }

  write_now(): void {
    clearTimeout(this._timer)
    const text = JSON.stringify(ordered(this._state))
    if (text == this.value) return
    this._checked = null
    this._written = text
    // no_change: the tab is not drawn again, so the field or slider that the user holds stays (Bokeh draws a Div after every change)
    this.setv({value: text}, {no_change: true})
  }

  // reads a state and changes nothing. What does not fit is as in Python and is named
  check(content: any): Checked {
    const text = (x: any) => typeof x == "string" && [...x].length <= LONGEST, why = (x: any) => typeof x == "string" ? `is longer than ${LONGEST} letters` : "is no text"
    const {given, notes} = parse(content, "figures with their texts"), figures = this._style.figures as Figure[], out: State = {}, unknown: string[] = []
    for (const [name, labels] of Object.entries(given)) {
      const f = figures.find((x) => x.name == name), own: any = {}
      if (f == null) { unknown.push(name); continue }
      for (const [key, value] of Object.entries(labels)) {
        const start = (f.labels as any)[key]
        if (Object.keys(this.lists).includes(key)) {
          if (value == null || typeof value != "object" || Array.isArray(value)) { notes.push(`${name}: ${key} is no list of texts; as in Python`); continue }
          for (const [from, to] of Object.entries(value)) {
            if (!Object.keys(start).includes(from)) unknown.push(`${name}, ${from}`)
            else if (!text(to)) notes.push(`${name}: ${from} ${why(to)}; as in Python`)
            else if (to !== start[from]) own[key] = {...own[key], [from]: to}
          }
        } else if (!Object.keys(this.texts).includes(key)) notes.push(`${name}: there is no text ${key}`)
        else if (!text(value)) notes.push(`${name}: ${key} ${why(value)}; as in Python`)
        else if (start == null) unknown.push(`${name}, ${key}`)
        else if (value !== start) own[key] = value
      }
      if (Object.keys(own).length > 0) out[name] = own
    }
    if (unknown.length > 0) notes.push(`not on this page: ${list(unknown)}`)
    this._checked = {text: JSON.stringify(ordered(out)), notes}
    return this._checked
  }
  private _checked: Checked | null = null

  // a saved state, a step of the log, or a text set by a program
  private _restore(): void {
    if (this.value == this._written) return
    clearTimeout(this._timer)
    const {text, notes} = this._checked?.text === this.value ? this._checked : this.check(this.value), next = JSON.parse(text) as State
    this._checked = null
    this._written = text
    for (const f of this._style.figures as Figure[]) if (!same(this._state[f.name] ?? {}, next[f.name] ?? {})) this._put(f, next[f.name] ?? {})
    this.message = notes.length == 0 ? "" : `of the saved labels: ${list(notes)}`
    if (this.message != "") console.warn(`RootInteractive labels: ${this.message}`)
    if (this.value != text) this.value = text                       // what is saved next is what the page shows
    this.shown.emit()
  }

  static __name__ = "LabelsTab"

  static {
    this.prototype.default_view = LabelsTabView
    this.define<LabelsTab.Props>(({Any, String}) => ({
      value: [String, "{}"],
      style_tab: [Any, null],
      texts: [Any, {}],
      lists: [Any, {}],
    }))
  }
}
