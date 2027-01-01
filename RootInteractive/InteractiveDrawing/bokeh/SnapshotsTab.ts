// PHASE_5_6_1 (Claude10.RI, 2026-12-28): the tab "Snapshots" (proposal v0.4 of Claude3.RI, chapter 2). It only shows and calls
// PageStates, which knows the rules. Every name and text is written as text, never as a piece of a page.
import {Div, DivView} from "models/widgets/div"
import {START, same} from "./PageStates"
import type {Entry, PageStates} from "./PageStates"
import type {PagePerformance} from "./PagePerformance"
import {stepText} from "./PageLog"
import * as p from "core/properties"

const CSS = `
.ri-snap{font:12px/1.5 Helvetica,Arial,sans-serif;color:#222;padding:4px 5px}
.ri-snap .ri-line{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin-bottom:5px}
.ri-snap button,.ri-snap select,.ri-snap input[type=text]{font:inherit;height:24px;box-sizing:border-box;padding:0 8px;
  border:1px solid #bbb;border-radius:4px;background:#fff;color:inherit}
.ri-snap button{cursor:pointer;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ri-snap button:not([aria-pressed=true]):not(.ri-use):hover:enabled{background:#eee}
.ri-snap button:disabled{color:#999;cursor:default}
.ri-snap button:focus-visible,.ri-snap select:focus-visible,.ri-snap input:focus-visible{outline:2px solid #2171b5;outline-offset:1px}
.ri-snap button[aria-pressed=true]{background:#2171b5;border-color:#2171b5;color:#fff}
.ri-snap .ri-gap{width:14px}
.ri-snap .ri-use{background:#fdae61;border-color:#d9822b}
.ri-snap .ri-problem{color:#b00000;white-space:pre-wrap;overflow-wrap:anywhere}
.ri-snap .ri-done{color:#555}
.ri-snap .ri-now{overflow-wrap:anywhere}
.ri-snap table{border-collapse:collapse;margin:5px 0;font-variant-numeric:tabular-nums}
.ri-snap th,.ri-snap td{padding:1px 12px 1px 0;text-align:right;font-weight:normal;border-bottom:1px solid #ddd}
.ri-snap th{color:#555}
.ri-snap th:first-child,.ri-snap td:first-child{text-align:left;max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}`

const number = (x: number): string => String(Number(x.toPrecision(5)))
const short = (t: string): string => t.length > 80 ? `${t.slice(0, 79)}\u2026` : t

// an entry as the user reads it: "0 ... 0.5", "pi, p", "20", with the state of the button where it is another one
export function entryText(entry: Entry, start: Entry): string {
  const v = entry.value, one = (x: any) => typeof x == "number" ? number(x) : String(x)
  const range = Array.isArray(v) && v.length == 2 && v.some((x) => typeof x == "number")
  const value = Array.isArray(v) ? range ? v.map(one).join(" ... ") : v.length == 0 ? "nothing" : v.map(one).join(", ") : one(v)
  const state = entry.state != null && entry.state != start?.state ? ` (${entry.state})` : ""
  return short(value) + state
}

export class SnapshotsTabView extends DivView {
  model: SnapshotsTab
  private _name: HTMLInputElement
  private _shown?: string
  private _refused: string = ""

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.model.page_states.updated, () => this._draw())
    if (this.model.performance != null) this.connect(this.model.performance.updated, () => { if (this._shown != this._measured()) this._draw() })
  }

  override render(): void {
    super.render()
    this._draw()
  }

  private _button(label: string, action: () => void, options: {title?: string, pressed?: boolean, disabled?: boolean, cls?: string, key?: string} = {}): HTMLButtonElement {
    const b = document.createElement("button")
    b.type = "button"
    b.textContent = label
    b.dataset.key = options.key ?? label
    b.title = options.title ?? label
    if (options.pressed != null) b.setAttribute("aria-pressed", String(options.pressed))
    if (options.disabled) b.disabled = true
    if (options.cls != null) b.className = options.cls
    b.addEventListener("click", action)
    return b
  }

  private _line(...items: (Node | null)[]): HTMLElement {
    const el = document.createElement("div")
    el.className = "ri-line"
    el.append(...items.filter((x): x is Node => x != null))
    return el
  }

  private _gap(): HTMLElement {
    const el = document.createElement("span")
    el.className = "ri-gap"
    return el
  }

  private _names(): HTMLElement {
    const s = this.model.page_states, names = [...s.snapshots.keys()]
    const label = (n: string): string => `${n}${(s.default_name ?? START) == n ? " (default)" : ""}`
    const button = (n: string) => this._button(label(n), () => { void s.go(n) }, {pressed: s.chosen == n, key: `state ${n}`,
      title: n == START ? "the state in the code" : `restore ${n}${s.snapshots.get(n)?.time != null ? `, saved ${s.snapshots.get(n)!.time}` : ""}`})
    if (names.length <= s.menu_above) return this._line(button(START), ...names.map(button))
    const menu = document.createElement("select")
    menu.setAttribute("aria-label", "saved states")
    menu.dataset.key = "saved states"
    const first = new Option(`${names.length} saved states`, "")
    first.disabled = true
    menu.append(first, ...names.map((n, i) => new Option(label(n), String(i))))
    menu.selectedIndex = s.chosen != null && s.chosen != START ? 1 + names.indexOf(s.chosen) : 0
    menu.addEventListener("change", () => { void s.go(names[Number(menu.value)]) })
    // the state that is chosen already, once more
    const again = this._button("Restore", () => { void s.go(names[Number(menu.value)]) }, {disabled: menu.selectedIndex < 1})
    const opens = document.createElement("span")
    opens.className = "ri-done"
    opens.textContent = `the page opens in ${s.default_name ?? START}`
    return this._line(button(START), menu, again, opens)
  }

  private _actions(): HTMLElement {
    const s = this.model.page_states, chosen = s.chosen, own = chosen != null && chosen != START
    if (this._name == null) {
      this._name = document.createElement("input")
      this._name.type = "text"
      this._name.placeholder = "name of the state"
      this._name.setAttribute("aria-label", "name of the state")
      this._name.addEventListener("keydown", (e) => { if (e.key == "Enter") this._save() })
    }
    const file = document.createElement("input")
    file.type = "file"
    file.accept = ".json"
    file.style.display = "none"
    file.addEventListener("change", () => {
      const f = file.files?.[0]
      file.value = ""                              // so that the same file can be chosen again after it was edited
      if (f != null) void f.text().then((t) => s.load(t))
    })
    return this._line(
      this._name, this._button("Save", () => this._save(), {title: "save the state of all controls under this name"}),
      this._button("Delete", () => { if (own) s.remove(chosen!) }, {disabled: !own, title: own ? `delete ${chosen}` : "choose a saved state first"}),
      this._button("Make default", () => { if (chosen != null) s.make_default(chosen) },
                   {disabled: chosen == null || (s.default_name ?? START) == chosen, title: "the page opens in the chosen state"}),
      this._gap(),
      this._button("Save page", () => this._save_page(), {title: "a new HTML file of this page with all saved states inside"}),
      this._button("Save to file", () => download(s.file(), `${fileName(s.page)}_snapshots.json`, "application/json"),
                   {title: "all saved states as a small JSON file"}),
      this._button("Load from file", () => file.click(), {title: "add the states of a JSON file"}), file,
      ...(this.model.performance != null ? [this._gap(), this._button(this.model.performance.measuring != "" ? "Measuring ..." : "Measure",
        () => { void this.model.performance!.measure() }, {key: "Measure", disabled: s.snapshots.size == 0 || this.model.performance.measuring != "",
        title: s.snapshots.size == 0 ? "save a state first" : "restore every saved state three times and show its time and memory; then the page is as before"})] : []))
  }

  // what the table of times depends on
  private _measured(): string {
    const m = this.model.performance
    return m == null ? "" : `${m.log.first != null}|${m.measuring}|${m.measured?.date ?? ""}|${m.log.steps.length + m.log.dropped}|${m.log.playing?.step ?? ""}|${m.log.loaded?.date ?? ""}|${m.log.foreign}`
  }

  // the log of what the user did: save, load, replay
  private _log(): HTMLElement[] {
    const log = this.model.performance?.log, s = this.model.page_states
    if (log?.first == null) return []
    const n = log.loaded?.steps.length ?? log.steps.length, steps = `${n} step${n == 1 ? "" : "s"}`, out: HTMLElement[] = []
    const line = (content: string, cls: string) => {
      const el = document.createElement("div")
      el.className = cls
      el.textContent = content
      out.push(el)
    }
    const file = document.createElement("input")
    file.type = "file"
    file.accept = ".json"
    file.style.display = "none"
    file.addEventListener("change", () => {
      const f = file.files?.[0]
      file.value = ""
      if (f != null) void f.text().then((t) => {
        const problem = log.load(t)
        this._refused = problem != null ? `The log is not loaded: ${problem}` : ""
        log.result = null
        this._draw()
      })
    })
    const title = document.createElement("span")
    title.textContent = log.loaded != null ? `Log from a file (${steps}):` : `Log of this page (${steps}):`
    title.title = "what was done on this page: controls, tabs, zoom, with time and memory"
    out.push(this._line(title,
      log.playing == null ? this._button("Replay", () => { void log.replay().then(() => this._draw()) },
        {disabled: n == 0 || this.model.performance!.measuring != "", title: "do all steps again, from the first state; compare the selected rows and the drawn numbers"})
        : this._button("Stop", () => log.stop(), {key: "Replay"}),
      this._button("Save log", () => download(JSON.stringify(log.file(), null, 1), `${fileName(s.page)}_log.json`, "application/json"),
                   {disabled: log.steps.length == 0, title: "the log of this page as a JSON file: it has the values of your cuts and texts, no data"}),
      this._button("Load log", () => file.click(), {disabled: log.playing != null, title: "a log from a file, to replay it here"}), file,
      ...(log.loaded != null && log.playing == null ? [this._button("Close log", () => { log.loaded = null; log.result = null; this._draw() }, {title: "back to the log of this page"})] : [])))
    if (this._refused != "") line(this._refused, "ri-problem")
    if (log.loaded != null && !same(log.loaded.data, s.data)) line("The log was made with other data: other numbers are expected.", "ri-problem")
    if (log.loaded != null && log.foreign) {
      const texts = log.texts()
      line(`Program text of the file, not used: ${texts.map(([k, v]) => `${k} = ${v}`).join("; ")}. Read it, then press "Use text"`, "ri-problem")
      out.push(this._line(this._button("Use text", () => { if (log.playing == null && same(texts, log.texts())) log.foreign = false; this._draw() }, {cls: "ri-use", key: "Use text of the log", title: "run the program text shown above in the replay"})))
    }
    if (log.playing != null) line(`replaying step ${log.playing.step} of ${log.playing.of}: ${log.playing.text}`, "ri-done")
    else if (log.result != null) {
      const {steps: done, of, unchecked, differs, problems, calculated_ms, recorded_ms} = log.result
      const found = differs.length > 0 ? `${differs.length} difference${differs.length == 1 ? "" : "s"}`
        : unchecked > 0 ? "no difference in the others" : "the same rows and the same drawn numbers as in the log"
      line(`${done} of ${of} steps replayed: ${unchecked > 0 ? `${unchecked} not checked, because the log has no numbers for ${unchecked == 1 ? "it" : "them"}; ` : ""}${found}; ` +
           `calculated ${Math.round(calculated_ms)} ms in all, ${Math.round(recorded_ms)} ms in the log`, differs.length == 0 && unchecked == 0 ? "ri-done" : "ri-problem")
      for (const x of [...differs, ...problems].slice(0, 5)) line(x, "ri-problem")
    } else if (log.loaded == null) {
      // always one line, so that the page does not move at the first step
      line(log.steps.length > 0 ? `last step: ${stepText(log.steps[log.steps.length - 1])}` : "last step: none yet", "ri-done")
    }
    return out
  }

  // the result of "Measure"
  private _times(): HTMLElement | null {
    const m = this.model.performance
    if (m?.measuring != null && m.measuring != "") {
      const el = document.createElement("div")
      el.className = "ri-done"
      el.textContent = `measuring ${m.measuring} ...`
      return el
    }
    if (m?.measured == null) return null
    const table = document.createElement("table"), {open_tab, snapshots} = m.measured
    const row = (cells: string[], tag: string) => {
      const tr = document.createElement("tr")
      for (const c of cells) {
        const td = document.createElement(tag)
        td.textContent = c
        tr.append(td)
      }
      table.append(tr)
    }
    row([`From start to${open_tab != "" ? ` (figures: ${open_tab})` : ""}`, "changed controls", "calculated", "shown", "data"], "th")
    for (const x of snapshots) row([x.name + (x.not_restored.length > 0 ? " (not everything restored)" : ""), String(x.changed), `${Math.round(x.calculated_ms_median)} ms`,
                                    `${Math.round(x.ms_median)} ms`, `${x.memory_MB} MB`], "td")
    const save = this._button("Save measurement", () => download(JSON.stringify(m.measured, null, 1), `${fileName(this.model.page_states.page)}_performance.json`,
                                                                "application/json"), {title: "these times as a JSON file"})
    const el = document.createElement("div")
    el.append(table, this._line(save))
    return el
  }

  private _save(): void {
    if (this.model.page_states.save(this._name.value) != null) this._name.value = ""
  }

  private _save_page(): void {
    const s = this.model.page_states, page = s.page_text()
    if (page == null) {
      s.message = '"Save page" works in an HTML file only, not in a notebook: use "Save to file"'
      s.done = ""
    } else {
      download(page, `${fileName(s.page)}_with_snapshots.html`, "text/html")
      s.message = this._unsaved() ? 'the changes of now are not in the new page: press "Save" first, then "Save page" again' : ""
      s.done = `the new page opens in ${s.default_name ?? START}`
    }
    s.updated.emit()
  }

  private _unsaved(): boolean {
    return this.model.page_states.changed
  }

  private _now(): HTMLElement {
    const s = this.model.page_states, el = document.createElement("div")
    el.className = "ri-now"
    if (!s.opened) {
      el.textContent = "the page opens ..."
      return el
    }
    const head = document.createElement("b"), controls = s.capture().controls
    head.textContent = `${s.chosen ?? "now"}${s.chosen == null ? " (not saved)" : this._unsaved() ? " (changed, not saved)" : ""}: `
    el.append(head)
    const other = Object.entries(controls).filter(([k, v]) => !same(v, s.start[k]))
    if (other.length == 0) el.append("as in the code")
    other.forEach(([k, v], i) => {
      const name = document.createElement("b")
      name.textContent = k
      el.append(i > 0 ? "; " : "", name, ` = ${entryText(v, s.start[k])}`)
    })
    return el
  }

  private _draw(): void {
    if (this.markup_el == null) return
    const s = this.model.page_states, all = document.createElement("div"), style = document.createElement("style")
    all.className = "ri-snap"
    style.textContent = CSS
    // the drawing is new after each action: the keyboard stays where it was
    const active = this.shadow_el.activeElement as HTMLElement | null, focus = active?.dataset?.key
    const texts = s.last != null && s.last.texts.length > 0 && s.chosen != null && s.snapshots.get(s.chosen)?.foreign === true
    all.append(style, this._names(), this._actions())
    if (s.message != "") {
      const el = document.createElement("div")
      el.className = "ri-problem"
      el.setAttribute("role", "alert")
      el.textContent = s.message
      all.append(el)
    }
    if (texts) all.append(this._line(this._button("Use text", () => { void s.go(s.chosen!, s.last!.texts) }, {cls: "ri-use", title: "run the program text shown above"})))
    all.append(this._now())
    if (s.done != "") {
      const el = document.createElement("div")
      el.className = "ri-done"
      el.textContent = s.done
      all.append(el)
    }
    const times = this._times()
    if (times != null) all.append(times)
    all.append(...this._log())
    this._shown = this._measured()
    this.markup_el.style.display = "block"
    this.markup_el.replaceChildren(all)
    if (active != null && active === this._name) this._name.focus()
    else if (focus != null) [...all.querySelectorAll<HTMLElement>("[data-key]")].find((x) => x.dataset.key == focus)?.focus()
  }
}

function fileName(page: string): string {
  return page.replace(/[^\p{L}\p{N}._-]+/gu, "_") || "page"
}

function download(content: string, name: string, type: string): void {
  const a = document.createElement("a")
  a.href = URL.createObjectURL(new Blob([content], {type}))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 60000)
}

export namespace SnapshotsTab {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props & {
    page_states: p.Property<PageStates>
    performance: p.Property<PagePerformance | null>
  }
}

export interface SnapshotsTab extends SnapshotsTab.Attrs {}

export class SnapshotsTab extends Div {
  properties: SnapshotsTab.Props
  __view_type__: SnapshotsTabView

  constructor(attrs?: Partial<SnapshotsTab.Attrs>) {
    super(attrs)
  }

  static __name__ = "SnapshotsTab"

  static {
    this.prototype.default_view = SnapshotsTabView
    this.define<SnapshotsTab.Props>(({AnyRef, Nullable}) => ({
      performance: [Nullable(AnyRef<PagePerformance>()), null],
      page_states: [AnyRef<PageStates>()],         // Bokeh compiles an imported model a second time, as another class
    }))
  }
}
