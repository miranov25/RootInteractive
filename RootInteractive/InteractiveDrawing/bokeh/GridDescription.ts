// PHASE_5_6 group C (Claude10.RI, 2026-12-24): title, selection and legend above the native facet and group grid, by
// dfdraw's common rule (specification v0.8, sections 2 to 4):
// - a text starts with its normal font and takes as many rows as it needs, up to its largest number of rows; else the
//   font gets smaller, 1 pt at a time, down to the smallest one; if it still does not fit it stays complete, with a warning;
// - the plots keep at least min_plot_fraction of the height of the grid; else all texts get smaller together, by one
//   factor (0.95, 0.90, ...), and the headings of the cells with them;
// - only what is present takes room; the distances are dfdraw's.
// The calculation (layoutDescription) knows no page: it gets the width and a function that measures a text, so that it
// is tested in Node against an independent copy of the rule. The view draws its result and calculates again when the
// width or the height of the cells changes. The legend's symbols are drawn here, because Bokeh's legend does not turn
// a marker (a diamond is a turned square).
import {Div, DivView} from "models/widgets/div"
import {Plot} from "models/plots/plot"
import {Title} from "models/annotations/title"
import {marker_funcs} from "models/glyphs/defs"
import * as p from "core/properties"

const PT = 4 / 3                     // 1 pt = 4/3 CSS px
const LINE = 1.25                    // the height of a text line in fonts
const EDGE = 5, BETWEEN_TEXTS = 3, TO_PLOT = 4, BESIDE = 14       // dfdraw's distances in pt
const SYMBOL = 2, DASHED_SYMBOL = 4, SYMBOL_GAP = 0.5, COLUMN_GAP = 1.5      // a legend entry in fonts: symbol, gap to its text, next column

// the length of a legend's symbols in px. v0.2: longer where a line is dashed, so that the pattern is seen twice beside the
// marker (the longest one, dash-dot, has 21 px)
export function symbolLength(entries: {dash: string | number[]}[], px: number): number {
  const dashed = entries.some((e) => e.dash as any !== "none" && (Array.isArray(e.dash) ? e.dash.length > 0 : e.dash !== "solid"))
  return dashed ? Math.max(DASHED_SYMBOL * px, 42) : SYMBOL * px
}
const FONT = "Helvetica, Arial, sans-serif"

export type TextSpec = {role: string, text: string, fontsize: number, min_fontsize: number, max_rows: number | null,
                        max_chars: number | null}
export type Entry = {label: string, color: string, marker: string | null, angle: number, dash: string | number[]}
export type LegendSpec = {title: string | null, title_fontsize: number | null, fontsize: number, min_fontsize: number,
                          max_rows: number | null, ncol: number | null, entries: Entry[]}
export type Measure = (text: string, px: number, bold: boolean) => number
export type Element = {role: string, fontsize: number, lines?: string[], ncol?: number, rows?: number, width?: number,
                       heading?: number, heading_lines?: string[]}
export type Result = {factor: number, height: number, share: number, warnings: string[], beside: boolean,
                      elements: Element[]}

// where a line may break: after a run of spaces, commas or operators, not inside a number like 1e-5
function breaks(text: string): number[] {
  const separators = " ,&|+-*/<>=!"
  const out: number[] = []
  for (let i = 1; i < text.length; i++) {
    if (!separators.includes(text[i - 1]) || separators.includes(text[i])) continue
    if ("+-".includes(text[i - 1]) && /[0-9.][eE]$/.test(text.slice(0, i - 1))) continue
    out.push(i)
  }
  return out
}

// a text longer than its limit is cut at the last possible line break before the limit and ends with an ellipsis
export function cut(text: string, limit: number | null): string {
  if (limit == null || text.length <= limit) return text
  const ok = breaks(text).filter((b) => b <= limit - 1)
  return text.slice(0, ok.length > 0 ? ok[ok.length - 1] : limit - 1).trimEnd() + "\u2026"
}

export function wrap(text: string, px: number, width: number, bold: boolean, measure: Measure): {lines: string[], wide: boolean} {
  const lines: string[] = []
  let wide = false
  for (const part of text.split("\n")) {
    const at = [0, ...breaks(part), part.length]
    let line = ""
    for (let i = 0; i + 1 < at.length; i++) {
      const token = part.slice(at[i], at[i + 1])
      if (line != "" && measure((line + token).trimEnd(), px, bold) > width) {
        lines.push(line.trimEnd())
        line = ""
      }
      line += token
      wide = wide || measure(token.trimEnd(), px, bold) > width
    }
    lines.push(line.trimEnd())
  }
  return {lines, wide}
}

// the fonts to try, in pt: the normal one times the factor, 1 pt smaller each time, then the smallest one. A normal
// font below the smallest one is used as it is
function sizes(normal: number, smallest: number, factor: number): number[] {
  const low = Math.min(normal, smallest)
  const out: number[] = []
  for (let s = Math.max(normal * factor, low); s > low + 1e-9; s -= 1) out.push(s)
  return [...out, low]
}

function fitText(t: TextSpec, factor: number, width: number, measure: Measure): {element: Element, fits: boolean} {
  const text = cut(t.text, t.max_chars), bold = false               // PHASE_5_7: a normal title, as in dfdraw
  let size = 0, lines: string[] = [], fits = false
  for (size of sizes(t.fontsize, t.min_fontsize, factor)) {
    const w = wrap(text, size * PT, width, bold, measure)
    lines = w.lines
    fits = !w.wide && (t.max_rows == null || lines.length <= t.max_rows)
    if (fits) break
  }
  return {element: {role: t.role, fontsize: size, lines}, fits}
}

// the font of a legend's heading when its entries have the font `size`: its own, made smaller by the same factor
export function headingSize(size: number, fontsize: number, min_fontsize: number, title_fontsize: number | null): number {
  return title_fontsize == null ? size : Math.max(Math.min(min_fontsize, title_fontsize), title_fontsize * size / fontsize)
}

// all legends with the same font: as few rows as possible, equal columns, read row by row. A heading that is wider than
// the grid takes several lines (v0.2: it was cut off without a message)
function fitLegends(legends: LegendSpec[], factor: number, width: number, measure: Measure): {elements: Element[], fits: boolean} {
  let elements: Element[] = [], fits = false
  for (const size of sizes(legends[0].fontsize, legends[0].min_fontsize, factor)) {
    const px = size * PT
    fits = true
    elements = legends.map((g) => {
      const n = g.entries.length, gap = COLUMN_GAP * px
      const column = symbolLength(g.entries, px) + SYMBOL_GAP * px + Math.max(...g.entries.map((e) => measure(e.label, px, false)))
      let ncol = g.ncol != null ? Math.min(g.ncol, n)
                                : Math.max(1, Math.min(n, Math.floor((width + gap) / (column + gap) + 1e-9)))
      const rows = Math.ceil(n / ncol)
      if (g.ncol == null) ncol = Math.ceil(n / rows)
      const entries = ncol * column + (ncol - 1) * gap
      const heading = headingSize(size, g.fontsize, g.min_fontsize, g.title_fontsize), one = (l: string) => measure(l, heading * PT, false)
      const {lines, wide} = g.title == null ? {lines: [], wide: false} : wrap(g.title, heading * PT, width, false, measure)
      fits = fits && !wide && entries <= width + 1e-6 && (g.ncol != null || g.max_rows == null || rows <= g.max_rows)
      return {role: "legend", fontsize: size, ncol, rows, width: Math.max(entries, ...lines.map(one)), heading, heading_lines: lines}
    })
    if (fits) break
  }
  return {elements, fits}
}

export function layoutDescription(texts: TextSpec[], legends: LegendSpec[], min_plot_fraction: number, width: number,
                                  measure: Measure, plot: number, rest: number, to_legend: number = 6): Result {
  let result: Result | null = null
  for (let step = 20; step > 0; step--) {
    const factor = step / 20
    const elements: Element[] = [], warnings: string[] = []
    let height = EDGE * PT, beside = false
    texts.forEach((t, i) => {
      const {element, fits} = fitText(t, factor, width, measure)
      elements.push(element)
      if (!fits) warnings.push(t.role)
      height += (i > 0 ? BETWEEN_TEXTS * PT : 0) + element.lines!.length * LINE * element.fontsize * PT
    })
    if (legends.length > 0) {
      const fitted = fitLegends(legends, factor, width, measure)
      elements.push(...fitted.elements)
      if (!fitted.fits) warnings.push("legend")
      const tall = fitted.elements.map((e) => (e.heading! * e.heading_lines!.length + e.rows! * e.fontsize) * LINE * PT)
      const wide = fitted.elements.reduce((sum, e) => sum + e.width!, 0) + BESIDE * PT * (legends.length - 1)
      beside = legends.length > 1 && wide <= width
      height += (texts.length > 0 ? to_legend * PT : 0)
        + (beside ? Math.max(...tall) : tall.reduce((a, b) => a + b, 0) + BETWEEN_TEXTS * PT * (legends.length - 1))
    }
    height += TO_PLOT * PT
    const share = plot / (plot + rest + height)
    result = {factor, height, share, warnings, beside, elements}
    const smallest = [...texts, ...legends].every((t) => t.fontsize * factor <= Math.min(t.fontsize, t.min_fontsize))
    if (min_plot_fraction == 0 || share >= min_plot_fraction || smallest) break
  }
  if (texts.length == 0 && legends.length == 0) return {...result!, height: 0, share: 1, warnings: []}      // nothing to write: no room
  if (min_plot_fraction > 0 && result!.share < min_plot_fraction) result!.warnings.push("plot")
  return result!
}

// Bokeh's own drawing of a marker of radius r around (0, 0), as SVG paths: its functions draw into this recorder instead
// of a canvas, so the legend shows every marker that a cell can show. (Until v0.2 there was a list of eight outlines
// here, and any other marker was shown as a circle.)
class PathRecorder {
  parts: {d: string, filled: boolean}[] = []
  fillStyle = ""
  strokeStyle = ""
  private _d = ""
  private _angle = 0
  private _at(x: number, y: number): string {
    const c = Math.cos(this._angle), s = Math.sin(this._angle)
    return `${x * c - y * s},${x * s + y * c}`
  }
  rotate(angle: number): void { this._angle += angle }
  beginPath(): void { this._d = "" }
  closePath(): void { this._d += "Z" }
  moveTo(x: number, y: number): void { this._d += `M${this._at(x, y)}` }
  // as a canvas: the first line of a path without a start only sets the start
  lineTo(x: number, y: number): void { this._d += `${this._d == "" ? "M" : "L"}${this._at(x, y)}` }
  quadraticCurveTo(a: number, b: number, x: number, y: number): void { this._d += `Q${this._at(a, b)} ${this._at(x, y)}` }
  rect(x: number, y: number, w: number, h: number): void {
    this.moveTo(x, y)
    this.lineTo(x + w, y)
    this.lineTo(x + w, y + h)
    this.lineTo(x, y + h)
    this.closePath()
  }
  arc(x: number, y: number, r: number): void {                     // Bokeh's markers have whole circles only
    this._d += `M${this._at(x - r, y)}A${r},${r} 0 1 0 ${this._at(x + r, y)}A${r},${r} 0 1 0 ${this._at(x - r, y)}Z`
  }
  fill(): void { this.parts.push({d: this._d, filled: true}) }
  stroke(): void { this.parts.push({d: this._d, filled: false}) }
}

export function markerParts(marker: string, r: number): {d: string, filled: boolean}[] {
  const recorder = new PathRecorder(), nothing = {apply: () => false, set_vectorize: () => {}}
  const visuals = {fill: {...nothing, apply: () => recorder.fill()}, hatch: nothing,
                   line: {...nothing, apply: () => recorder.stroke()}}
  ;(marker_funcs as any)[marker](recorder, 0, r, visuals)
  return recorder.parts
}

const DASHES: {[key: string]: string} = {solid: "", dashed: "6", dotted: "2 4", dotdash: "2 4 6 4", dashdot: "6 4 2 4"}

function svg(name: string, attributes: {[key: string]: string | number}): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name)
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, String(value))
  return el
}

function box(class_name: string, styles: {[key: string]: string}, text?: string): HTMLElement {
  const el = document.createElement("div")
  el.className = class_name
  Object.assign(el.style, styles)
  if (text != null) el.textContent = text
  return el
}

// the font of the headings of the cells: it becomes smaller with the texts above
export function headingFont(px: number, factor: number, smallest: number): string {
  return `${Math.round(100 * Math.max(Math.min(px, smallest), px * factor)) / 100}px`
}

export class GridDescriptionView extends DivView {
  model: GridDescription
  last_layout: Result | null = null
  private _drawn_for = ""
  private _timer = 0
  private _told = ""
  private _context: CanvasRenderingContext2D | null = null
  private _watch: ResizeObserver

  // an observer of its own: Bokeh calls _after_resize only when its layout did not see the new size before
  override initialize(): void {
    super.initialize()
    this._watch = new ResizeObserver(() => this._draw())
    this._watch.observe(this.el)
  }

  override remove(): void {
    this._watch.disconnect()
    clearTimeout(this._timer)
    super.remove()
  }

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.model.properties.plot.change, () => this._draw())
    const {legends, texts, marker_size, heading_px, heading_min, rest} = this.model.properties
    for (const property of [legends, texts, marker_size, heading_px, heading_min, rest]) this.connect(property.change, () => this._draw())
    for (const row of this.model.rows) this.connect(row.properties.height.change, () => this._draw())
  }

  private _measure(text: string, px: number, bold: boolean): number {
    this._context = this._context ?? document.createElement("canvas").getContext("2d")
    if (this._context == null) return text.length * px * 0.55
    this._context.font = `${bold ? "bold " : ""}${px}px ${FONT}`
    return this._context.measureText(text).width
  }

  override render(): void {
    super.render()
    this._drawn_for = ""
    this._draw()
  }

  private _draw(): void {
    const width = this.el.clientWidth
    if (!(width > 0) || this.markup_el == null) return
    const {model} = this
    const {plot, rest} = model.heights()
    const key = JSON.stringify([width, plot, rest, model.marker_size, model.legends, model.texts, model.heading_px, model.heading_min])
    if (key == this._drawn_for) return
    this._drawn_for = key
    // 2 px less than the width: the browser rounds the width of a drawn text
    const result = model.layout_for(width - 2, (text, px, bold) => this._measure(text, px, bold), plot, rest)
    // the message only when the sizes have settled: the first width and height of a page are not yet the final ones
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => {
      if (result.warnings.length > 0 && String(result.warnings) != this._told) {
        console.warn(`RootInteractive grid ${model.name ?? ""}: the ${result.warnings.join(" and the ")} `
          + `do(es) not fit by dfdraw's rule; a wider window or higher cells give more room`)
      }
      this._told = String(result.warnings)
    }, 500)
    this.last_layout = result
    const all = box("ri-description", {"font-family": FONT, "line-height": String(LINE), "text-align": "center",
                                       "box-sizing": "border-box", height: `${result.height}px`,
                                       "padding-top": `${EDGE * PT}px`, overflow: "visible"})
    model.texts.forEach((t, i) => {
      const e = result.elements[i]
      const block = box(`ri-${t.role}`, {"font-size": `${e.fontsize * PT}px`, "margin-top": i > 0 ? `${BETWEEN_TEXTS * PT}px` : "0",
                                         ...(t.role == "selection" ? {"font-style": "italic", color: "#595959"} : {color: "black"})})
      if (e.lines!.join("") != t.text) block.title = t.text                 // the complete text, also when it was cut
      for (const line of e.lines!) {
        const row = box("ri-row", {})
        const span = document.createElement("span")
        span.className = "ri-line"
        span.style.whiteSpace = "pre"
        span.textContent = line != "" ? line : "\u00a0"
        row.appendChild(span)
        block.appendChild(row)
      }
      all.appendChild(block)
    })
    if (model.legends.length > 0) {
      const strip = box("ri-legends", {display: "flex", "flex-direction": result.beside ? "row" : "column",
                                       "justify-content": "center", "align-items": result.beside ? "flex-start" : "center",
                                       gap: `${(result.beside ? BESIDE : BETWEEN_TEXTS) * PT}px`,
                                       "margin-top": model.texts.length > 0 ? `${model.to_legend * PT}px` : "0"})
      model.legends.forEach((g, i) => strip.appendChild(this._legend(g, result.elements[model.texts.length + i])))
      all.appendChild(strip)
    }
    this.markup_el.style.display = "block"
    this.markup_el.replaceChildren(all)
    for (const title of model.headings) {
      const size = headingFont(model.heading_px, result.factor, model.heading_min)
      if (title.text_font_size !== size) title.text_font_size = size as any
    }
  }

  private _legend(g: LegendSpec, e: Element): HTMLElement {
    const px = e.fontsize * PT, height = LINE * px
    const legend = box("ri-legend", {})
    for (const line of e.heading_lines!) {
      legend.appendChild(box("ri-heading", {"font-size": `${e.heading! * PT}px`, "white-space": "nowrap"}, line != "" ? line : "\u00a0"))
    }
    const grid = box("ri-entries", {display: "inline-grid", "grid-template-columns": `repeat(${e.ncol}, max-content)`,
                                    "column-gap": `${COLUMN_GAP * px}px`, "text-align": "left", "font-size": `${px}px`,
                                    "vertical-align": "top"})
    const radius = Math.min(this.model.marker_size, height) / 2, length = symbolLength(g.entries, px)
    for (const entry of g.entries) {
      const item = box("ri-entry", {display: "flex", "align-items": "center", height: `${height}px`, "white-space": "nowrap",
                                    "font-size": `${px}px`})
      const picture = svg("svg", {width: length, height, viewBox: `${-length / 2} ${-height / 2} ${length} ${height}`})
      picture.style.marginRight = `${SYMBOL_GAP * px}px`
      picture.style.flex = "none"
      picture.style.overflow = "visible"
      const dash = Array.isArray(entry.dash) ? entry.dash.join(" ") : DASHES[entry.dash] ?? ""
      if (!(entry.dash as any === "none")) {
        picture.appendChild(svg("line", {x1: -length / 2, x2: length / 2, y1: 0, y2: 0, stroke: entry.color,
                                         "stroke-width": 2, "stroke-dasharray": dash}))
      }
      if (entry.marker != null) {
        // Bokeh turns a marker counter-clockwise, SVG clockwise
        const degrees = Math.round(-1800 * entry.angle / Math.PI) / 10
        const symbol = svg("g", {class: "ri-marker", transform: `rotate(${degrees == 0 ? 0 : degrees})`})
        for (const part of markerParts(entry.marker, radius)) {
          symbol.appendChild(svg("path", {d: part.d, fill: part.filled ? entry.color : "none",
                                          stroke: part.filled ? "none" : entry.color, "stroke-width": 1}))
        }
        picture.appendChild(symbol)
      }
      item.appendChild(picture)
      const label = document.createElement("span")
      label.textContent = entry.label
      item.appendChild(label)
      grid.appendChild(item)
    }
    legend.appendChild(grid)
    return legend
  }
}

export namespace GridDescription {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props & {
    texts: p.Property<TextSpec[]>
    legends: p.Property<LegendSpec[]>
    min_plot_fraction: p.Property<number>
    rows: p.Property<Plot[]>
    rest: p.Property<number>
    headings: p.Property<Title[]>
    heading_px: p.Property<number>
    heading_min: p.Property<number>
    to_legend: p.Property<number>
    marker_size: p.Property<number>
    plot: p.Property<number | null>
  }
}

export interface GridDescription extends GridDescription.Attrs {}

export class GridDescription extends Div {
  properties: GridDescription.Props
  __view_type__: GridDescriptionView

  constructor(attrs?: Partial<GridDescription.Attrs>) {
    super(attrs)
  }

  // the height of the plots, from the top of the highest cell to the bottom of the lowest one, and of the rest of the
  // grid (the heading above the first row, the numbers and labels below the last one)
  heights(): {plot: number, rest: number} {
    const n = this.rows.length
    if (n == 0) return {plot: 0, rest: this.rest}
    const border = (value: any) => typeof value == "number" ? value : 0
    const around = border(this.rows[0].min_border_top) + border(this.rows[n - 1].min_border_bottom)
    if (this.plot != null) return {plot: this.plot, rest: this.rest + around}
    const total = this.rows.reduce((sum, r) => sum + (r.height ?? 0), 0)
    return {plot: total - around, rest: this.rest + around}
  }

  layout_for(width: number, measure: Measure, plot: number, rest: number, legends: LegendSpec[] = this.legends): Result {
    return layoutDescription(this.texts, legends, this.min_plot_fraction, width, measure, plot, rest, this.to_legend)
  }

  static __name__ = "GridDescription"

  static {
    this.prototype.default_view = GridDescriptionView
    this.define<GridDescription.Props>(({Any, Array, Nullable, Number, Ref}) => ({
      texts: [Array(Any), []],
      legends: [Array(Any), []],
      min_plot_fraction: [Number, 0.55],
      rows: [Array(Ref(Plot)), []],
      rest: [Number, 0],
      headings: [Array(Ref(Title)), []],
      heading_px: [Number, 13],
      heading_min: [Number, 8],
      to_legend: [Number, 6],
      marker_size: [Number, 8],
      plot: [Nullable(Number), null],
    }))
  }
}
