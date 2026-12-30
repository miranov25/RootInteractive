// PHASE_5_6 group C, the page layout (Claude10.RI, 2026-12-24): a facet grid whose plots all get their height at once.
// The rows of the grid are CSS lengths that contain the variable --ri-plot, the height of one plot area. The page (the
// model PageFit) calculates that height from the window and sets the one variable. (Changing the height of each cell
// alone made Bokeh calculate the whole page again for every cell: 25 to 31 s with 100 cells.)
import {GridBox, GridBoxView} from "models/layouts/grid_box"
import {font_metrics} from "core/util/text"
import * as p from "core/properties"
import {headingSize, wrap, type Measure} from "./GridDescription"

const PT = 4 / 3                     // 1 pt = 4/3 CSS px
const LINE = 1.25                    // the height of a text line in fonts
const FONT = "Helvetica, Arial, sans-serif"
let context: CanvasRenderingContext2D | null = null

function measure(text: string, px: number, bold: boolean): number {
  context = context ?? document.createElement("canvas").getContext("2d")
  if (context == null) return text.length * px * 0.55
  context.font = `${bold ? "bold " : ""}${px}px ${FONT}`
  return context.measureText(text).width
}

// the texts of a legend inside a cell, measured as Bokeh draws them, with the legend's own font: the width of a text, and
// the height of its lines. (Before, they were measured with FONT. A computer can draw the letters of the two names with
// different widths; on one, a legend became 9 px wider than its plot allows.)
function legendText(legend: any, part: "label" | "title"): {width: Measure, height: (lines: number, px: number) => number} {
  const style = legend[`${part}_text_font_style`], family = legend[`${part}_text_font`], spacing = legend[`${part}_text_line_height`]
  const font = (px: number) => `${style} ${px}px ${family}`
  return {
    width: (text, px) => {
      context = context ?? document.createElement("canvas").getContext("2d")
      if (context == null) return text.length * px * 0.55
      context.font = font(px)
      return context.measureText(text).width
    },
    height: (lines, px) => lines == 0 ? 0 : font_metrics(font(px)).height * (lines + (spacing - 1) * (lines - 1)),
  }
}

export type Inside = {legends: any[], above: any[], rows: number, ncol: number, labels: string[], title: string | null,
                      title_fontsize: number | null, fontsize: number, min_fontsize: number, max_height_fraction: number | null}
// the columns of cells: their number, the px left of the first plot, right of the last one, between two plots, of the
// tools; and what the caller asked for (parts of a plot's width, of the grid's width), or null
export type Columns = {n: number, left: number, right: number, between: number, spacing: number | null,
                       margins: [number, number] | null}
export type Heights = {total: number, above: number, below: number}

const MARGIN = 5, STANDOFF = 5       // Bokeh's px between a legend and its plot, and between its heading and its entries

export class FitGridView extends GridBoxView {
  model: FitGrid
  private _timer = 0
  private _told = ""

  override remove(): void {
    clearTimeout(this._timer)
    super.remove()
  }

  override render(): void {
    super.render()
    if (this.model.plot_height != null) this.set_plot_height(this.model.plot_height, this.el.clientWidth)
  }

  // sets the height of every plot; the caller has the page laid out once afterwards
  set_plot_height(plot: number, width: number): void {
    const {above, below} = this.model.heights(plot, width)
    const values: [string, string][] = [["--ri-plot", `${plot}px`], ["--ri-above", `${above}px`], ["--ri-below", `${below}px`]]
    for (const [name, value] of values) {
      if (this.el.style.getPropertyValue(name) != value) this.el.style.setProperty(name, value)
    }
    const {description} = this.model
    if (description != null) description.setv({plot: this.model.block(plot), ...(this.model.inside == null ? {}
      : {legends: this.model.legends_above(plot, width)})})
    this._fit_inside(plot, width)
    // the message once, and only when the sizes have settled: the first sizes of a page are not yet the final ones
    clearTimeout(this._timer)
    this._timer = window.setTimeout(() => {
      const told = this.model.not_followed(plot, width).join("; ")
      if (told != "" && told != this._told) console.warn(`RootInteractive grid ${this.model.name ?? ""}: ${told}`)
      this._told = told
    }, 500)
  }

  // the legends inside the cells: their fonts, or not shown where they do not fit
  private _fit_inside(plot: number, width: number): void {
    const {inside} = this.model
    if (inside == null) return
    const size = this.model.inside_font(plot, width), pt = size ?? inside.min_fontsize, px = pt * PT
    const heading = headingSize(pt, inside.fontsize, inside.min_fontsize, inside.title_fontsize) * PT
    const title = inside.title == null ? null
      : wrap(inside.title, heading, this.model.plot_width(width) - 2 * MARGIN, false, legendText(inside.legends[0], "title").width).lines.join("\n")
    for (const legend of inside.legends) {
      // without a signal each: the page is laid out once afterwards
      legend.setv({visible: size != null, label_text_font_size: `${px}px`, title_text_font_size: `${heading}px`, title,
                   label_height: Math.round(LINE * px), glyph_height: Math.round(LINE * px),
                   glyph_width: Math.round(2 * px), label_standoff: Math.round(px / 2)}, {silent: true})
    }
  }
}

export namespace FitGrid {
  export type Attrs = p.AttrsOf<Props>
  export type Props = GridBox.Props & {
    description: p.Property<any>
    borders: p.Property<number[][]>
    texts_height: p.Property<number>
    row_space: p.Property<number>
    margin_top: p.Property<number | null>
    margin_bottom: p.Property<number | null>
    plot_height: p.Property<number | null>
    max_plot_height: p.Property<number | null>
    inside: p.Property<Inside | null>
    columns: p.Property<Columns | null>
  }
}

export interface FitGrid extends FitGrid.Attrs {}

export class FitGrid extends GridBox {
  properties: FitGrid.Props
  __view_type__: FitGridView

  constructor(attrs?: Partial<FitGrid.Attrs>) {
    super(attrs)
  }

  // the width of a plot in a grid of this width, as the CSS lengths of the columns give it (_compactCells)
  plot_width(width: number): number {
    const {n, left, right, between, spacing, margins} = this.columns!
    const before = margins == null ? 0 : Math.max(0, margins[0] * width - left)
    const after = margins == null ? 0 : Math.max(0, (1 - margins[1]) * width - right)
    const room = width - left - right - before - after - (n - 1) * between
    return spacing == null || n == 1 ? room / n : Math.min(room / n, (room + (n - 1) * between) / (n + (n - 1) * spacing))
  }

  // the font in pt of the legends inside plots of this height, in a grid of this width (dfdraw's rule: 1 pt smaller at a
  // time while a legend, with its heading, is wider than the plot or higher than its part of the plot); null: it does
  // not fit even with the smallest font
  inside_font(plot: number, width: number): number | null {
    const {legends, rows, ncol, labels, title, title_fontsize, fontsize, min_fontsize, max_height_fraction} = this.inside!
    // a name can have several lines (given with a line break); Bokeh places the names column by column
    const names = labels.map((l) => l.split("\n"))
    const lines_of_row = Array.from({length: rows}, (_, r) => Math.max(1, ...names.filter((_, i) => i % rows == r).map((n) => n.length)))
    const room = this.plot_width(width) - 2 * MARGIN, label = legendText(legends[0], "label"), top = legendText(legends[0], "title")
    for (let size = fontsize; ; size = Math.max(min_fontsize, size - 1)) {
      const px = size * PT, heading = headingSize(size, fontsize, min_fontsize, title_fontsize) * PT
      const {lines, wide} = title == null ? {lines: [], wide: false} : wrap(title, heading, room, false, top.width)
      const height = lines_of_row.reduce((sum, n) => sum + Math.max(LINE * px, label.height(n, px)), 0)
        + (lines.length > 0 ? Math.max(lines.length * LINE * heading, top.height(lines.length, heading)) + STANDOFF : 0)
      const entries = ncol * (Math.round(2 * px) + Math.round(px / 2) + Math.max(20, ...names.map((n) => Math.max(...n.map((l) => label.width(l, px, false))))))
      if (!wide && entries <= room && (max_height_fraction == null || height <= max_height_fraction * plot)) return size
      if (size <= min_fontsize) return null
    }
  }

  legends_above(plot: number, width: number): any[] {
    return this.inside_font(plot, width) == null ? this.inside!.above : []
  }

  // the distances and margins that the caller asked for and that would cut the numbers, titles or headings (v0.2)
  not_followed(plot: number, width: number): string[] {
    const {columns, borders, row_space} = this, out: string[] = []
    if (columns == null) return out
    const w = this.plot_width(width), {n, left, right, between, spacing, margins} = columns
    const rows = Math.max(0, ...borders.slice(1).map(([top], i) => borders[i][1] + top)), px = (x: number) => `${Math.round(x)} px`
    if (spacing != null && n > 1 && between > spacing * w + 1) {
      out.push(`subplot_spacing asks for ${px(spacing * w)} between two columns; their numbers and titles need ${px(between)}`)
    }
    if (spacing != null && rows > row_space * plot + 1) {
      out.push(`subplot_spacing asks for ${px(row_space * plot)} between two rows; their numbers and titles need ${px(rows)}`)
    }
    if (margins != null) {
      const {total, above, below} = this.heights(plot, width), top = total - this.block(plot) - borders[borders.length - 1][1]
        - this.texts_height - above - below, bottom = borders[borders.length - 1][1] + this.texts_height
      for (const [name, asked, needed] of [["left", margins[0] * width, left], ["right", (1 - margins[1]) * width, right],
                                           ["top", (1 - this.margin_top!) * total, top],
                                           ["bottom", this.margin_bottom! * total, bottom]] as [string, number, number][]) {
        if (needed > asked + 1) out.push(`figure_margins asks for ${px(asked)} at the ${name}; the texts there need ${px(needed)}`)
      }
    }
    return out
  }

  // from the top of the highest plot to the bottom of the lowest one
  block(plot: number): number {
    const {borders, row_space} = this
    let sum = 0
    borders.forEach(([top, bottom], i) => {
      sum += plot
      if (i > 0) sum += top
      if (i + 1 < borders.length) sum += bottom + Math.max(0, row_space * plot - bottom - borders[i + 1][0])
    })
    return sum
  }

  // the height of the whole grid with plots of this height, and the empty room that figure_margins adds above and below
  heights(plot: number, width: number): Heights {
    const {borders, description} = this, block = this.block(plot)
    const top = borders[0][0], bottom = borders[borders.length - 1][1] + this.texts_height
    const texts = description == null ? 0 : description.layout_for(
      width - 2, measure, block, top + bottom, this.inside == null ? undefined : this.legends_above(plot, width)).height
    // the plots stand between the fractions margin_top and margin_bottom of the height, if the texts leave the room:
    // height = max(texts + top, a height) + block + max(bottom, b height), so the largest of the four solutions
    const a = 1 - (this.margin_top ?? 1), b = this.margin_bottom ?? 0
    const total = Math.max(texts + top + block + bottom, (block + bottom) / (1 - a), (texts + top + block) / (1 - b),
                           block / (1 - a - b))
    const above = this.margin_top == null ? 0 : Math.max(0, a * total - texts - top)
    const below = this.margin_bottom == null ? 0 : Math.max(0, b * total - bottom)
    return {total: texts + top + block + bottom + above + below, above, below}
  }

  static __name__ = "FitGrid"

  static {
    this.prototype.default_view = FitGridView
    this.define<FitGrid.Props>(({Any, Array, Nullable, Number}) => ({
      description: [Any, null],
      borders: [Array(Array(Number)), []],
      texts_height: [Number, 0],
      row_space: [Number, 0],
      margin_top: [Nullable(Number), null],
      margin_bottom: [Nullable(Number), null],
      plot_height: [Nullable(Number), null],
      max_plot_height: [Nullable(Number), null],
      inside: [Any, null],
      columns: [Any, null],
    }))
  }
}
