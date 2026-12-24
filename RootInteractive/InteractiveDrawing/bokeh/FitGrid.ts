// PHASE_5_6 group C, the page layout (Claude10.RI, 2026-12-24): a facet grid whose plots all get their height at once.
// The rows of the grid are CSS lengths that contain the variable --ri-plot, the height of one plot area. The page (the
// model PageFit) calculates that height from the window and sets the one variable. (Changing the height of each cell
// alone made Bokeh calculate the whole page again for every cell: 25 to 31 s with 100 cells.)
import {GridBox, GridBoxView} from "models/layouts/grid_box"
import * as p from "core/properties"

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

export type Inside = {legends: any[], above: any[], rows: number, fontsize: number, min_fontsize: number,
                      max_height_fraction: number | null}
export type Heights = {total: number, above: number, below: number}

export class FitGridView extends GridBoxView {
  model: FitGrid

  override render(): void {
    super.render()
    if (this.model.plot_height != null) this.set_plot_height(this.model.plot_height, this.el.clientWidth)
  }

  // sets the height of every plot; the caller has the page laid out once afterwards. Returns whether it changed
  set_plot_height(plot: number, width: number): boolean {
    const {above, below} = this.model.heights(plot, width)
    const values: [string, string][] = [["--ri-plot", `${plot}px`], ["--ri-above", `${above}px`], ["--ri-below", `${below}px`]]
    let changed = false
    for (const [name, value] of values) {
      if (this.el.style.getPropertyValue(name) == value) continue
      this.el.style.setProperty(name, value)
      changed = true
    }
    const {description} = this.model
    if (description != null) description.setv({plot: this.model.block(plot), ...(this.model.inside == null ? {}
      : {legends: this.model.legends_above(plot)})})
    return this._fit_inside(plot) || changed
  }

  // the legends inside the cells: their font, or not shown where they do not fit
  private _fit_inside(plot: number): boolean {
    const {inside} = this.model
    if (inside == null) return false
    const size = this.model.inside_font(plot), px = (size ?? inside.min_fontsize) * PT
    let changed = false
    for (const legend of inside.legends) {
      if (legend.visible == (size != null) && (size == null || legend.label_text_font_size == `${px}px`)) continue
      // without a signal each: the page is laid out once afterwards
      legend.setv({visible: size != null, label_text_font_size: `${px}px`, title_text_font_size: `${px}px`,
                   label_height: Math.round(1.25 * px), glyph_height: Math.round(1.25 * px),
                   glyph_width: Math.round(2 * px), label_standoff: Math.round(px / 2)}, {silent: true})
      changed = true
    }
    return changed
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
  }
}

export interface FitGrid extends FitGrid.Attrs {}

export class FitGrid extends GridBox {
  properties: FitGrid.Props
  __view_type__: FitGridView

  constructor(attrs?: Partial<FitGrid.Attrs>) {
    super(attrs)
  }

  // the font in pt of the legends inside plots of this height (dfdraw's rule: 1 pt smaller at a time while a legend is
  // higher than its part of the plot); null: it does not fit even with the smallest font
  inside_font(plot: number): number | null {
    const {rows, fontsize, min_fontsize, max_height_fraction} = this.inside!
    if (max_height_fraction == null) return fontsize
    for (let size = fontsize; ; size = Math.max(min_fontsize, size - 1)) {
      if (rows * LINE * size * PT <= max_height_fraction * plot) return size
      if (size <= min_fontsize) return null
    }
  }

  legends_above(plot: number): any[] {
    return this.inside_font(plot) == null ? this.inside!.above : []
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
      width - 2, measure, block, top + bottom, this.inside == null ? undefined : this.legends_above(plot)).height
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
    }))
  }
}
