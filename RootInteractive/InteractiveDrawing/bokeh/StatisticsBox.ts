import {Annotation, AnnotationView} from "models/annotations/annotation"
import * as p from "core/properties"

// PHASE_5_7: the frame with the numbers of a plot (PlotStatistics), drawn as dfdraw's statistics box: its text begins at 5 % of the
// plot, the lines are 1.2 fonts high, the frame is white, with a black edge and round corners.
const PT = 4 / 3, LINE = 1.2, LOW_PLOT = 200, FONT = "Helvetica, Arial, sans-serif"
const PLACES: {[name: string]: string} = {"upper right": "top_right", "upper left": "top_left", "lower right": "bottom_right", "lower left": "bottom_left"}

export type Drawn = {lines: string[], pt: number, left: number, top: number, width: number, height: number}

export class StatisticsBoxView extends AnnotationView {
  model: StatisticsBox
  drawn: Drawn | null = null

  override connect_signals(): void {
    super.connect_signals()
    this.connect(this.model.change, () => this.request_render())
    this.connect(this.model.statistics.changed, () => this.request_render())
  }

  // a legend in the same corner keeps its place; the box stands beside it: below it, or above it in a lower corner
  private _taken(upper: boolean): number {
    const {bbox} = this.plot_view.frame, place = PLACES[this.model.position]
    let taken = 0
    for (const view of (this.plot_view as any).renderer_views.values()) {
      const legend = view.model
      if (legend.type != "Legend" || !legend.visible || legend.location != place || legend.items.length == 0 || !(view.bbox.height > 0)) continue
      taken = Math.max(taken, upper ? view.bbox.bottom - bbox.top : bbox.bottom - view.bbox.top)
    }
    return taken
  }

  protected _render(): void {
    this.drawn = null
    const {statistics, cell, position, fontsize, smallest, alpha} = this.model
    if (!statistics.show || !statistics.watched) return
    const all: string[] = statistics.lines(cell)
    if (all.length == 0) return
    const {ctx} = this.layer, {bbox} = this.plot_view.frame, upper = position.startsWith("upper"), right = position.endsWith("right")
    const taken = this._taken(upper)
    ctx.save()
    // the size that the numbers of the axes have in a plot of this height; smaller where the box would be larger than the plot
    const least = Math.min(fontsize, smallest)
    let pt = Math.max(least, fontsize * Math.min(1, bbox.height / LOW_PLOT))
    const measure = (size: number, lines: string[]) => {
      ctx.font = `${size * PT}px ${FONT}`
      const pad = 0.3 * size * PT
      return {pad, width: Math.max(...lines.map((l) => ctx.measureText(l).width)) + 2 * pad, height: lines.length * LINE * size * PT + 2 * pad}
    }
    const free_height = 0.95 * bbox.height - taken, free_width = 0.95 * bbox.width
    const fits = (m: {width: number, height: number}) => m.width <= free_width && m.height <= free_height
    while (pt > least && !fits(measure(pt, all))) pt = Math.max(least, pt - 0.5)
    // where the smallest font is still too large, the last lines are left out, and "..." says it; a long name ends with "..."
    const {pad} = measure(pt, all), most = Math.max(1, Math.floor((free_height - 2 * pad) / (LINE * pt * PT)))
    const lines = (all.length <= most ? all : most == 1 ? all.slice(0, 1) : [...all.slice(0, most - 1), "..."]).map((line) => {
      let text = line
      while (text.length > 1 && ctx.measureText(text).width > free_width - 2 * pad) text = `${text.replace(/\.\.\.$/, "").slice(0, -1)}...`
      return text.length < 5 ? line : text
    })
    const {width, height} = measure(pt, lines), px = pt * PT
    const edge = (length: number) => Math.max(2, 0.05 * length - pad)
    const left = right ? bbox.right - edge(bbox.width) - width : bbox.left + edge(bbox.width)
    const away = Math.max(edge(bbox.height), taken > 0 ? taken + 3 : 0)
    const top = upper ? bbox.top + away : bbox.bottom - away - height
    ctx.globalAlpha = alpha
    ctx.beginPath()
    const r = pad
    ctx.moveTo(left + r, top)
    ctx.arcTo(left + width, top, left + width, top + height, r)
    ctx.arcTo(left + width, top + height, left, top + height, r)
    ctx.arcTo(left, top + height, left, top, r)
    ctx.arcTo(left, top, left + width, top, r)
    ctx.closePath()
    ctx.fillStyle = "white"
    ctx.fill()
    ctx.strokeStyle = "black"
    ctx.lineWidth = 1
    ctx.setLineDash([])
    ctx.stroke()
    ctx.globalAlpha = 1
    ctx.fillStyle = "black"
    ctx.textAlign = "left"
    ctx.textBaseline = "middle"
    lines.forEach((line, i) => ctx.fillText(line, left + pad, top + pad + (i + 0.5) * LINE * px))
    ctx.restore()
    this.drawn = {lines, pt, left: left - bbox.left, top: top - bbox.top, width, height}
  }
}

export namespace StatisticsBox {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Annotation.Props & {
    statistics: p.Property<any>
    cell: p.Property<number>
    position: p.Property<string>
    fontsize: p.Property<number>
    smallest: p.Property<number>
    alpha: p.Property<number>
  }
}

export interface StatisticsBox extends StatisticsBox.Attrs {}

export class StatisticsBox extends Annotation {
  properties: StatisticsBox.Props
  __view_type__: StatisticsBoxView

  constructor(attrs?: Partial<StatisticsBox.Attrs>) {
    super(attrs)
  }

  static __name__ = "StatisticsBox"

  static {
    this.prototype.default_view = StatisticsBoxView
    this.define<StatisticsBox.Props>(({Any, Int, Number, String}) => ({
      statistics: [Any, null],
      cell: [Int, 0],
      position: [String, "upper right"],
      fontsize: [Number, 10],
      smallest: [Number, 7],
      alpha: [Number, 0.8],
    }))
  }
}
