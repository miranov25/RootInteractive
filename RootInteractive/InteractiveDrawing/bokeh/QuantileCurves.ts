import {Annotation, AnnotationView} from "models/annotations/annotation"
import * as p from "core/properties"
import {columnOf, dashOf} from "./GridQuantiles"

// PHASE_5_7: the quantiles of all curves in one plot, under the curves (GridQuantiles.py). The numbers are columns of the profiles; a
// profile calculates them when they are read, so without levels, and in a closed tab, nothing is calculated.
type Curve = {renderer: any, source: any, x: string, group: number, curve: number}

export class QuantileCurvesView extends AnnotationView {
  model: QuantileCurves

  override connect_signals(): void {
    super.connect_signals()
    // the range of Y contains the quantiles (KeptDataRange1d.also), so it is calculated again
    const again = () => { this.plot_view.invalidate_dataranges = true; this.request_render() }
    this.connect(this.model.quantiles.changed, again)
    for (const s of new Set((this.model.curves as Curve[]).map((c) => c.source))) this.connect(s.change, () => { if (this.model.quantiles.levels.length > 0 || this.model.first) again() })
  }

  protected _render(): void {
    const {quantiles: q, curves} = this.model
    const {form, lines, pairs} = q.layout(), {ctx} = this.layer, {x_scale, y_scale} = this.coordinates
    if (q.levels.length > 0) {
      ctx.save()
      ctx.lineJoin = "round"
      for (const {renderer, source, x, group, curve} of curves as Curve[]) {
        if (!renderer.visible) continue
        const color = q.colors[group][curve], sx = x_scale.v_compute(source.get_column(x))
        const at = (level: number) => { const c = columnOf(q.profiles[curve], level); return c == null ? null : y_scale.v_compute(source.get_column(c)) }
        ctx.strokeStyle = ctx.fillStyle = color
        lines.forEach((level: number, i: number) => {
          const sy = at(level), width = (q.grouped ? 0.7 : 0.8) * q.line_width
          if (sy == null || width == 0) return
          ctx.globalAlpha = 1
          ctx.lineWidth = width
          ctx.setLineDash(dashOf(q.dashes[i % q.dashes.length], width))
          ctx.beginPath()
          let open = false
          for (let j = 0; j < sx.length; j++) {
            if (!Number.isFinite(sx[j] + sy[j])) { open = false; continue }
            if (open) ctx.lineTo(sx[j], sy[j])
            else ctx.moveTo(sx[j], sy[j])
            open = true
          }
          ctx.stroke()
        })
        pairs.forEach(([low, high]: [number, number], i: number) => {
          const a = at(low), b = at(high)
          if (a == null || b == null) return
          const good = Array.from(sx, (_v: number, j: number) => Number.isFinite(sx[j] + a[j] + b[j]))
          if (form == "error_bars") {
            ctx.globalAlpha = 1
            ctx.lineWidth = q.line_width
            ctx.setLineDash([])
            ctx.beginPath()
            good.forEach((ok, j) => {
              if (!ok) return
              ctx.moveTo(sx[j], a[j]); ctx.lineTo(sx[j], b[j])
              for (const y of [a[j], b[j]]) { ctx.moveTo(sx[j] - q.capsize, y); ctx.lineTo(sx[j] + q.capsize, y) }
            })
            if (q.line_width > 0) ctx.stroke()
            return
          }
          ctx.globalAlpha = q.alpha * (i + 1) / pairs.length
          for (let j = 0; j < good.length;) {                       // a bin without rows divides the area, as it divides the line
            if (!good[j]) { j++; continue }
            let end = j
            while (end < good.length && good[end]) end++
            ctx.beginPath()
            for (let k = j; k < end; k++) ctx.lineTo(sx[k], b[k])
            for (let k = end - 1; k >= j; k--) ctx.lineTo(sx[k], a[k])
            ctx.closePath()
            ctx.fill()
            j = end
          }
        })
      }
      ctx.restore()
    }
    if (this.model.first && q.counted) this._counted()
  }

  // PHASE_5_6, the memory work: how exact counted quantiles are, the largest possible difference, rounded up to 2 digits
  private _counted(): void {
    const step = Math.max(0, ...(this.model.quantiles.profiles as any[]).map((p) => p.quantile_step ?? 0))
    this.model.counted_text = ""
    if (!(step > 0)) return
    const digits = 1 - Math.floor(Math.log10(step)), near = Number(step.toPrecision(2))
    const up = near >= step * (1 - 1e-12) ? near : Number((near + 10 ** -digits).toPrecision(2))
    this.model.counted_text = `counted, exact to ${up}`
    const {ctx} = this.layer, {bbox} = this.plot_view.frame
    ctx.save()
    ctx.font = `${8 * 4 / 3}px Helvetica, Arial, sans-serif`
    ctx.fillStyle = "gray"
    ctx.textAlign = "left"
    ctx.textBaseline = "bottom"
    ctx.fillText(this.model.counted_text, bbox.left + 4, bbox.bottom - 4)
    ctx.restore()
  }
}

export namespace QuantileCurves {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Annotation.Props & {
    quantiles: p.Property<any>
    curves: p.Property<any[]>
    first: p.Property<boolean>
  }
}

export interface QuantileCurves extends QuantileCurves.Attrs {}

export class QuantileCurves extends Annotation {
  properties: QuantileCurves.Props
  __view_type__: QuantileCurvesView
  counted_text = ""

  constructor(attrs?: Partial<QuantileCurves.Attrs>) {
    super(attrs)
  }

  // the smallest and the largest shown quantile, for the automatic range of Y; positive: only numbers above 0 (a logarithmic axis)
  extent(positive: boolean): [number, number] {
    const {quantiles: q, curves} = this
    let low = Infinity, high = -Infinity
    if (q.levels.length == 0) return [low, high]
    const {lines, pairs} = q.layout(), levels = [...lines, ...pairs.flat()]
    for (const {renderer, source, curve} of curves as Curve[]) {
      if (!renderer.visible) continue
      for (const level of levels) {
        const c = columnOf(q.profiles[curve], level)
        for (const v of c == null ? [] : source.get_column(c)) {
          if (!Number.isFinite(v) || (positive && v <= 0)) continue
          if (v < low) low = v
          if (v > high) high = v
        }
      }
    }
    return [low, high]
  }

  static __name__ = "QuantileCurves"

  static {
    this.prototype.default_view = QuantileCurvesView
    this.define<QuantileCurves.Props>(({Any, Array, Boolean}) => ({
      quantiles: [Any, null],
      curves: [Array(Any), []],
      first: [Boolean, false],
    }))
    this.override<QuantileCurves.Props>({level: "underlay"})
  }
}
