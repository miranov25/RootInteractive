import {DataRange1d} from "models/ranges/data_range1d"
import * as p from "core/properties"

export namespace KeptDataRange1d {
  export type Attrs = p.AttrsOf<Props>
  export type Props = DataRange1d.Props & {
    counts: p.Property<boolean>
    from_zero: p.Property<boolean>
    keep: p.Property<boolean>
    also: p.Property<any[]>
  }
}

export interface KeptDataRange1d extends KeptDataRange1d.Attrs {}

export class KeptDataRange1d extends DataRange1d {
  declare properties: KeptDataRange1d.Props

  constructor(attrs?: Partial<KeptDataRange1d.Attrs>) {
    super(attrs)
  }

  static __name__ = "KeptDataRange1d"

  static {
    this.define<KeptDataRange1d.Props>(({Any, Array, Boolean}) => ({
      counts: [Boolean, false],
      from_zero: [Boolean, false],
      keep: [Boolean, true],
      also: [Array(Any), []],
    }))
  }

  // Several plots can share the range, and each of them reports its curves when it is painted. So the question is not what
  // the painted plot shows, but whether a curve of any plot has a point now.
  override update(...args: Parameters<DataRange1d["update"]>): void {
    if (this.keep && Number.isFinite(this.start) && Number.isFinite(this.end) && !this._has_points()) return
    super.update(...args)
  }

  override _compute_range(min: number, max: number): [number, number] {
    const log = this.scale_hint === "log"
    // PHASE_5_7: what is drawn and is no curve of Bokeh: the quantiles (QuantileCurves)
    for (const drawn of this.also) {
      const [low, high] = drawn.extent(log)
      if (low < min || !Number.isFinite(min)) min = Number.isFinite(low) ? low : min
      if (high > max || !Number.isFinite(max)) max = Number.isFinite(high) ? high : max
    }
    // nothing was drawn yet, for example in a tab that was never opened: an axis with numbers, because Bokeh does not paint
    // an axis without them, and a page with a formula on such an axis never says that it is ready
    if (!(Number.isFinite(min) && Number.isFinite(max)) && !(Number.isFinite(this.start) && Number.isFinite(this.end))) {
      return log ? [1, 10] : [0, 1]
    }
    const [start, end] = super._compute_range(min, max)
    return this.from_zero && min >= 0 && !log ? [0, end] : [start, end]
  }

  private _has_points(): boolean {
    for (const r of this.computed_renderers() as any[]) {
      if (this.only_visible && !r.visible) continue
      const field = r.glyph?.y?.field
      if (field == null) continue                          // the ends of the error bars go with their curve
      const values = r.data_source.get_column(field) ?? []
      // a bin of a histogram is a point if it has rows, also where their weights cancel and its height is 0; the outline of a
      // histogram has other points than bins, so its bins are asked
      const rows = !this.counts ? null : (r.data_source.type === "HistogramOutline" ? r.data_source.source : r.data_source).get_column("count")
      for (const v of rows ?? values) if (Number.isFinite(v) && !(this.counts && v === 0)) return true
    }
    return false
  }
}
