import {DataRange1d} from "models/ranges/data_range1d"
import * as p from "core/properties"

export namespace KeptDataRange1d {
  export type Attrs = p.AttrsOf<Props>
  export type Props = DataRange1d.Props
}

export interface KeptDataRange1d extends KeptDataRange1d.Attrs {}

export class KeptDataRange1d extends DataRange1d {
  declare properties: KeptDataRange1d.Props

  constructor(attrs?: Partial<KeptDataRange1d.Attrs>) {
    super(attrs)
  }

  static __name__ = "KeptDataRange1d"

  // Several plots can share the range, and each of them reports its curves when it is painted. So the question is not what
  // the painted plot shows, but whether a curve of any plot has a point now.
  override update(...args: Parameters<DataRange1d["update"]>): void {
    if (Number.isFinite(this.start) && Number.isFinite(this.end) && !this._has_points()) return
    super.update(...args)
  }

  private _has_points(): boolean {
    for (const r of this.computed_renderers() as any[]) {
      if (this.only_visible && !r.visible) continue
      const field = r.glyph?.y?.field
      if (field == null) continue                          // the ends of the error bars go with their curve
      for (const v of r.data_source.get_column(field) ?? []) if (Number.isFinite(v)) return true
    }
    return false
  }
}
