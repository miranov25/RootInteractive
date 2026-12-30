import {TeeHead, TeeHeadView} from "models/annotations/arrow_head"
import * as p from "core/properties"
import {Context2d} from "core/util/canvas"

// PHASE_5_6 delivery 2 v0.2: the cap of an error bar at a marker, left out where the bar ends inside the marker
export class MarkerTeeHeadView extends TeeHeadView {
  model: MarkerTeeHead

  render(ctx: Context2d, i: number): void {
    // the ends of bar i on the screen, as the Whisker calculated them; the marker is in the middle
    const bars = this.parent as any
    const length = Math.abs(bars._upper_sy[i] - bars._lower_sy[i])
    if (length > this.model.marker_size) super.render(ctx, i)
  }
}

export namespace MarkerTeeHead {
  export type Attrs = p.AttrsOf<Props>
  export type Props = TeeHead.Props & {
    marker_size: p.Property<number>
  }
}

export interface MarkerTeeHead extends MarkerTeeHead.Attrs {}

export class MarkerTeeHead extends TeeHead {
  properties: MarkerTeeHead.Props
  __view_type__: MarkerTeeHeadView

  constructor(attrs?: Partial<MarkerTeeHead.Attrs>) {
    super(attrs)
  }

  static __name__ = "MarkerTeeHead"

  static {
    this.prototype.default_view = MarkerTeeHeadView
    this.define<MarkerTeeHead.Props>(({Number}) => ({
      marker_size: [Number, 0],
    }))
  }
}
