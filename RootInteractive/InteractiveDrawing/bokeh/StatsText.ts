// PHASE_5_4 stage 3 (proposal v0.4, 8.3; Claude10.RI 2026-12-18): a line of numbers on a control's title row or a
// table line - Bokeh's Div, whose text is written in place when only the text changes (no new drawing of the
// element, its style sheets or the page's layout), so that numbers refreshed after every action cost little.
import {Div, DivView} from "models/widgets/div"
import type * as p from "core/properties"

export class StatsTextView extends DivView {
  model: StatsText
  private _drawn_key?: string

  // what a full drawing depends on, apart from the text
  private _key_of_model(): string {
    const m = this.model
    return JSON.stringify([m.css_classes, m.visible, m.width, m.height, m.render_as_text,
                           m.stylesheets.map((x: any) => typeof x === "string" ? x : x.id)])
  }

  override rerender(): void {
    const key = this._key_of_model()
    if (key === this._drawn_key && this.markup_el != null && this.markup_el.isConnected) {
      if (this.markup_el.textContent !== this.model.text) this.markup_el.textContent = this.model.text
      return
    }
    this._drawn_key = key
    super.rerender()
  }

  override render(): void {
    this._drawn_key = this._key_of_model()
    super.render()
  }
}

export namespace StatsText {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props
}

export interface StatsText extends StatsText.Attrs {}

export class StatsText extends Div {
  properties: StatsText.Props
  __view_type__: StatsTextView

  constructor(attrs?: Partial<StatsText.Attrs>) {
    super(attrs)
  }

  static __name__ = "StatsText"

  static {
    this.prototype.default_view = StatsTextView
  }
}
