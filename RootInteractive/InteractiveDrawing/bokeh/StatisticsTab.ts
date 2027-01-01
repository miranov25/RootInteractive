import {Div} from "models/widgets/div"
import * as p from "core/properties"
import {StyleTabView, StyleTab} from "./StyleTab"

// PHASE_5_7: the control tab "Statistics": some settings of the figures, held and drawn by the model StyleTab (StatisticsTab.py)
export class StatisticsTabView extends StyleTabView {
  override get tab(): StyleTab { return (this.model as any).style_tab }
  override get subtabs(): {[title: string]: string[]} { return (this.model as any).subtabs }
  override get names(): string[] { return [...new Set(Object.values(this.subtabs).flat())] }
}

export namespace StatisticsTab {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Div.Props & {
    style_tab: p.Property<any>
    subtabs: p.Property<any>
  }
}

export interface StatisticsTab extends StatisticsTab.Attrs {}

export class StatisticsTab extends Div {
  properties: StatisticsTab.Props

  constructor(attrs?: Partial<StatisticsTab.Attrs>) {
    super(attrs)
  }

  static __name__ = "StatisticsTab"

  static {
    this.prototype.default_view = StatisticsTabView as any
    this.define<StatisticsTab.Props>(({Any}) => ({
      style_tab: [Any, null],
      subtabs: [Any, {}],
    }))
  }
}
