import {LinearColorMapper} from "models/mappers/linear_color_mapper"
import * as p from "core/properties"

export namespace RowsColorMapper {
  export type Attrs = p.AttrsOf<Props>
  export type Props = LinearColorMapper.Props
}

export interface RowsColorMapper extends RowsColorMapper.Attrs {}

export class RowsColorMapper extends LinearColorMapper {
  declare properties: RowsColorMapper.Props

  constructor(attrs?: Partial<RowsColorMapper.Attrs>) {
    super(attrs)
  }

  static __name__ = "RowsColorMapper"

  // When a table changes, Bokeh colours the points before it renews its list of the visible ones. So it takes the rows of the
  // last drawing; if the table has no row any more, that is an error, and the listeners after it do not hear of the change.
  protected override *_collect(domain: any): any {
    yield* (super._collect as any)(domain.filter(([renderer]: [any]) => renderer.data_source.get_length() !== 0))
  }
}
