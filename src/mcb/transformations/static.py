from __future__ import annotations

from dataclasses import dataclass, field

from .base import (Transformation, TransformContext, _entities_to_pick, _remove_values,
                   _require_columns)


@dataclass
class RemovePerEntity(Transformation):
    columns: list[str] = field(default_factory=list)
    percentage_of_entities: float = 0.15

    kind = "RemovePerEntity"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, self.columns)
        out = df.copy()
        targets = _entities_to_pick(rng, out[ctx.entity_col].unique(),
                                    self.percentage_of_entities)
        mask = out[ctx.entity_col].isin(targets).to_numpy()
        return out, _remove_values(out, self.columns, mask, "was_removed")
