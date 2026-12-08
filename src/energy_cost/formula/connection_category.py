from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from typing import TYPE_CHECKING, Literal

from pandas.core.api import DataFrame as DataFrame
from pydantic import Field

from energy_cost.meter import Meter
from energy_cost.resolution import Resolution

from .base import FormulaBase

if TYPE_CHECKING:
    from .formula import Formula


class ConnectionCategoryFormula(FormulaBase):
    """A different formula per meter connection category."""

    kind: Literal["connection_category"] = "connection_category"
    """Selects this formula type."""
    by_connection_category: dict[str | Literal["default"], Formula] = Field(default_factory=dict)
    """Formula per connection category; `default` applies to categories without their own entry."""

    def apply(
        self,
        meter: Meter,
        start: datetime,
        end: datetime,
        output_resolution: Resolution,
        timezone: tzinfo = UTC,
        binning_anchor: datetime | None = None,
    ) -> DataFrame:
        formula = self.by_connection_category.get(meter.connection_category, self.by_connection_category.get("default"))
        if formula is None:
            raise ValueError(
                f"No formula configured for connection category {meter.connection_category} and no default formula provided."
            )

        return formula.apply(meter, start, end, output_resolution, timezone, binning_anchor)
