from typing import Annotated, cast

from pydantic import Discriminator, Tag

from .connection_category import ConnectionCategoryFormula
from .index import IndexFormula
from .metertype import MeterTypeFormula
from .minmax import MaximumFormula, MinimumFormula
from .periodic import PeriodicFormula, UnitPeriodicFormula
from .scheduled import ScheduledFormulas
from .tiered import TieredFormula


def _formula_discriminator(v: object) -> str | None:
    """Return the ``kind`` tag used for union routing.

    Explicit ``kind`` fields take priority; otherwise heuristics based on the
    presence of characteristic keys are used (for YAML that omits ``kind``).
    Model instances are routed via their ``.kind`` attribute.
    """
    if isinstance(v, dict):
        d = cast(dict[str, object], v)
        if "kind" in d:
            return str(d["kind"])
        if "bands" in d:
            return "tiered"
        if "minimum" in d:
            return "minimum"
        if "maximum" in d:
            return "maximum"
        if "by_meter_type" in d:
            return "meter_type"
        if "by_connection_category" in d:
            return "connection_category"
        if "period" in d:
            return "periodic"
        if "schedule" in d:
            return "scheduled"
        if "constant_cost" in d or "variable_costs" in d:
            return "index"
        return None
    return getattr(v, "kind", None)


# Discriminated union of all concrete formula types.
# A callable Discriminator handles both explicit ``kind`` fields and
# heuristic routing for YAML that omits ``kind``.
Formula = Annotated[
    Annotated[IndexFormula, Tag("index")]
    | Annotated[PeriodicFormula, Tag("periodic")]
    | Annotated[UnitPeriodicFormula, Tag("unit_periodic")]
    | Annotated[ScheduledFormulas, Tag("scheduled")]
    | Annotated[TieredFormula, Tag("tiered")]
    | Annotated[MinimumFormula, Tag("minimum")]
    | Annotated[MaximumFormula, Tag("maximum")]
    | Annotated[MeterTypeFormula, Tag("meter_type")]
    | Annotated[ConnectionCategoryFormula, Tag("connection_category")],
    Discriminator(_formula_discriminator),
]
