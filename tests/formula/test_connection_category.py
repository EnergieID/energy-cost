from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from energy_cost.formula import IndexFormula
from energy_cost.formula.connection_category import ConnectionCategoryFormula
from energy_cost.meter import Meter, TimeseriesFrame


def _meter(value: float = 1.0, connection_category: str | None = None) -> Meter:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=2, freq="15min", tz=dt.UTC),
            "value": [value, value],
        }
    )
    return Meter(measurements=TimeseriesFrame(data), connection_category=connection_category)


def test_connection_category_formula_routes_to_matching_formula() -> None:
    formula = ConnectionCategoryFormula(
        by_connection_category={
            "1x25A": IndexFormula(constant_cost=10.0),
            "3x25A": IndexFormula(constant_cost=5.0),
        }
    )
    meter = _meter(value=2.0, connection_category="1x25A")

    out = formula.apply(
        meter, meter.measurements.start, meter.measurements.end, output_resolution=dt.timedelta(minutes=15)
    )

    assert out["value"].tolist() == pytest.approx([20.0, 20.0])


def test_connection_category_formula_falls_back_to_default_when_no_match() -> None:
    formula = ConnectionCategoryFormula(
        by_connection_category={
            "1x25A": IndexFormula(constant_cost=10.0),
            "default": IndexFormula(constant_cost=3.0),
        }
    )
    meter = _meter(value=2.0, connection_category="3x25A")

    out = formula.apply(
        meter, meter.measurements.start, meter.measurements.end, output_resolution=dt.timedelta(minutes=15)
    )

    assert out["value"].tolist() == pytest.approx([6.0, 6.0])


def test_connection_category_formula_raises_when_no_match_and_no_default() -> None:
    formula = ConnectionCategoryFormula(
        by_connection_category={
            "1x25A": IndexFormula(constant_cost=10.0),
        }
    )
    meter = _meter(value=1.0, connection_category="3x25A")

    with pytest.raises(ValueError, match="No formula configured for connection category"):
        formula.apply(
            meter, meter.measurements.start, meter.measurements.end, output_resolution=dt.timedelta(minutes=15)
        )


def test_connection_category_formula_parses_from_dict_without_kind() -> None:
    formula = ConnectionCategoryFormula.model_validate({"by_connection_category": {"default": {"constant_cost": 2.0}}})

    meter = _meter(value=3.0, connection_category="3x25A")
    out = formula.apply(
        meter, meter.measurements.start, meter.measurements.end, output_resolution=dt.timedelta(minutes=15)
    )

    assert out["value"].tolist() == pytest.approx([6.0, 6.0])
