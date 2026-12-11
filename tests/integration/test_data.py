"""
Smoke tests for the data module.

For every region, connection type, distributor and customer type, verify that a
Contract built from the real distributor + fees + taxes data can be evaluated
against a simple constant-consumption meter without crashing and returns a
non-empty DataFrame.

No exact output values are checked – these tests guard against import errors,
YAML-structure mismatches and formula evaluation failures.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import isodate
import pandas as pd
import pytest
from pydantic import BaseModel

from energy_cost.contract import Contract
from energy_cost.data import ConnectionType, CustomerType, RegionalData
from energy_cost.formula import ConnectionCategoryFormula
from energy_cost.meter import Meter, TimeseriesFrame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CET = dt.timezone(dt.timedelta(hours=1))

_START = dt.datetime(2025, 1, 1, tzinfo=CET)
_END = dt.datetime(2026, 7, 1, tzinfo=CET)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def consumption_meter_15min() -> Meter:
    """Constant-consumption meter at 4 kW (1 kWh / 15 min) for 1.5 years."""
    timestamps = pd.date_range(_START, _END, freq="15min", inclusive="left")
    data = pd.DataFrame({"timestamp": timestamps, "value": 0.001})
    return Meter(measurements=TimeseriesFrame(data))


# ---------------------------------------------------------------------------
# Test parametrisation
# ---------------------------------------------------------------------------

_CASES: list[tuple[str, ConnectionType, CustomerType, str]] = [
    (region, connection_type, customer_type, distributor_name)
    for (region, connection_type), regional_data in RegionalData.items()
    for distributor_name in regional_data.distributors
    for customer_type in regional_data.fees
]


@pytest.mark.parametrize(
    "region,connection_type,customer_type,distributor_name",
    [pytest.param(r, ct, cust, dist, id=f"{r}/{ct}/{cust}/{dist}") for r, ct, cust, dist in _CASES],
)
def test_contract_produces_valid_dataframe(
    region: str,
    connection_type: ConnectionType,
    customer_type: CustomerType,
    distributor_name: str,
    consumption_meter_15min: Meter,
) -> None:
    """Contract with fees + distributor + taxes returns a non-empty DataFrame."""
    meter = consumption_meter_15min
    if region == "nl":
        # NL distributor tariffs dispatch on the meter's connection category.
        nl_categories = {
            ConnectionType.ELECTRICITY: ">1x10A t/m 3x25A",
            ConnectionType.GAS: "G4/G6 (sjv 500-4000 m3)",
        }
        meter = Meter(
            measurements=consumption_meter_15min.measurements,
            connection_category=nl_categories[connection_type],
        )

    contract = Contract(
        region=region,
        connection_type=connection_type,
        customer_type=customer_type,
        distributor_key=distributor_name,
    )

    result = contract.apply(meter)

    assert isinstance(result, pd.DataFrame), "apply must return a DataFrame"
    assert not result.empty, "result DataFrame must not be empty"


def test_p7d_resolution_produces_no_nan_values() -> None:
    """Regression test: weekly (P7D) resolution must not produce NaN values.

    P1M capacity and P1Y periodic fees are bridged to P7D via their common divisor
    P1D: costs are first distributed from the coarse calendar period to daily bins,
    then daily bins are summed into weekly bins.
    """
    CET = dt.timezone(dt.timedelta(hours=1))
    start = dt.datetime(2025, 1, 1, tzinfo=CET)
    end = dt.datetime(2025, 2, 1, tzinfo=CET)

    # Generate quarter-hourly data covering the full month
    timestamps = pd.date_range(start=start, end=end, freq="15min", inclusive="left")
    meter = Meter(measurements=TimeseriesFrame(pd.DataFrame({"timestamp": timestamps, "value": 1.0})))

    contract = Contract(
        region="be_flanders",
        connection_type=ConnectionType.ELECTRICITY,
        customer_type=CustomerType.RESIDENTIAL,
        distributor_key="fluvius_antwerpen",
    )

    result = contract.apply(meter, start=start, end=end, output_resolution=isodate.parse_duration("P7D"))

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    # Five weekly buckets expected in January 2025
    assert len(result) == 5, f"Expected 5 weekly rows, got {len(result)}"
    # First four weeks: no nan, correctly distributed
    # last week: Nan values are expected for the last week, which only has 3 days of data (Jan 29-31)
    # so it is incomplete
    nan_rows = result[result.isna().any(axis=1)]
    assert len(nan_rows) == 1, f"Expected exactly 1 row with NaN values, got {len(nan_rows)}"
    assert nan_rows["timestamp"].iloc[0] == pd.Timestamp("2025-01-29T00:00:00+01:00"), (
        f"Expected NaN row to start on 2025-01-29, got {nan_rows['timestamp'].iloc[0]}"
    )


def test_regression_gas_gives_correct_fees_in_october() -> None:
    """Regression test: gas fees in BE Flanders should be correct in October."""
    contract = Contract(
        region="be_flanders", connection_type=ConnectionType.GAS, customer_type=CustomerType.RESIDENTIAL
    )

    meter = Meter(
        measurements=TimeseriesFrame(
            {
                "timestamp": pd.to_datetime(
                    [
                        "2025-05-01T00:00:00+02:00",
                        "2025-06-01T00:00:00+02:00",
                        "2025-07-01T00:00:00+02:00",
                        "2025-08-01T00:00:00+02:00",
                        "2025-09-01T00:00:00+02:00",
                        "2025-10-01T00:00:00+02:00",
                        "2025-11-01T00:00:00+01:00",
                        "2025-12-01T00:00:00+01:00",
                        "2026-01-01T00:00:00+01:00",
                        "2026-02-01T00:00:00+01:00",
                        "2026-03-01T00:00:00+01:00",
                        "2026-04-01T00:00:00+02:00",
                    ],
                    format="ISO8601",
                    utc=True,
                ),
                "value": 1,
            }
        )
    )

    result = contract.apply(meter, output_resolution=isodate.parse_duration("P1M"))
    assert isinstance(result, pd.DataFrame)
    assert not result.empty

    # for october, november and december 2025, the fees should be:
    # (fees, consumption, energy_contribution) = 0.9978
    # (fees, consumption, excise) = 8.23

    for month in ["2025-10", "2025-11", "2025-12"]:
        row = result[result["timestamp"].dt.strftime("%Y-%m") == month]
        assert not row.empty, f"No data for month {month}"
        assert row[("fees", "consumption", "energy_contribution")].iloc[0] == pytest.approx(0.9978)
        assert row[("fees", "consumption", "excise")].iloc[0] == pytest.approx(8.23)


# ---------------------------------------------------------------------------
# Regional declarations: energy unit and connection categories
# ---------------------------------------------------------------------------


_REGION_KEYS = sorted(key for key, _ in RegionalData.items())


@pytest.mark.parametrize(
    "region,connection_type",
    [pytest.param(r, ct, id=f"{r}/{ct}") for r, ct in _REGION_KEYS],
)
def test_every_region_declares_energy_unit(region: str, connection_type: ConnectionType) -> None:
    """Each region/carrier declares the unit meter values must be in."""
    regional = RegionalData.get((region, connection_type))

    assert regional.energy_unit is not None, f"{region}/{connection_type.value} must declare an energy_unit"
    assert isinstance(regional.energy_unit, str) and regional.energy_unit


def _iter_models(value: object) -> Iterator[BaseModel]:
    if isinstance(value, BaseModel):
        yield value
        for field_value in value.__dict__.values():
            yield from _iter_models(field_value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_models(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_models(item)


@pytest.mark.parametrize(
    "region,connection_type",
    [pytest.param(r, ct, id=f"{r}/{ct}") for r, ct in _REGION_KEYS],
)
def test_connection_categories_used_in_data_are_declared(region: str, connection_type: ConnectionType) -> None:
    """Every category dispatched on in the region's data must be in the declared set."""
    regional = RegionalData.get((region, connection_type))

    used: set[str] = set()
    for tariff in [*regional.fees.values(), *regional.distributors.values()]:
        for model in _iter_models(tariff):
            if isinstance(model, ConnectionCategoryFormula):
                used |= set(model.by_connection_category) - {"default"}

    declared = regional.connection_categories or set()
    assert used <= declared, f"{region}/{connection_type.value}: categories used {sorted(used)} not all declared"


def test_nl_declared_categories_match_dispatched_categories() -> None:
    """Every NL category dispatched on by some distributor is declared, and vice versa."""
    for connection_type in (ConnectionType.ELECTRICITY, ConnectionType.GAS):
        regional = RegionalData.get(("nl", connection_type))
        declared = regional.connection_categories or set()

        dispatched: set[str] = set()
        for tariff in regional.distributors.values():
            for model in _iter_models(tariff):
                if isinstance(model, ConnectionCategoryFormula):
                    dispatched |= set(model.by_connection_category) - {"default"}

        assert dispatched == declared, (
            f"nl/{connection_type.value}: dispatched {sorted(dispatched)} != declared {sorted(declared)}"
        )


@pytest.mark.parametrize(
    "connection_type,category",
    [
        pytest.param(ConnectionType.ELECTRICITY, cat, id=f"elec/{cat}")
        for cat in [
            "1x6A geschakeld",
            "t/m 1x10A",
            ">1x10A t/m 3x25A",
            "3x35A",
            "3x40A",
            "3x50A",
            "3x63A",
            "3x80A",
        ]
    ]
    + [
        pytest.param(ConnectionType.GAS, cat, id=f"gas/{cat}")
        for cat in [
            "G4/G6 (sjv < 500 m3)",
            "G4/G6 (sjv 500-4000 m3)",
            "G4/G6 (sjv > 4000 m3)",
            "G10",
            "G16",
            "G25",
            "G25 met EVHI",
        ]
    ],
)
def test_nl_every_category_evaluates(connection_type: ConnectionType, category: str) -> None:
    """Each declared NL category produces a valid bill for every distributor that offers it."""
    regional = RegionalData.get(("nl", connection_type))

    timestamps = pd.date_range(_START, _END, freq="15min", inclusive="left")
    meter = Meter(
        measurements=TimeseriesFrame(pd.DataFrame({"timestamp": timestamps, "value": 0.001})),
        connection_category=category,
    )

    for distributor_name, tariff in regional.distributors.items():
        formulas = [model for model in _iter_models(tariff) if isinstance(model, ConnectionCategoryFormula)]
        if formulas and all(category not in formula.by_connection_category for formula in formulas):
            continue  # distributor does not offer this category

        contract = Contract(
            distributor=tariff,
            fees=regional.fees[CustomerType.RESIDENTIAL],
            taxes=regional.taxes,
            timezone=regional.timezone,
        )
        result = contract.apply(meter, start=_START, end=_END)
        assert isinstance(result, pd.DataFrame) and not result.empty
        distributor_cols = [c for c in result.columns if isinstance(c, tuple) and c[0] == "distributor"]
        assert result[distributor_cols].notna().all().all(), (
            f"nl/{connection_type.value}/{distributor_name}/{category}: NaN in result"
        )
