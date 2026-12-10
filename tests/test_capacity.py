from __future__ import annotations

import datetime as dt

import isodate
import pandas as pd
import pytest

from energy_cost.capacity import CapacityRule
from energy_cost.meter import Meter, TimeseriesFrame


def _measurements_meter(values: list[float], freq: str = "15min") -> Meter:
    timestamps = pd.date_range("2025-01-01", periods=len(values), freq=freq, tz=dt.UTC)
    return Meter(measurements=TimeseriesFrame(pd.DataFrame({"timestamp": timestamps, "value": values})))


def test_capacity_rule_uses_existing_capacity_data() -> None:
    """When the meter already has capacity data, it is used directly (line 24: capacity branch)."""
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT15M"),
        billing_period=isodate.parse_duration("P1M"),
    )
    # Build a meter that already has capacity set (two monthly rows).
    cap_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01", "2025-02-01"], utc=True),
            "value": [3.0, 5.0],
        }
    )
    measurements_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="15min", tz=dt.UTC),
            "value": [1.0] * 4,
        }
    )
    meter = Meter(
        measurements=TimeseriesFrame(measurements_df),
        capacity=TimeseriesFrame(cap_df, resolution=isodate.parse_duration("P1M")),
    )

    result = cap_rule.apply(meter)

    # Capacity already monthly → billing_period (P1M) resampling gives max per month.
    assert result.capacity is not None
    assert result.capacity["value"].tolist() == pytest.approx([3.0, 5.0])


def test_capacity_rule_raises_when_measurements_resolution_not_divisor_of_measurement_period() -> None:
    """Power data resolution must evenly divide measurement_period (line 34)."""
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT10M"),
        billing_period=isodate.parse_duration("P1M"),
    )
    meter = _measurements_meter([1.0, 2.0, 3.0, 4.0], freq="15min")  # 15-min data

    with pytest.raises(ValueError, match="divisor of measurement period"):
        cap_rule.apply(meter)


def test_capacity_rule_raises_when_capacity_resolution_not_divisor_of_billing_period() -> None:
    """Capacity data resolution must evenly divide billing_period (line 43)."""
    cap_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="30min", tz=dt.UTC),
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    measurements_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="30min", tz=dt.UTC),
            "value": [1.0] * 4,
        }
    )
    cap_rule2 = CapacityRule(
        measurement_period=isodate.parse_duration("PT20M"),
        billing_period=isodate.parse_duration("PT40M"),  # 40 min; 30 min is not a divisor
    )
    meter = Meter(
        measurements=TimeseriesFrame(measurements_df),
        capacity=TimeseriesFrame(cap_df, resolution=isodate.parse_duration("PT30M")),
    )

    with pytest.raises(ValueError, match="divisor of billing period"):
        cap_rule2.apply(meter)


def _capacity_meter(cap_values: list[float]) -> Meter:
    cap_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([f"2025-0{month}-01" for month in range(1, len(cap_values) + 1)], utc=True),
            "value": cap_values,
        }
    )
    measurements_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="15min", tz=dt.UTC),
            "value": [1.0] * 4,
        }
    )
    return Meter(
        measurements=TimeseriesFrame(measurements_df),
        capacity=TimeseriesFrame(cap_df, resolution=isodate.parse_duration("P1M")),
    )


def test_capacity_rule_applies_minimum_before_averaging() -> None:
    """Each billing-period peak counts as at least `minimum` before the rolling average (VREG 2.5 kW)."""
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT15M"),
        billing_period=isodate.parse_duration("P1M"),
        window_periods=2,
        minimum=0.0025,
    )

    result = cap_rule.apply(_capacity_meter([0.001, 0.005, 0.010]))  # 1, 5, 10 kW

    # Floored to 2.5 kW first, then averaged over a window of 2.
    assert result.capacity is not None
    assert result.capacity["value"].tolist() == pytest.approx([0.0025, 0.00375, 0.0075])


def test_capacity_rule_minimum_defaults_to_no_flooring() -> None:
    """Without a minimum, peaks are averaged as measured."""
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT15M"),
        billing_period=isodate.parse_duration("P1M"),
        window_periods=2,
    )

    result = cap_rule.apply(_capacity_meter([0.001, 0.005, 0.010]))

    assert result.capacity is not None
    assert result.capacity["value"].tolist() == pytest.approx([0.001, 0.003, 0.0075])


def test_capacity_rule_applies_minimum_to_peaks_from_measurements() -> None:
    """The minimum also applies when peaks are computed from measurements."""
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT15M"),
        billing_period=isodate.parse_duration("P1M"),
        window_periods=12,
        minimum=0.0025,
    )
    # One month of constant 1 kW (0.00025 MWh per 15 minutes).
    meter = _measurements_meter([0.00025] * 96)

    result = cap_rule.apply(meter)

    # Monthly peak of 1 kW counts as 2.5 kW.
    assert result.capacity is not None
    assert result.capacity["value"].tolist() == pytest.approx([0.0025])


def test_capacity_rule_minimum_keeps_missing_months_nan() -> None:
    """A billing period without data stays NaN and is skipped by the rolling average."""
    cap_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01", "2025-03-01"], utc=True),  # February missing
            "value": [0.001, 0.005],
        }
    )
    measurements_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4, freq="15min", tz=dt.UTC),
            "value": [1.0] * 4,
        }
    )
    cap_rule = CapacityRule(
        measurement_period=isodate.parse_duration("PT15M"),
        billing_period=isodate.parse_duration("P1M"),
        window_periods=2,
        minimum=0.0025,
    )
    meter = Meter(
        measurements=TimeseriesFrame(measurements_df),
        capacity=TimeseriesFrame(cap_df, resolution=isodate.parse_duration("P1M")),
    )

    result = cap_rule.apply(meter)

    # February has no peak: it is floored to nothing and the average uses the available peaks.
    assert result.capacity is not None
    assert result.capacity["value"].tolist() == pytest.approx([0.0025, 0.0025, 0.005])
