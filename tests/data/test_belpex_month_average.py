import datetime as dt
import zoneinfo
from collections.abc import Callable

import pandas as pd
import pytest
from isodate import Duration

from energy_cost.data.be.electricity.indexes import BelpexMonthAverage, BelpexMonthAverageIndex
from energy_cost.index import DataFrameIndex, Index

TIMEZONE = zoneinfo.ZoneInfo("Europe/Brussels")


def make_day_ahead_index(start: str, end: str, value_fn: Callable[[pd.Timestamp], float]) -> DataFrameIndex:
    timestamps = pd.date_range(start=start, end=end, freq="15min", tz="UTC", inclusive="left")
    values = [value_fn(ts) for ts in timestamps]
    return DataFrameIndex(pd.DataFrame({"timestamp": timestamps, "value": values}), resolution=dt.timedelta(minutes=15))


def fake_price(ts: pd.Timestamp) -> float:
    # Deterministic, hour-of-day shaped price so a partial month differs from a full one.
    return 50.0 + 40.0 * ((ts.hour * 60 + ts.minute) / (24 * 60))


def expected_month_mean(year: int, month: int) -> float:
    """The plain arithmetic mean over all quarter-hours of the calendar month."""
    start = pd.Timestamp(year, month, 1, tz=TIMEZONE).tz_convert("UTC")
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    end = pd.Timestamp(next_year, next_month, 1, tz=TIMEZONE).tz_convert("UTC")
    timestamps = pd.date_range(start=start, end=end, freq="15min", inclusive="left")
    return float(sum(fake_price(ts) for ts in timestamps) / len(timestamps))


def get_monthly(index: Index, start: tuple[int, int], end: tuple[int, int]) -> pd.DataFrame:
    return index.get_values(
        dt.datetime(start[0], start[1], 1, tzinfo=TIMEZONE),
        dt.datetime(end[0], end[1], 1, tzinfo=TIMEZONE),
        Duration(months=1),
        TIMEZONE,
    )


def test_month_average_is_the_arithmetic_mean_per_calendar_month() -> None:
    data = make_day_ahead_index("2025-12-30", "2026-04-02", fake_price)
    index = BelpexMonthAverageIndex(data)
    df = get_monthly(index, start=(2026, 1), end=(2026, 4))

    assert len(df) == 3
    for ts, value in zip(df["timestamp"], df["value"], strict=True):
        assert float(value) == pytest.approx(expected_month_mean(ts.year, ts.month), rel=1e-9)


def test_month_average_weights_every_quarter_hour_equally_across_dst() -> None:
    # March 2026 contains the DST switch; the mean must still run over all
    # quarter-hourly prices of the calendar month, not over wall-clock hours.
    data = make_day_ahead_index("2026-02-25", "2026-04-02", fake_price)
    index = BelpexMonthAverageIndex(data)
    df = get_monthly(index, start=(2026, 3), end=(2026, 4))

    assert len(df) == 1
    assert float(df["value"].iloc[0]) == pytest.approx(expected_month_mean(2026, 3), rel=1e-9)


def test_incomplete_month_is_forward_filled_from_last_complete_month() -> None:
    # Day-ahead data ends mid-March: March is incomplete and must not get a
    # preliminary value computed from the days already passed.
    data = make_day_ahead_index("2025-12-30", "2026-03-20T12:00", fake_price)
    index = BelpexMonthAverageIndex(data)
    df = get_monthly(index, start=(2026, 1), end=(2026, 4))

    assert len(df) == 3
    assert float(df["value"].iloc[0]) == pytest.approx(expected_month_mean(2026, 1), rel=1e-9)
    assert float(df["value"].iloc[1]) == pytest.approx(expected_month_mean(2026, 2), rel=1e-9)
    assert float(df["value"].iloc[2]) == pytest.approx(expected_month_mean(2026, 2), rel=1e-9)


def test_forward_fills_far_beyond_the_last_complete_month() -> None:
    data = make_day_ahead_index("2025-12-30", "2026-02-02", fake_price)
    index = BelpexMonthAverageIndex(data)
    df = get_monthly(index, start=(2026, 5), end=(2026, 7))

    assert len(df) == 2
    assert all(float(value) == pytest.approx(expected_month_mean(2026, 1), rel=1e-9) for value in df["value"])


def test_belpex_month_average_wrapper_uses_bring_your_own_day_ahead_index(tmp_path) -> None:
    data = make_day_ahead_index("2025-12-30", "2026-03-02", fake_price)
    index = BelpexMonthAverage(belpex15min=data, cache_dir=tmp_path)
    df = get_monthly(index, start=(2026, 1), end=(2026, 3))

    assert len(df) == 2
    for ts, value in zip(df["timestamp"], df["value"], strict=True):
        assert float(value) == pytest.approx(expected_month_mean(ts.year, ts.month), rel=1e-9)


def test_belpex_month_average_requires_data_source() -> None:
    with pytest.raises(ValueError, match="Either entsoe_api_key or belpex15min must be provided"):
        BelpexMonthAverage()


def test_belpex_month_average_can_be_registered(tmp_path) -> None:
    data = make_day_ahead_index("2025-12-30", "2026-02-02", fake_price)
    index = BelpexMonthAverage(belpex15min=data, cache_dir=tmp_path)

    Index.register("belpex_month_average", index)

    assert Index.get("belpex_month_average") is index
