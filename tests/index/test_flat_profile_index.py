import datetime as dt
from typing import cast

import pandas as pd

from energy_cost.index import FlatProfileIndex


def test_flat_profile_index_returns_a_constant_value_for_every_interval() -> None:
    index = FlatProfileIndex(resolution=dt.timedelta(minutes=15))

    df = index.get_values(
        start=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        end=dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
        resolution=dt.timedelta(minutes=15),
    )

    assert len(df) == 96
    assert all(value == 1.0 for value in df["value"])


def test_flat_profile_index_emits_any_requested_resolution() -> None:
    # A flat profile has no native resolution: the same constant value exists at
    # every instant, so a coarser request than the index resolution is fine.
    index = FlatProfileIndex(resolution=dt.timedelta(minutes=15))

    df = index.get_values(
        start=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        end=dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
        resolution=dt.timedelta(hours=1),
    )

    assert len(df) == 24
    assert all(value == 1.0 for value in df["value"])


def test_flat_profile_index_localizes_naive_timestamps_to_utc() -> None:
    index = FlatProfileIndex(resolution=dt.timedelta(minutes=15))

    start = cast(pd.Timestamp, pd.Timestamp("2026-01-01T00:00"))
    end = cast(pd.Timestamp, pd.Timestamp("2026-01-01T01:00"))
    df = index._get_values(start, end, dt.UTC)

    assert str(df["timestamp"].dt.tz) == "UTC"
    assert len(df) == 4
    assert all(value == 1.0 for value in df["value"])
