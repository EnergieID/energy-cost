from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from energy_cost.index import DataFrameIndex, Index


class DummyIndex(Index):
    def __init__(self):
        super().__init__(resolution=dt.timedelta(minutes=15))

    def _get_values(self, start: pd.Timestamp, end: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": pd.date_range(start=start, end=end, freq="15min", inclusive="left"),
                "value": 1.0,
            }
        )


def test_register_and_get_returns_same_instance() -> None:
    index = DummyIndex()

    Index.register("dummy", index)

    assert Index.get("dummy") is index


def test_get_raises_for_unknown_index() -> None:
    with pytest.raises(KeyError):
        Index.get("unknown")


def test_index_returns_nan_for_out_of_range_values() -> None:
    index = DataFrameIndex(
        pd.DataFrame(
            {"timestamp": pd.date_range("2020-01-01", periods=4, freq="15min"), "value": [1.0, 2.0, 3.0, 4.0]}
        ),
        resolution=dt.timedelta(minutes=15),
    )

    Index.register("dummy", index)

    df = index.get_values(
        start=dt.datetime(2020, 1, 1, 0, 30),
        end=dt.datetime(2020, 1, 1, 7, 0),
        resolution=dt.timedelta(minutes=15),
    )

    assert df["value"].tolist()[:2] == [3.0, 4.0]
    assert all(pd.isna(df["value"].tolist()[2:]))


def test_index_forwards_fill_values_if_requested() -> None:
    index = DataFrameIndex(
        pd.DataFrame(
            {"timestamp": pd.date_range("2020-01-01", periods=4, freq="15min"), "value": [1.0, 2.0, 3.0, 4.0]}
        ),
        resolution=dt.timedelta(minutes=15),
        forward_fill=True,
    )

    Index.register("dummy", index)

    df = index.get_values(
        start=dt.datetime(2020, 1, 1, 0, 30),
        end=dt.datetime(2020, 1, 1, 7, 0),
        resolution=dt.timedelta(minutes=15),
    )

    assert df["value"].tolist()[:2] == [3.0, 4.0]
    assert df["value"].tolist()[2:] == [4.0] * (len(df) - 2)


def test_index_returns_all_nan_if_no_data_in_range() -> None:
    index = DataFrameIndex(
        pd.DataFrame(
            {"timestamp": pd.date_range("2020-01-01", periods=4, freq="15min"), "value": [1.0, 2.0, 3.0, 4.0]}
        ),
        resolution=dt.timedelta(minutes=15),
    )

    Index.register("dummy", index)

    df = index.get_values(
        start=dt.datetime(2021, 1, 1, 1, 0),
        end=dt.datetime(2021, 1, 1, 2, 0),
        resolution=dt.timedelta(minutes=15),
    )

    assert all(pd.isna(df["value"].tolist()))


def test_index_still_forward_fills_if_no_data_in_range() -> None:
    index = DataFrameIndex(
        pd.DataFrame(
            {"timestamp": pd.date_range("2020-01-01", periods=4, freq="15min"), "value": [1.0, 2.0, 3.0, 4.0]}
        ),
        resolution=dt.timedelta(minutes=15),
        forward_fill=True,
    )

    Index.register("dummy", index)

    df = index.get_values(
        start=dt.datetime(2021, 1, 1, 1, 0),
        end=dt.datetime(2021, 1, 1, 2, 0),
        resolution=dt.timedelta(minutes=15),
    )

    assert all(value == 4.0 for value in df["value"].tolist())


@pytest.mark.parametrize("zone", ["Europe/Brussels", "Europe/Amsterdam", "America/New_York", "Asia/Tokyo"])
def test_index_forward_fills_from_before_the_look_back_window_in_a_timezone(zone: str) -> None:
    # The last value lies more than one native period before `start`, so the look-back
    # window is empty and the fallback search for an earlier value runs. In a zone whose
    # earliest offset is not UTC, that search must not fail on its lower bound.
    tz = ZoneInfo(zone)
    index = DataFrameIndex(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-08-01", periods=3, freq="MS", tz=tz),
                "value": [1.0, 2.0, 3.0],
            }
        ),
        resolution=dt.timedelta(days=1),
        forward_fill=True,
    )

    df = index.get_values(
        start=dt.datetime(2026, 12, 1, tzinfo=tz),
        end=dt.datetime(2026, 12, 3, tzinfo=tz),
        resolution=dt.timedelta(days=1),
        timezone=tz,
    )

    assert df["value"].tolist() == [3.0, 3.0]


class RecordingIndex(Index):
    """An index that records every probe range and yields a single old value."""

    def __init__(self, value_timestamp: str):
        super().__init__(resolution=dt.timedelta(minutes=15), forward_fill=True)
        self.value_timestamp = pd.Timestamp(value_timestamp, tz="UTC")
        self.probe_starts: list[pd.Timestamp] = []

    def _get_values(self, start: pd.Timestamp, end: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        self.probe_starts.append(start)
        if start <= self.value_timestamp:
            return pd.DataFrame({"timestamp": [self.value_timestamp], "value": [42.0]})
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[us, UTC]"), "value": pd.Series(dtype="float64")})


def test_forward_fill_search_expands_the_look_back_window_by_doubling() -> None:
    # The only value lies far before the requested range, so the fallback must keep
    # widening its probe window until it finds it. The windows must double in size
    # instead of reaching back to pd.Timestamp.min in one go.
    index = RecordingIndex("2020-01-01")

    df = index.get_values(
        start=dt.datetime(2021, 6, 1, tzinfo=dt.UTC),
        end=dt.datetime(2021, 6, 2, tzinfo=dt.UTC),
        resolution=dt.timedelta(minutes=15),
    )

    assert all(value == 42.0 for value in df["value"].tolist())

    # The first recorded range is the normal fetch; the probes after it start one native
    # period before that fetch window and every next probe doubles the distance.
    fetch_start = pd.Timestamp("2021-06-01", tz="UTC") - pd.Timedelta(minutes=15)
    distances = [(fetch_start - probe_start).total_seconds() for probe_start in index.probe_starts[1:]]
    assert distances[0] == 15 * 60
    assert all(b > a for a, b in zip(distances, distances[1:], strict=False))
    assert all(b == 2 * a for a, b in zip(distances, distances[1:], strict=False))
    # The search never reaches back before the bounded floor.
    assert all(probe_start >= fetch_start - pd.Timedelta(days=365 * 20) for probe_start in index.probe_starts[1:])


def test_forward_fill_gives_up_after_the_maximum_look_back() -> None:
    # A value older than the maximum look-back must not be found, and the search
    # must stop at the floor instead of probing ever wider windows.
    index = RecordingIndex("1990-01-01")

    df = index.get_values(
        start=dt.datetime(2021, 6, 1, tzinfo=dt.UTC),
        end=dt.datetime(2021, 6, 2, tzinfo=dt.UTC),
        resolution=dt.timedelta(minutes=15),
    )

    assert all(pd.isna(df["value"].tolist()))
    # The last probe reached exactly the maximum look-back floor, and the search
    # stopped there instead of probing ever wider windows.
    fetch_start = pd.Timestamp("2021-06-01", tz="UTC") - pd.Timedelta(minutes=15)
    assert fetch_start - index.probe_starts[-1] == pd.Timedelta(days=365 * 20)
    assert len(index.probe_starts) < 40


def test_index_get_values_return_in_timezone_of_input() -> None:
    index = DataFrameIndex(
        pd.DataFrame(
            {"timestamp": pd.date_range("2020-01-01", periods=4, freq="15min"), "value": [1.0, 2.0, 3.0, 4.0]}
        ),
        resolution=dt.timedelta(minutes=15),
    )

    df = index.get_values(
        start=dt.datetime(2020, 1, 1, 0, 30, tzinfo=dt.UTC),
        end=dt.datetime(2020, 1, 1, 7, 0, tzinfo=dt.UTC),
        resolution=dt.timedelta(minutes=15),
    )

    assert str(df["timestamp"].dt.tz) == "UTC"


def test_index_ger_values_return_in_timezone_of_the_request() -> None:
    class DumIndex(Index):
        def __init__(self):
            super().__init__(resolution=dt.timedelta(minutes=15))

        def _get_values(self, start: dt.datetime, end: dt.datetime, timezone: dt.tzinfo) -> pd.DataFrame:
            # explicitly use naive timestamps to test that they are localized to the timezone of the input timestamps
            start = dt.datetime(2020, 1, 1, 0, 30)
            end = dt.datetime(2020, 1, 1, 7, 0)
            return pd.DataFrame(
                {
                    "timestamp": pd.date_range(start=start, end=end, freq="15min", inclusive="left"),
                    "value": 1.0,
                }
            )

    z = ZoneInfo("Europe/Amsterdam")
    index = DumIndex()
    df = index.get_values(
        start=dt.datetime(2020, 1, 1, 0, 30, tzinfo=z),
        end=dt.datetime(2020, 1, 1, 7, 0, tzinfo=z),
        resolution=dt.timedelta(minutes=15),
        timezone=z,
    )

    assert str(df["timestamp"].dt.tz) == "Europe/Amsterdam"
