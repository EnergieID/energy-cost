import datetime as dt
from typing import cast

import pandas as pd

from energy_cost.resolution import Resolution, align_datetime_to_tz, is_divisor, to_pandas_freq

from .index import Index


class FlatProfileIndex(Index):
    """A constant load profile: every interval in the requested range weighs equally.

    Combined with ``LoadProfileIndex`` this yields the plain (unweighted) arithmetic
    average of the data profile over each output period.
    """

    def __init__(self, resolution: dt.timedelta = dt.timedelta(minutes=15)) -> None:
        super().__init__(resolution)

    def get_values(
        self,
        start: dt.datetime,
        end: dt.datetime,
        resolution: Resolution,
        timezone: dt.tzinfo = dt.UTC,
    ) -> pd.DataFrame:
        # A flat profile has a value for every interval, ever, so it never needs the
        # generic fetch/forward-fill machinery: the constant profile is emitted directly.
        if not is_divisor(self.resolution, resolution):
            raise ValueError(
                f"Requested resolution {resolution!r} is not a whole divisor "
                f"of the index resolution {self.resolution!r}."
            )
        start_ts = cast(pd.Timestamp, pd.Timestamp(align_datetime_to_tz(start, timezone)))
        end_ts = cast(pd.Timestamp, pd.Timestamp(align_datetime_to_tz(end, timezone)))
        return self._flat_frame(start_ts, end_ts, timezone)

    def _get_values(self, start: pd.Timestamp, end: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        return self._flat_frame(start, end, timezone)

    def _flat_frame(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        # Build the range on a UTC grid and convert afterwards: a local-time grid would
        # repeat or skip wall-clock times around DST transitions, while the data profile
        # is UTC-based.
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(dt.UTC)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize(dt.UTC)
        timestamps = pd.date_range(
            start=start_ts.tz_convert("UTC"),
            end=end_ts.tz_convert("UTC"),
            freq=to_pandas_freq(self.resolution),
            inclusive="left",
        ).tz_convert(timezone)
        return pd.DataFrame({"timestamp": timestamps, "value": 1.0})
