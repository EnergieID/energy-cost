import datetime as dt

import pandas as pd

from energy_cost.resolution import Resolution, align_datetime_to_tz, to_pandas_freq

from .index import Index


class FlatProfileIndex(Index):
    """A constant load profile: every interval in the requested range weighs equally.

    Combined with ``LoadProfileIndex`` this yields the plain (unweighted) arithmetic
    average of the data profile over each output period.
    """

    def get_values(
        self,
        start: dt.datetime,
        end: dt.datetime,
        resolution: Resolution,
        timezone: dt.tzinfo = dt.UTC,
    ) -> pd.DataFrame:
        # A flat profile has a value for every interval at any resolution, so the grid
        # is emitted directly instead of going through the fetch machinery of Index.
        # The range is built on a UTC grid and converted afterwards: a local-time grid
        # would repeat or skip wall-clock times around DST transitions, while the data
        # profile is UTC-based.
        start_utc = align_datetime_to_tz(start, timezone).astimezone(dt.UTC)
        end_utc = align_datetime_to_tz(end, timezone).astimezone(dt.UTC)
        timestamps = pd.date_range(
            start=start_utc,
            end=end_utc,
            freq=to_pandas_freq(resolution),
            inclusive="left",
        ).tz_convert(timezone)
        return pd.DataFrame({"timestamp": timestamps, "value": 1.0})

    def _get_values(self, start: pd.Timestamp, end: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        # Required by the Index base class, which routes all fetching through here.
        return self.get_values(start, end, self.resolution, timezone)
