import datetime as dt
from abc import ABC, abstractmethod
from typing import cast

import pandas as pd

from ..catalog import Catalog
from ..registry import RegistryMixin
from ..resolution import (
    Resolution,
    align_datetime_to_tz,
    align_timestamps_to_tz,
    is_divisor,
    to_pandas_freq,
    to_pandas_offset,
)

# How far back the forward-fill fallback is willing to search for the most recent
# value before the requested range.
_MAX_LOOKBACK = pd.Timedelta(days=365 * 20)


class Index(RegistryMixin[str, "Index"], ABC):
    """An index used for calculating energy costs (€/MWh)."""

    @classmethod
    def _registry(cls) -> dict[str, "Index"]:
        return Catalog.current().indexes

    def __init__(self, resolution: Resolution, forward_fill: bool = False) -> None:
        self.resolution = resolution
        self.forward_fill = forward_fill

    def get_values(
        self,
        start: dt.datetime,
        end: dt.datetime,
        resolution: Resolution,
        timezone: dt.tzinfo = dt.UTC,
    ) -> pd.DataFrame:
        if not is_divisor(self.resolution, resolution):
            raise ValueError(
                f"Requested resolution {resolution!r} is not a whole divisor "
                f"of the index resolution {self.resolution!r}."
            )

        start_ts = cast(pd.Timestamp, pd.Timestamp(align_datetime_to_tz(start, timezone)))
        end_ts = cast(pd.Timestamp, pd.Timestamp(align_datetime_to_tz(end, timezone)))

        requested_freq = to_pandas_freq(resolution)
        native_resolution_offset = to_pandas_offset(self.resolution)

        target_index = pd.date_range(start=start_ts, end=end_ts, freq=requested_freq, inclusive="left")

        # When forward-filling, we may need the last known value that lies
        # *before* `start`, so we widen the look-back window by one native resolution period.
        fetch_start = start_ts - native_resolution_offset
        raw = self._get_values(fetch_start, end_ts, timezone)

        if self.forward_fill and raw.empty:
            # No data in the look-back window; find the most recent value before start_ts.
            # Rather than fetching everything since pd.Timestamp.min, double the look-back
            # window until a value turns up, capped at _MAX_LOOKBACK. Only the latest value
            # of the first non-empty window is used: all later windows were empty.
            # The lower bound is one day after pd.Timestamp.min: localizing pd.Timestamp.min
            # itself in a zone ahead of UTC puts it before the earliest representable moment.
            # No UTC offset reaches a day, so this is representable in every zone.
            earliest = cast(pd.Timestamp, pd.Timestamp.min + pd.Timedelta(days=1)).tz_localize(timezone)
            search_floor = earliest if fetch_start <= earliest + _MAX_LOOKBACK else fetch_start - _MAX_LOOKBACK
            look_back = native_resolution_offset
            while True:
                # Clamp before subtracting: once the window would reach the floor, probe
                # the floor directly so the arithmetic stays representable.
                probe_start = cast(
                    pd.Timestamp,
                    search_floor if fetch_start <= search_floor + look_back else fetch_start - look_back,
                )
                fallback = self._get_values(probe_start, fetch_start, timezone)
                if not fallback.empty:
                    raw = fallback.tail(1).copy()
                    break
                if probe_start <= search_floor:
                    break
                look_back = look_back * 2

        if not raw.empty and not self.forward_fill:
            # explicitly add a timestamp one native resolution after the last raw timestamp with value `nan`
            # This way, they are not forward-filled with the last known value, but correctly marked as out-of-range.
            last_raw_ts = raw["timestamp"].max()
            last_period_end = last_raw_ts + native_resolution_offset
            raw = pd.concat(
                [raw, pd.DataFrame({"timestamp": [last_period_end], "value": [float("nan")]})], ignore_index=True
            )

        # Convert raw timestamps to the target timezone for correct merging
        raw = align_timestamps_to_tz(raw, timezone)

        merged = pd.merge_asof(
            left=pd.DataFrame({"timestamp": target_index}),
            right=raw,
            on="timestamp",
            direction="backward",
        )

        return merged

    @abstractmethod
    def _get_values(self, start: pd.Timestamp, end: pd.Timestamp, timezone: dt.tzinfo) -> pd.DataFrame:
        """Return raw index values for the given range.

        Must return a ``pd.DataFrame`` with:
        - a ``"timestamp"`` column (``pd.Timestamp``, UTC-aware or naive,
          consistent with the inputs) marking the *start* of each period,
        - a ``"value"`` column (float) with the index value for that period in €/MWh.
        """
