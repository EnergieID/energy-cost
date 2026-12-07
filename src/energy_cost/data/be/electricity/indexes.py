import datetime as dt
import zoneinfo
from pathlib import Path

import pandas as pd
from isodate import Duration

from energy_cost.index import CachedIndex, EntsoeDayAheadIndex, FlatProfileIndex, Index, LoadProfileIndex

from ..synergrid_load_profile_index import SynergridLoadProfileIndex

OVERWRITES = [
    ("RLP0N", "flanders", 2025, 3, 1, 94.61),
]


class BelpexLoadProfile(LoadProfileIndex):
    def __init__(
        self, profile: str, region: str, entsoe_api_key: str | None = None, belpex15min: Index | None = None
    ) -> None:
        self.region = region.upper()
        self.profile = profile.lower()
        load_profile_index = SynergridLoadProfileIndex(profile=self.profile, region=self.region)
        if belpex15min is not None:
            data_profile_index = belpex15min
        elif entsoe_api_key is not None:
            data_profile_index = CachedIndex(
                EntsoeDayAheadIndex("BE", entsoe_api_key, resolution=dt.timedelta(minutes=15)), file_name="belpex15min"
            )
        else:
            raise ValueError("Either entsoe_api_key or belpex15min must be provided.")
        super().__init__(load_profile_index, data_profile_index, resolution=Duration(months=1))

    def _get_values(self, start: dt.datetime, end: dt.datetime, timezone: dt.tzinfo) -> pd.DataFrame:
        result = super()._get_values(start, end, timezone)

        for profile, region, year, month, day, expected in OVERWRITES:
            if profile == self.profile and region == self.region:
                result.loc[
                    (result["timestamp"].dt.year == year)
                    & (result["timestamp"].dt.month == month)
                    & (result["timestamp"].dt.day == day),
                    "value",
                ] = expected

        return result


class BelpexRLP0N(CachedIndex):
    def __init__(
        self, region: str = "belgium", entsoe_api_key: str | None = None, belpex15min: Index | None = None
    ) -> None:
        index = BelpexLoadProfile("RLP0N", region, entsoe_api_key, belpex15min)
        super().__init__(
            index,
            f"belpex_rlp0n_{region.lower()}",
            old_threshold=dt.timedelta(days=32),
            cache_timezone=zoneinfo.ZoneInfo("Europe/Brussels"),
        )


class BelpexSPP(CachedIndex):
    def __init__(
        self, region: str = "belgium", entsoe_api_key: str | None = None, belpex15min: Index | None = None
    ) -> None:
        index = BelpexLoadProfile("SPP", region, entsoe_api_key, belpex15min)
        super().__init__(
            index,
            f"belpex_spp_{region.lower()}",
            old_threshold=dt.timedelta(days=32),
            cache_timezone=zoneinfo.ZoneInfo("Europe/Brussels"),
        )


class BelpexMonthAverageIndex(LoadProfileIndex):
    """The unweighted monthly average of the day-ahead prices.

    Per calendar month, the arithmetic mean of all quarter-hourly day-ahead prices.
    Implemented as a ``LoadProfileIndex`` with a flat (constant) profile, so every
    quarter-hour weighs equally.
    """

    def __init__(self, data_profile: Index) -> None:
        flat_profile = FlatProfileIndex(resolution=dt.timedelta(minutes=15))
        super().__init__(flat_profile, data_profile, resolution=Duration(months=1), forward_fill=True)

    def _get_values(self, start: dt.datetime, end: dt.datetime, timezone: dt.tzinfo) -> pd.DataFrame:
        result = super()._get_values(start, end, timezone)
        # An incomplete month (e.g. the current month) gets no preliminary value: it is
        # dropped here and forward-filled from the last complete month by Index.get_values.
        return result.dropna(subset=["value"])


class BelpexMonthAverage(CachedIndex):
    """The unweighted monthly average of the Belgian day-ahead prices.

    Since the "Koopkracht Energie" law, Belgian variable electricity contracts may no
    longer use profile-weighted prices such as BelpexRLP0N or BelpexSPP. They have to
    use the plain arithmetic monthly average of the day-ahead price instead; some
    suppliers call this index ``EPEXgem``.

    Per calendar month (Europe/Brussels), this is the arithmetic mean of all
    quarter-hourly day-ahead prices. The current month gets no preliminary value:
    it is forward-filled from the last complete month.

    Either an ENTSO-E API key or your own 15-minute day-ahead index can be provided.
    """

    def __init__(
        self, entsoe_api_key: str | None = None, belpex15min: Index | None = None, cache_dir: Path | str | None = None
    ) -> None:
        if belpex15min is not None:
            data_profile_index: Index = belpex15min
        elif entsoe_api_key is not None:
            data_profile_index = CachedIndex(
                EntsoeDayAheadIndex("BE", entsoe_api_key, resolution=dt.timedelta(minutes=15)), file_name="belpex15min"
            )
        else:
            raise ValueError("Either entsoe_api_key or belpex15min must be provided.")
        index = BelpexMonthAverageIndex(data_profile_index)
        super().__init__(
            index,
            "belpex_month_average",
            cache_dir=cache_dir,
            old_threshold=dt.timedelta(days=32),
            cache_timezone=zoneinfo.ZoneInfo("Europe/Brussels"),
        )
