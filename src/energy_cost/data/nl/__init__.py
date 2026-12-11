from pathlib import Path
from zoneinfo import ZoneInfo

from energy_cost.data.models import ConnectionType, CustomerType, RegionalData
from energy_cost.tariff import Tariff
from energy_cost.tax import Tax

_DIR = Path(__file__).parent
_TIMEZONE = ZoneInfo("Europe/Amsterdam")
_CUSTOMER_TYPES = (CustomerType.RESIDENTIAL, CustomerType.NON_RESIDENTIAL)
_ENERGY_UNITS = {ConnectionType.ELECTRICITY: "MWh", ConnectionType.GAS: "m3"}
_CONNECTION_CATEGORIES = {
    ConnectionType.ELECTRICITY: {
        "1x6A geschakeld",
        "t/m 1x10A",
        ">1x10A t/m 3x25A",
        "3x35A",
        "3x40A",
        "3x50A",
        "3x63A",
        "3x80A",
    },
    ConnectionType.GAS: {
        "G4/G6 (sjv < 500 m3)",
        "G4/G6 (sjv 500-4000 m3)",
        "G4/G6 (sjv > 4000 m3)",
        "G10",
        "G16",
        "G25",
        "G25 met EVHI",
    },
}


def _regional_data(connection_type: ConnectionType) -> RegionalData:
    fees_dir = _DIR / "fees" / connection_type.value
    distributors_dir = _DIR / "distributors" / connection_type.value
    return RegionalData(
        fees={
            customer_type: Tariff.from_yaml(fees_dir / f"{customer_type.value}.yml")
            for customer_type in _CUSTOMER_TYPES
        },
        distributors={path.stem: Tariff.from_yaml(path) for path in sorted(distributors_dir.glob("*.yml"))},
        taxes=Tax.from_yaml(_DIR / "taxes.yml"),
        timezone=_TIMEZONE,
        energy_unit=_ENERGY_UNITS[connection_type],
        connection_categories=_CONNECTION_CATEGORIES[connection_type],
    )


registry = {
    ("nl", ConnectionType.ELECTRICITY): _regional_data(ConnectionType.ELECTRICITY),
    ("nl", ConnectionType.GAS): _regional_data(ConnectionType.GAS),
}
