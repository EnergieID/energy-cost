"""Value checks for the bundled Dutch regional data.

These tests assert exact amounts for 2026: the energiebelasting bands, the
vermindering energiebelasting, the netbeheerder vastrecht totals and the 21% BTW.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from energy_cost.contract import Contract
from energy_cost.data import ConnectionType, CustomerType
from energy_cost.meter import Meter, TimeseriesFrame

CET = dt.timezone(dt.timedelta(hours=1))

_YEAR_START = dt.datetime(2026, 1, 1, tzinfo=CET)
_YEAR_END = dt.datetime(2027, 1, 1, tzinfo=CET)


ELEC_CATEGORY = ">1x10A t/m 3x25A"
GAS_CATEGORY = "G4/G6 (sjv 500-4000 m3)"


def _yearly_meter(total: float, *, category: str, resolution: str = "15min") -> Meter:
    """A meter with a constant flow adding up to *total* MWh (electricity) or m3 (gas) over 2026."""
    timestamps = pd.date_range(_YEAR_START, _YEAR_END, freq=resolution, inclusive="left")
    value = total / len(timestamps)
    return Meter(
        measurements=TimeseriesFrame(pd.DataFrame({"timestamp": timestamps, "value": value})),
        connection_category=category,
    )


def _total(result: pd.DataFrame, category: str) -> float:
    return result[(category, "total", "total")].sum()


@pytest.mark.parametrize(
    "distributor_key,expected_fixed",
    [
        ("liander", 395.076),
        ("stedin", 394.02),
        ("enexis", 393.251),
    ],
)
def test_electricity_netbeheer_fixed_costs(distributor_key: str, expected_fixed: float) -> None:
    """Netbeheer vastrecht for the standard household connection, 2026, excl. btw."""
    contract = Contract(
        region="nl",
        connection_type=ConnectionType.ELECTRICITY,
        customer_type=CustomerType.RESIDENTIAL,
        distributor_key=distributor_key,
    )
    result = contract.apply(_yearly_meter(total=2, category=ELEC_CATEGORY), start=_YEAR_START, end=_YEAR_END)
    assert _total(result, "distributor") == pytest.approx(expected_fixed, abs=0.001)


def test_electricity_energy_tax_and_reduction() -> None:
    """Energiebelasting on 2.000 kWh plus vermindering, 2026, excl. btw."""
    contract = Contract(
        region="nl",
        connection_type=ConnectionType.ELECTRICITY,
        customer_type=CustomerType.RESIDENTIAL,
        distributor_key="liander",
    )
    result = contract.apply(_yearly_meter(total=2, category=ELEC_CATEGORY), start=_YEAR_START, end=_YEAR_END)

    excise = result[("fees", "consumption", "excise")].sum()
    assert excise == pytest.approx(2000 * 0.09161, rel=1e-6)

    reduction = result[("fees", "fixed", "tax_reduction")].sum()
    assert reduction == pytest.approx(-519.80, rel=1e-6)

    # BTW: 21% over the whole pre-tax bill (netbeheer + fees), which nets to a
    # positive tax line here because the vastrecht exceeds the negative fees.
    taxes = _total(result, "taxes")
    pre_tax = 395.076 + (2 * 0.09161 * 1000 - 519.80)
    assert taxes == pytest.approx(0.21 * pre_tax, rel=1e-6)


def test_electricity_energy_tax_higher_band() -> None:
    """Consumption above 50.000 kWh/yr is billed in the lower band."""
    contract = Contract(
        region="nl",
        connection_type=ConnectionType.ELECTRICITY,
        customer_type=CustomerType.NON_RESIDENTIAL,
        distributor_key="liander",
    )
    result = contract.apply(_yearly_meter(total=60, category=ELEC_CATEGORY), start=_YEAR_START, end=_YEAR_END)

    excise = result[("fees", "consumption", "excise")].sum()
    expected = (2.9 + 7.1) * 91.61 + 40 * 66.71 + 10 * 37.35
    assert excise == pytest.approx(expected, rel=1e-6)


def test_gas_energy_tax_and_netbeheer() -> None:
    """Energiebelasting on 928 m3 (in m3!) plus Enexis vastrecht, 2026, excl. btw."""
    contract = Contract(
        region="nl",
        connection_type=ConnectionType.GAS,
        customer_type=CustomerType.RESIDENTIAL,
        distributor_key="enexis",
    )
    total = 928
    result = contract.apply(_yearly_meter(total=total, category=GAS_CATEGORY), start=_YEAR_START, end=_YEAR_END)

    excise = result[("fees", "consumption", "excise")].sum()
    assert excise == pytest.approx(total * 0.60066, rel=1e-6)

    assert _total(result, "distributor") == pytest.approx(220.1328, abs=0.001)

    taxes = _total(result, "taxes")
    assert taxes == pytest.approx(0.21 * (total * 0.60066 + 220.1328), rel=1e-4)


def test_injection_is_not_taxed() -> None:
    """Returned electricity carries no energiebelasting and no BTW (saldering)."""
    contract = Contract(
        region="nl",
        connection_type=ConnectionType.ELECTRICITY,
        customer_type=CustomerType.RESIDENTIAL,
        distributor_key="liander",
    )
    result = contract.apply(
        _yearly_meter(total=3, category=ELEC_CATEGORY),
        injection=_yearly_meter(total=1.5, category=ELEC_CATEGORY),
        start=_YEAR_START,
        end=_YEAR_END,
    )

    # Excise is billed over the gross consumption; injection carries no fees.
    assert result[("fees", "consumption", "excise")].sum() == pytest.approx(3 * 91.61, rel=1e-6)
    # And injection costs carry no BTW or energiebelasting: the tax base is the
    # same as without injection.
    taxes = _total(result, "taxes")
    pre_tax = _total(result, "distributor") + _total(result, "fees")
    assert taxes == pytest.approx(0.21 * pre_tax, rel=1e-6)
