from pathlib import Path

import yaml

import energy_cost.data as data_package
from energy_cost.data.be.flanders.electricity.parse_distributors import _LAYOUTS, extract_tariffs

DATA_DIR = Path(data_package.__file__).parent
# Bundled prices come from regulator sheets with a few decimals; a longer repr is binary rounding noise.
MAX_DECIMALS = 6


def _floats(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _floats(value)
    elif isinstance(node, list):
        for value in node:
            yield from _floats(value)
    elif isinstance(node, float):
        yield node


def _decimals(value: float) -> int:
    text = repr(value)
    return 0 if "e" in text or "." not in text else len(text.split(".")[1])


def test_bundled_yaml_prices_carry_no_float_noise():
    noisy = [
        (path.relative_to(DATA_DIR).as_posix(), value)
        for path in sorted(DATA_DIR.rglob("*.yml"))
        for value in _floats(yaml.safe_load(path.read_text(encoding="utf-8")))
        if _decimals(value) > MAX_DECIMALS
    ]
    assert noisy == []


class _Sheet:
    def __init__(self, rows):
        self._rows = rows

    def iter_rows(self, values_only=True):
        return iter(self._rows)


def _sheet(values: dict[str, float]):
    layout = _LAYOUTS["new"]
    col = layout["col"]
    rows = [[None] * (col + 1) for _ in range(max(v for k, v in layout.items() if k != "col") + 1)]
    rows[3][13] = "Laagspanningsnet"
    for key, value in values.items():
        rows[layout[key]][col] = value
    return _Sheet(rows)


def test_extract_tariffs_converts_units_without_float_noise():
    # 0.0105292 * 1000 is 10.529200000000001 in binary floating point.
    tariffs = extract_tariffs(
        _sheet(
            {
                "row_cap": 39.4068693,
                "row_kwh_net": 0.0105292,
                "row_databeheer": 14.28,
                "row_odv_norm": 0.0279066,
                "row_odv_nacht": 0.016744,
                "row_toeslagen": 0.0013433,
                "row_max_kwh_price": 0.1920264,
            }
        )
    )

    assert tariffs == {
        "capacity_per_year": 39406.8693,
        "transmission": 10.5292,
        "public_service_all": 27.9066,
        "public_service_night": 16.744,
        "levies": 1.3433,
        "databeheer": 14.28,
        "max_capacity_normaal": 152.2473,
        "max_capacity_nacht": 163.4099,
    }
