"""Deterministic unit normalization and conversion engine using Decimal arithmetic."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Optional, Tuple

# Canonical base units per dimension:
# - Energy: MWh
# - Emissions: tonnes CO2e
# - Water: kilolitres (1 kilolitre == 1 m3)
# - Mass / Waste: tonnes

UNIT_ALIASES = {
    "mwh": ("energy", "MWh", Decimal("1")),
    "megawatt hour": ("energy", "MWh", Decimal("1")),
    "megawatt hours": ("energy", "MWh", Decimal("1")),
    "megawatt-hours": ("energy", "MWh", Decimal("1")),
    "kwh": ("energy", "MWh", Decimal("0.001")),
    "kilowatt hour": ("energy", "MWh", Decimal("0.001")),
    "kilowatt hours": ("energy", "MWh", Decimal("0.001")),
    "gwh": ("energy", "MWh", Decimal("1000")),
    "gigawatt hours": ("energy", "MWh", Decimal("1000")),
    "gj": ("energy", "MWh", Decimal("0.2777777778")),
    "gigajoules": ("energy", "MWh", Decimal("0.2777777778")),
    "tj": ("energy", "MWh", Decimal("277.7777778")),
    "mj": ("energy", "MWh", Decimal("0.0002777778")),
    "mmbtu": ("energy", "MWh", Decimal("0.29307107")),
    "tonnes co2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "tco2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "t co2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "mtco2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "mt co2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "metric tons co2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "metric tonnes co2e": ("emissions", "tonnes CO2e", Decimal("1")),
    "kg co2e": ("emissions", "tonnes CO2e", Decimal("0.001")),
    "kgco2e": ("emissions", "tonnes CO2e", Decimal("0.001")),
    "megatonnes co2e": ("emissions", "tonnes CO2e", Decimal("1000000")),
    "kt co2e": ("emissions", "tonnes CO2e", Decimal("1000")),
    "kilolitres": ("water", "kilolitres", Decimal("1")),
    "kiloliters": ("water", "kilolitres", Decimal("1")),
    "kl": ("water", "kilolitres", Decimal("1")),
    "m3": ("water", "kilolitres", Decimal("1")),
    "cubic meters": ("water", "kilolitres", Decimal("1")),
    "cubic metres": ("water", "kilolitres", Decimal("1")),
    "litres": ("water", "kilolitres", Decimal("0.001")),
    "liters": ("water", "kilolitres", Decimal("0.001")),
    "megalitres": ("water", "kilolitres", Decimal("1000")),
    "megaliters": ("water", "kilolitres", Decimal("1000")),
    "ml": ("water", "kilolitres", Decimal("1000")),
    "million litres": ("water", "kilolitres", Decimal("1000")),
    "tonnes": ("mass", "tonnes", Decimal("1")),
    "metric tons": ("mass", "tonnes", Decimal("1")),
    "metric tonnes": ("mass", "tonnes", Decimal("1")),
    "mt": ("mass", "tonnes", Decimal("1")),
    "kg": ("mass", "tonnes", Decimal("0.001")),
    "kilograms": ("mass", "tonnes", Decimal("0.001")),
    "%": ("percent", "%", Decimal("1")),
    "percent": ("percent", "%", Decimal("1")),
    "hours": ("time", "hours", Decimal("1")),
    "employees": ("headcount", "employees", Decimal("1")),
    "fte": ("headcount", "employees", Decimal("1")),
    "inr crore": ("currency", "INR Crore", Decimal("1")),
    "usd million": ("currency", "USD Million", Decimal("1")),
}


def parse_decimal(value: object) -> Optional[Decimal]:
    """Parse numeric string (including commas or % sign) into Decimal safely."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    cleaned = str(value).strip().replace(",", "").rstrip("%")
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def normalize_unit_value(
    value: object,
    unit: Optional[str],
    expected_dimension: Optional[str] = None,
) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """
    Convert a value + unit into canonical ESG units.
    Returns (normalized_float, canonical_unit, conversion_note).
    """
    dec = parse_decimal(value)
    if dec is None:
        return None, unit, None
    if not unit:
        return float(dec), None, None

    key = " ".join(unit.strip().lower().split())
    # Special case: exact "MtCO2e" uppercase M = megatonnes vs "MT" metric tonnes
    if unit.strip() in ("MtCO2e", "Mt CO2e"):
        factor_info = ("emissions", "tonnes CO2e", Decimal("1000000"))
    else:
        factor_info = UNIT_ALIASES.get(key)

    if not factor_info:
        return float(dec), unit.strip(), None

    dimension, target_unit, factor = factor_info
    if expected_dimension and dimension != expected_dimension:
        # Leave unconverted so conflict detection can flag unit/dimension mismatch
        return float(dec), unit.strip(), f"Dimension mismatch: {dimension} vs expected {expected_dimension}"

    converted = (dec * factor).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    note = None
    if unit.strip().lower() != target_unit.lower():
        note = f"Converted {dec} {unit} -> {converted} {target_unit} (factor={factor})"
    return float(converted), target_unit, note
