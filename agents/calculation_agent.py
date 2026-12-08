"""Deterministic ESG Calculation Guardrail (zero LLM math) using Decimal and versioned emission factors."""

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.units import normalize_unit_value, parse_decimal

EMISSION_FACTORS_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "emission_factors"
    / "emission_factors_v2026_1.json"
)


def load_emission_factors() -> Dict[str, Any]:
    return json.loads(EMISSION_FACTORS_PATH.read_text(encoding="utf-8"))


def _round4(val: Decimal) -> float:
    return float(val.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def _pick_primary_metric(records: List[Dict[str, Any]], keywords_or_ids: List[str], expected_dim: Optional[str]):
    """Select the highest-confidence primary normalized value for a given metric family."""
    candidates = []
    targets = {t.lower() for t in keywords_or_ids}
    for rec in records:
        kw = str(rec.get("keyword", "")).lower()
        ind_id = str(rec.get("indicator_id", "")).lower()
        if kw in targets or ind_id in targets:
            norm_val, norm_unit, conv_note = normalize_unit_value(
                rec.get("value"), rec.get("unit"), expected_dimension=expected_dim
            )
            if conv_note and conv_note.startswith("Dimension mismatch"):
                continue
            if norm_val is not None:
                candidates.append((rec, Decimal(str(norm_val)), norm_unit, conv_note))

    if not candidates:
        return None, None, None

    # Prefer actual records with explicit units and consolidated/summary confidence
    candidates.sort(
        key=lambda item: (
            0 if item[0].get("actual_or_estimated", "actual") == "actual" else 1,
            0 if item[0].get("unit") else 1,
            -(float(item[0].get("confidence") or 0.5)),
            -(float(item[1])),
        )
    )
    rec, dec_val, norm_unit, conv_note = candidates[0]
    return dec_val, norm_unit, conv_note


def calculate_emissions(
    esg_records: List[Dict[str, Any]],
    intensity_denominators: Optional[Dict[str, float]] = None,
    grid_region: str = "india",
) -> Dict[str, Any]:
    """
    Deterministically compute Scope 1, Scope 2 (location & market-based), Scope 3,
    total GHG footprints, and ESG intensity KPIs using versioned emission factors.
    """
    factors = load_emission_factors()
    ef_version = factors.get("version", "2026.1")
    unit_conversions: List[Dict[str, Any]] = []
    ef_sources: List[Dict[str, Any]] = []
    formulas: Dict[str, str] = {}

    def _track_conv(label: str, conv_note: Optional[str]):
        if conv_note:
            unit_conversions.append({"metric": label, "conversion": conv_note})

    # 1. Extract reported emissions in canonical tonnes CO2e
    scope_1, _, c1 = _pick_primary_metric(
        esg_records, ["scope 1", "scope 1 emissions", "env-emissions-001"], "emissions"
    )
    _track_conv("Scope 1", c1)

    scope_2_loc, _, c2l = _pick_primary_metric(
        esg_records,
        ["scope 2", "scope 2 location", "location-based scope 2", "scope 2 emissions", "env-emissions-002"],
        "emissions",
    )
    _track_conv("Scope 2 (Location-Based)", c2l)

    scope_2_mkt, _, c2m = _pick_primary_metric(
        esg_records,
        ["scope 2 market", "market-based scope 2", "scope 2 market-based", "env-emissions-002m"],
        "emissions",
    )
    _track_conv("Scope 2 (Market-Based)", c2m)

    scope_3, _, c3 = _pick_primary_metric(
        esg_records, ["scope 3", "scope 3 emissions", "env-emissions-003"], "emissions"
    )
    _track_conv("Scope 3", c3)

    # 2. Extract Activity Metrics (Energy, Water, Waste, Workforce)
    elec_mwh, _, ce = _pick_primary_metric(
        esg_records, ["electricity consumption", "purchased electricity", "env-energy-001"], "energy"
    )
    _track_conv("Electricity Consumption", ce)

    renew_mwh, _, cr = _pick_primary_metric(
        esg_records, ["renewable energy consumption", "renewable energy", "solar energy", "env-energy-002"], "energy"
    )
    _track_conv("Renewable Energy Consumption", cr)

    total_energy_mwh, _, cte = _pick_primary_metric(
        esg_records, ["total energy consumption", "energy consumption", "env-energy-003"], "energy"
    )
    _track_conv("Total Energy Consumption", cte)

    water_cons_kl, _, cwc = _pick_primary_metric(
        esg_records, ["water consumption", "env-water-001"], "water"
    )
    _track_conv("Water Consumption", cwc)

    water_with_kl, _, cww = _pick_primary_metric(
        esg_records, ["water withdrawal", "env-water-002"], "water"
    )
    _track_conv("Water Withdrawal", cww)

    water_rec_kl, _, cwr = _pick_primary_metric(
        esg_records, ["water recycled", "recycled water", "env-water-003"], "water"
    )
    _track_conv("Water Recycled", cwr)

    waste_gen_t, _, cwg = _pick_primary_metric(
        esg_records, ["waste generated", "env-waste-001"], "mass"
    )
    _track_conv("Waste Generated", cwg)

    waste_rec_t, _, cwr_t = _pick_primary_metric(
        esg_records, ["recycled waste", "waste recycled", "env-waste-002"], "mass"
    )
    _track_conv("Recycled Waste", cwr_t)

    employees, _, _ = _pick_primary_metric(
        esg_records, ["total employees", "headcount", "workforce", "soc-workforce-001"], "headcount"
    )

    # 3. Deterministic Activity-to-Emissions Fallback / Dual Scope 2 Derivation
    grid_table = factors["scope_2_location_based_grid"]
    grid_info = grid_table.get(grid_region.lower(), grid_table["global_default"])
    grid_factor = Decimal(str(grid_info["factor"]))

    if scope_2_loc is not None:
        formulas["scope_2_location"] = f"Reported Scope 2 Location-Based = {_round4(scope_2_loc)} tCO2e"
    elif elec_mwh is not None:
        scope_2_loc = elec_mwh * grid_factor
        formulas["scope_2_location"] = (
            f"Electricity ({_round4(elec_mwh)} MWh) * Grid EF ({grid_factor} tCO2e/MWh) = {_round4(scope_2_loc)} tCO2e"
        )
        ef_sources.append(
            {
                "scope": "Scope 2 Location-Based",
                "factor": float(grid_factor),
                "unit": grid_info["unit"],
                "source": grid_info["source"],
                "region": grid_region,
            }
        )

    # Scope 2 Market-Based: derive using contractual renewable zero-emission + residual mix if not explicitly reported
    if scope_2_mkt is not None:
        formulas["scope_2_market"] = f"Reported Scope 2 Market-Based = {_round4(scope_2_mkt)} tCO2e"
    elif elec_mwh is not None:
        res_info = factors["scope_2_market_based"]["residual_mix_default"]
        ppa_info = factors["scope_2_market_based"]["renewable_ppa_or_rec"]
        res_factor = Decimal(str(res_info["factor"]))
        renewable_portion = min(elec_mwh, renew_mwh) if renew_mwh is not None else Decimal("0")
        non_renewable_mwh = max(Decimal("0"), elec_mwh - renewable_portion)
        scope_2_mkt = non_renewable_mwh * res_factor
        formulas["scope_2_market"] = (
            f"(Electricity {_round4(elec_mwh)} - Renewable {_round4(renewable_portion)} MWh) "
            f"* Residual Mix ({res_factor} tCO2e/MWh) + Renewable * 0 = {_round4(scope_2_mkt)} tCO2e"
        )
        ef_sources.append(
            {
                "scope": "Scope 2 Market-Based (Residual Mix)",
                "factor": float(res_factor),
                "unit": res_info["unit"],
                "source": res_info["source"],
            }
        )
        ef_sources.append(
            {
                "scope": "Scope 2 Market-Based (Renewable REC/PPA)",
                "factor": float(ppa_info["factor"]),
                "unit": ppa_info["unit"],
                "source": ppa_info["source"],
            }
        )

    if scope_1 is not None:
        formulas["scope_1"] = f"Reported Scope 1 = {_round4(scope_1)} tCO2e"
    if scope_3 is not None:
        formulas["scope_3"] = f"Reported Scope 3 = {_round4(scope_3)} tCO2e"

    # 4. Totals
    total_loc = None
    total_mkt = None
    if scope_1 is not None and scope_2_loc is not None and scope_3 is not None:
        total_loc = scope_1 + scope_2_loc + scope_3
        formulas["total_location_based"] = (
            f"Scope 1 ({_round4(scope_1)}) + Scope 2 Loc ({_round4(scope_2_loc)}) + Scope 3 ({_round4(scope_3)}) = {_round4(total_loc)} tCO2e"
        )
    elif any(x is not None for x in (scope_1, scope_2_loc, scope_3)):
        partial = sum((x for x in (scope_1, scope_2_loc, scope_3) if x is not None), Decimal("0"))
        formulas["partial_location_based"] = f"Partial sum of available scopes = {_round4(partial)} tCO2e"

    if scope_1 is not None and scope_2_mkt is not None and scope_3 is not None:
        total_mkt = scope_1 + scope_2_mkt + scope_3
        formulas["total_market_based"] = (
            f"Scope 1 ({_round4(scope_1)}) + Scope 2 Mkt ({_round4(scope_2_mkt)}) + Scope 3 ({_round4(scope_3)}) = {_round4(total_mkt)} tCO2e"
        )

    # 5. Deterministic Intensity & Efficiency KPIs
    intensity_kpis: Dict[str, Any] = {}
    energy_denom = total_energy_mwh or elec_mwh
    if renew_mwh is not None and energy_denom and energy_denom > 0:
        pct = min(Decimal("100"), (renew_mwh / energy_denom) * Decimal("100"))
        intensity_kpis["renewable_energy_share_pct"] = _round4(pct)
        formulas["renewable_energy_share_pct"] = (
            f"({ _round4(renew_mwh) } / { _round4(energy_denom) }) * 100 = {_round4(pct)}%"
        )

    if waste_rec_t is not None and waste_gen_t and waste_gen_t > 0:
        pct = min(Decimal("100"), (waste_rec_t / waste_gen_t) * Decimal("100"))
        intensity_kpis["waste_recycling_rate_pct"] = _round4(pct)
        formulas["waste_recycling_rate_pct"] = (
            f"({ _round4(waste_rec_t) } / { _round4(waste_gen_t) }) * 100 = {_round4(pct)}%"
        )

    if water_rec_kl is not None and water_with_kl and water_with_kl > 0:
        pct = min(Decimal("100"), (water_rec_kl / water_with_kl) * Decimal("100"))
        intensity_kpis["water_recycling_rate_pct"] = _round4(pct)
        formulas["water_recycling_rate_pct"] = (
            f"({ _round4(water_rec_kl) } / { _round4(water_with_kl) }) * 100 = {_round4(pct)}%"
        )

    if scope_1 is not None and scope_2_loc is not None:
        s12 = scope_1 + scope_2_loc
        intensity_kpis["scope_1_plus_2_location_tco2e"] = _round4(s12)
        if employees and employees > 0:
            per_emp = s12 / employees
            intensity_kpis["ghg_intensity_per_employee_tco2e"] = _round4(per_emp)
            formulas["ghg_intensity_per_employee"] = f"{_round4(s12)} / {_round4(employees)} = {_round4(per_emp)} tCO2e/employee"
        if intensity_denominators and intensity_denominators.get("revenue_usd_million"):
            rev = parse_decimal(intensity_denominators["revenue_usd_million"])
            if rev and rev > 0:
                per_rev = s12 / rev
                intensity_kpis["ghg_intensity_per_musd_revenue"] = _round4(per_rev)
                formulas["ghg_intensity_per_revenue"] = f"{_round4(s12)} / {_round4(rev)} = {_round4(per_rev)} tCO2e/$M"

    status = "calculated" if total_loc is not None else ("partial" if any(x is not None for x in (scope_1, scope_2_loc, scope_3)) else "incomplete")

    return {
        "scope_1": _round4(scope_1) if scope_1 is not None else None,
        "scope_2": _round4(scope_2_loc) if scope_2_loc is not None else None,
        "scope_2_location": _round4(scope_2_loc) if scope_2_loc is not None else None,
        "scope_2_market": _round4(scope_2_mkt) if scope_2_mkt is not None else None,
        "scope_3": _round4(scope_3) if scope_3 is not None else None,
        "total_emissions": _round4(total_loc) if total_loc is not None else None,
        "total_location_based": _round4(total_loc) if total_loc is not None else None,
        "total_market_based": _round4(total_mkt) if total_mkt is not None else None,
        "unit": "tonnes CO2e",
        "intensity_kpis": intensity_kpis,
        "emission_factor_version": ef_version,
        "gwp_standard": factors.get("gwp_standard", {}).get("name"),
        "emission_factor_sources": ef_sources,
        "unit_conversions": unit_conversions,
        "formulas": formulas,
        "status": status,
    }
