"""Verification & Conflict Resolution Agent.
Detects mismatched values across period, boundary, unit, actual vs estimated, and numeric discrepancies.
Never silently chooses a single value; creates explicit escalations and evidence requests.
"""

from collections import defaultdict
from typing import Any, Dict, List

from database.db import new_id
from services.units import normalize_unit_value, parse_decimal


def verify_esg_records(esg_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate individual ESG records and detect multi-dimensional conflicts across records."""
    verification_results: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []

    # Group normalized records by indicator_id (or fallback category+keyword)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, record in enumerate(esg_records):
        category = record.get("category")
        keyword = record.get("keyword")
        indicator_id = record.get("indicator_id") or f"{category}:{str(keyword).lower()}"
        indicator_name = record.get("indicator_name") or str(keyword or "Unknown")
        value = record.get("value")
        evidence = record.get("evidence")
        unit = record.get("unit")
        period = record.get("reporting_period") or record.get("year")
        facility = record.get("facility") or "Unspecified"
        boundary = record.get("boundary") or "Unspecified"
        actual_est = record.get("actual_or_estimated") or "actual"
        ref = record.get("page_or_cell_ref") or (f"Page {record.get('page')}" if record.get("page") else "Unknown")

        issues: List[str] = []

        if not evidence or not str(evidence).strip():
            issues.append("Missing source evidence")

        dec_val = parse_decimal(value)
        if dec_val is None:
            issues.append("Invalid numerical value")
            numeric_val = None
        else:
            numeric_val = float(dec_val)
            if numeric_val < 0:
                issues.append("Negative value is not allowed")

        norm_val, norm_unit, conv_note = normalize_unit_value(value, unit)
        if conv_note and conv_note.startswith("Dimension mismatch"):
            issues.append(conv_note)

        enriched = {
            **record,
            "_idx": idx,
            "_indicator_key": indicator_id,
            "_indicator_name": indicator_name,
            "numeric_value": numeric_val,
            "normalized_value": norm_val,
            "normalized_unit": norm_unit,
            "reporting_period": period,
            "facility": facility,
            "boundary": boundary,
            "actual_or_estimated": actual_est,
            "page_or_cell_ref": ref,
        }
        grouped[indicator_id].append(enriched)

        verification_results.append(
            {
                "category": category,
                "keyword": keyword,
                "indicator_id": record.get("indicator_id"),
                "indicator_name": indicator_name,
                "value": value,
                "unit": unit,
                "normalized_value": norm_val,
                "normalized_unit": norm_unit,
                "reporting_period": period,
                "facility": facility,
                "boundary": boundary,
                "actual_or_estimated": actual_est,
                "page_or_cell_ref": ref,
                "evidence": evidence,
                "status": "verified" if not issues else "needs_review",
                "issues": issues,
            }
        )

    # Multi-dimensional conflict detection across records of the same indicator
    conflicting_indices = set()
    for ind_key, items in grouped.items():
        if len(items) < 2:
            continue

        ind_name = items[0]["_indicator_name"]
        ind_id = items[0].get("indicator_id")

        periods = {str(i["reporting_period"]) for i in items if i.get("reporting_period")}
        boundaries = {str(i["boundary"]).lower() for i in items if i.get("boundary") and i["boundary"] != "Unspecified"}
        facilities = {str(i["facility"]).lower() for i in items if i.get("facility") and i["facility"] != "Unspecified"}
        raw_units = {str(i["unit"]).strip().lower() for i in items if i.get("unit")}
        norm_units = {str(i["normalized_unit"]).strip().lower() for i in items if i.get("normalized_unit")}
        actual_flags = {str(i["actual_or_estimated"]).lower() for i in items}
        norm_vals = {round(float(i["normalized_value"]), 4) for i in items if i.get("normalized_value") is not None}

        candidate_payload = [
            {
                "value": i.get("value"),
                "unit": i.get("unit"),
                "normalized_value": i.get("normalized_value"),
                "normalized_unit": i.get("normalized_unit"),
                "period": i.get("reporting_period"),
                "facility": i.get("facility"),
                "boundary": i.get("boundary"),
                "actual_or_estimated": i.get("actual_or_estimated"),
                "source_ref": i.get("page_or_cell_ref"),
                "evidence": str(i.get("evidence", ""))[:220],
            }
            for i in items
        ]

        detected_types: List[tuple] = []

        if len(periods) > 1:
            detected_types.append(
                (
                    "period_mismatch",
                    "high",
                    f"Multiple reporting periods found for {ind_name}: {sorted(periods)}. Cannot silently merge across periods.",
                )
            )
        if len(boundaries) > 1 or len(facilities) > 1:
            detected_types.append(
                (
                    "boundary_mismatch",
                    "high",
                    f"Mismatched organizational/facility boundaries for {ind_name} (boundaries={sorted(boundaries)}, facilities={sorted(facilities)}).",
                )
            )
        if len(norm_units) > 1 or (len(raw_units) > 1 and len(norm_vals) > 1):
            detected_types.append(
                (
                    "unit_mismatch",
                    "medium",
                    f"Inconsistent units reported for {ind_name}: {sorted(raw_units)}. Requires unit verification.",
                )
            )
        if len(actual_flags) > 1:
            detected_types.append(
                (
                    "actual_vs_estimated",
                    "high",
                    f"Both actual/metered and estimated/proxy figures reported for {ind_name}. Escalated for evidence verification.",
                )
            )
        if len(norm_vals) > 1 and not detected_types:
            detected_types.append(
                (
                    "value_discrepancy",
                    "high",
                    f"Conflicting numeric values for {ind_name}: {sorted(norm_vals)}. System refuses to silently pick one value.",
                )
            )
        elif len(norm_vals) > 1 and detected_types:
            # Also note value difference in description
            detected_types.append(
                (
                    "value_discrepancy",
                    "high",
                    f"Discrepant normalized values ({sorted(norm_vals)}) alongside context mismatch for {ind_name}.",
                )
            )

        if detected_types:
            for item in items:
                conflicting_indices.add(item["_idx"])
                for c_type, _, _ in detected_types:
                    tag = f"Conflict escalated ({c_type})"
                    if tag not in verification_results[item["_idx"]]["issues"]:
                        verification_results[item["_idx"]]["issues"].append(tag)
                verification_results[item["_idx"]]["status"] = "needs_review"

            for c_type, severity, desc in detected_types:
                conflicts.append(
                    {
                        "conflict_id": new_id("conf"),
                        "indicator_id": ind_id,
                        "indicator_name": ind_name,
                        "conflict_type": c_type,
                        "severity": severity,
                        "description": desc,
                        "values": candidate_payload,
                        "status": "escalated",
                        "requires_human_approval": True,
                    }
                )

    verified_count = sum(1 for r in verification_results if r["status"] == "verified")
    review_count = len(verification_results) - verified_count

    return {
        "total_records": len(verification_results),
        "verified_records": verified_count,
        "records_needing_review": review_count,
        "conflicts_count": len(conflicts),
        "conflicts": conflicts,
        "verification_results": verification_results,
    }
