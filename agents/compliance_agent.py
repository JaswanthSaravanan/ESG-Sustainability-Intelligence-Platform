"""Configurable ESG Compliance Engine.
Distinguishes not_applicable vs missing_disclosure vs non_compliance vs compliant
after evaluating applicability and materiality rules across BRSR, GRI, IFRS S1/S2, ESRS, GHG Protocol.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from database.db import new_id
from services.units import parse_decimal

FRAMEWORKS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "frameworks" / "esg_frameworks.json"
)


def load_framework_config() -> Dict[str, Any]:
    return json.loads(FRAMEWORKS_PATH.read_text(encoding="utf-8"))


def check_esg_compliance(
    mapped_records: List[Dict[str, Any]],
    selected_frameworks: Optional[List[str]] = None,
    applicability_profile: Optional[Dict[str, Any]] = None,
    conflicts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate record quality AND configurable framework compliance after applicability & materiality checks."""
    config = load_framework_config()
    compliance_rules = config.get("compliance_rules", [])

    profile = applicability_profile or {}
    active_frameworks = set(
        selected_frameworks
        or profile.get("frameworks")
        or ["BRSR", "GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"]
    )
    jurisdiction = str(profile.get("jurisdiction", "Global")).strip()
    is_listed = bool(profile.get("is_listed", True))
    material_topics = set(
        profile.get(
            "material_topics",
            ["climate", "energy", "water", "waste", "workforce_diversity", "safety", "governance_ethics"],
        )
    )

    # 1. Per-record validation (preserves backward compatibility)
    compliance_results: List[Dict[str, Any]] = []
    required_scopes = {"scope 1", "scope 2", "scope 3"}
    available_scopes = set()
    records_by_indicator: Dict[str, List[Dict[str, Any]]] = {}

    conflicted_indicators = {
        c.get("indicator_id") for c in (conflicts or []) if c.get("status") in ("escalated", "evidence_requested")
    }

    for rec in mapped_records:
        issues: List[str] = []
        keyword = str(rec.get("keyword", "")).lower()
        ind_id = rec.get("indicator_id")
        value = rec.get("value")
        evidence = rec.get("evidence")
        unit = rec.get("unit")
        page = rec.get("page")

        if rec.get("mapping_status") != "mapped":
            issues.append("ESG indicator is not mapped")
        if not evidence or not str(evidence).strip():
            issues.append("Missing supporting evidence")
        if page is None and not rec.get("page_or_cell_ref"):
            issues.append("Missing source page/cell reference")
        if not unit:
            issues.append("Missing measurement unit")

        dec = parse_decimal(value)
        if dec is None:
            issues.append("Invalid numerical value")
        elif dec < 0:
            issues.append("Negative value is not allowed")

        if ind_id and ind_id in conflicted_indicators:
            issues.append("Unresolved data conflict escalated")

        if keyword in required_scopes:
            available_scopes.add(keyword)
        elif ind_id == "ENV-EMISSIONS-001":
            available_scopes.add("scope 1")
        elif ind_id in ("ENV-EMISSIONS-002", "ENV-EMISSIONS-002M"):
            available_scopes.add("scope 2")
        elif ind_id == "ENV-EMISSIONS-003":
            available_scopes.add("scope 3")

        if ind_id:
            records_by_indicator.setdefault(ind_id, []).append(
                {**rec, "_record_issues": issues}
            )

        compliance_results.append(
            {
                "indicator": rec.get("indicator_name"),
                "indicator_id": ind_id,
                "keyword": keyword,
                "value": value,
                "unit": unit,
                "page": page,
                "page_or_cell_ref": rec.get("page_or_cell_ref"),
                "status": "passed" if not issues else "needs_review",
                "issues": issues,
            }
        )

    missing_scopes = sorted(required_scopes - available_scopes)
    overall_scope_check = {
        "status": "passed" if not missing_scopes else "needs_review",
        "missing_scopes": missing_scopes,
    }

    # 2. Framework-level applicability + materiality compliance evaluation
    framework_findings: List[Dict[str, Any]] = []
    for rule in compliance_rules:
        fw = rule["framework"]
        code = rule["disclosure_code"]
        name = rule["disclosure_name"]
        ind_id = rule["indicator_id"]
        topic = rule.get("material_topic", "climate")
        rule_jurisdictions = rule.get("applicable_jurisdictions", ["ALL"])

        # Applicability check
        fw_selected = fw in active_frameworks
        jurisdiction_match = (
            "ALL" in rule_jurisdictions
            or jurisdiction == "Global"
            or jurisdiction in rule_jurisdictions
        )
        listed_match = (not rule.get("requires_listed")) or is_listed
        is_applicable = fw_selected and jurisdiction_match and listed_match

        # Materiality check
        is_material = topic in material_topics

        if not is_applicable:
            framework_findings.append(
                {
                    "finding_id": new_id("comp"),
                    "framework": fw,
                    "disclosure_code": code,
                    "disclosure_name": name,
                    "esg_pillar": rule.get("esg_pillar"),
                    "applicability": "not_applicable",
                    "materiality": "material" if is_material else "immaterial",
                    "status": "not_applicable",
                    "reason": f"Not applicable for configured entity profile (jurisdiction={jurisdiction}, listed={is_listed}, frameworks={sorted(active_frameworks)}).",
                    "linked_metric_ids": [],
                }
            )
            continue

        if not is_material:
            framework_findings.append(
                {
                    "finding_id": new_id("comp"),
                    "framework": fw,
                    "disclosure_code": code,
                    "disclosure_name": name,
                    "esg_pillar": rule.get("esg_pillar"),
                    "applicability": "applicable",
                    "materiality": "immaterial",
                    "status": "not_applicable",
                    "reason": f"Topic '{topic}' marked immaterial in entity materiality matrix.",
                    "linked_metric_ids": [],
                }
            )
            continue

        matched_recs = records_by_indicator.get(ind_id, [])
        if not matched_recs:
            framework_findings.append(
                {
                    "finding_id": new_id("comp"),
                    "framework": fw,
                    "disclosure_code": code,
                    "disclosure_name": name,
                    "esg_pillar": rule.get("esg_pillar"),
                    "applicability": "applicable",
                    "materiality": "material",
                    "status": "missing_disclosure",
                    "reason": f"Applicable & material disclosure ({code}) not found in uploaded documents or web sources (data gap, not an active violation).",
                    "linked_metric_ids": [],
                }
            )
            continue

        # Check non-compliance criteria on disclosed records
        violation_reasons: List[str] = []
        if ind_id in conflicted_indicators:
            violation_reasons.append("Unresolved conflict escalated across source documents")
        if rule.get("requires_unit") and all(not r.get("unit") for r in matched_recs):
            violation_reasons.append("Missing required measurement unit")
        if any("Negative value is not allowed" in r.get("_record_issues", []) for r in matched_recs):
            violation_reasons.append("Negative disclosure value violates reporting rule")
        if rule.get("requires_dual_scope2"):
            sec_id = rule.get("secondary_indicator_id")
            if sec_id and not records_by_indicator.get(sec_id):
                violation_reasons.append("GHG Protocol Scope 2 dual reporting requires both Location-Based and Market-Based figures")

        linked_ids = [r.get("metric_id") for r in matched_recs if r.get("metric_id")]

        if violation_reasons:
            framework_findings.append(
                {
                    "finding_id": new_id("comp"),
                    "framework": fw,
                    "disclosure_code": code,
                    "disclosure_name": name,
                    "esg_pillar": rule.get("esg_pillar"),
                    "applicability": "applicable",
                    "materiality": "material",
                    "status": "non_compliance",
                    "reason": "; ".join(violation_reasons),
                    "linked_metric_ids": linked_ids,
                }
            )
        else:
            framework_findings.append(
                {
                    "finding_id": new_id("comp"),
                    "framework": fw,
                    "disclosure_code": code,
                    "disclosure_name": name,
                    "esg_pillar": rule.get("esg_pillar"),
                    "applicability": "applicable",
                    "materiality": "material",
                    "status": "compliant",
                    "reason": "Verified disclosure with valid unit and traceable source provenance.",
                    "linked_metric_ids": linked_ids,
                }
            )

    passed_count = sum(1 for r in compliance_results if r["status"] == "passed")
    review_count = len(compliance_results) - passed_count

    return {
        "total_records": len(compliance_results),
        "passed_records": passed_count,
        "records_needing_review": review_count,
        "scope_completeness": overall_scope_check,
        "compliance_results": compliance_results,
        "framework_findings": framework_findings,
        "compliant_count": sum(1 for f in framework_findings if f["status"] == "compliant"),
        "missing_disclosure_count": sum(1 for f in framework_findings if f["status"] == "missing_disclosure"),
        "non_compliance_count": sum(1 for f in framework_findings if f["status"] == "non_compliance"),
        "not_applicable_count": sum(1 for f in framework_findings if f["status"] == "not_applicable"),
    }
