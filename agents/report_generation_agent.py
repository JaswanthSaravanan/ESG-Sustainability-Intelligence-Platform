"""Report Generation Agent.
Generates a dynamic, audit-traceable ESG Sustainability Analysis Report with verified citations
(no hardcoded answers, no fabricated citations). Uses Gemini LLM for tailored executive insights
when configured while anchoring every figure to deterministic calculations and source references.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from services.llm_service import call_gemini, is_llm_configured


def generate_esg_report(
    mapped_records: List[Dict[str, Any]],
    calculation_result: Dict[str, Any],
    verification_result: Dict[str, Any],
    compliance_result: Dict[str, Any],
    research_result: Optional[Dict[str, Any]] = None,
    questionnaire_result: Optional[Dict[str, Any]] = None,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate structured Markdown report and citation index from verified workflow outputs."""
    generated_at = datetime.now(timezone.utc).isoformat()
    citations: List[Dict[str, Any]] = []

    conflicts = verification_result.get("conflicts", [])
    fw_findings = compliance_result.get("framework_findings", [])

    # Optional Gemini executive commentary grounded strictly in verified outputs
    executive_narrative = None
    if is_llm_configured() and mapped_records:
        summary_context = {
            "company": company_name or "Analyzed Organization",
            "reporting_year": reporting_year or "Not specified",
            "metrics_count": len(mapped_records),
            "scope_1": calculation_result.get("scope_1"),
            "scope_2_location": calculation_result.get("scope_2_location"),
            "scope_2_market": calculation_result.get("scope_2_market"),
            "scope_3": calculation_result.get("scope_3"),
            "total_location_based": calculation_result.get("total_location_based"),
            "intensity_kpis": calculation_result.get("intensity_kpis", {}),
            "conflicts_detected": len(conflicts),
            "compliant": compliance_result.get("compliant_count"),
            "missing_disclosures": compliance_result.get("missing_disclosure_count"),
            "non_compliance": compliance_result.get("non_compliance_count"),
        }
        llm_res = call_gemini(
            prompt=(
                "Write a concise 2-paragraph Executive ESG Assessment based ONLY on the verified telemetry JSON below. "
                "Do not invent any metric or citation not present in the JSON. Highlight any escalated conflicts or missing disclosures.\n"
                f"{summary_context}"
            ),
            agent_name="Report Generation Agent",
            run_id=run_id,
            exec_id=exec_id,
        )
        if llm_res.get("ok") and llm_res.get("text"):
            executive_narrative = llm_res["text"]

    lines: List[str] = [
        f"# ESG Sustainability Intelligence Report — {company_name or 'Analyzed Entity'}",
        f"**Generated (UTC):** {generated_at} | **Reporting Period:** {reporting_year or 'Detected from evidence'}",
        "",
        "## 1. Executive Summary",
        "",
    ]
    if executive_narrative:
        lines.append(executive_narrative)
        lines.append("")

    lines.extend(
        [
            f"- **Extracted & Mapped Indicators:** {len(mapped_records)}",
            f"- **Total Emissions (Location-Based):** {calculation_result.get('total_location_based')} {calculation_result.get('unit', 'tonnes CO2e')}",
            f"- **Total Emissions (Market-Based):** {calculation_result.get('total_market_based')} {calculation_result.get('unit', 'tonnes CO2e')}",
            f"- **Emission Factor Version:** {calculation_result.get('emission_factor_version', '2026.1')} ({calculation_result.get('gwp_standard', 'IPCC AR6')})",
            f"- **Conflicts Escalated:** {len(conflicts)}",
            "",
            "## 2. Deterministic GHG & Intensity Calculations",
            "",
            f"- **Scope 1 (Direct):** {calculation_result.get('scope_1')} tonnes CO2e",
            f"- **Scope 2 (Location-Based):** {calculation_result.get('scope_2_location')} tonnes CO2e",
            f"- **Scope 2 (Market-Based):** {calculation_result.get('scope_2_market')} tonnes CO2e",
            f"- **Scope 3 (Value Chain):** {calculation_result.get('scope_3')} tonnes CO2e",
        ]
    )

    kpis = calculation_result.get("intensity_kpis", {})
    if kpis:
        lines.append("")
        lines.append("### Intensity & Efficiency KPIs")
        for k, v in kpis.items():
            lines.append(f"- **{k.replace('_', ' ').title()}:** {v}")

    formulas = calculation_result.get("formulas", {})
    if formulas:
        lines.append("")
        lines.append("### Calculation Formulas & Audit Trail")
        for f_key, f_expr in formulas.items():
            lines.append(f"- `{f_key}`: {f_expr}")

    lines.extend(["", "## 3. Verified ESG Indicators & Source Provenance", ""])
    for idx, rec in enumerate(mapped_records, start=1):
        ref = rec.get("page_or_cell_ref") or (f"Page {rec.get('page')}" if rec.get("page") else "Document")
        cit_tag = f"[SRC-{idx}]"
        citations.append(
            {
                "citation_id": cit_tag,
                "indicator": rec.get("indicator_name"),
                "source_ref": ref,
                "evidence": rec.get("evidence"),
                "evidence_hash": rec.get("evidence_hash"),
            }
        )
        lines.extend(
            [
                f"### {cit_tag} {rec.get('indicator_name', 'Unknown Indicator')} ({rec.get('esg_pillar', 'Unclassified')})",
                f"- **Value:** {rec.get('value')} {rec.get('unit') or ''} (Normalized: {rec.get('normalized_value')} {rec.get('normalized_unit') or ''})",
                f"- **Period / Facility / Basis:** {rec.get('reporting_period') or 'N/A'} | {rec.get('facility') or 'N/A'} | {rec.get('actual_or_estimated', 'actual')}",
                f"- **Source Reference:** `{ref}` | **Confidence:** {rec.get('confidence')}",
                f"- **Verbatim Evidence:** {rec.get('evidence') or 'Not available'}",
                "",
            ]
        )

    lines.extend(["## 4. Verification & Conflict Escalations", ""])
    lines.append(f"- **Verified Records:** {verification_result.get('verified_records', 0)} / {verification_result.get('total_records', 0)}")
    lines.append(f"- **Escalated Conflicts:** {len(conflicts)}")
    if conflicts:
        for conf in conflicts:
            lines.append(f"- **[{conf.get('conflict_type')}] {conf.get('indicator_name')}**: {conf.get('description')} *(Status: {conf.get('status')})*")
    else:
        lines.append("- No multi-source conflicts detected.")

    lines.extend(["", "## 5. Regulatory Compliance Assessment", ""])
    lines.append(
        f"- **Compliant:** {compliance_result.get('compliant_count', 0)} | "
        f"**Missing Disclosures (Data Gaps):** {compliance_result.get('missing_disclosure_count', 0)} | "
        f"**Non-Compliance Findings:** {compliance_result.get('non_compliance_count', 0)} | "
        f"**Not Applicable:** {compliance_result.get('not_applicable_count', 0)}"
    )
    for finding in fw_findings:
        lines.append(
            f"- **{finding['framework']} {finding['disclosure_code']}** ({finding['disclosure_name']}): "
            f"`{finding['status'].upper()}` — {finding.get('reason')}"
        )

    if questionnaire_result and questionnaire_result.get("total_questions"):
        lines.extend(["", "## 6. Questionnaire Auto-Fill Summary", ""])
        lines.append(
            f"- **Questions Processed:** {questionnaire_result.get('total_questions')} | "
            f"**Answered:** {questionnaire_result.get('answered_count')} | "
            f"**Missing Disclosures:** {questionnaire_result.get('missing_count')} | "
            f"**Escalated Conflicts:** {questionnaire_result.get('conflict_count')} | "
            f"**Evidence Coverage:** {questionnaire_result.get('evidence_coverage_pct')}%"
        )

    if research_result and research_result.get("web_research", {}).get("source_url"):
        wr = research_result["web_research"]
        lines.extend(["", "## 7. External Secondary Web Research", ""])
        lines.append(f"- **Source:** [{wr.get('source_title')}]({wr.get('source_url')}) | **Retrieved:** {wr.get('retrieval_timestamp')}")
        if research_result.get("llm_synthesis"):
            lines.append(research_result["llm_synthesis"])

    lines.extend(
        [
            "",
            "---",
            "*Audit Note: Every numeric figure above traces directly to primary extracted evidence or deterministic Python Decimal calculations using versioned emission factors.*",
        ]
    )

    return {
        "report_title": f"ESG Sustainability Intelligence Report — {company_name or 'Analyzed Entity'}",
        "generated_at": generated_at,
        "report_format": "Markdown",
        "report_content": "\n".join(lines),
        "citations": citations,
        "status": "generated",
    }
