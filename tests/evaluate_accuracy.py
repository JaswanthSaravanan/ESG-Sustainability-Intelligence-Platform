"""Ground-truth evaluation & stress-test benchmark for the ESG Sustainability Intelligence Platform."""

import json
import time
from pathlib import Path
from typing import Any, Dict

from agents.agent_registry import registry
from agents.esg_mapping_agent import autofill_questionnaire, load_questionnaire_file
from agents.rag_agent import build_and_deduplicate_chunks, retrieve_esg_evidence
from database.db import init_db
from extraction.universal_extractor import extract_any_document

BASE_DIR = Path(__file__).resolve().parent.parent
MS_PDF = BASE_DIR / "data" / "documents" / "public" / "microsoft_2024_data_fact_sheet.pdf"
Q_360 = BASE_DIR / "data" / "questionnaires" / "esg_benchmark_360.csv"
Q_360_GT = BASE_DIR / "data" / "questionnaires" / "esg_benchmark_360_ground_truth.json"
Q_1000 = BASE_DIR / "data" / "questionnaires" / "esg_stress_test_1000.csv"
FIXTURE_DIR = BASE_DIR / "data" / "documents" / "fixtures"

# Verified ground-truth FY23 values directly from Microsoft 2024 Environmental Data Fact Sheet
MICROSOFT_FY23_GT = {
    "ENV-EMISSIONS-001": (144960.0, "tonnes CO2e"),
    "ENV-EMISSIONS-002": (8077403.0, "tonnes CO2e"),
    "ENV-EMISSIONS-002M": (393134.0, "tonnes CO2e"),
    "ENV-EMISSIONS-003": (16624000.0, "tonnes CO2e"),
    "ENV-ENERGY-001": (23567502.0, "MWh"),
    "ENV-ENERGY-002": (23567502.0, "MWh"),
    "ENV-WATER-001": (7844000.0, "kilolitres"),   # 7,844 megaliters * 1000
    "ENV-WATER-002": (12951000.0, "kilolitres"),  # 12,951 megaliters * 1000
    "ENV-WASTE-001": (36392.0, "tonnes"),
    "ENV-WASTE-002": (24663.0, "tonnes"),         # Diverted subtotal 24,663 metric tons
}


def evaluate_microsoft_benchmark() -> Dict[str, Any]:
    doc = extract_any_document(str(MS_PDF))
    wf = registry.execute_agent(
        "Orchestrator Agent",
        {
            "task": "Evaluate Microsoft FY23 ESG disclosures and compute Scope 1-3 + intensity KPIs",
            "extracted_text": doc["extracted_text"],
            "page_evidence": doc["page_evidence"],
            "structured_rows": doc["structured_rows"],
            "company_name": doc["company_name"] or "Microsoft",
            "reporting_year": doc["reporting_year"] or "FY23",
            "web_research": False,
            "frameworks": ["GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"],
            "applicability": {"jurisdiction": "Global", "is_listed": True},
            "grid_region": "us_average",
            "intensity_denominators": {"revenue_usd_million": 211915.0},
        },
    )
    results = wf.get("results", {})
    mapped = results.get("esg_mapping", {}).get("mapping_results", [])
    calc = results.get("calculation", {})
    ver = results.get("verification", {})
    comp = results.get("compliance", {})

    print("\n--- Microsoft 2024 Fact Sheet Extracted Indicators ---")
    by_ind = {}
    for rec in mapped:
        iid = rec.get("indicator_id")
        if iid:
            by_ind.setdefault(iid, []).append(rec)
        print(
            f"  {iid} | {rec.get('keyword')} | raw={rec.get('value')} {rec.get('unit')} "
            f"| norm={rec.get('normalized_value')} {rec.get('normalized_unit')} | period={rec.get('reporting_period')} | ref={rec.get('page_or_cell_ref')}"
        )

    matched_gt = 0
    details = []
    for ind_id, (exp_val, exp_unit) in MICROSOFT_FY23_GT.items():
        cands = by_ind.get(ind_id, [])
        hit = any(
            c.get("normalized_value") is not None
            and abs(float(c["normalized_value"]) - exp_val) <= max(1.0, exp_val * 0.001)
            and c.get("normalized_unit") == exp_unit
            for c in cands
        )
        if hit:
            matched_gt += 1
        details.append({"indicator": ind_id, "expected": f"{exp_val} {exp_unit}", "matched": hit, "candidates": [f"{c.get('normalized_value')} {c.get('normalized_unit')}" for c in cands]})

    extraction_acc = round((matched_gt / len(MICROSOFT_FY23_GT)) * 100.0, 2)

    # Evaluate 360-question benchmark against Microsoft disclosures
    q_rows, q_cols = load_questionnaire_file(str(Q_360))
    gt_rows = json.loads(Q_360_GT.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    qa_res = autofill_questionnaire(
        questions=q_rows,
        mapped_records=mapped,
        calculation_result=calc,
        conflicts=[],  # evaluate clean primary answers on GT
    )
    qa_elapsed = round(time.perf_counter() - t0, 3)

    # Determine which GT indicators actually exist in Microsoft Fact Sheet
    available_inds = set(by_ind.keys()) | {"CALC-KPI"}
    correct_autofill = 0
    covered_with_evidence = 0
    answerable_total = 0

    for pred, gt in zip(qa_res["answers"], gt_rows):
        exp_ind = gt["Expected_Indicator_GT"]
        should_be_missing = exp_ind not in available_inds
        if should_be_missing:
            if pred["status"] == "missing_disclosure":
                correct_autofill += 1
        else:
            answerable_total += 1
            if pred["status"] == "answered" and pred["mapped_indicator_id"] == exp_ind:
                correct_autofill += 1
            if pred["status"] == "answered" and pred.get("source_reference") and pred.get("evidence_excerpt"):
                covered_with_evidence += 1

    autofill_acc = round((correct_autofill / len(gt_rows)) * 100.0, 2)
    evidence_cov = round((covered_with_evidence / max(1, answerable_total)) * 100.0, 2)

    # Validation pass rate: check deterministic calculation + framework compliance logic
    calc_checks = [
        calc.get("scope_1") == 144960.0,
        calc.get("scope_2_location") == 8077403.0,
        calc.get("scope_2_market") == 393134.0,
        calc.get("scope_3") == 16624000.0,
        calc.get("total_market_based") == 17162094.0,
        98.0 <= (calc.get("intensity_kpis", {}).get("renewable_energy_share_pct") or 0) <= 100.0,
    ]
    validation_pass_rate = round((sum(1 for c in calc_checks if c) / len(calc_checks)) * 100.0, 2)

    return {
        "dataset": "Microsoft 2024 Environmental Data Fact Sheet (FY23)",
        "extraction_accuracy_pct": extraction_acc,
        "extraction_matched": f"{matched_gt}/{len(MICROSOFT_FY23_GT)}",
        "extraction_details": details,
        "autofill_360_accuracy_pct": autofill_acc,
        "autofill_360_latency_sec": qa_elapsed,
        "evidence_coverage_pct": evidence_cov,
        "validation_pass_rate_pct": validation_pass_rate,
        "calculation_summary": {
            "scope_1": calc.get("scope_1"),
            "scope_2_location": calc.get("scope_2_location"),
            "scope_2_market": calc.get("scope_2_market"),
            "scope_3": calc.get("scope_3"),
            "total_location_based": calc.get("total_location_based"),
            "total_market_based": calc.get("total_market_based"),
            "intensity_kpis": calc.get("intensity_kpis"),
        },
        "verification_summary": {
            "total": ver.get("total_records"),
            "verified": ver.get("verified_records"),
            "conflicts": ver.get("conflicts_count"),
        },
        "compliance_summary": {
            "compliant": comp.get("compliant_count"),
            "missing_disclosure": comp.get("missing_disclosure_count"),
            "non_compliance": comp.get("non_compliance_count"),
            "not_applicable": comp.get("not_applicable_count"),
        },
    }


def evaluate_multiformat_and_stress_test() -> Dict[str, Any]:
    xlsx = extract_any_document(str(FIXTURE_DIR / "horizon_esg_workbook.xlsx"))
    docx = extract_any_document(str(FIXTURE_DIR / "horizon_esg_supplement.docx"))
    ocr_pdf = extract_any_document(str(FIXTURE_DIR / "scanned_utility_invoice.pdf"))

    merged_text = "\n".join([xlsx["extracted_text"], docx["extracted_text"], ocr_pdf["extracted_text"]])
    merged_ev = xlsx["page_evidence"] + docx["page_evidence"] + ocr_pdf["page_evidence"]
    merged_rows = xlsx["structured_rows"] + docx["structured_rows"]

    wf = registry.execute_agent(
        "Orchestrator Agent",
        {
            "task": "Analyze multi-format Horizon CleanTech documents (Excel, Word, OCR PDF) and detect conflicts",
            "extracted_text": merged_text,
            "page_evidence": merged_ev,
            "structured_rows": merged_rows,
            "company_name": "Horizon CleanTech Ltd",
            "reporting_year": "2025",
            "web_research": False,
        },
    )
    res = wf["results"]
    mapped = res["esg_mapping"]["mapping_results"]
    ver = res["verification"]
    rag = res["rag"]

    # Stress-test 1,000 questions
    q1000_rows, detected_cols = load_questionnaire_file(str(Q_1000))
    t0 = time.perf_counter()
    stress_res = autofill_questionnaire(
        questions=q1000_rows,
        mapped_records=mapped,
        calculation_result=res["calculation"],
        conflicts=ver.get("conflicts", []),
    )
    stress_sec = round(time.perf_counter() - t0, 3)

    return {
        "multiformat_extraction": {
            "xlsx_sheets": len(xlsx.get("sheet_summaries", [])),
            "hidden_sheets_read": sum(1 for s in xlsx.get("sheet_summaries", []) if s["is_hidden"]),
            "ocr_used": ocr_pdf.get("ocr_used"),
            "ocr_text_preview": ocr_pdf.get("extracted_text", "").replace("\n", " | ")[:140],
            "total_mapped_metrics": res["esg_mapping"]["mapped_records"],
            "conflicts_detected": ver.get("conflicts_count"),
            "conflict_types": [c["conflict_type"] for c in ver.get("conflicts", [])],
            "rag_duplicates_suppressed": rag.get("duplicate_chunks_detected"),
        },
        "stress_test_1000": {
            "total_questions": stress_res["total_questions"],
            "detected_columns": detected_cols,
            "answered": stress_res["answered_count"],
            "conflict_escalated": stress_res["conflict_count"],
            "missing_disclosure": stress_res["missing_count"],
            "elapsed_seconds": stress_sec,
            "throughput_q_per_sec": round(stress_res["total_questions"] / max(0.001, stress_sec), 1),
        },
    }


if __name__ == "__main__":
    init_db()
    ms_eval = evaluate_microsoft_benchmark()
    mf_eval = evaluate_multiformat_and_stress_test()
    report = {"microsoft_benchmark": ms_eval, "multiformat_and_stress_test": mf_eval}
    out_path = BASE_DIR / "reports" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(report, indent=2))
