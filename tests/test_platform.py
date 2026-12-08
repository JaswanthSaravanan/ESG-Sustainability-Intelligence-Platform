"""Comprehensive end-to-end test suite covering all 12 agents, universal extraction + OCR,
deterministic calculations, conflict escalation, compliance, hybrid RAG, questionnaire auto-fill,
LangGraph checkpoint failure recovery, and FastAPI integration.
"""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from agents.agent_registry import registry
from agents.calculation_agent import calculate_emissions
from agents.compliance_agent import check_esg_compliance
from agents.esg_extraction_agent import extract_esg_information
from agents.esg_mapping_agent import autofill_questionnaire, load_questionnaire_file, map_esg_records
from agents.orchestrator_agent import resume_esg_workflow
from agents.rag_agent import build_and_deduplicate_chunks, retrieve_esg_evidence
from agents.verification_agent import verify_esg_records
from agents.web_scraping_agent import scrape_esg_webpage
from backend.main import app
from database.db import get_full_run_details, init_db, resolve_conflict_db
from extraction.universal_extractor import extract_any_document

BASE_DIR = Path(__file__).resolve().parent.parent
FIXTURE_DIR = BASE_DIR / "data" / "documents" / "fixtures"
Q_360 = BASE_DIR / "data" / "questionnaires" / "esg_benchmark_360.csv"
SAMPLE_PDF = BASE_DIR / "data" / "documents" / "sample_esg_sustainability_test_report.pdf"


@pytest.fixture(autouse=True)
def _setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_esg.db"
    monkeypatch.setenv("ESG_DB_PATH", str(db_file))
    init_db(db_file)
    yield


def test_12_agents_registered_with_schemas():
    agents = registry.get_agents()
    names = {a["name"] for a in agents}
    expected = {
        "Orchestrator Agent",
        "Planner Agent",
        "Research Agent",
        "Web Search Agent",
        "Web Scraping Agent",
        "Document Extraction Agent",
        "ESG Mapping Agent",
        "RAG Agent",
        "Calculation Agent",
        "Compliance Agent",
        "Verification Agent",
        "Report Generation Agent",
    }
    assert expected == names
    for a in agents:
        assert "required" in a["input_schema"]
        assert isinstance(a["tools"], list) and len(a["tools"]) > 0


def test_universal_extraction_excel_merged_hidden_formula():
    xlsx_path = FIXTURE_DIR / "horizon_esg_workbook.xlsx"
    res = extract_any_document(str(xlsx_path))
    assert res["file_type"] == "xlsx"
    assert res["pages_or_sheets"] == 2
    assert any(s["is_hidden"] for s in res["sheet_summaries"])
    assert "Hidden_Social_Gov_Audit" in res["extracted_text"]
    assert "6200" in res["extracted_text"]  # formula =SUM(C5:C6) -> 4000+2200
    assert "Horizon CleanTech Ltd" in res["extracted_text"]  # merged cell A1:E1 propagated


def test_universal_extraction_docx():
    docx_path = FIXTURE_DIR / "horizon_esg_supplement.docx"
    res = extract_any_document(str(docx_path))
    assert res["file_type"] == "docx"
    assert len(res["structured_rows"]) == 3
    assert "Training hours" in res["extracted_text"]


def test_universal_extraction_ocr_scanned_pdf():
    pdf_path = FIXTURE_DIR / "scanned_utility_invoice.pdf"
    res = extract_any_document(str(pdf_path))
    assert res["is_scanned"] is True
    assert res["ocr_used"] is True
    assert "4500" in res["extracted_text"]
    assert "9500" in res["extracted_text"]


def test_deterministic_calculations_and_unit_conversions():
    records = [
        {"category": "Emissions", "keyword": "scope 1", "value": "50000", "unit": "kg CO2e", "confidence": 0.9},
        {"category": "Emissions", "keyword": "scope 3", "value": "200", "unit": "tonnes CO2e", "confidence": 0.9},
        {"category": "Energy", "keyword": "electricity consumption", "value": "1000000", "unit": "kWh", "confidence": 0.9},
        {"category": "Energy", "keyword": "renewable energy consumption", "value": "400", "unit": "MWh", "confidence": 0.9},
        {"category": "Waste", "keyword": "waste generated", "value": "100", "unit": "tonnes", "confidence": 0.9},
        {"category": "Waste", "keyword": "recycled waste", "value": "75", "unit": "tonnes", "confidence": 0.9},
    ]
    calc = calculate_emissions(records, grid_region="india")
    # 50,000 kg CO2e = 50 tonnes CO2e; 1,000,000 kWh = 1,000 MWh * 0.727 (CEA India) = 727 tCO2e
    assert calc["scope_1"] == 50.0
    assert calc["scope_2_location"] == 727.0
    assert calc["scope_2_market"] == 288.0  # (1000 - 400) * 0.48
    assert calc["scope_3"] == 200.0
    assert calc["total_location_based"] == 977.0
    assert calc["intensity_kpis"]["renewable_energy_share_pct"] == 40.0
    assert calc["intensity_kpis"]["waste_recycling_rate_pct"] == 75.0
    assert len(calc["unit_conversions"]) >= 2


def test_multi_dimensional_conflict_escalation_and_approval():
    records = [
        {
            "indicator_id": "ENV-EMISSIONS-001",
            "indicator_name": "Scope 1 Emissions",
            "category": "Emissions",
            "keyword": "scope 1",
            "value": "320",
            "unit": "tonnes CO2e",
            "reporting_period": "2025",
            "facility": "Bengaluru Campus",
            "boundary": "facility:Bengaluru Campus",
            "actual_or_estimated": "actual",
            "evidence": "Metered Scope 1 = 320 tonnes CO2e at Bengaluru Campus in 2025",
            "page_or_cell_ref": "Workbook!C5",
        },
        {
            "indicator_id": "ENV-EMISSIONS-001",
            "indicator_name": "Scope 1 Emissions",
            "category": "Emissions",
            "keyword": "scope 1",
            "value": "510",
            "unit": "tonnes CO2e",
            "reporting_period": "2024",
            "facility": "Global",
            "boundary": "consolidated_group",
            "actual_or_estimated": "estimated",
            "evidence": "Estimated Scope 1 = 510 tonnes CO2e Consolidated 2024",
            "page_or_cell_ref": "Memo!T1R2",
        },
    ]
    ver = verify_esg_records(records)
    c_types = {c["conflict_type"] for c in ver["conflicts"]}
    assert {"period_mismatch", "boundary_mismatch", "actual_vs_estimated", "value_discrepancy"}.issubset(c_types)
    assert all(c["status"] == "escalated" for c in ver["conflicts"])


def test_compliance_distinguishes_missing_vs_noncompliance():
    mapped = [
        {
            "metric_id": "m1",
            "indicator_id": "ENV-EMISSIONS-001",
            "indicator_name": "Scope 1 Emissions",
            "keyword": "scope 1",
            "value": "450",
            "unit": "tonnes CO2e",
            "page": 1,
            "evidence": "Scope 1 was 450 tonnes CO2e",
            "mapping_status": "mapped",
        },
        {
            "metric_id": "m2",
            "indicator_id": "ENV-EMISSIONS-002",
            "indicator_name": "Scope 2 Emissions (Location-Based)",
            "keyword": "scope 2",
            "value": "780",
            "unit": "tonnes CO2e",
            "page": 1,
            "evidence": "Scope 2 was 780 tonnes CO2e",
            "mapping_status": "mapped",
        },
    ]
    comp = check_esg_compliance(
        mapped,
        selected_frameworks=["GHG Protocol", "ESRS", "BRSR"],
        applicability_profile={"jurisdiction": "India", "is_listed": True},
    )
    by_code = {f["disclosure_code"]: f["status"] for f in comp["framework_findings"]}
    assert by_code["GHG-S1"] == "compliant"
    assert by_code["GHG-S2-DUAL"] == "non_compliance"  # missing Scope 2 Market-Based dual reporting
    assert by_code["BRSR-P6-E1"] == "missing_disclosure"  # energy data gap
    assert by_code["ESRS-E1-5"] == "not_applicable"  # EU ESRS not applicable for India-only profile


def test_hybrid_rag_primary_secondary_and_dedup():
    recs = [
        {"metric_id": "m1", "category": "Emissions", "keyword": "scope 1", "value": "450", "unit": "tonnes CO2e", "reporting_period": "2025", "facility": "Chennai Plant", "source_type": "primary", "page": 1, "evidence": "Scope 1 greenhouse gas emissions were 450 tonnes CO2e in 2025 at Chennai Plant."},
        {"metric_id": "m2", "category": "Emissions", "keyword": "scope 1", "value": "450", "unit": "tonnes CO2e", "reporting_period": "2025", "facility": "Chennai Plant", "source_type": "primary", "page": 2, "evidence": "Scope 1 greenhouse gas emissions were 450 tonnes CO2e in 2025 at Chennai Plant."},
    ]
    web = [{"title": "Blog", "url": "https://example.com/esg", "published_date": "2025", "retrieval_timestamp": "2026-12-07T00:00:00Z", "content": "Industry commentary on Scope 1 greenhouse gas emissions accounting."}]
    rag = retrieve_esg_evidence("Scope 1 emissions", recs, web_sources=web, filters={"period": "2025"})
    assert rag["duplicate_chunks_detected"] >= 1
    assert rag["independent_confirmations"] == 1
    assert len(rag["primary_evidence"]) >= 1
    assert len(rag["secondary_evidence"]) >= 1


def test_robots_txt_enforcement():
    robots_resp = Mock(status_code=200, text="User-agent: *\nDisallow: /private-esg\n")
    with patch("agents.web_scraping_agent.requests.get", return_value=robots_resp):
        res = scrape_esg_webpage("https://example.org/private-esg/report.html")
    assert res["robots_allowed"] is False
    assert res["status"] == "failed"
    assert "robots.txt" in res["error"]


def test_schema_agnostic_360_questionnaire_autofill():
    doc = extract_any_document(str(SAMPLE_PDF))
    recs = extract_esg_information(doc["extracted_text"], doc["page_evidence"], use_llm_enrichment=False)
    mapped = map_esg_records(recs)["mapping_results"]
    calc = calculate_emissions(mapped)
    q_rows, cols = load_questionnaire_file(str(Q_360))
    assert cols["question_text"] == "Disclosure_Prompt"
    assert len(q_rows) == 360
    qa = autofill_questionnaire(q_rows, mapped, calculation_result=calc)
    assert qa["total_questions"] == 360
    assert qa["answered_count"] >= 180
    assert qa["missing_count"] >= 50  # refuses to fabricate ungrounded disclosures


def test_langgraph_checkpoint_failure_and_resume():
    doc = extract_any_document(str(SAMPLE_PDF))
    failed_res = registry.execute_agent(
        "Orchestrator Agent",
        {
            "task": "Test failure injection and checkpoint resume",
            "extracted_text": doc["extracted_text"],
            "page_evidence": doc["page_evidence"],
            "web_research": False,
            "failure_injection_agent": "Verification Agent",
        },
    )
    run_id = failed_res["run_id"]
    assert failed_res["status"] == "failed"
    assert any(e["agent"] == "Verification Agent" for e in failed_res["errors"])

    resumed_res = resume_esg_workflow(run_id, registry)
    assert resumed_res["status"] == "completed"
    details = get_full_run_details(run_id)
    assert any(a["action"] == "resumed" for a in details["approval_history"])
    assert details["report"].get("report_content")


def test_fastapi_end_to_end_api():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["registered_agents"] == 12

    with open(FIXTURE_DIR / "horizon_esg_workbook.xlsx", "rb") as f_xl, open(
        FIXTURE_DIR / "horizon_esg_supplement.docx", "rb"
    ) as f_dx, open(Q_360, "rb") as f_q:
        resp = client.post(
            "/workflows/run",
            files=[
                ("files", ("horizon_esg_workbook.xlsx", f_xl, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")),
                ("files", ("horizon_esg_supplement.docx", f_dx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                ("questionnaire", ("esg_benchmark_360.csv", f_q, "text/csv")),
            ],
            data={"task": "End to end API test", "web_research": "false"},
        )
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run_id"]
    assert body["workflow_status"] == "completed"
    assert len(body["details"]["conflicts"]) >= 1

    # Human conflict resolution via API
    cid = body["details"]["conflicts"][0]["conflict_id"]
    r_conf = client.post(
        f"/conflicts/{cid}/resolve",
        json={"action": "approved", "actor": "Pytest Auditor", "selected_value": "320 tonnes CO2e", "comment": "Verified metered reading"},
    )
    assert r_conf.status_code == 200
    assert r_conf.json()["status"] == "approved"

    # CSV export
    exp = client.get(f"/workflows/{run_id}/questionnaire/export")
    assert exp.status_code == 200
    assert "Item_Ref" in exp.text or "ESG-Q-0001" in exp.text
