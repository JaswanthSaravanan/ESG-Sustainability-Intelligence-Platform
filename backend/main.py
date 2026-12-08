"""FastAPI Backend for the ESG Sustainability Intelligence Platform."""

import io
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agents.agent_registry import registry
from agents.esg_mapping_agent import load_questionnaire_file
from agents.orchestrator_agent import resume_esg_workflow
from agents.rag_agent import retrieve_esg_evidence
from database.db import (
    approve_questionnaire_answer_db,
    get_full_run_details,
    get_observability_summary,
    init_db,
    list_workflows,
    new_id,
    resolve_conflict_db,
    save_document,
)
from extraction.universal_extractor import extract_any_document
from services.llm_service import get_default_model, is_llm_configured

init_db()

app = FastAPI(
    title="ESG Sustainability Intelligence Platform",
    description="Autonomous Multi-Agent AI for ESG Reporting, Questionnaire Intelligence, Calculations & Audit Lineage",
    version="2.0.0",
)

UPLOAD_FOLDER = Path("data/documents/uploads")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


class ConflictResolutionRequest(BaseModel):
    action: str  # 'approved' | 'evidence_requested' | 'rejected'
    actor: str = "ESG Reviewer"
    selected_value: Optional[str] = None
    comment: Optional[str] = None


class AnswerApprovalRequest(BaseModel):
    action: str  # 'approved' | 'rejected'
    actor: str = "ESG Reviewer"
    override_value: Optional[str] = None
    comment: Optional[str] = None


class RagQueryRequest(BaseModel):
    question: str
    top_k: int = 5
    period: Optional[str] = None
    company: Optional[str] = None
    facility: Optional[str] = None
    source_type: Optional[str] = None


@app.get("/")
def home():
    return {
        "message": "Welcome to ESG Sustainability Intelligence Platform",
        "status": "Running",
        "version": "2.0.0",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "ESG Sustainability Intelligence Platform",
        "backend": "FastAPI + LangGraph",
        "registered_agents": len(registry.get_agents()),
        "llm_configured": is_llm_configured(),
        "llm_model": get_default_model(),
    }


@app.get("/agents")
def get_registered_agents():
    agents = registry.get_agents()
    return {"total_agents": len(agents), "agents": agents}


@app.get("/agent-logs")
def get_agent_logs():
    logs = registry.get_logs()
    return {"total_logs": len(logs), "logs": logs}


@app.get("/observability")
def observability(run_id: Optional[str] = None):
    return get_observability_summary(run_id=run_id)


@app.get("/workflows")
def get_workflows(limit: int = 25):
    return {"workflows": list_workflows(limit=limit)}


@app.get("/workflows/{run_id}")
def get_workflow_detail(run_id: str):
    details = get_full_run_details(run_id)
    if not details:
        raise HTTPException(status_code=404, detail=f"Workflow '{run_id}' not found")
    return details


@app.post("/workflows/run")
def run_workflow(
    files: List[UploadFile] = File(...),
    questionnaire: Optional[UploadFile] = File(None),
    task: str = Form("Extract ESG metrics, verify conflicts, calculate Scope 1-3 emissions, evaluate compliance, and generate report"),
    web_research: bool = Form(False),
    frameworks: str = Form("BRSR,GRI,IFRS S1/S2,ESRS,GHG Protocol"),
    jurisdiction: str = Form("Global"),
    is_listed: bool = Form(True),
    grid_region: str = Form("india"),
    revenue_usd_million: Optional[float] = Form(None),
    failure_injection_agent: Optional[str] = Form(None),
):
    """Run an end-to-end multi-document ESG workflow with optional 300-1,000Q questionnaire and failure injection."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one ESG document must be uploaded")

    run_id = new_id("run")
    run_upload_dir = UPLOAD_FOLDER / run_id
    run_upload_dir.mkdir(parents=True, exist_ok=True)

    combined_texts: List[str] = []
    combined_evidence: List[Dict[str, Any]] = []
    combined_rows: List[Dict[str, Any]] = []
    detected_company: Optional[str] = None
    detected_year: Optional[str] = None
    parsed_docs: List[Dict[str, Any]] = []

    try:
        for upload in files:
            if not upload.filename:
                continue
            dest = run_upload_dir / os.path.basename(upload.filename)
            with open(dest, "wb") as buf:
                shutil.copyfileobj(upload.file, buf)
            upload.file.close()

            extracted = extract_any_document(str(dest))
            parsed_docs.append(extracted)
            combined_texts.append(f"\n=== Document: {extracted['filename']} ===\n" + extracted.get("extracted_text", ""))
            for blk in extracted.get("page_evidence", []):
                blk_copy = dict(blk)
                blk_copy["page_or_cell_ref"] = f"{extracted['filename']} | {blk_copy.get('page_or_cell_ref', 'Page 1')}"
                combined_evidence.append(blk_copy)
            combined_rows.extend(extracted.get("structured_rows", []))
            if not detected_company and extracted.get("company_name"):
                detected_company = extracted["company_name"]
            if not detected_year and extracted.get("reporting_year"):
                detected_year = extracted["reporting_year"]

        merged_text = "\n".join(combined_texts).strip()
        if not merged_text:
            raise HTTPException(status_code=400, detail="No readable text or OCR output extracted from uploaded files")

        q_rows: List[Dict[str, Any]] = []
        q_cols: Dict[str, Any] = {}
        q_filename: Optional[str] = None
        if questionnaire is not None and questionnaire.filename:
            q_filename = os.path.basename(questionnaire.filename)
            q_dest = run_upload_dir / q_filename
            with open(q_dest, "wb") as qbuf:
                shutil.copyfileobj(questionnaire.file, qbuf)
            questionnaire.file.close()
            q_rows, q_cols = load_questionnaire_file(str(q_dest))

        fw_list = [f.strip() for f in frameworks.split(",") if f.strip()]
        intensity_denoms = {"revenue_usd_million": revenue_usd_million} if revenue_usd_million else {}

        workflow_result = registry.execute_agent(
            "Orchestrator Agent",
            {
                "run_id": run_id,
                "task": task,
                "extracted_text": merged_text,
                "page_evidence": combined_evidence,
                "structured_rows": combined_rows,
                "web_research": web_research,
                "company_name": detected_company,
                "reporting_year": detected_year,
                "frameworks": fw_list,
                "applicability": {
                    "frameworks": fw_list,
                    "jurisdiction": jurisdiction,
                    "is_listed": is_listed,
                },
                "grid_region": grid_region,
                "intensity_denominators": intensity_denoms,
                "questionnaire_filename": q_filename,
                "questionnaire_columns": q_cols,
                "questionnaire_rows": q_rows,
                "failure_injection_agent": failure_injection_agent.strip() if failure_injection_agent and failure_injection_agent.strip() != "None" else None,
            },
            run_id=run_id,
            step_order=0,
        )

        # Persist document records after workflow creates the parent workflow row
        for doc_info in parsed_docs:
            save_document(
                run_id=run_id,
                filename=doc_info["filename"],
                file_type=doc_info["file_type"],
                file_hash=doc_info["file_hash"],
                pages_or_sheets=doc_info["pages_or_sheets"],
                is_scanned=doc_info["is_scanned"],
                ocr_used=doc_info["ocr_used"],
                company_name=doc_info.get("company_name") or detected_company,
                reporting_year=doc_info.get("reporting_year") or detected_year,
            )

        full_details = get_full_run_details(run_id)
        return {
            "run_id": run_id,
            "workflow_status": workflow_result.get("status"),
            "execution_trace": workflow_result.get("execution_trace", []),
            "workflow_errors": workflow_result.get("errors", []),
            "results": workflow_result.get("results", {}),
            "details": full_details,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Workflow processing failed: {error}")


@app.post("/workflows/{run_id}/resume")
def resume_workflow_endpoint(run_id: str):
    """Resume a failed workflow cleanly from its SQLite checkpoint."""
    try:
        res = resume_esg_workflow(run_id=run_id, registry=registry)
        details = get_full_run_details(run_id)
        return {
            "run_id": run_id,
            "workflow_status": res.get("status"),
            "execution_trace": res.get("execution_trace", []),
            "workflow_errors": res.get("errors", []),
            "details": details,
        }
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Resume failed: {err}")


@app.post("/workflows/{run_id}/rag-query")
def query_rag_evidence(run_id: str, payload: RagQueryRequest):
    """Run filtered Hybrid RAG query against persisted run evidence."""
    details = get_full_run_details(run_id)
    if not details:
        raise HTTPException(status_code=404, detail=f"Workflow '{run_id}' not found")
    filters = {
        k: v
        for k, v in {
            "period": payload.period,
            "company": payload.company,
            "facility": payload.facility,
            "source_type": payload.source_type,
        }.items()
        if v
    }
    res = retrieve_esg_evidence(
        question=payload.question,
        esg_records=details.get("extracted_metrics", []),
        top_k=payload.top_k,
        page_evidence=[
            {
                "text": c["text"],
                "page_or_cell_ref": c.get("page_or_cell_ref"),
                "page": None,
            }
            for c in details.get("evidence_chunks", [])
            if c.get("source_type") == "primary"
        ],
        filters=filters,
    )
    return res


@app.post("/conflicts/{conflict_id}/resolve")
def resolve_conflict(conflict_id: str, payload: ConflictResolutionRequest):
    updated = resolve_conflict_db(
        conflict_id=conflict_id,
        action=payload.action,
        actor=payload.actor,
        selected_value=payload.selected_value,
        comment=payload.comment,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Conflict '{conflict_id}' not found")
    return updated


@app.post("/questionnaire-answers/{answer_id}/approve")
def approve_answer(answer_id: str, payload: AnswerApprovalRequest):
    updated = approve_questionnaire_answer_db(
        answer_id=answer_id,
        action=payload.action,
        actor=payload.actor,
        override_value=payload.override_value,
        comment=payload.comment,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Answer '{answer_id}' not found")
    return updated


@app.get("/workflows/{run_id}/questionnaire/export")
def export_questionnaire_csv(run_id: str):
    details = get_full_run_details(run_id)
    if not details or not details.get("questionnaire_answers"):
        raise HTTPException(status_code=404, detail="No questionnaire answers found for this workflow")
    df = pd.DataFrame(details["questionnaire_answers"])
    export_cols = [
        c
        for c in [
            "question_id",
            "section",
            "framework_hint",
            "question_text",
            "mapped_indicator_id",
            "answer_value",
            "answer_unit",
            "confidence",
            "status",
            "source_reference",
            "source_type",
            "evidence_excerpt",
            "approval_status",
            "approved_by",
        ]
        if c in df.columns
    ]
    buf = io.StringIO()
    df[export_cols].to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=esg_questionnaire_{run_id}.csv"},
    )


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Backward-compatible single-PDF analysis endpoint."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    run_id = new_id("run")
    run_upload_dir = UPLOAD_FOLDER / run_id
    run_upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = run_upload_dir / os.path.basename(file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        pdf_result = extract_any_document(str(file_path))
        extracted_text = pdf_result["extracted_text"]
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="No readable text found in PDF")

        workflow_result = registry.execute_agent(
            "Orchestrator Agent",
            {
                "run_id": run_id,
                "task": "Analyze uploaded ESG report and research related public ESG information",
                "extracted_text": extracted_text,
                "page_evidence": pdf_result["page_evidence"],
                "structured_rows": pdf_result.get("structured_rows", []),
                "company_name": pdf_result.get("company_name"),
                "reporting_year": pdf_result.get("reporting_year"),
                "web_research": True,
            },
            run_id=run_id,
            step_order=0,
        )

        save_document(
            run_id=run_id,
            filename=pdf_result["filename"],
            file_type=pdf_result["file_type"],
            file_hash=pdf_result["file_hash"],
            pages_or_sheets=pdf_result["pages_or_sheets"],
            is_scanned=pdf_result["is_scanned"],
            ocr_used=pdf_result["ocr_used"],
            company_name=pdf_result.get("company_name"),
            reporting_year=pdf_result.get("reporting_year"),
        )

        results = workflow_result.get("results", {})
        return {
            "run_id": run_id,
            "message": "PDF uploaded and ESG workflow executed",
            "filename": file.filename,
            "pages": pdf_result["pages"],
            "workflow_status": workflow_result.get("status"),
            "total_agents_executed": workflow_result.get("total_agents_executed"),
            "completed_agents": workflow_result.get("completed_agents"),
            "failed_agents": workflow_result.get("failed_agents"),
            "execution_trace": workflow_result.get("execution_trace"),
            "workflow_errors": workflow_result.get("errors"),
            "esg_records_count": len(results.get("esg_records", [])),
            "esg_records": results.get("esg_records", []),
            "emissions_calculation": results.get("calculation", {}),
            "verification_result": results.get("verification", {}),
            "esg_mapping": results.get("esg_mapping", {}),
            "rag_result": results.get("rag", {}),
            "compliance_result": results.get("compliance", {}),
            "report_result": results.get("report", {}),
            "research_result": results.get("research", {}),
            "web_search_result": results.get("web_search", {}),
            "web_scraping_result": results.get("web_scraping", {}),
            "execution_plan": results.get("execution_plan", {}),
            "extracted_text": extracted_text[:5000],
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {str(error)}")
    finally:
        await file.close()
