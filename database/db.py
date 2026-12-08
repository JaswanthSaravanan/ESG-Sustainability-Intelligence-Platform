"""SQLite persistence layer for the ESG Sustainability Intelligence Platform."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "esg_platform.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    """Generate a compact traceable ID with a semantic prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_db_path() -> Path:
    """Resolve the active SQLite database path from environment or default."""
    env_path = os.getenv("ESG_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def init_db(db_path: Optional[Path] = None) -> Path:
    """Create database tables from schema.sql if they do not yet exist."""
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(str(path)) as conn:
        conn.executescript(schema_sql)
        conn.commit()
    return path


@contextmanager
def get_conn(db_path: Optional[Path] = None):
    """Yield an initialized SQLite connection with Row dict-like access."""
    path = init_db(db_path)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, default=str)


def _loads(value: Optional[str], default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# WORKFLOWS & CHECKPOINTS
# ---------------------------------------------------------------------------

def create_workflow(
    run_id: str,
    task: str,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
    frameworks: Optional[List[str]] = None,
    applicability: Optional[Dict[str, Any]] = None,
    failure_injection_agent: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new workflow run record."""
    started_at = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO workflows (
                run_id, task, company_name, reporting_year,
                frameworks_json, applicability_json, status,
                current_node, last_completed_step, checkpoint_json,
                failure_injection_agent, started_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'running', 'Planner Agent', 0, '{}', ?, ?)
            """,
            (
                run_id,
                task,
                company_name,
                reporting_year,
                _dumps(frameworks or ["BRSR", "GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"]),
                _dumps(applicability or {}),
                failure_injection_agent,
                started_at,
            ),
        )
    return {"run_id": run_id, "status": "running", "started_at": started_at}


def update_workflow_checkpoint(
    run_id: str,
    current_node: str,
    last_completed_step: int,
    checkpoint_state: Dict[str, Any],
    status: Optional[str] = None,
    error: Optional[str] = None,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
) -> None:
    """Persist intermediate workflow state so execution can resume after failure."""
    fields = [
        "current_node = ?",
        "last_completed_step = ?",
        "checkpoint_json = ?",
    ]
    params: List[Any] = [current_node, last_completed_step, _dumps(checkpoint_state)]
    if status is not None:
        fields.append("status = ?")
        params.append(status)
        if status in ("completed", "completed_with_errors", "failed"):
            fields.append("completed_at = ?")
            params.append(utc_now())
    if error is not None:
        fields.append("error = ?")
        params.append(error)
    if company_name:
        fields.append("company_name = ?")
        params.append(company_name)
    if reporting_year:
        fields.append("reporting_year = ?")
        params.append(reporting_year)
    params.append(run_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE workflows SET {', '.join(fields)} WHERE run_id = ?", params)


def clear_failure_injection(run_id: str) -> None:
    """Clear failure injection flag before resuming a failed workflow."""
    with get_conn() as conn:
        conn.execute("UPDATE workflows SET failure_injection_agent = NULL, error = NULL WHERE run_id = ?", (run_id,))


def get_workflow(run_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single workflow run with parsed JSON fields."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM workflows WHERE run_id = ?", (run_id,)).fetchone()
    if not row:
        return None
    data = dict(row)
    data["frameworks"] = _loads(data.pop("frameworks_json", "[]"), [])
    data["applicability"] = _loads(data.pop("applicability_json", "{}"), {})
    data["checkpoint"] = _loads(data.pop("checkpoint_json", "{}"), {})
    return data


def list_workflows(limit: int = 25) -> List[Dict[str, Any]]:
    """Return recent workflow runs ordered newest-first."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT run_id, task, company_name, reporting_year, status, current_node, last_completed_step, started_at, completed_at, error FROM workflows ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# AGENT EXECUTION & LLM/TOOL OBSERVABILITY
# ---------------------------------------------------------------------------

def record_agent_execution(
    exec_id: str,
    run_id: str,
    agent_name: str,
    step_order: int,
    status: str,
    started_at: str,
    completed_at: Optional[str] = None,
    duration_ms: float = 0.0,
    retries: int = 0,
    input_summary: Optional[Dict[str, Any]] = None,
    output_summary: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Insert or update an agent execution trace record."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO agent_executions (
                exec_id, run_id, agent_name, step_order, status,
                input_summary, output_summary, started_at, completed_at,
                duration_ms, retries, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                exec_id,
                run_id,
                agent_name,
                step_order,
                status,
                _dumps(input_summary or {}),
                _dumps(output_summary or {}),
                started_at,
                completed_at,
                round(duration_ms, 2),
                retries,
                error,
            ),
        )


def record_llm_tool_call(
    run_id: Optional[str],
    exec_id: Optional[str],
    agent_name: str,
    call_type: str,
    provider: str,
    model_or_tool: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    latency_ms: float = 0.0,
    cost_usd: float = 0.0,
    retries: int = 0,
    status: str = "success",
    error: Optional[str] = None,
) -> str:
    """Persist an LLM or external tool call telemetry record."""
    call_id = new_id("call")
    if not run_id:
        return call_id
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO llm_tool_calls (
                call_id, run_id, exec_id, agent_name, call_type, provider,
                model_or_tool, input_tokens, output_tokens, total_tokens,
                latency_ms, cost_usd, retries, status, error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_id,
                run_id,
                exec_id,
                agent_name,
                call_type,
                provider,
                model_or_tool,
                input_tokens,
                output_tokens,
                total_tokens or (input_tokens + output_tokens),
                round(latency_ms, 2),
                round(cost_usd, 6),
                retries,
                status,
                error,
                utc_now(),
            ),
        )
    return call_id


def get_observability_summary(run_id: Optional[str] = None) -> Dict[str, Any]:
    """Return aggregated agent execution timeline, token usage, latency, cost, retries, and errors."""
    with get_conn() as conn:
        if run_id:
            exec_rows = conn.execute(
                "SELECT * FROM agent_executions WHERE run_id = ? ORDER BY step_order ASC, started_at ASC",
                (run_id,),
            ).fetchall()
            call_rows = conn.execute(
                "SELECT * FROM llm_tool_calls WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
        else:
            exec_rows = conn.execute(
                "SELECT * FROM agent_executions ORDER BY started_at DESC LIMIT 200"
            ).fetchall()
            call_rows = conn.execute(
                "SELECT * FROM llm_tool_calls ORDER BY created_at DESC LIMIT 200"
            ).fetchall()

    executions = [dict(r) for r in exec_rows]
    calls = [dict(r) for r in call_rows]
    total_tokens = sum(c["total_tokens"] or 0 for c in calls)
    total_input_tokens = sum(c["input_tokens"] or 0 for c in calls)
    total_output_tokens = sum(c["output_tokens"] or 0 for c in calls)
    total_cost = round(sum(c["cost_usd"] or 0.0 for c in calls), 6)
    total_retries = sum(e["retries"] or 0 for e in executions) + sum(c["retries"] or 0 for c in calls)
    total_errors = sum(1 for e in executions if e["status"] == "failed") + sum(
        1 for c in calls if c["status"] == "error"
    )
    total_latency_ms = round(sum(e["duration_ms"] or 0.0 for e in executions), 2)
    return {
        "executions": executions,
        "llm_tool_calls": calls,
        "metrics": {
            "total_agent_runs": len(executions),
            "total_llm_calls": sum(1 for c in calls if c["call_type"] == "llm"),
            "total_tool_calls": sum(1 for c in calls if c["call_type"] == "tool"),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "total_latency_ms": total_latency_ms,
            "total_retries": total_retries,
            "total_errors": total_errors,
        },
    }


# ---------------------------------------------------------------------------
# DOCUMENTS, EVIDENCE, METRICS, CALCULATIONS, CONFLICTS, COMPLIANCE, QA
# ---------------------------------------------------------------------------

def save_document(
    run_id: str,
    filename: str,
    file_type: str,
    file_hash: str,
    pages_or_sheets: int,
    is_scanned: bool = False,
    ocr_used: bool = False,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    doc_id = new_id("doc")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                doc_id, run_id, filename, file_type, file_hash,
                pages_or_sheets, is_scanned, ocr_used, company_name,
                reporting_year, metadata_json, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                run_id,
                filename,
                file_type,
                file_hash,
                pages_or_sheets,
                int(is_scanned),
                int(ocr_used),
                company_name,
                reporting_year,
                _dumps(metadata or {}),
                utc_now(),
            ),
        )
    return doc_id


def save_evidence_chunks(run_id: str, chunks: List[Dict[str, Any]]) -> None:
    if not chunks:
        return
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO evidence_chunks (
                chunk_id, run_id, doc_id, source_type, source_title,
                source_url, retrieval_timestamp, company, period, facility,
                page_or_cell_ref, text, content_hash, is_duplicate,
                duplicate_of_chunk_id, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c["chunk_id"],
                    run_id,
                    c.get("doc_id"),
                    c.get("source_type", "primary"),
                    c.get("source_title"),
                    c.get("source_url"),
                    c.get("retrieval_timestamp"),
                    c.get("company"),
                    c.get("period"),
                    c.get("facility"),
                    c.get("page_or_cell_ref"),
                    c["text"],
                    c["content_hash"],
                    int(bool(c.get("is_duplicate", False))),
                    c.get("duplicate_of_chunk_id"),
                    _dumps(c.get("metadata", {})),
                )
                for c in chunks
            ],
        )


def save_extracted_metrics(run_id: str, metrics: List[Dict[str, Any]], exec_id: Optional[str] = None) -> None:
    if not metrics:
        return
    with get_conn() as conn:
        conn.execute("DELETE FROM extracted_metrics WHERE run_id = ?", (run_id,))
        conn.executemany(
            """
            INSERT INTO extracted_metrics (
                metric_id, run_id, doc_id, category, indicator_id, indicator_name,
                esg_pillar, framework_refs_json, raw_keyword, raw_value, numeric_value,
                unit, normalized_value, normalized_unit, reporting_period, facility,
                boundary, actual_or_estimated, source_type, page_or_cell_ref,
                evidence_text, evidence_hash, confidence, mapping_status, exec_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    m.get("metric_id") or new_id("met"),
                    run_id,
                    m.get("doc_id"),
                    m.get("category", "General"),
                    m.get("indicator_id"),
                    m.get("indicator_name"),
                    m.get("esg_pillar"),
                    _dumps(m.get("framework_refs", [])),
                    m.get("keyword") or m.get("raw_keyword"),
                    str(m.get("value", "")),
                    m.get("numeric_value"),
                    m.get("unit"),
                    m.get("normalized_value"),
                    m.get("normalized_unit"),
                    m.get("reporting_period") or m.get("year"),
                    m.get("facility"),
                    m.get("boundary"),
                    m.get("actual_or_estimated", "actual"),
                    m.get("source_type", "primary"),
                    m.get("page_or_cell_ref") or (f"Page {m['page']}" if m.get("page") else None),
                    m.get("evidence"),
                    m.get("evidence_hash"),
                    m.get("confidence", 0.0),
                    m.get("mapping_status", "unmapped"),
                    m.get("exec_id") or exec_id,
                )
                for m in metrics
            ],
        )


def save_calculation(run_id: str, calc: Dict[str, Any], exec_id: Optional[str] = None) -> str:
    calc_id = calc.get("calc_id") or new_id("calc")
    with get_conn() as conn:
        conn.execute("DELETE FROM calculations WHERE run_id = ?", (run_id,))
        conn.execute(
            """
            INSERT INTO calculations (
                calc_id, run_id, exec_id, scope_1, scope_2_location, scope_2_market,
                scope_3, total_location_based, total_market_based, unit,
                intensity_kpis_json, emission_factor_version, emission_factor_sources_json,
                unit_conversions_json, formulas_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                calc_id,
                run_id,
                exec_id,
                calc.get("scope_1"),
                calc.get("scope_2_location", calc.get("scope_2")),
                calc.get("scope_2_market"),
                calc.get("scope_3"),
                calc.get("total_location_based", calc.get("total_emissions")),
                calc.get("total_market_based"),
                calc.get("unit", "tonnes CO2e"),
                _dumps(calc.get("intensity_kpis", {})),
                calc.get("emission_factor_version"),
                _dumps(calc.get("emission_factor_sources", [])),
                _dumps(calc.get("unit_conversions", [])),
                _dumps(calc.get("formulas", {})),
                calc.get("status", "incomplete"),
                utc_now(),
            ),
        )
    return calc_id


def save_conflicts(run_id: str, conflicts: List[Dict[str, Any]]) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM conflicts WHERE run_id = ?", (run_id,))
        if not conflicts:
            return
        conn.executemany(
            """
            INSERT INTO conflicts (
                conflict_id, run_id, indicator_id, indicator_name, conflict_type,
                severity, description, values_json, status, selected_value,
                resolution_note, approved_by, resolved_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.get("conflict_id") or new_id("conf"),
                    run_id,
                    c.get("indicator_id"),
                    c.get("indicator_name", "Unknown"),
                    c["conflict_type"],
                    c.get("severity", "high"),
                    c["description"],
                    _dumps(c.get("values", [])),
                    c.get("status", "escalated"),
                    c.get("selected_value"),
                    c.get("resolution_note"),
                    c.get("approved_by"),
                    c.get("resolved_at"),
                    utc_now(),
                )
                for c in conflicts
            ],
        )


def resolve_conflict_db(
    conflict_id: str,
    action: str,
    actor: str,
    selected_value: Optional[str] = None,
    comment: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Apply a human-in-the-loop conflict resolution decision and append audit history."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)).fetchone()
        if not row:
            return None
        prev_status = row["status"]
        new_status = action
        resolved_at = utc_now() if action in ("approved", "rejected") else None
        conn.execute(
            """
            UPDATE conflicts
            SET status = ?, selected_value = COALESCE(?, selected_value),
                resolution_note = ?, approved_by = ?, resolved_at = ?
            WHERE conflict_id = ?
            """,
            (new_status, selected_value, comment, actor, resolved_at, conflict_id),
        )
        conn.execute(
            """
            INSERT INTO approval_history (
                approval_id, run_id, target_type, target_id, action,
                actor, comment, previous_state, new_state, created_at
            ) VALUES (?, ?, 'conflict', ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id("appr"), row["run_id"], conflict_id, action, actor, comment, prev_status, new_status, utc_now()),
        )
        updated = conn.execute("SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)).fetchone()
    res = dict(updated)
    res["values"] = _loads(res.pop("values_json", "[]"), [])
    return res


def save_compliance_findings(run_id: str, findings: List[Dict[str, Any]]) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM compliance_findings WHERE run_id = ?", (run_id,))
        if not findings:
            return
        conn.executemany(
            """
            INSERT INTO compliance_findings (
                finding_id, run_id, framework, disclosure_code, disclosure_name,
                esg_pillar, applicability, materiality, status, reason, linked_metric_ids_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    f.get("finding_id") or new_id("comp"),
                    run_id,
                    f["framework"],
                    f["disclosure_code"],
                    f["disclosure_name"],
                    f.get("esg_pillar"),
                    f.get("applicability", "applicable"),
                    f.get("materiality", "material"),
                    f["status"],
                    f.get("reason"),
                    _dumps(f.get("linked_metric_ids", [])),
                )
                for f in findings
            ],
        )


def save_questionnaire_results(
    run_id: str,
    filename: str,
    detected_columns: Dict[str, Any],
    answers: List[Dict[str, Any]],
) -> str:
    questionnaire_id = new_id("qst")
    answered_count = sum(1 for a in answers if a["status"] in ("answered", "approved"))
    missing_count = sum(1 for a in answers if a["status"] == "missing_disclosure")
    conflict_count = sum(1 for a in answers if a["status"] == "conflict_escalated")
    confidences = [float(a.get("confidence", 0.0) or 0.0) for a in answers]
    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO questionnaires (
                questionnaire_id, run_id, filename, total_questions,
                answered_count, missing_count, conflict_count, avg_confidence,
                detected_columns_json, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                questionnaire_id,
                run_id,
                filename,
                len(answers),
                answered_count,
                missing_count,
                conflict_count,
                avg_conf,
                _dumps(detected_columns),
                utc_now(),
            ),
        )
        conn.executemany(
            """
            INSERT INTO questionnaire_answers (
                answer_id, questionnaire_id, run_id, row_index, question_id,
                section, framework_hint, question_text, mapped_indicator_id,
                answer_value, answer_unit, confidence, status, source_reference,
                source_type, evidence_excerpt, calculation_id, exec_id,
                approval_status, audit_lineage_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    a.get("answer_id") or new_id("ans"),
                    questionnaire_id,
                    run_id,
                    a["row_index"],
                    a.get("question_id"),
                    a.get("section"),
                    a.get("framework_hint"),
                    a["question_text"],
                    a.get("mapped_indicator_id"),
                    a.get("answer_value"),
                    a.get("answer_unit"),
                    a.get("confidence", 0.0),
                    a["status"],
                    a.get("source_reference"),
                    a.get("source_type"),
                    a.get("evidence_excerpt"),
                    a.get("calculation_id"),
                    a.get("exec_id"),
                    a.get("approval_status", "pending_review"),
                    _dumps(a.get("audit_lineage", {})),
                )
                for a in answers
            ],
        )
    return questionnaire_id


def approve_questionnaire_answer_db(
    answer_id: str,
    action: str,
    actor: str,
    override_value: Optional[str] = None,
    comment: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Approve or reject an auto-filled questionnaire answer with full audit trail."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM questionnaire_answers WHERE answer_id = ?", (answer_id,)).fetchone()
        if not row:
            return None
        prev_state = row["approval_status"]
        new_status = "approved" if action == "approved" else "rejected"
        ans_status = "approved" if action == "approved" else row["status"]
        conn.execute(
            """
            UPDATE questionnaire_answers
            SET approval_status = ?, status = ?, answer_value = COALESCE(?, answer_value),
                approved_by = ?, approved_at = ?
            WHERE answer_id = ?
            """,
            (new_status, ans_status, override_value, actor, utc_now(), answer_id),
        )
        conn.execute(
            """
            INSERT INTO approval_history (
                approval_id, run_id, target_type, target_id, action,
                actor, comment, previous_state, new_state, created_at
            ) VALUES (?, ?, 'questionnaire_answer', ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id("appr"), row["run_id"], answer_id, action, actor, comment, prev_state, new_status, utc_now()),
        )
        updated = conn.execute("SELECT * FROM questionnaire_answers WHERE answer_id = ?", (answer_id,)).fetchone()
    res = dict(updated)
    res["audit_lineage"] = _loads(res.pop("audit_lineage_json", "{}"), {})
    return res


def save_web_sources(run_id: str, sources: List[Dict[str, Any]]) -> None:
    if not sources:
        return
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO web_sources (
                source_id, run_id, query, url, domain, robots_allowed,
                fetch_method, published_date, retrieval_timestamp, title,
                content_length, content_hash, status, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.get("source_id") or new_id("web"),
                    run_id,
                    s.get("query"),
                    s["url"],
                    s.get("domain"),
                    int(bool(s.get("robots_allowed", True))),
                    s.get("fetch_method"),
                    s.get("published_date"),
                    s.get("retrieval_timestamp"),
                    s.get("title"),
                    s.get("content_length", 0),
                    s.get("content_hash"),
                    s.get("status", "unknown"),
                    s.get("error"),
                )
                for s in sources
            ],
        )


def save_report(run_id: str, title: str, fmt: str, content: str, citations: List[Dict[str, Any]]) -> str:
    report_id = new_id("rep")
    with get_conn() as conn:
        conn.execute("DELETE FROM reports WHERE run_id = ?", (run_id,))
        conn.execute(
            """
            INSERT INTO reports (report_id, run_id, report_title, report_format, report_content, citations_json, generated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (report_id, run_id, title, fmt, content, _dumps(citations), utc_now()),
        )
    return report_id


def record_approval_event(
    run_id: str,
    target_type: str,
    target_id: str,
    action: str,
    actor: str,
    comment: Optional[str] = None,
    previous_state: Optional[str] = None,
    new_state: Optional[str] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO approval_history (
                approval_id, run_id, target_type, target_id, action,
                actor, comment, previous_state, new_state, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id("appr"), run_id, target_type, target_id, action, actor, comment, previous_state, new_state, utc_now()),
        )


def get_full_run_details(run_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve complete workflow state, evidence, calculations, conflicts, compliance, QA, lineage, and telemetry."""
    wf = get_workflow(run_id)
    if not wf:
        return None
    with get_conn() as conn:
        docs = [dict(r) for r in conn.execute("SELECT * FROM documents WHERE run_id = ?", (run_id,)).fetchall()]
        metrics = [dict(r) for r in conn.execute("SELECT * FROM extracted_metrics WHERE run_id = ?", (run_id,)).fetchall()]
        chunks = [dict(r) for r in conn.execute("SELECT * FROM evidence_chunks WHERE run_id = ?", (run_id,)).fetchall()]
        calcs = [dict(r) for r in conn.execute("SELECT * FROM calculations WHERE run_id = ?", (run_id,)).fetchall()]
        confs = [dict(r) for r in conn.execute("SELECT * FROM conflicts WHERE run_id = ?", (run_id,)).fetchall()]
        comps = [dict(r) for r in conn.execute("SELECT * FROM compliance_findings WHERE run_id = ?", (run_id,)).fetchall()]
        qsts = [dict(r) for r in conn.execute("SELECT * FROM questionnaires WHERE run_id = ?", (run_id,)).fetchall()]
        qans = [dict(r) for r in conn.execute("SELECT * FROM questionnaire_answers WHERE run_id = ? ORDER BY row_index ASC", (run_id,)).fetchall()]
        webs = [dict(r) for r in conn.execute("SELECT * FROM web_sources WHERE run_id = ?", (run_id,)).fetchall()]
        apprs = [dict(r) for r in conn.execute("SELECT * FROM approval_history WHERE run_id = ? ORDER BY created_at DESC", (run_id,)).fetchall()]
        reps = [dict(r) for r in conn.execute("SELECT * FROM reports WHERE run_id = ?", (run_id,)).fetchall()]

    for m in metrics:
        m["framework_refs"] = _loads(m.pop("framework_refs_json", "[]"), [])
    for c in confs:
        c["values"] = _loads(c.pop("values_json", "[]"), [])
    for cal in calcs:
        cal["intensity_kpis"] = _loads(cal.pop("intensity_kpis_json", "{}"), {})
        cal["emission_factor_sources"] = _loads(cal.pop("emission_factor_sources_json", "[]"), [])
        cal["unit_conversions"] = _loads(cal.pop("unit_conversions_json", "[]"), [])
        cal["formulas"] = _loads(cal.pop("formulas_json", "{}"), {})
    for qa in qans:
        qa["audit_lineage"] = _loads(qa.pop("audit_lineage_json", "{}"), {})

    obs = get_observability_summary(run_id)
    return {
        "workflow": wf,
        "documents": docs,
        "extracted_metrics": metrics,
        "evidence_chunks": chunks,
        "calculation": calcs[0] if calcs else {},
        "conflicts": confs,
        "compliance_findings": comps,
        "questionnaires": qsts,
        "questionnaire_answers": qans,
        "web_sources": webs,
        "approval_history": apprs,
        "report": reps[0] if reps else {},
        "observability": obs,
    }
