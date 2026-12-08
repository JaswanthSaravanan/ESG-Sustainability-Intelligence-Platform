-- ESG Sustainability Intelligence Platform Database Schema (SQLite)
-- Captures full multi-agent observability, workflow checkpoints, universal document provenance,
-- hybrid RAG evidence deduplication, deterministic calculations, conflict escalations,
-- compliance evaluations, questionnaire auto-fill answers, and end-to-end audit lineage.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS workflows (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    company_name TEXT,
    reporting_year TEXT,
    frameworks_json TEXT DEFAULT '[]',
    applicability_json TEXT DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    current_node TEXT,
    last_completed_step INTEGER DEFAULT 0,
    checkpoint_json TEXT DEFAULT '{}',
    failure_injection_agent TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS agent_executions (
    exec_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    status TEXT NOT NULL,
    input_summary TEXT,
    output_summary TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    duration_ms REAL DEFAULT 0.0,
    retries INTEGER DEFAULT 0,
    error TEXT,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS llm_tool_calls (
    call_id TEXT PRIMARY KEY,
    run_id TEXT,
    exec_id TEXT,
    agent_name TEXT NOT NULL,
    call_type TEXT NOT NULL, -- 'llm' or 'tool'
    provider TEXT,
    model_or_tool TEXT NOT NULL,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    latency_ms REAL DEFAULT 0.0,
    cost_usd REAL DEFAULT 0.0,
    retries INTEGER DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    pages_or_sheets INTEGER DEFAULT 0,
    is_scanned INTEGER DEFAULT 0,
    ocr_used INTEGER DEFAULT 0,
    company_name TEXT,
    reporting_year TEXT,
    metadata_json TEXT DEFAULT '{}',
    uploaded_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence_chunks (
    chunk_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    doc_id TEXT,
    source_type TEXT NOT NULL, -- 'primary' or 'secondary'
    source_title TEXT,
    source_url TEXT,
    retrieval_timestamp TEXT,
    company TEXT,
    period TEXT,
    facility TEXT,
    page_or_cell_ref TEXT,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    is_duplicate INTEGER DEFAULT 0,
    duplicate_of_chunk_id TEXT,
    metadata_json TEXT DEFAULT '{}',
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS extracted_metrics (
    metric_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    doc_id TEXT,
    category TEXT NOT NULL,
    indicator_id TEXT,
    indicator_name TEXT,
    esg_pillar TEXT,
    framework_refs_json TEXT DEFAULT '[]',
    raw_keyword TEXT,
    raw_value TEXT,
    numeric_value REAL,
    unit TEXT,
    normalized_value REAL,
    normalized_unit TEXT,
    reporting_period TEXT,
    facility TEXT,
    boundary TEXT,
    actual_or_estimated TEXT DEFAULT 'actual',
    source_type TEXT DEFAULT 'primary',
    page_or_cell_ref TEXT,
    evidence_text TEXT,
    evidence_hash TEXT,
    confidence REAL DEFAULT 0.0,
    mapping_status TEXT DEFAULT 'unmapped',
    exec_id TEXT,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS calculations (
    calc_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    exec_id TEXT,
    scope_1 REAL,
    scope_2_location REAL,
    scope_2_market REAL,
    scope_3 REAL,
    total_location_based REAL,
    total_market_based REAL,
    unit TEXT DEFAULT 'tonnes CO2e',
    intensity_kpis_json TEXT DEFAULT '{}',
    emission_factor_version TEXT,
    emission_factor_sources_json TEXT DEFAULT '[]',
    unit_conversions_json TEXT DEFAULT '[]',
    formulas_json TEXT DEFAULT '{}',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    indicator_id TEXT,
    indicator_name TEXT NOT NULL,
    conflict_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    description TEXT NOT NULL,
    values_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'escalated',
    selected_value TEXT,
    resolution_note TEXT,
    approved_by TEXT,
    resolved_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS compliance_findings (
    finding_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    framework TEXT NOT NULL,
    disclosure_code TEXT NOT NULL,
    disclosure_name TEXT NOT NULL,
    esg_pillar TEXT,
    applicability TEXT NOT NULL,
    materiality TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    linked_metric_ids_json TEXT DEFAULT '[]',
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS questionnaires (
    questionnaire_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    total_questions INTEGER DEFAULT 0,
    answered_count INTEGER DEFAULT 0,
    missing_count INTEGER DEFAULT 0,
    conflict_count INTEGER DEFAULT 0,
    avg_confidence REAL DEFAULT 0.0,
    detected_columns_json TEXT DEFAULT '{}',
    uploaded_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS questionnaire_answers (
    answer_id TEXT PRIMARY KEY,
    questionnaire_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    row_index INTEGER NOT NULL,
    question_id TEXT,
    section TEXT,
    framework_hint TEXT,
    question_text TEXT NOT NULL,
    mapped_indicator_id TEXT,
    answer_value TEXT,
    answer_unit TEXT,
    confidence REAL DEFAULT 0.0,
    status TEXT NOT NULL,
    source_reference TEXT,
    source_type TEXT,
    evidence_excerpt TEXT,
    calculation_id TEXT,
    exec_id TEXT,
    approval_status TEXT DEFAULT 'pending_review',
    approved_by TEXT,
    approved_at TEXT,
    audit_lineage_json TEXT DEFAULT '{}',
    FOREIGN KEY (questionnaire_id) REFERENCES questionnaires(questionnaire_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS web_sources (
    source_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    query TEXT,
    url TEXT NOT NULL,
    domain TEXT,
    robots_allowed INTEGER DEFAULT 1,
    fetch_method TEXT,
    published_date TEXT,
    retrieval_timestamp TEXT,
    title TEXT,
    content_length INTEGER DEFAULT 0,
    content_hash TEXT,
    status TEXT NOT NULL,
    error TEXT,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approval_history (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    comment TEXT,
    previous_state TEXT,
    new_state TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    report_title TEXT NOT NULL,
    report_format TEXT NOT NULL,
    report_content TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    generated_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflows(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_agent_exec_run ON agent_executions(run_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_tool_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON extracted_metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_chunks_run ON evidence_chunks(run_id);
CREATE INDEX IF NOT EXISTS idx_conflicts_run ON conflicts(run_id);
CREATE INDEX IF NOT EXISTS idx_qa_run ON questionnaire_answers(run_id);
CREATE INDEX IF NOT EXISTS idx_compliance_run ON compliance_findings(run_id);
