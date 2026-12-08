"""Dynamic ESG Multi-Agent Registry with I/O schemas, tools, retry handling, and persisted observability."""

import inspect
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agents.calculation_agent import calculate_emissions
from agents.compliance_agent import check_esg_compliance
from agents.esg_extraction_agent import extract_esg_information
from agents.esg_mapping_agent import map_esg_records
from agents.orchestrator_agent import orchestrate_esg_workflow
from agents.planner_agent import create_esg_execution_plan
from agents.rag_agent import retrieve_esg_evidence
from agents.report_generation_agent import generate_esg_report
from agents.research_agent import research_esg_information
from agents.verification_agent import verify_esg_records
from agents.web_scraping_agent import scrape_esg_webpage
from agents.web_search_agent import search_esg_web
from database.db import new_id, record_agent_execution


class AgentRegistry:
    """Dynamic registry managing all 12 ESG agents, schemas, status, retries, and execution logs."""

    def __init__(self):
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.execution_logs: List[Dict[str, Any]] = []

    def register_agent(
        self,
        name: str,
        description: str,
        function,
        input_schema: Dict[str, Any],
        output_schema: Dict[str, Any],
        tools: Optional[List[str]] = None,
        max_retries: int = 1,
    ) -> None:
        if name in self.agents:
            raise ValueError(f"Agent '{name}' is already registered")
        self.agents[name] = {
            "name": name,
            "description": description,
            "function": function,
            "input_schema": input_schema,
            "output_schema": output_schema,
            "tools": tools or [],
            "max_retries": max_retries,
            "status": "idle",
            "last_run_at": None,
            "last_duration_seconds": None,
            "last_error": None,
        }

    def record_external_failure(
        self,
        name: str,
        error_message: str,
        run_id: Optional[str] = None,
        step_order: int = 0,
    ) -> None:
        """Record a failure triggered outside the direct function body (e.g., checkpointed fault injection)."""
        now_iso = datetime.now(timezone.utc).isoformat()
        if name in self.agents:
            self.agents[name]["status"] = "failed"
            self.agents[name]["last_run_at"] = now_iso
            self.agents[name]["last_error"] = error_message

        log = {
            "exec_id": new_id("exec"),
            "run_id": run_id,
            "agent": name,
            "step_order": step_order,
            "status": "failed",
            "started_at": now_iso,
            "completed_at": now_iso,
            "duration_seconds": 0.0,
            "retries": 0,
            "error": error_message,
        }
        self.execution_logs.append(log)
        if run_id:
            record_agent_execution(
                exec_id=log["exec_id"],
                run_id=run_id,
                agent_name=name,
                step_order=step_order,
                status="failed",
                started_at=now_iso,
                completed_at=now_iso,
                duration_ms=0.0,
                retries=0,
                error=error_message,
            )

    def execute_agent(
        self,
        name: str,
        inputs: Dict[str, Any],
        run_id: Optional[str] = None,
        step_order: int = 0,
    ) -> Any:
        if name not in self.agents:
            raise ValueError(f"Agent '{name}' is not registered")

        agent = self.agents[name]
        exec_id = new_id("exec")
        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()
        agent["status"] = "running"

        required_fields = agent["input_schema"].get("required", [])
        for field in required_fields:
            if field not in inputs:
                err_msg = f"Missing required input: {field}"
                agent["status"] = "failed"
                agent["last_error"] = err_msg
                raise ValueError(err_msg)

        retries_allowed = agent.get("max_retries", 0)
        attempts = 0
        last_error: Optional[Exception] = None

        enriched_inputs = dict(inputs)
        enriched_inputs.setdefault("_run_id", run_id)
        enriched_inputs.setdefault("_exec_id", exec_id)

        try:
            while attempts <= retries_allowed:
                try:
                    sig = inspect.signature(agent["function"])
                    if len(sig.parameters) >= 1:
                        result = agent["function"](enriched_inputs)
                    else:
                        result = agent["function"]()

                    duration_sec = round(time.perf_counter() - start_time, 4)
                    completed_at = datetime.now(timezone.utc).isoformat()
                    agent["status"] = "completed"
                    agent["last_run_at"] = completed_at
                    agent["last_duration_seconds"] = duration_sec
                    agent["last_error"] = None

                    log = {
                        "exec_id": exec_id,
                        "run_id": run_id,
                        "agent": name,
                        "step_order": step_order,
                        "status": "completed",
                        "started_at": started_at,
                        "completed_at": completed_at,
                        "duration_seconds": duration_sec,
                        "retries": attempts,
                        "error": None,
                    }
                    self.execution_logs.append(log)
                    if run_id:
                        record_agent_execution(
                            exec_id=exec_id,
                            run_id=run_id,
                            agent_name=name,
                            step_order=step_order,
                            status="completed",
                            started_at=started_at,
                            completed_at=completed_at,
                            duration_ms=duration_sec * 1000.0,
                            retries=attempts,
                            input_summary={"keys": sorted(inputs.keys())},
                            output_summary={"type": type(result).__name__},
                        )
                    return result
                except Exception as exc:
                    last_error = exc
                    attempts += 1
                    if attempts > retries_allowed:
                        raise
            raise last_error  # pragma: no cover
        except Exception as error:
            duration_sec = round(time.perf_counter() - start_time, 4)
            completed_at = datetime.now(timezone.utc).isoformat()
            agent["status"] = "failed"
            agent["last_run_at"] = completed_at
            agent["last_duration_seconds"] = duration_sec
            agent["last_error"] = str(error)

            log = {
                "exec_id": exec_id,
                "run_id": run_id,
                "agent": name,
                "step_order": step_order,
                "status": "failed",
                "started_at": started_at,
                "completed_at": completed_at,
                "duration_seconds": duration_sec,
                "retries": max(0, attempts - 1),
                "error": str(error),
            }
            self.execution_logs.append(log)
            if run_id:
                record_agent_execution(
                    exec_id=exec_id,
                    run_id=run_id,
                    agent_name=name,
                    step_order=step_order,
                    status="failed",
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_ms=duration_sec * 1000.0,
                    retries=max(0, attempts - 1),
                    input_summary={"keys": sorted(inputs.keys())},
                    error=str(error),
                )
            raise

    def get_agents(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": agent["name"],
                "description": agent["description"],
                "input_schema": agent["input_schema"],
                "output_schema": agent["output_schema"],
                "tools": agent["tools"],
                "status": agent["status"],
                "last_run_at": agent["last_run_at"],
                "last_duration_seconds": agent["last_duration_seconds"],
                "last_error": agent["last_error"],
            }
            for agent in self.agents.values()
        ]

    def get_logs(self) -> List[Dict[str, Any]]:
        return self.execution_logs


registry = AgentRegistry()

# 1. Document Extraction Agent
registry.register_agent(
    name="Document Extraction Agent",
    description="Extracts normalized ESG metrics and provenance across PDF, OCR, Excel, Word, and CSV",
    function=lambda inputs: extract_esg_information(
        inputs["extracted_text"],
        inputs.get("page_evidence"),
        structured_rows=inputs.get("structured_rows"),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
        company_name=inputs.get("company_name"),
        reporting_year=inputs.get("reporting_year"),
    ),
    input_schema={
        "type": "object",
        "required": ["extracted_text"],
        "properties": {
            "extracted_text": {"type": "string"},
            "page_evidence": {"type": "array"},
            "structured_rows": {"type": "array"},
        },
    },
    output_schema={
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "keyword": {"type": "string"},
                "value": {"type": "string"},
                "unit": {"type": ["string", "null"]},
                "reporting_period": {"type": ["string", "null"]},
                "facility": {"type": ["string", "null"]},
                "page_or_cell_ref": {"type": ["string", "null"]},
                "confidence": {"type": "number"},
                "evidence": {"type": "string"},
            },
        },
    },
    tools=["PyMuPDF", "RapidOCR ONNX", "OpenPyXL", "python-docx", "Gemini Multimodal"],
)

# 2. Calculation Agent
registry.register_agent(
    name="Calculation Agent",
    description="Deterministically computes Scope 1, Scope 2 (location & market), Scope 3, and intensity KPIs using Decimal and versioned emission factors",
    function=lambda inputs: calculate_emissions(
        inputs["esg_records"],
        intensity_denominators=inputs.get("intensity_denominators"),
        grid_region=inputs.get("grid_region", "india"),
    ),
    input_schema={
        "type": "object",
        "required": ["esg_records"],
        "properties": {"esg_records": {"type": "array"}, "grid_region": {"type": "string"}},
    },
    output_schema={
        "type": "object",
        "properties": {
            "scope_1": {"type": ["number", "null"]},
            "scope_2_location": {"type": ["number", "null"]},
            "scope_2_market": {"type": ["number", "null"]},
            "scope_3": {"type": ["number", "null"]},
            "total_location_based": {"type": ["number", "null"]},
            "total_market_based": {"type": ["number", "null"]},
            "intensity_kpis": {"type": "object"},
            "emission_factor_version": {"type": "string"},
            "status": {"type": "string"},
        },
    },
    tools=["Python Decimal", "Unit Conversion Engine", "Versioned Emission Factors v2026.1"],
)

# 3. Verification Agent
registry.register_agent(
    name="Verification Agent",
    description="Validates ESG records and escalates period, boundary, unit, actual-vs-estimated, and value conflicts without silent selection",
    function=lambda inputs: verify_esg_records(inputs["esg_records"]),
    input_schema={"type": "object", "required": ["esg_records"], "properties": {"esg_records": {"type": "array"}}},
    output_schema={
        "type": "object",
        "properties": {
            "total_records": {"type": "integer"},
            "verified_records": {"type": "integer"},
            "records_needing_review": {"type": "integer"},
            "conflicts_count": {"type": "integer"},
            "conflicts": {"type": "array"},
        },
    },
    tools=["Multi-Dimensional Conflict Detector", "Provenance Verifier"],
)

# 4. ESG Mapping Agent
registry.register_agent(
    name="ESG Mapping Agent",
    description="Maps extracted metrics to BRSR, GRI, IFRS S1/S2, ESRS, GHG Protocol and auto-fills 300-1,000+ question questionnaires",
    function=lambda inputs: map_esg_records(inputs["esg_records"]),
    input_schema={"type": "object", "required": ["esg_records"], "properties": {"esg_records": {"type": "array"}}},
    output_schema={
        "type": "object",
        "properties": {
            "total_records": {"type": "integer"},
            "mapped_records": {"type": "integer"},
            "unmapped_records": {"type": "integer"},
            "mapping_results": {"type": "array"},
        },
    },
    tools=["ESG Taxonomy Mapper", "Schema-Agnostic Questionnaire Intelligence", "Gemini Semantic Mapping"],
)

# 5. RAG Agent
registry.register_agent(
    name="RAG Agent",
    description="Hybrid BM25 + ChromaDB vector retrieval with period/company/facility filtering, primary/secondary separation, and duplicate detection",
    function=lambda inputs: retrieve_esg_evidence(
        inputs["question"],
        inputs["esg_records"],
        top_k=inputs.get("top_k", 5),
        page_evidence=inputs.get("page_evidence"),
        web_sources=inputs.get("web_sources"),
        filters=inputs.get("filters"),
    ),
    input_schema={
        "type": "object",
        "required": ["question", "esg_records"],
        "properties": {
            "question": {"type": "string"},
            "esg_records": {"type": "array"},
            "top_k": {"type": "integer"},
            "filters": {"type": "object"},
        },
    },
    output_schema={
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "retrieved_count": {"type": "integer"},
            "duplicate_chunks_detected": {"type": "integer"},
            "primary_evidence": {"type": "array"},
            "secondary_evidence": {"type": "array"},
            "status": {"type": "string"},
        },
    },
    tools=["ChromaDB Vector Store", "BM25 Keyword Scorer", "RRF Rank Fusion", "Duplicate Evidence Detector"],
)

# 6. Compliance Agent
registry.register_agent(
    name="Compliance Agent",
    description="Evaluates applicability & materiality to distinguish missing disclosures from non-compliance across BRSR, GRI, IFRS S1/S2, ESRS, GHG Protocol",
    function=lambda inputs: check_esg_compliance(
        inputs["mapped_records"],
        selected_frameworks=inputs.get("selected_frameworks"),
        applicability_profile=inputs.get("applicability_profile"),
        conflicts=inputs.get("conflicts"),
    ),
    input_schema={"type": "object", "required": ["mapped_records"], "properties": {"mapped_records": {"type": "array"}}},
    output_schema={
        "type": "object",
        "properties": {
            "total_records": {"type": "integer"},
            "compliant_count": {"type": "integer"},
            "missing_disclosure_count": {"type": "integer"},
            "non_compliance_count": {"type": "integer"},
            "not_applicable_count": {"type": "integer"},
            "framework_findings": {"type": "array"},
        },
    },
    tools=["Configurable Framework Rules", "Applicability & Materiality Matrix"],
)

# 7. Report Generation Agent
registry.register_agent(
    name="Report Generation Agent",
    description="Compiles citation-backed ESG sustainability intelligence reports grounded in verified metrics and calculations",
    function=lambda inputs: generate_esg_report(
        mapped_records=inputs["mapped_records"],
        calculation_result=inputs["calculation_result"],
        verification_result=inputs["verification_result"],
        compliance_result=inputs["compliance_result"],
        research_result=inputs.get("research_result"),
        questionnaire_result=inputs.get("questionnaire_result"),
        company_name=inputs.get("company_name"),
        reporting_year=inputs.get("reporting_year"),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
    ),
    input_schema={
        "type": "object",
        "required": ["mapped_records", "calculation_result", "verification_result", "compliance_result"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "report_title": {"type": "string"},
            "generated_at": {"type": "string"},
            "report_format": {"type": "string"},
            "report_content": {"type": "string"},
            "citations": {"type": "array"},
            "status": {"type": "string"},
        },
    },
    tools=["Citation-Grounded Markdown Generator", "Gemini Executive Synthesis"],
)

# 8. Research Agent
registry.register_agent(
    name="Research Agent",
    description="Synthesizes primary document evidence and secondary scraped web research to identify disclosure gaps",
    function=lambda inputs: research_esg_information(
        mapped_records=inputs["mapped_records"],
        web_research=inputs.get("web_research"),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
    ),
    input_schema={"type": "object", "required": ["mapped_records"]},
    output_schema={
        "type": "object",
        "properties": {
            "total_indicators_reviewed": {"type": "integer"},
            "research_gaps_count": {"type": "integer"},
            "findings": {"type": "array"},
            "web_research": {"type": "object"},
            "status": {"type": "string"},
        },
    },
    tools=["Primary Evidence Analyzer", "Secondary Web Cross-Referencer", "Gemini Research Synthesis"],
)

# 9. Web Search Agent
registry.register_agent(
    name="Web Search Agent",
    description="Searches public sustainability portals and ESG standards using Tavily Search API",
    function=lambda inputs: search_esg_web(
        query=inputs["query"],
        max_results=inputs.get("max_results", 5),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
    ),
    input_schema={"type": "object", "required": ["query"]},
    output_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}, "total_results": {"type": "integer"}, "results": {"type": "array"}, "status": {"type": "string"}},
    },
    tools=["Tavily Search API"],
    max_retries=1,
)

# 10. Web Scraping Agent
registry.register_agent(
    name="Web Scraping Agent",
    description="Scrapes public ESG webpages respecting robots.txt, rate limits, pagination, and JS hydration",
    function=lambda inputs: scrape_esg_webpage(
        url=inputs["url"],
        max_pages=inputs.get("max_pages", 2),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
    ),
    input_schema={"type": "object", "required": ["url"]},
    output_schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "url": {"type": "string"},
            "robots_allowed": {"type": "boolean"},
            "retrieval_timestamp": {"type": "string"},
            "content": {"type": "string"},
            "status": {"type": "string"},
        },
    },
    tools=["RobotFileParser", "Per-Domain Rate Limiter", "BeautifulSoup", "Playwright/JS Hydration"],
    max_retries=1,
)

# 11. Planner Agent
registry.register_agent(
    name="Planner Agent",
    description="Dynamically determines the optimal ESG multi-agent execution plan for a given objective",
    function=lambda inputs: create_esg_execution_plan(
        task=inputs["task"],
        web_research=inputs.get("web_research", True),
        has_documents=inputs.get("has_documents", True),
        has_questionnaire=inputs.get("has_questionnaire", False),
        run_id=inputs.get("_run_id"),
        exec_id=inputs.get("_exec_id"),
    ),
    input_schema={"type": "object", "required": ["task"]},
    output_schema={
        "type": "object",
        "properties": {
            "task": {"type": "string"},
            "total_steps": {"type": "integer"},
            "execution_plan": {"type": "array"},
            "planner_mode": {"type": "string"},
            "status": {"type": "string"},
        },
    },
    tools=["Autonomous Goal Router", "Gemini Planner"],
)

# 12. Orchestrator Agent
registry.register_agent(
    name="Orchestrator Agent",
    description="Supervises end-to-end LangGraph workflow execution with SQLite checkpointing and failure resume",
    function=lambda inputs: orchestrate_esg_workflow(
        task=inputs["task"],
        registry=registry,
        extracted_text=inputs.get("extracted_text"),
        page_evidence=inputs.get("page_evidence"),
        structured_rows=inputs.get("structured_rows"),
        web_research=inputs.get("web_research", False),
        company_name=inputs.get("company_name"),
        reporting_year=inputs.get("reporting_year"),
        frameworks=inputs.get("frameworks"),
        applicability=inputs.get("applicability"),
        grid_region=inputs.get("grid_region", "india"),
        intensity_denominators=inputs.get("intensity_denominators"),
        questionnaire_filename=inputs.get("questionnaire_filename"),
        questionnaire_columns=inputs.get("questionnaire_columns"),
        questionnaire_rows=inputs.get("questionnaire_rows"),
        failure_injection_agent=inputs.get("failure_injection_agent"),
        run_id=inputs.get("run_id"),
    ),
    input_schema={"type": "object", "required": ["task"]},
    output_schema={
        "type": "object",
        "properties": {
            "run_id": {"type": "string"},
            "task": {"type": "string"},
            "status": {"type": "string"},
            "execution_trace": {"type": "array"},
            "results": {"type": "object"},
        },
    },
    tools=["LangGraph StateGraph", "SQLite Checkpointer", "Dynamic Agent Registry"],
)
