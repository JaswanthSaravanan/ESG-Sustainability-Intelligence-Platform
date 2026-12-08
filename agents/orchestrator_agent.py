"""Orchestrator Agent: supervises end-to-end multi-agent ESG workflows via LangGraph state checkpoints."""

from typing import Any, Dict, List, Optional

from workflows.esg_graph import resume_esg_langgraph_workflow, run_esg_langgraph_workflow


def orchestrate_esg_workflow(
    task: str,
    registry,
    extracted_text: Optional[str] = None,
    page_evidence: Optional[List[Dict[str, Any]]] = None,
    structured_rows: Optional[List[Dict[str, Any]]] = None,
    web_research: bool = False,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
    frameworks: Optional[List[str]] = None,
    applicability: Optional[Dict[str, Any]] = None,
    grid_region: str = "india",
    intensity_denominators: Optional[Dict[str, float]] = None,
    questionnaire_filename: Optional[str] = None,
    questionnaire_columns: Optional[Dict[str, Any]] = None,
    questionnaire_rows: Optional[List[Dict[str, Any]]] = None,
    failure_injection_agent: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the complete autonomous multi-agent ESG pipeline through LangGraph."""
    return run_esg_langgraph_workflow(
        registry=registry,
        task=task,
        extracted_text=extracted_text or "",
        page_evidence=page_evidence,
        structured_rows=structured_rows,
        web_research=web_research,
        company_name=company_name,
        reporting_year=reporting_year,
        frameworks=frameworks,
        applicability=applicability,
        grid_region=grid_region,
        intensity_denominators=intensity_denominators,
        questionnaire_filename=questionnaire_filename,
        questionnaire_columns=questionnaire_columns,
        questionnaire_rows=questionnaire_rows,
        failure_injection_agent=failure_injection_agent,
        run_id=run_id,
    )


def resume_esg_workflow(run_id: str, registry) -> Dict[str, Any]:
    """Resume a previously failed workflow from its SQLite checkpoint."""
    return resume_esg_langgraph_workflow(run_id=run_id, registry=registry)
