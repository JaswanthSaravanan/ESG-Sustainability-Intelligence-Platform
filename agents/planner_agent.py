"""Planner Agent: dynamically constructs an ESG multi-agent execution plan for a given objective."""

import json
from typing import Any, Dict, List, Optional

from services.llm_service import call_gemini_json, is_llm_configured

ALLOWED_AGENTS = {
    "Web Search Agent",
    "Web Scraping Agent",
    "Document Extraction Agent",
    "ESG Mapping Agent",
    "RAG Agent",
    "Calculation Agent",
    "Verification Agent",
    "Compliance Agent",
    "Research Agent",
    "Report Generation Agent",
}


def create_esg_execution_plan(
    task: str,
    web_research: bool = True,
    has_documents: bool = True,
    has_questionnaire: bool = False,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create an ordered multi-agent execution plan given an ESG objective and available artifacts.
    Uses Gemini LLM for autonomous planning when configured, validated against registered agents.
    """
    plan_source = "rule_based_autonomous_planner"
    execution_plan: List[Dict[str, Any]] = []

    if web_research:
        execution_plan.extend(
            [
                {
                    "step": 1,
                    "agent": "Web Search Agent",
                    "purpose": "Discover authoritative public ESG filings, standards, and sustainability pages",
                },
                {
                    "step": 2,
                    "agent": "Web Scraping Agent",
                    "purpose": "Scrape discovered ESG pages respecting robots.txt, rate limits, and pagination",
                },
            ]
        )

    if has_documents:
        execution_plan.extend(
            [
                {
                    "step": 0,
                    "agent": "Document Extraction Agent",
                    "purpose": "Extract normalized ESG metrics and provenance from PDF/Excel/Word/OCR sources",
                },
                {
                    "step": 0,
                    "agent": "ESG Mapping Agent",
                    "purpose": "Map extracted metrics to BRSR/GRI/IFRS S1-S2/ESRS/GHG Protocol indicators and auto-fill questionnaires",
                },
                {
                    "step": 0,
                    "agent": "RAG Agent",
                    "purpose": "Index and retrieve primary vs secondary evidence via hybrid BM25 + vector search with duplicate detection",
                },
                {
                    "step": 0,
                    "agent": "Calculation Agent",
                    "purpose": "Deterministically calculate Scope 1, Scope 2 (location/market), Scope 3, and intensity KPIs",
                },
                {
                    "step": 0,
                    "agent": "Verification Agent",
                    "purpose": "Detect period, boundary, unit, actual-vs-estimated, and value conflicts without silent overrides",
                },
                {
                    "step": 0,
                    "agent": "Compliance Agent",
                    "purpose": "Evaluate applicability & materiality to distinguish missing disclosures from non-compliance",
                },
                {
                    "step": 0,
                    "agent": "Research Agent",
                    "purpose": "Synthesize primary document evidence and secondary web context to surface gaps",
                },
                {
                    "step": 0,
                    "agent": "Report Generation Agent",
                    "purpose": "Compile citation-backed ESG Sustainability Intelligence Report",
                },
            ]
        )

    # Optional Gemini LLM autonomous step ordering & purpose tailoring
    if is_llm_configured() and has_documents:
        llm_res = call_gemini_json(
            prompt=(
                f"Objective: {task}\n"
                f"Context: web_research={web_research}, has_documents={has_documents}, has_questionnaire={has_questionnaire}.\n"
                f"Allowed agents: {sorted(ALLOWED_AGENTS)}.\n"
                "Return a JSON object with key 'steps' as a list of {agent, purpose} in logical execution order. "
                "Document Extraction Agent must precede ESG Mapping Agent; Verification and Compliance must precede Report Generation Agent."
            ),
            agent_name="Planner Agent",
            run_id=run_id,
            exec_id=exec_id,
        )
        if llm_res.get("ok") and isinstance(llm_res.get("data"), dict):
            raw_steps = llm_res["data"].get("steps", [])
            validated = [
                {"step": idx + 1, "agent": s["agent"], "purpose": s.get("purpose", "Execute agent step")}
                for idx, s in enumerate(raw_steps)
                if isinstance(s, dict) and s.get("agent") in ALLOWED_AGENTS
            ]
            # Ensure essential analytical pipeline steps exist
            present = {s["agent"] for s in validated}
            required_core = {
                "Document Extraction Agent",
                "ESG Mapping Agent",
                "Calculation Agent",
                "Verification Agent",
                "Compliance Agent",
                "Report Generation Agent",
            }
            if required_core.issubset(present):
                execution_plan = validated
                plan_source = "gemini_autonomous_planner"

    for index, item in enumerate(execution_plan, start=1):
        item["step"] = index

    return {
        "task": task,
        "total_steps": len(execution_plan),
        "execution_plan": execution_plan,
        "web_research_enabled": web_research,
        "has_questionnaire": has_questionnaire,
        "planner_mode": plan_source,
        "status": "plan_created",
    }
