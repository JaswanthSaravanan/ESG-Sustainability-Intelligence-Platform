"""LangGraph-powered ESG multi-agent state machine with SQLite checkpointing and failure recovery."""

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

from langgraph.graph import END, START, StateGraph

from agents.esg_mapping_agent import autofill_questionnaire
from agents.rag_agent import HybridESGIndex, build_and_deduplicate_chunks
from database.db import (
    clear_failure_injection,
    create_workflow,
    get_workflow,
    new_id,
    record_approval_event,
    save_calculation,
    save_compliance_findings,
    save_conflicts,
    save_evidence_chunks,
    save_extracted_metrics,
    save_questionnaire_results,
    save_report,
    save_web_sources,
    update_workflow_checkpoint,
)


class ESGWorkflowState(TypedDict, total=False):
    run_id: str
    task: str
    extracted_text: str
    page_evidence: List[Dict[str, Any]]
    structured_rows: List[Dict[str, Any]]
    company_name: Optional[str]
    reporting_year: Optional[str]
    web_research: bool
    frameworks: List[str]
    applicability: Dict[str, Any]
    grid_region: str
    intensity_denominators: Dict[str, float]
    questionnaire_filename: Optional[str]
    questionnaire_columns: Dict[str, Any]
    questionnaire_rows: List[Dict[str, Any]]
    failure_injection_agent: Optional[str]
    execution_plan: Dict[str, Any]
    workflow_results: Dict[str, Any]
    execution_trace: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    last_completed_step: int
    status: str
    started_at: str
    completed_at: str


def _save_checkpoint(state: ESGWorkflowState, node_name: str, step_idx: int, status: Optional[str] = None, error: Optional[str] = None):
    snapshot = {
        "task": state.get("task"),
        "extracted_text": state.get("extracted_text", ""),
        "page_evidence": state.get("page_evidence", []),
        "structured_rows": state.get("structured_rows", []),
        "company_name": state.get("company_name"),
        "reporting_year": state.get("reporting_year"),
        "web_research": state.get("web_research", False),
        "frameworks": state.get("frameworks", []),
        "applicability": state.get("applicability", {}),
        "grid_region": state.get("grid_region", "india"),
        "intensity_denominators": state.get("intensity_denominators", {}),
        "questionnaire_filename": state.get("questionnaire_filename"),
        "questionnaire_columns": state.get("questionnaire_columns", {}),
        "questionnaire_rows": state.get("questionnaire_rows", []),
        "execution_plan": state.get("execution_plan", {}),
        "workflow_results": state.get("workflow_results", {}),
        "execution_trace": state.get("execution_trace", []),
        "errors": state.get("errors", []),
        "last_completed_step": step_idx,
        "started_at": state.get("started_at"),
    }
    update_workflow_checkpoint(
        run_id=state["run_id"],
        current_node=node_name,
        last_completed_step=step_idx,
        checkpoint_state=snapshot,
        status=status,
        error=error,
        company_name=state.get("company_name"),
        reporting_year=state.get("reporting_year"),
    )


def _build_search_query(extracted_text: str, company_name: Optional[str], reporting_year: Optional[str]) -> str:
    doc_lower = (extracted_text or "").lower()
    synthetic_terms = [
        "fictional company",
        "synthetic data",
        "demonstration test fixture",
        "not real company data",
    ]
    if any(term in doc_lower for term in synthetic_terms) or not company_name:
        return (
            "site:efrag.org OR site:ghgprotocol.org OR "
            "site:globalreporting.org OR site:ifrs.org "
            "official ESG sustainability reporting standards Scope 1 Scope 2 Scope 3 emissions"
        )
    return (
        f'"{company_name}" sustainability report {reporting_year or ""} '
        "ESG BRSR GRI Scope 1 Scope 2 Scope 3 emissions energy water waste"
    )


def build_esg_state_graph(registry):
    """Build compiled LangGraph StateGraph wiring the 12 ESG agents with conditional failure exits."""

    def _run_step(state: ESGWorkflowState, step_idx: int, agent_name: str, fn):
        # Skip already-completed steps when resuming from checkpoint
        if state.get("last_completed_step", 0) >= step_idx:
            return {}
        if state.get("status") == "failed":
            return {}

        run_id = state["run_id"]
        trace = list(state.get("execution_trace", []))
        errors = list(state.get("errors", []))
        results = dict(state.get("workflow_results", {}))

        # Check controlled failure injection for demonstrating recovery after agent failure
        if state.get("failure_injection_agent") == agent_name:
            err_msg = f"Injected agent failure in {agent_name} (simulated network/model timeout for failure-recovery demo)"
            registry.record_external_failure(agent_name, err_msg, run_id=run_id, step_order=step_idx)
            errors.append({"agent": agent_name, "step": step_idx, "error": err_msg})
            trace.append({"step": step_idx, "agent": agent_name, "status": "failed", "error": err_msg})
            state_updates = {
                "execution_trace": trace,
                "errors": errors,
                "status": "failed",
            }
            merged = {**state, **state_updates}
            _save_checkpoint(merged, agent_name, step_idx - 1, status="failed", error=err_msg)
            return state_updates

        try:
            step_updates = fn(state, results, trace, errors)
            merged = {**state, **step_updates, "last_completed_step": step_idx}
            _save_checkpoint(merged, agent_name, step_idx)
            return {**step_updates, "last_completed_step": step_idx}
        except Exception as exc:
            err_msg = str(exc)
            errors.append({"agent": agent_name, "step": step_idx, "error": err_msg})
            trace.append({"step": step_idx, "agent": agent_name, "status": "failed", "error": err_msg})
            state_updates = {
                "execution_trace": trace,
                "errors": errors,
                "status": "failed",
            }
            merged = {**state, **state_updates}
            _save_checkpoint(merged, agent_name, step_idx - 1, status="failed", error=err_msg)
            return state_updates

    def planner_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            plan = registry.execute_agent(
                "Planner Agent",
                {
                    "task": st["task"],
                    "web_research": st.get("web_research", False),
                    "has_documents": bool(st.get("extracted_text")),
                    "has_questionnaire": bool(st.get("questionnaire_rows")),
                },
                run_id=st["run_id"],
                step_order=1,
            )
            results["execution_plan"] = plan
            trace.append({"step": 1, "agent": "Planner Agent", "status": "completed"})
            return {"execution_plan": plan, "workflow_results": results, "execution_trace": trace}

        return _run_step(state, 1, "Planner Agent", _exec)

    def web_search_node(state: ESGWorkflowState):
        if not state.get("web_research"):
            return {}

        def _exec(st, results, trace, errors):
            query = _build_search_query(
                st.get("extracted_text", ""),
                st.get("company_name"),
                st.get("reporting_year"),
            )
            try:
                res = registry.execute_agent(
                    "Web Search Agent",
                    {"query": query, "max_results": 5},
                    run_id=st["run_id"],
                    step_order=2,
                )
                results["web_search"] = res
                if res.get("status") == "failed":
                    errors.append({"agent": "Web Search Agent", "error": res.get("error")})
                    trace.append({"step": 2, "agent": "Web Search Agent", "status": "failed", "error": res.get("error")})
                else:
                    trace.append({"step": 2, "agent": "Web Search Agent", "status": "completed"})
            except Exception as exc:
                errors.append({"agent": "Web Search Agent", "error": str(exc)})
                trace.append({"step": 2, "agent": "Web Search Agent", "status": "failed", "error": str(exc)})
            return {"workflow_results": results, "execution_trace": trace, "errors": errors}

        return _run_step(state, 2, "Web Search Agent", _exec)

    def web_scraping_node(state: ESGWorkflowState):
        if not state.get("web_research"):
            return {}

        def _exec(st, results, trace, errors):
            search_res = results.get("web_search", {})
            items = search_res.get("results", [])
            trusted_domains = ["efrag.org", "europa.eu", "globalreporting.org", "ghgprotocol.org", "ifrs.org"]
            candidates = []
            seen = set()
            for item in items:
                url = item.get("url", "")
                if not url.startswith(("http://", "https://")) or url in seen:
                    continue
                if url.lower().split("?")[0].endswith(".pdf") or "academia.edu" in url.lower():
                    continue
                seen.add(url)
                host = (urlparse(url).hostname or "").lower()
                is_trusted = any(host == d or host.endswith("." + d) for d in trusted_domains)
                candidates.append((not is_trusted, url))
            candidates.sort()

            scraped_list = []
            primary_scrape = None
            web_sources_db = []
            for _, url in candidates[:3]:
                attempt = registry.execute_agent(
                    "Web Scraping Agent",
                    {"url": url, "max_pages": 2},
                    run_id=st["run_id"],
                    step_order=3,
                )
                web_sources_db.append(
                    {
                        "query": search_res.get("query"),
                        "url": url,
                        "domain": attempt.get("domain") or urlparse(url).netloc,
                        "robots_allowed": attempt.get("robots_allowed", True),
                        "fetch_method": attempt.get("fetch_method"),
                        "published_date": attempt.get("published_date"),
                        "retrieval_timestamp": attempt.get("retrieval_timestamp"),
                        "title": attempt.get("title"),
                        "content_length": attempt.get("content_length", 0),
                        "content_hash": attempt.get("content_hash"),
                        "status": attempt.get("status", "failed"),
                        "error": attempt.get("error"),
                    }
                )
                if attempt.get("status") == "completed":
                    scraped_list.append(attempt)
                    if primary_scrape is None:
                        primary_scrape = attempt
                    break

            save_web_sources(st["run_id"], web_sources_db)
            if primary_scrape:
                results["web_scraping"] = primary_scrape
                results["web_sources_list"] = scraped_list
                trace.append({"step": 3, "agent": "Web Scraping Agent", "status": "completed"})
            else:
                msg = "No suitable public webpages scraped"
                results["web_scraping"] = {"status": "failed", "error": msg}
                results["web_sources_list"] = []
                errors.append({"agent": "Web Scraping Agent", "error": msg})
                trace.append({"step": 3, "agent": "Web Scraping Agent", "status": "failed", "error": msg})
            return {"workflow_results": results, "execution_trace": trace, "errors": errors}

        return _run_step(state, 3, "Web Scraping Agent", _exec)

    def extraction_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            records = registry.execute_agent(
                "Document Extraction Agent",
                {
                    "extracted_text": st.get("extracted_text", ""),
                    "page_evidence": st.get("page_evidence", []),
                    "structured_rows": st.get("structured_rows", []),
                    "company_name": st.get("company_name"),
                    "reporting_year": st.get("reporting_year"),
                },
                run_id=st["run_id"],
                step_order=4,
            )
            results["esg_records"] = records
            trace.append({"step": 4, "agent": "Document Extraction Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 4, "Document Extraction Agent", _exec)

    def mapping_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapping_res = registry.execute_agent(
                "ESG Mapping Agent",
                {"esg_records": results.get("esg_records", [])},
                run_id=st["run_id"],
                step_order=5,
            )
            results["esg_mapping"] = mapping_res
            save_extracted_metrics(st["run_id"], mapping_res.get("mapping_results", []))
            trace.append({"step": 5, "agent": "ESG Mapping Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 5, "ESG Mapping Agent", _exec)

    def rag_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            web_sources = results.get("web_sources_list", [])
            rag_res = registry.execute_agent(
                "RAG Agent",
                {
                    "question": st["task"],
                    "esg_records": mapped,
                    "page_evidence": st.get("page_evidence", []),
                    "web_sources": web_sources,
                    "top_k": 5,
                },
                run_id=st["run_id"],
                step_order=6,
            )
            results["rag"] = rag_res
            chunks = rag_res.get("all_chunks") or build_and_deduplicate_chunks(
                mapped, st.get("page_evidence", []), web_sources, st.get("company_name"), st.get("reporting_year")
            )["chunks"]
            save_evidence_chunks(st["run_id"], chunks)
            trace.append({"step": 6, "agent": "RAG Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 6, "RAG Agent", _exec)

    def calculation_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            calc_res = registry.execute_agent(
                "Calculation Agent",
                {
                    "esg_records": mapped,
                    "intensity_denominators": st.get("intensity_denominators", {}),
                    "grid_region": st.get("grid_region", "india"),
                },
                run_id=st["run_id"],
                step_order=7,
            )
            calc_id = save_calculation(st["run_id"], calc_res)
            calc_res["calc_id"] = calc_id
            results["calculation"] = calc_res
            trace.append({"step": 7, "agent": "Calculation Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 7, "Calculation Agent", _exec)

    def verification_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            ver_res = registry.execute_agent(
                "Verification Agent",
                {"esg_records": mapped},
                run_id=st["run_id"],
                step_order=8,
            )
            results["verification"] = ver_res
            save_conflicts(st["run_id"], ver_res.get("conflicts", []))
            trace.append({"step": 8, "agent": "Verification Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 8, "Verification Agent", _exec)

    def compliance_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            conflicts = results.get("verification", {}).get("conflicts", [])
            comp_res = registry.execute_agent(
                "Compliance Agent",
                {
                    "mapped_records": mapped,
                    "selected_frameworks": st.get("frameworks"),
                    "applicability_profile": st.get("applicability"),
                    "conflicts": conflicts,
                },
                run_id=st["run_id"],
                step_order=9,
            )
            results["compliance"] = comp_res
            save_compliance_findings(st["run_id"], comp_res.get("framework_findings", []))
            trace.append({"step": 9, "agent": "Compliance Agent", "status": "completed"})
            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 9, "Compliance Agent", _exec)

    def research_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            research_res = registry.execute_agent(
                "Research Agent",
                {
                    "mapped_records": mapped,
                    "web_research": results.get("web_scraping"),
                },
                run_id=st["run_id"],
                step_order=10,
            )
            results["research"] = research_res
            trace.append({"step": 10, "agent": "Research Agent", "status": "completed"})

            # Questionnaire Auto-fill if questionnaire rows uploaded
            q_rows = st.get("questionnaire_rows") or []
            if q_rows:
                hybrid_idx = HybridESGIndex(
                    esg_records=mapped,
                    page_evidence=st.get("page_evidence", []),
                    web_sources=results.get("web_sources_list", []),
                )
                qa_res = autofill_questionnaire(
                    questions=q_rows,
                    mapped_records=mapped,
                    calculation_result=results.get("calculation"),
                    conflicts=results.get("verification", {}).get("conflicts", []),
                    rag_retriever=hybrid_idx.query,
                    run_id=st["run_id"],
                    exec_id=f"exec_{st['run_id']}_qa",
                )
                q_id = save_questionnaire_results(
                    run_id=st["run_id"],
                    filename=st.get("questionnaire_filename") or "questionnaire.csv",
                    detected_columns=st.get("questionnaire_columns") or {},
                    answers=qa_res["answers"],
                )
                qa_res["questionnaire_id"] = q_id
                results["questionnaire"] = qa_res

            return {"workflow_results": results, "execution_trace": trace}

        return _run_step(state, 10, "Research Agent", _exec)

    def report_node(state: ESGWorkflowState):
        def _exec(st, results, trace, errors):
            mapped = results.get("esg_mapping", {}).get("mapping_results", [])
            rep_res = registry.execute_agent(
                "Report Generation Agent",
                {
                    "mapped_records": mapped,
                    "calculation_result": results.get("calculation", {}),
                    "verification_result": results.get("verification", {}),
                    "compliance_result": results.get("compliance", {}),
                    "research_result": results.get("research"),
                    "questionnaire_result": results.get("questionnaire"),
                    "company_name": st.get("company_name"),
                    "reporting_year": st.get("reporting_year"),
                },
                run_id=st["run_id"],
                step_order=11,
            )
            save_report(
                run_id=st["run_id"],
                title=rep_res.get("report_title", "ESG Report"),
                fmt=rep_res.get("report_format", "Markdown"),
                content=rep_res.get("report_content", ""),
                citations=rep_res.get("citations", []),
            )
            results["report"] = rep_res
            trace.append({"step": 11, "agent": "Report Generation Agent", "status": "completed"})
            final_status = "completed_with_errors" if errors else "completed"
            return {
                "workflow_results": results,
                "execution_trace": trace,
                "status": final_status,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }

        return _run_step(state, 11, "Report Generation Agent", _exec)

    def _route_after_step(state: ESGWorkflowState) -> str:
        return "stop" if state.get("status") == "failed" else "continue"

    graph = StateGraph(ESGWorkflowState)
    nodes = [
        ("planner", planner_node),
        ("web_search", web_search_node),
        ("web_scraping", web_scraping_node),
        ("extraction", extraction_node),
        ("mapping", mapping_node),
        ("rag", rag_node),
        ("calculation", calculation_node),
        ("verification", verification_node),
        ("compliance", compliance_node),
        ("research", research_node),
        ("report", report_node),
    ]
    for name, fn in nodes:
        graph.add_node(name, fn)

    graph.add_edge(START, "planner")
    for idx in range(len(nodes) - 1):
        curr_name = nodes[idx][0]
        next_name = nodes[idx + 1][0]
        graph.add_conditional_edges(curr_name, _route_after_step, {"continue": next_name, "stop": END})
    graph.add_edge("report", END)

    return graph.compile()


def _finalize_workflow_output(final_state: ESGWorkflowState) -> Dict[str, Any]:
    trace = final_state.get("execution_trace", [])
    errors = final_state.get("errors", [])
    results = final_state.get("workflow_results", {})
    status = final_state.get("status")
    if status != "failed":
        status = "completed_with_errors" if errors else ("completed" if "report" in results else "failed")

    update_workflow_checkpoint(
        run_id=final_state["run_id"],
        current_node=trace[-1]["agent"] if trace else "Planner Agent",
        last_completed_step=final_state.get("last_completed_step", 0),
        checkpoint_state=final_state,
        status=status,
        error=errors[-1]["error"] if status == "failed" and errors else None,
        company_name=final_state.get("company_name"),
        reporting_year=final_state.get("reporting_year"),
    )

    completed_count = sum(1 for item in trace if item["status"] == "completed")
    failed_count = sum(1 for item in trace if item["status"] == "failed")
    return {
        "run_id": final_state["run_id"],
        "task": final_state["task"],
        "status": status,
        "started_at": final_state.get("started_at"),
        "completed_at": final_state.get("completed_at") or datetime.now(timezone.utc).isoformat(),
        "total_agents_executed": len(trace),
        "completed_agents": completed_count,
        "failed_agents": failed_count,
        "execution_trace": trace,
        "errors": errors,
        "results": results,
    }


def run_esg_langgraph_workflow(
    registry,
    task: str,
    extracted_text: str = "",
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
    """Start and execute a new persistent LangGraph ESG workflow."""
    rid = run_id or new_id("run")
    started_at = datetime.now(timezone.utc).isoformat()
    create_workflow(
        run_id=rid,
        task=task,
        company_name=company_name,
        reporting_year=reporting_year,
        frameworks=frameworks,
        applicability=applicability,
        failure_injection_agent=failure_injection_agent,
    )

    initial_state: ESGWorkflowState = {
        "run_id": rid,
        "task": task,
        "extracted_text": extracted_text or "",
        "page_evidence": page_evidence or [],
        "structured_rows": structured_rows or [],
        "company_name": company_name,
        "reporting_year": reporting_year,
        "web_research": web_research,
        "frameworks": frameworks or ["BRSR", "GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"],
        "applicability": applicability or {"jurisdiction": "Global", "is_listed": True},
        "grid_region": grid_region,
        "intensity_denominators": intensity_denominators or {},
        "questionnaire_filename": questionnaire_filename,
        "questionnaire_columns": questionnaire_columns or {},
        "questionnaire_rows": questionnaire_rows or [],
        "failure_injection_agent": failure_injection_agent,
        "workflow_results": {},
        "execution_trace": [],
        "errors": [],
        "last_completed_step": 0,
        "status": "running",
        "started_at": started_at,
    }

    compiled = build_esg_state_graph(registry)
    final_state = compiled.invoke(initial_state)
    return _finalize_workflow_output(final_state)


def resume_esg_langgraph_workflow(run_id: str, registry) -> Dict[str, Any]:
    """Resume a failed or paused workflow seamlessly from its last persisted checkpoint."""
    wf = get_workflow(run_id)
    if not wf:
        raise ValueError(f"Workflow '{run_id}' not found")
    ckpt = wf.get("checkpoint") or {}
    if not ckpt:
        raise ValueError(f"No checkpoint found for workflow '{run_id}'")

    clear_failure_injection(run_id)
    record_approval_event(
        run_id=run_id,
        target_type="workflow",
        target_id=run_id,
        action="resumed",
        actor="operator",
        comment=f"Resumed workflow from step {wf.get('last_completed_step', 0)} after failure recovery",
        previous_state=wf.get("status"),
        new_state="running",
    )

    resume_state: ESGWorkflowState = {
        "run_id": run_id,
        "task": ckpt.get("task", wf["task"]),
        "extracted_text": ckpt.get("extracted_text", ""),
        "page_evidence": ckpt.get("page_evidence", []),
        "structured_rows": ckpt.get("structured_rows", []),
        "company_name": ckpt.get("company_name") or wf.get("company_name"),
        "reporting_year": ckpt.get("reporting_year") or wf.get("reporting_year"),
        "web_research": ckpt.get("web_research", False),
        "frameworks": ckpt.get("frameworks") or wf.get("frameworks") or [],
        "applicability": ckpt.get("applicability") or wf.get("applicability") or {},
        "grid_region": ckpt.get("grid_region", "india"),
        "intensity_denominators": ckpt.get("intensity_denominators", {}),
        "questionnaire_filename": ckpt.get("questionnaire_filename"),
        "questionnaire_columns": ckpt.get("questionnaire_columns", {}),
        "questionnaire_rows": ckpt.get("questionnaire_rows", []),
        "failure_injection_agent": None,
        "execution_plan": ckpt.get("execution_plan", {}),
        "workflow_results": ckpt.get("workflow_results", {}),
        "execution_trace": [t for t in ckpt.get("execution_trace", []) if t.get("status") != "failed"],
        "errors": [],
        "last_completed_step": wf.get("last_completed_step", 0),
        "status": "running",
        "started_at": ckpt.get("started_at") or wf.get("started_at"),
    }

    compiled = build_esg_state_graph(registry)
    final_state = compiled.invoke(resume_state)
    return _finalize_workflow_output(final_state)
