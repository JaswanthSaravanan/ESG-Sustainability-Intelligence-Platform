"""Streamlit Control Center UI for the ESG Sustainability Intelligence Platform."""

import json
import os
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="ESG Sustainability Intelligence Platform",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def api_get(path: str, timeout: int = 15):
    return requests.get(f"{API_URL}{path}", timeout=timeout)


def api_post(path: str, timeout: int = 120, **kwargs):
    return requests.post(f"{API_URL}{path}", timeout=timeout, **kwargs)


# ---------------------------------------------------------------------------
# SIDEBAR: BACKEND HEALTH, WORKFLOW HISTORY & AGENT REGISTRY STATUS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🌱 ESG Control Center")
    st.caption("Autonomous Multi-Agent AI for ESG Reporting")

    try:
        health_resp = api_get("/health", timeout=4)
        if health_resp.status_code == 200:
            h = health_resp.json()
            st.success(f"Backend Online ({h.get('registered_agents', 12)} Agents)")
            if h.get("llm_configured"):
                st.info(f"LLM Active: `{h.get('llm_model')}`")
            else:
                st.warning("GEMINI_API_KEY not set — running deterministic/local mode")
        else:
            st.error("Backend error")
    except requests.exceptions.RequestException:
        st.error(f"Backend unreachable at {API_URL}")

    st.divider()
    st.subheader("Recent Workflow Runs")
    try:
        wf_list = api_get("/workflows?limit=15", timeout=5).json().get("workflows", [])
    except Exception:
        wf_list = []

    if wf_list:
        wf_options = {
            f"{w['run_id']} | {w['status']} | {w.get('company_name') or 'Run'}": w["run_id"]
            for w in wf_list
        }
        selected_label = st.selectbox("Load Run from Database", list(wf_options.keys()))
        if st.button("Load Selected Run", use_container_width=True):
            chosen_id = wf_options[selected_label]
            det = api_get(f"/workflows/{chosen_id}", timeout=15).json()
            st.session_state.active_run_id = chosen_id
            st.session_state.run_details = det
            st.rerun()
    else:
        st.caption("No persisted runs yet.")

    st.divider()
    if st.button("Refresh Active Run", use_container_width=True) and st.session_state.get("active_run_id"):
        rid = st.session_state.active_run_id
        st.session_state.run_details = api_get(f"/workflows/{rid}", timeout=15).json()
        st.rerun()


# ---------------------------------------------------------------------------
# HEADER & TOP-LEVEL KPIs
# ---------------------------------------------------------------------------
st.title("🌱 ESG Sustainability Intelligence Platform")
st.markdown(
    "Autonomous 12-agent LangGraph workflow for universal document extraction (PDF/OCR/Excel/Word), "
    "300–1,000Q semantic questionnaire auto-fill, deterministic GHG calculations, conflict escalation, "
    "compliance evaluation, and full audit lineage."
)

details: Dict[str, Any] = st.session_state.get("run_details") or {}
workflow_meta = details.get("workflow", {})
obs_data = details.get("observability", {})
obs_metrics = obs_data.get("metrics", {})
calc_data = details.get("calculation", {})
conflicts_data = details.get("conflicts", [])
qa_data = details.get("questionnaire_answers", [])

top_c1, top_c2, top_c3, top_c4, top_c5, top_c6 = st.columns(6)
top_c1.metric("Active Run", workflow_meta.get("run_id", "None"))
top_c2.metric("Workflow Status", workflow_meta.get("status", "idle").upper())
top_c3.metric("Extracted Metrics", len(details.get("extracted_metrics", [])))
top_c4.metric("Conflicts Escalated", sum(1 for c in conflicts_data if c.get("status") in ("escalated", "evidence_requested")))
top_c5.metric("QA Auto-Filled", sum(1 for a in qa_data if a.get("status") in ("answered", "approved")))
top_c6.metric("LLM Tokens / Cost", f"{obs_metrics.get('total_tokens', 0)} / ${obs_metrics.get('total_cost_usd', 0):.4f}")

# Alert banner if workflow failed and can be resumed
if workflow_meta.get("status") == "failed":
    st.error(f"Workflow `{workflow_meta.get('run_id')}` failed at **{workflow_meta.get('current_node')}**: {workflow_meta.get('error')}")
    if st.button("🔄 Resume Failed Workflow from Last Checkpoint", type="primary"):
        with st.spinner("Resuming workflow from persisted SQLite checkpoint..."):
            res = api_post(f"/workflows/{workflow_meta['run_id']}/resume", timeout=120)
            if res.status_code == 200:
                payload = res.json()
                st.session_state.run_details = payload.get("details", {})
                st.success(f"Workflow resumed and finished with status: {payload.get('workflow_status')}")
                st.rerun()
            else:
                st.error(res.text)

st.divider()

# ---------------------------------------------------------------------------
# MAIN NAVIGATION TABS
# ---------------------------------------------------------------------------
tab_run, tab_qa, tab_calc, tab_conflicts, tab_obs, tab_rag_rep = st.tabs(
    [
        "1. Run Workflow & Upload",
        "2. Questionnaire & Audit Lineage",
        "3. GHG Calculations & KPIs",
        "4. Conflicts & Compliance",
        "5. Agent Observability & Registry",
        "6. Hybrid RAG, Web & Report",
    ]
)

# ===========================================================================
# TAB 1: RUN WORKFLOW & MULTI-FORMAT UPLOAD
# ===========================================================================
with tab_run:
    st.subheader("Configure & Launch Autonomous Multi-Agent ESG Workflow")
    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        uploaded_docs = st.file_uploader(
            "Upload ESG Documents (Digital/Scanned PDF, Excel .xlsx/.xlsm, Word .docx, CSV, Images)",
            type=["pdf", "xlsx", "xlsm", "docx", "csv", "png", "jpg", "jpeg", "tiff"],
            accept_multiple_files=True,
        )
        uploaded_q = st.file_uploader(
            "Optional: Upload ESG Questionnaire (CSV / XLSX / JSON — supports 300–1,000+ questions)",
            type=["csv", "xlsx", "xlsm", "json"],
            accept_multiple_files=False,
        )
        task_prompt = st.text_area(
            "ESG Analysis Objective",
            value="Extract all ESG metrics, resolve source conflicts, compute Scope 1-3 & intensity KPIs, evaluate BRSR/GRI/IFRS/ESRS compliance, auto-fill questionnaire, and generate audit report.",
            height=90,
        )

    with col_r:
        frameworks_sel = st.multiselect(
            "Target Reporting Frameworks",
            ["BRSR", "GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"],
            default=["BRSR", "GRI", "IFRS S1/S2", "ESRS", "GHG Protocol"],
        )
        c_a, c_b = st.columns(2)
        jurisdiction = c_a.selectbox("Entity Jurisdiction", ["Global", "India", "EU", "US"])
        grid_region = c_b.selectbox("Grid Emission Region", ["india", "us_average", "uk", "eu_average", "global_default"])
        c_c, c_d = st.columns(2)
        is_listed = c_c.checkbox("Listed Entity (BRSR Applicable)", value=True)
        web_research = c_d.checkbox("Enable Autonomous Web Research (Tavily + robots.txt)", value=False)
        rev_input = st.number_input("Optional Revenue ($M USD) for Intensity KPI", min_value=0.0, value=0.0, step=10.0)
        failure_inject = st.selectbox(
            "Failure Recovery Demo (Optional Agent Failure Injection)",
            ["None", "Verification Agent", "Calculation Agent", "Compliance Agent", "Report Generation Agent"],
            help="Select an agent to intentionally simulate a transient failure so you can demonstrate checkpoint recovery via Resume.",
        )

    if st.button("🚀 Launch ESG Multi-Agent Workflow", type="primary", use_container_width=True):
        if not uploaded_docs:
            st.warning("Please upload at least one ESG document.")
        else:
            files_payload = [
                ("files", (f.name, f.getvalue(), "application/octet-stream"))
                for f in uploaded_docs
            ]
            if uploaded_q is not None:
                files_payload.append(("questionnaire", (uploaded_q.name, uploaded_q.getvalue(), "application/octet-stream")))

            form_data = {
                "task": task_prompt,
                "web_research": str(web_research).lower(),
                "frameworks": ",".join(frameworks_sel),
                "jurisdiction": jurisdiction,
                "is_listed": str(is_listed).lower(),
                "grid_region": grid_region,
                "failure_injection_agent": "" if failure_inject == "None" else failure_inject,
            }
            if rev_input > 0:
                form_data["revenue_usd_million"] = str(rev_input)

            with st.spinner("Executing 12-agent LangGraph pipeline..."):
                try:
                    resp = api_post("/workflows/run", files=files_payload, data=form_data, timeout=180)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.active_run_id = data["run_id"]
                        st.session_state.run_details = data["details"]
                        if data.get("workflow_status") == "failed":
                            st.error("Workflow halted on agent failure (checkpoint saved! Click Resume above to recover).")
                        else:
                            st.success(f"Workflow `{data['run_id']}` completed ({data.get('workflow_status')})!")
                        st.rerun()
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except requests.exceptions.RequestException as err:
                    st.error(f"Connection failed: {err}")

    if details.get("documents"):
        st.subheader("Processed Documents & Extraction Provenance")
        st.dataframe(pd.DataFrame(details["documents"])[["filename", "file_type", "pages_or_sheets", "is_scanned", "ocr_used", "company_name", "reporting_year", "file_hash"]], use_container_width=True, hide_index=True)

    if details.get("extracted_metrics"):
        st.subheader("Normalized Extracted ESG Metrics")
        m_df = pd.DataFrame(details["extracted_metrics"])
        cols_show = [c for c in ["esg_pillar", "category", "indicator_name", "raw_value", "unit", "normalized_value", "normalized_unit", "reporting_period", "facility", "actual_or_estimated", "page_or_cell_ref", "confidence"] if c in m_df.columns]
        st.dataframe(m_df[cols_show], use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: QUESTIONNAIRE AUTO-FILL & AUDIT LINEAGE
# ===========================================================================
with tab_qa:
    st.subheader("Questionnaire Intelligence & End-to-End Audit Lineage")
    q_meta = details.get("questionnaires", [])
    if not qa_data:
        st.info("Upload a CSV/XLSX/JSON questionnaire in Tab 1 (e.g., `data/questionnaires/esg_benchmark_360.csv`) to view auto-filled answers and audit lineage.")
    else:
        qm = q_meta[0] if q_meta else {}
        qc1, qc2, qc3, qc4, qc5 = st.columns(5)
        qc1.metric("Total Questions", qm.get("total_questions", len(qa_data)))
        qc2.metric("Answered", qm.get("answered_count", 0))
        qc3.metric("Missing Disclosures", qm.get("missing_count", 0))
        qc4.metric("Conflict Escalations", qm.get("conflict_count", 0))
        qc5.metric("Avg Confidence", f"{qm.get('avg_confidence', 0):.2f}")

        if workflow_meta.get("run_id"):
            st.markdown(f"[⬇️ Download Auto-Filled Questionnaire CSV]({API_URL}/workflows/{workflow_meta['run_id']}/questionnaire/export)")

        qa_df = pd.DataFrame(qa_data)
        f_col1, f_col2 = st.columns([1, 2])
        status_filter = f_col1.multiselect(
            "Filter by Answer Status",
            sorted(qa_df["status"].dropna().unique().tolist()),
            default=sorted(qa_df["status"].dropna().unique().tolist()),
        )
        search_q = f_col2.text_input("Search Questions / Indicators / References", "")
        filtered_qa = qa_df[qa_df["status"].isin(status_filter)]
        if search_q:
            mask = (
                filtered_qa["question_text"].str.contains(search_q, case=False, na=False)
                | filtered_qa["source_reference"].fillna("").str.contains(search_q, case=False, na=False)
                | filtered_qa["mapped_indicator_id"].fillna("").str.contains(search_q, case=False, na=False)
            )
            filtered_qa = filtered_qa[mask]

        show_cols = [c for c in ["question_id", "section", "framework_hint", "question_text", "mapped_indicator_id", "answer_value", "answer_unit", "confidence", "status", "source_reference", "approval_status"] if c in filtered_qa.columns]
        st.dataframe(filtered_qa[show_cols], use_container_width=True, hide_index=True, height=340)

        st.divider()
        st.subheader("🔍 Audit Lineage & Reviewer Approval")
        ans_choices = {
            f"{a['question_id']} — {a['question_text'][:75]} [{a['status']}]": a
            for a in qa_data[:200]
        }
        chosen_q_label = st.selectbox("Inspect Answer Audit Lineage", list(ans_choices.keys()))
        chosen_ans = ans_choices[chosen_q_label]

        l_col1, l_col2 = st.columns([1.3, 1])
        with l_col1:
            st.markdown(f"**Question:** {chosen_ans['question_text']}")
            st.markdown(f"**Answer:** `{chosen_ans.get('answer_value')}` {chosen_ans.get('answer_unit') or ''} | **Confidence:** `{chosen_ans.get('confidence')}`")
            st.markdown(f"**Source Reference:** `{chosen_ans.get('source_reference')}` (`{chosen_ans.get('source_type')}`)")
            st.markdown(f"**Evidence Excerpt:** {chosen_ans.get('evidence_excerpt')}")
            st.json(chosen_ans.get("audit_lineage", {}))

        with l_col2:
            st.markdown("**Human Reviewer Approval**")
            reviewer_name = st.text_input("Reviewer Name", value="Sustainability Lead", key="qa_actor")
            override_val = st.text_input("Optional Value Override", value=str(chosen_ans.get("answer_value") or ""), key="qa_override")
            qa_comment = st.text_input("Audit Comment", value="Verified against primary disclosure", key="qa_comment")
            b1, b2 = st.columns(2)
            if b1.button("✅ Approve Answer", use_container_width=True):
                r = api_post(
                    f"/questionnaire-answers/{chosen_ans['answer_id']}/approve",
                    json={"action": "approved", "actor": reviewer_name, "override_value": override_val or None, "comment": qa_comment},
                )
                if r.status_code == 200:
                    st.session_state.run_details = api_get(f"/workflows/{workflow_meta['run_id']}").json()
                    st.success("Answer approved and recorded in audit lineage!")
                    st.rerun()
            if b2.button("❌ Reject Answer", use_container_width=True):
                r = api_post(
                    f"/questionnaire-answers/{chosen_ans['answer_id']}/approve",
                    json={"action": "rejected", "actor": reviewer_name, "comment": qa_comment},
                )
                if r.status_code == 200:
                    st.session_state.run_details = api_get(f"/workflows/{workflow_meta['run_id']}").json()
                    st.warning("Answer rejected.")
                    st.rerun()

# ===========================================================================
# TAB 3: DETERMINISTIC GHG CALCULATIONS & INTENSITY KPIs
# ===========================================================================
with tab_calc:
    st.subheader("Deterministic Scope 1, 2 (Location & Market), Scope 3 & Intensity KPIs")
    if not calc_data:
        st.info("Run a workflow to compute deterministic emissions and intensity KPIs.")
    else:
        st.caption(f"Emission Factor Version: `{calc_data.get('emission_factor_version', '2026.1')}` | Unit: `{calc_data.get('unit', 'tonnes CO2e')}` | Status: `{calc_data.get('status')}`")
        cc1, cc2, cc3, cc4, cc5 = st.columns(5)
        cc1.metric("Scope 1", f"{calc_data.get('scope_1'):,.2f}" if calc_data.get("scope_1") is not None else "N/A")
        cc2.metric("Scope 2 (Location)", f"{calc_data.get('scope_2_location'):,.2f}" if calc_data.get("scope_2_location") is not None else "N/A")
        cc3.metric("Scope 2 (Market)", f"{calc_data.get('scope_2_market'):,.2f}" if calc_data.get("scope_2_market") is not None else "N/A")
        cc4.metric("Scope 3", f"{calc_data.get('scope_3'):,.2f}" if calc_data.get("scope_3") is not None else "N/A")
        cc5.metric("Total (Location-Based)", f"{calc_data.get('total_location_based'):,.2f}" if calc_data.get("total_location_based") is not None else "N/A")

        chart_rows = [
            {"Scope": "Scope 1 (Direct)", "tCO2e": calc_data.get("scope_1") or 0},
            {"Scope": "Scope 2 (Location-Based)", "tCO2e": calc_data.get("scope_2_location") or 0},
            {"Scope": "Scope 2 (Market-Based)", "tCO2e": calc_data.get("scope_2_market") or 0},
            {"Scope": "Scope 3 (Value Chain)", "tCO2e": calc_data.get("scope_3") or 0},
        ]
        fig = px.bar(pd.DataFrame(chart_rows), x="Scope", y="tCO2e", color="Scope", title="GHG Emissions Breakdown (tonnes CO2e)")
        st.plotly_chart(fig, use_container_width=True)

        kpis = calc_data.get("intensity_kpis", {})
        if kpis:
            st.subheader("Intensity & Circularity KPIs")
            k_cols = st.columns(min(4, len(kpis)))
            for idx, (k, v) in enumerate(kpis.items()):
                k_cols[idx % len(k_cols)].metric(k.replace("_", " ").title(), f"{v}")

        c_f, c_ef = st.columns(2)
        with c_f:
            st.subheader("Calculation Audit Formulas")
            st.json(calc_data.get("formulas", {}))
        with c_ef:
            st.subheader("Emission Factor Citations & Unit Conversions")
            st.json({"emission_factors": calc_data.get("emission_factor_sources", []), "unit_conversions": calc_data.get("unit_conversions", [])})

# ===========================================================================
# TAB 4: CONFLICTS & COMPLIANCE ENGINE
# ===========================================================================
with tab_conflicts:
    st.subheader("⚠️ Conflict Detection & Human-in-the-Loop Escalation")
    if not conflicts_data:
        st.success("No unresolved conflicts detected in this workflow.")
    else:
        for idx, conf in enumerate(conflicts_data):
            with st.expander(f"[{conf['status'].upper()}] {conf['conflict_type']} — {conf['indicator_name']} (Severity: {conf['severity']})", expanded=True):
                st.write(conf["description"])
                vals = conf.get("values", [])
                if vals:
                    st.dataframe(pd.DataFrame(vals), use_container_width=True, hide_index=True)

                c_r1, c_r2, c_r3 = st.columns([1, 1, 1])
                actor = c_r1.text_input("Approver", value="ESG Audit Lead", key=f"c_actor_{idx}")
                val_options = [f"{v.get('value')} {v.get('unit') or ''} ({v.get('source_ref')})" for v in vals]
                chosen_val = c_r2.selectbox("Select Authoritative Value (if approving)", val_options or ["Manual Override"], key=f"c_val_{idx}")
                note = c_r3.text_input("Resolution Note", value="Confirmed primary metered figure", key=f"c_note_{idx}")

                b_a, b_e, b_r = st.columns(3)
                if b_a.button("✅ Approve Selected Value", key=f"btn_appr_{idx}", use_container_width=True):
                    api_post(f"/conflicts/{conf['conflict_id']}/resolve", json={"action": "approved", "actor": actor, "selected_value": chosen_val, "comment": note})
                    st.session_state.run_details = api_get(f"/workflows/{workflow_meta['run_id']}").json()
                    st.rerun()
                if b_e.button("📩 Request Additional Evidence", key=f"btn_ev_{idx}", use_container_width=True):
                    api_post(f"/conflicts/{conf['conflict_id']}/resolve", json={"action": "evidence_requested", "actor": actor, "comment": note})
                    st.session_state.run_details = api_get(f"/workflows/{workflow_meta['run_id']}").json()
                    st.rerun()
                if b_r.button("🚫 Reject Disputed Figures", key=f"btn_rej_{idx}", use_container_width=True):
                    api_post(f"/conflicts/{conf['conflict_id']}/resolve", json={"action": "rejected", "actor": actor, "comment": note})
                    st.session_state.run_details = api_get(f"/workflows/{workflow_meta['run_id']}").json()
                    st.rerun()

    st.divider()
    st.subheader("📋 Compliance Engine (Missing Disclosure vs Non-Compliance)")
    comp_findings = details.get("compliance_findings", [])
    if comp_findings:
        comp_df = pd.DataFrame(comp_findings)
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Compliant", int((comp_df["status"] == "compliant").sum()))
        sc2.metric("Missing Disclosure (Data Gap)", int((comp_df["status"] == "missing_disclosure").sum()))
        sc3.metric("Non-Compliance Finding", int((comp_df["status"] == "non_compliance").sum()))
        sc4.metric("Not Applicable", int((comp_df["status"] == "not_applicable").sum()))
        st.dataframe(comp_df[["framework", "disclosure_code", "disclosure_name", "esg_pillar", "applicability", "materiality", "status", "reason"]], use_container_width=True, hide_index=True)

    if details.get("approval_history"):
        st.subheader("Approval & Governance Audit Trail")
        st.dataframe(pd.DataFrame(details["approval_history"]), use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 5: AGENT OBSERVABILITY, TIMELINE, COST & DYNAMIC REGISTRY
# ===========================================================================
with tab_obs:
    st.subheader("📊 Real-Time Agent Execution Timeline & LLM/Tool Observability")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Agent Runs", obs_metrics.get("total_agent_runs", 0))
    m2.metric("LLM Calls", obs_metrics.get("total_llm_calls", 0))
    m3.metric("Tool Calls", obs_metrics.get("total_tool_calls", 0))
    m4.metric("Total Tokens", obs_metrics.get("total_tokens", 0))
    m5.metric("Total Latency (ms)", f"{obs_metrics.get('total_latency_ms', 0):.1f}")
    m6.metric("Retries / Errors", f"{obs_metrics.get('total_retries', 0)} / {obs_metrics.get('total_errors', 0)}")

    execs = obs_data.get("executions", [])
    if execs:
        exec_df = pd.DataFrame(execs)
        fig_lat = px.bar(
            exec_df,
            x="agent_name",
            y="duration_ms",
            color="status",
            title="Per-Agent Execution Latency (ms) & Status",
            hover_data=["step_order", "retries", "error"],
        )
        st.plotly_chart(fig_lat, use_container_width=True)
        st.dataframe(exec_df[["step_order", "agent_name", "status", "duration_ms", "retries", "started_at", "completed_at", "error"]], use_container_width=True, hide_index=True)

    calls = obs_data.get("llm_tool_calls", [])
    if calls:
        st.subheader("LLM & External Tool Call Telemetry")
        st.dataframe(pd.DataFrame(calls)[["agent_name", "call_type", "provider", "model_or_tool", "input_tokens", "output_tokens", "total_tokens", "latency_ms", "cost_usd", "retries", "status", "error"]], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🤖 Dynamic Agent Registry (12 Registered Agents & I/O Schemas)")
    try:
        reg_agents = api_get("/agents", timeout=5).json().get("agents", [])
        if reg_agents:
            reg_df = pd.DataFrame([
                {
                    "Agent": a["name"],
                    "Status": a["status"],
                    "Tools": ", ".join(a.get("tools", [])),
                    "Last Duration (s)": a.get("last_duration_seconds"),
                    "Description": a["description"],
                }
                for a in reg_agents
            ])
            st.dataframe(reg_df, use_container_width=True, hide_index=True)
            with st.expander("Inspect Full Agent Input/Output Schemas"):
                st.json(reg_agents)
    except Exception:
        st.warning("Unable to fetch registered agents.")

# ===========================================================================
# TAB 6: HYBRID RAG EVIDENCE, WEB DISCOVERY & FINAL REPORT
# ===========================================================================
with tab_rag_rep:
    st.subheader("🔎 Hybrid RAG Evidence Explorer (BM25 + ChromaDB RRF + Duplicate Detection)")
    chunks = details.get("evidence_chunks", [])
    if chunks:
        dup_cnt = sum(1 for c in chunks if c.get("is_duplicate"))
        prim_cnt = sum(1 for c in chunks if c.get("source_type") == "primary" and not c.get("is_duplicate"))
        sec_cnt = sum(1 for c in chunks if c.get("source_type") == "secondary" and not c.get("is_duplicate"))
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("Unique Primary Chunks", prim_cnt)
        rc2.metric("Unique Secondary Web Chunks", sec_cnt)
        rc3.metric("Duplicates Suppressed", dup_cnt)

    if workflow_meta.get("run_id"):
        q_col1, q_col2, q_col3 = st.columns([2, 1, 1])
        rag_q = q_col1.text_input("Query Hybrid RAG Evidence Store", value="What is Scope 1 and Scope 2 emissions?")
        f_period = q_col2.text_input("Filter Period (optional)", value="")
        f_src = q_col3.selectbox("Filter Source Type", ["All", "primary", "secondary"])
        if st.button("Search Evidence"):
            payload = {
                "question": rag_q,
                "top_k": 5,
                "period": f_period or None,
                "source_type": None if f_src == "All" else f_src,
            }
            rag_res = api_post(f"/workflows/{workflow_meta['run_id']}/rag-query", json=payload).json()
            st.write(f"Independent confirmations: `{rag_res.get('independent_confirmations', 0)}` | Duplicates detected: `{rag_res.get('duplicate_chunks_detected', 0)}`")
            if rag_res.get("retrieved_evidence"):
                st.dataframe(pd.DataFrame(rag_res["retrieved_evidence"])[["source_type", "page_or_cell_ref", "period", "facility", "relevance_score", "evidence"]], use_container_width=True, hide_index=True)

    if details.get("web_sources"):
        st.divider()
        st.subheader("🌐 Web Scraping Provenance & Robots.txt Audit")
        st.dataframe(pd.DataFrame(details["web_sources"])[["url", "domain", "robots_allowed", "fetch_method", "published_date", "retrieval_timestamp", "status", "error"]], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📑 Generated ESG Sustainability Intelligence Report")
    rep = details.get("report", {})
    if rep.get("report_content"):
        st.download_button(
            "⬇️ Download Markdown Report",
            data=rep["report_content"],
            file_name=f"esg_report_{workflow_meta.get('run_id', 'latest')}.md",
            mime="text/markdown",
        )
        st.markdown(rep["report_content"])
    else:
        st.info("Complete a workflow run to generate and download the citation-backed ESG report.")
