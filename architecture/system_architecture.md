# ESG Sustainability Intelligence Platform — System Architecture

![System Architecture Diagram](system_architecture.svg)

## 1. High-Level Multi-Agent Architecture

```mermaid
flowchart TD
    UI["Streamlit Control Center UI (frontend/app.py)"] -->|HTTP / Multipart / JSON| API["FastAPI REST Gateway (backend/main.py)"]
    API -->|Start / Resume Workflow| REG["Dynamic Agent Registry (agents/agent_registry.py)"]
    REG --> LG["LangGraph Stateful Orchestrator (workflows/esg_graph.py)"]

    subgraph LangGraph["LangGraph Checkpointed Multi-Agent Pipeline"]
        P["1. Planner Agent"] --> WS["2. Web Search Agent (Tavily)"]
        WS --> WSC["3. Web Scraping Agent (robots.txt + Rate Limit + JS/Pagination)"]
        WSC --> DE["4. Document Extraction Agent (PDF / OCR / Excel / Word / CSV)"]
        DE --> EM["5. ESG Mapping Agent (Taxonomy + 300-1000Q Questionnaire)"]
        EM --> RAG["6. Hybrid RAG Agent (BM25 + ChromaDB RRF + Dedup)"]
        RAG --> CALC["7. Calculation Agent (Deterministic Decimal + Versioned EF)"]
        CALC --> VER["8. Verification & Conflict Resolution Agent"]
        VER --> COMP["9. Compliance Engine Agent (Applicability + Materiality)"]
        COMP --> RES["10. Research Agent (Primary vs Secondary Synthesis)"]
        RES --> REP["11. Report Generation Agent (Citation-Grounded Markdown)"]
    end

    LG --> LangGraph
    LG -->|Checkpoint + Audit Lineage + Telemetry| DB[("SQLite Database (database/schema.sql)")]
    DE --> LLM["Gemini LLM Gateway (services/llm_service.py)"]
    P --> LLM
    EM --> LLM
    RES --> LLM
    REP --> LLM
    LLM -->|Tokens, Latency, Cost, Retries| DB
```

## 2. Core Design Guarantees

1. **Universal Document Extraction (`extraction/`)**:
   - **Digital & Scanned PDFs**: PyMuPDF block + table extraction with automatic RapidOCR / Gemini Vision fallback on image-only pages.
   - **Multi-Sheet Excel**: OpenPyXL dual-pass reading (`data_only=False` for formulas + `data_only=True` for cached values), merged-cell unmerging/propagation, and hidden-sheet scanning with exact `Sheet!Cell` provenance.
   - **Word & CSV**: `python-docx` paragraph heading hierarchy + table row pairing.
2. **Deterministic Calculation Guardrail (`agents/calculation_agent.py`, `services/units.py`)**:
   - All GHG Scope 1, Scope 2 (Location-Based & Market-Based), Scope 3, unit conversions, and intensity KPIs use Python `Decimal` arithmetic and versioned emission factors (`data/emission_factors/emission_factors_v2026_1.json`). Zero LLM arithmetic.
3. **Verification & Conflict Resolution (`agents/verification_agent.py`)**:
   - Detects period, boundary, unit, actual-vs-estimated, and numeric discrepancies across sources. Never silently picks one value—escalates conflicts for human-in-the-loop approval persisted to `approval_history`.
4. **Hybrid RAG & Duplicate Suppression (`agents/rag_agent.py`)**:
   - Combines BM25 keyword retrieval and ChromaDB vector similarity via Reciprocal Rank Fusion (RRF), filters by period/company/facility/source_type, separates primary vs secondary evidence, and suppresses near-duplicate chunks (>0.88 Jaccard / SHA-256 hash).
5. **Failure Recovery & Audit Lineage (`workflows/esg_graph.py`, `database/db.py`)**:
   - Checkpoints full state after every agent step so failed workflows resume cleanly from the last completed step (`POST /workflows/{run_id}/resume`).
