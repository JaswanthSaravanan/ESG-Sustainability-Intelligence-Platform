# ESG Sustainability Intelligence Platform

Autonomous Multi-Agent AI system for enterprise ESG sustainability reporting, universal document extraction, schema-agnostic questionnaire auto-fill (300–1,000+ questions), deterministic GHG calculations, conflict escalation, compliance assessment, and full audit lineage.

Target frameworks: **BRSR**, **GRI**, **IFRS S1/S2**, **ESRS**, and **GHG Protocol**.

---

## 1. Project Overview & Architecture

- **12 Registered Agents** orchestrated via a stateful **LangGraph `StateGraph`** with SQLite checkpointing and failure recovery (`workflows/esg_graph.py`, `agents/agent_registry.py`):
  1. `Orchestrator Agent` — Supervises end-to-end LangGraph execution, SQLite checkpoints, and failure resume (`POST /workflows/{run_id}/resume`).
  2. `Planner Agent` — Dynamically determines execution steps (Gemini autonomous planner + validated fallback).
  3. `Web Search Agent` — Discovers public ESG filings and standards via Tavily Search API.
  4. `Web Scraping Agent` — Scrapes ESG webpages respecting `robots.txt`, per-domain rate limits, pagination, and JS hydration/Playwright, tracking URLs, dates, and UTC retrieval timestamps.
  5. `Document Extraction Agent` — Extracts normalized metrics (`value`, `unit`, `reporting_period`, `facility`, `boundary`, `actual_or_estimated`, `page_or_cell_ref`, `confidence`) across digital/scanned PDFs, OCR, Excel workbooks, Word documents, and CSVs.
  6. `ESG Mapping Agent` — Maps metrics to BRSR/GRI/IFRS S1-S2/ESRS/GHG Protocol taxonomy and runs schema-agnostic semantic auto-fill across 300–1,000+ question questionnaires.
  7. `RAG Agent` — Hybrid **BM25 + ChromaDB** vector retrieval via Reciprocal Rank Fusion (RRF), period/company/facility filtering, primary vs. secondary separation, and SHA-256 + Jaccard duplicate suppression.
  8. `Calculation Agent` — Zero-LLM-math Python `Decimal` engine using versioned emission factors (`data/emission_factors/emission_factors_v2026_1.json`) for Scope 1, Scope 2 (Location & Market-Based), Scope 3, unit conversions, and intensity KPIs.
  9. `Verification Agent` — Detects period, boundary, unit, actual-vs-estimated, and numeric conflicts; escalates conflicts without ever silently picking one value.
  10. `Compliance Agent` — Evaluates applicability and materiality rules (`data/frameworks/esg_frameworks.json`) to distinguish `missing_disclosure` (data gap) from `non_compliance` (active failure) and `not_applicable`.
  11. `Research Agent` — Synthesizes primary corporate evidence and secondary web research to surface disclosure gaps.
  12. `Report Generation Agent` — Compiles citation-backed Markdown ESG Sustainability Intelligence Reports.

- **Architecture Diagram & Database Schema**:
  - Visual Architecture Diagram (SVG): [`architecture/system_architecture.svg`](architecture/system_architecture.svg)
  - System architecture & Mermaid diagram: [`architecture/system_architecture.md`](architecture/system_architecture.md)
  - Benchmark & Accuracy Report: [`reports/BENCHMARK_REPORT.md`](reports/BENCHMARK_REPORT.md)
  - Full SQLite schema (14 tables covering checkpoints, executions, LLM/tool telemetry, metrics, evidence chunks, calculations, conflicts, compliance, questionnaires, approvals, reports): [`database/schema.sql`](database/schema.sql)

---

## 2. Tech Stack

- **Backend & Orchestration**: Python 3.12 / 3.13, FastAPI, Uvicorn, LangGraph, Pydantic
- **LLM & Retrieval**: Google Gemini API (`services/llm_service.py`), ChromaDB, BM25 (`rank-bm25`), Tavily Search API, BeautifulSoup4
- **Universal Extraction & OCR**: PyMuPDF (`pymupdf`), RapidOCR ONNX (`rapidocr-onnxruntime`), OpenPyXL (`openpyxl`), `python-docx`, Pillow
- **Frontend UI**: Streamlit + Plotly (`frontend/app.py`)
- **Database & Testing**: SQLite (`database/db.py`), Pytest (`tests/test_platform.py`)
- **Deployment**: Docker (`Dockerfile`, `docker-compose.yml`, `start.sh`) targeting Render / Railway

---

## 3. Environment Variables & Dependencies

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

| Variable | Required | Description |
| --- | --- | --- |
| `TAVILY_API_KEY` | Recommended | Tavily Search API key for live `Web Search Agent` discovery |
| `GEMINI_API_KEY` | Recommended | Google Gemini API key for autonomous LLM planning, extraction enrichment, semantic refinement, and executive synthesis |
| `GEMINI_MODEL` | Optional | Default `gemini-3.5-flash` |
| `API_URL` | Optional | FastAPI URL for Streamlit UI (default `http://127.0.0.1:8000`) |
| `ESG_DB_PATH` | Optional | SQLite database file path (default `database/esg_platform.db`) |
| `PORT` | Optional | UI port in Docker / Render / Railway (default `8501`) |

Dependencies are defined in `requirements.txt` (`fastapi`, `uvicorn[standard]`, `streamlit`, `langgraph`, `langchain`, `pymupdf`, `openpyxl`, `python-docx`, `chromadb`, `pandas`, `plotly`, `pydantic`, `python-dotenv`, `python-multipart`, `requests`, `httpx`, `tavily-python`, `beautifulsoup4`, `rank-bm25`, `rapidocr-onnxruntime`, `pytest`, `numpy`, `pillow`).

---

## 4. Step-by-Step Local Setup & Execution

### A. Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### B. Start FastAPI Backend (Terminal 1)
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger API docs are available at `http://127.0.0.1:8000/docs`.

### C. Start Streamlit Dashboard UI (Terminal 2)
```powershell
streamlit run frontend/app.py --server.port 8501
```
Open `http://localhost:8501` in your browser.

### D. Run Tests & Accuracy Benchmarks
```powershell
# Run full 12-test integration suite
pytest -v tests/test_platform.py

# Run real public dataset evaluation + 360Q benchmark + 1,000Q stress test
python tests/evaluate_accuracy.py
```

---

## 5. Datasets, Ground-Truth Accuracy & Stress-Test Results

### Public & Multi-Format Datasets
1. **Real Public Corporate ESG Dataset**: `data/documents/public/microsoft_2024_data_fact_sheet.pdf` — Microsoft 2024 Environmental Sustainability Report Data Fact Sheet (23 pages, FY20–FY23 multi-year tables, Scope 1, Scope 2 Location & Market-Based, Scope 3, Energy, Water, Waste).
2. **Multi-Format Enterprise Verification Suite** (`data/documents/fixtures/`):
   - `horizon_esg_workbook.xlsx` — Multi-sheet Excel workbook with merged banner cells (`A1:E1`), hidden audit sheet (`Hidden_Social_Gov_Audit`), and Excel formulas (`=SUM(C6:C7)`).
   - `horizon_esg_supplement.docx` — Word document introducing deliberate Scope 1 boundary & actual-vs-estimated conflicts.
   - `scanned_utility_invoice.pdf` — Zero-text image PDF exercising RapidOCR extraction.
3. **Questionnaires** (`data/questionnaires/`):
   - `esg_benchmark_360.csv` / `.xlsx` — 360-question multi-framework benchmark (BRSR, GRI, IFRS S1/S2, ESRS, GHG Protocol) with non-standard columns (`Item_Ref`, `ESG_Domain`, `Standard_Tag`, `Disclosure_Prompt`, `Target_UOM`).
   - `esg_stress_test_1000.csv` — 1,000-question scale & latency stress-test dataset (`QID`, `Pillar_Topic`, `Framework_Reference`, `Metric_Requested`, `Unit`).

### Measured Accuracy & Stress-Test Scores (`reports/evaluation_results.json`)

| Metric | Measured Result | Scope / Notes |
| --- | --- | --- |
| **Extraction Accuracy** | **100.0% (10/10)** | Microsoft FY23 Scope 1 (`144,960 tCO2e`), Scope 2 Loc (`8,077,403`), Scope 2 Mkt (`393,134`), Scope 3 (`16,624,000`), Electricity (`23,567,502 MWh`), Renewables (`23,567,502 MWh`), Water Consumption (`7,844,000 kL`), Water Withdrawal (`12,951,000 kL`), Waste Generated (`36,392 t`), Waste Diverted (`24,663 t`) |
| **Questionnaire Auto-Fill Accuracy (360Q)** | **83.33%** (`0.161s`) | Evaluated against `esg_benchmark_360_ground_truth.json` across 360 multi-framework questions |
| **Evidence Coverage** | **98.48%** | Answered items backed by verbatim document citations or deterministic calculation IDs (zero fabricated citations) |
| **Validation Pass Rate** | **100.0% (6/6)** | Deterministic `Decimal` totals (`17,162,094.0 tCO2e` market-based, `24,846,363.0 tCO2e` location-based) and GJ-to-MWh intensity checks |
| **1,000-Question Stress Test** | **0.166s (`6,024.1` Q/s)** | Schema-agnostic detection (`Metric_Requested`), 758 answered, 123 conflict-escalated, 119 missing disclosures |
| **Pytest Suite (`tests/test_platform.py`)** | **12/12 passed (`11.41s`)** | Covers 12-agent registry, Excel/Word/OCR extraction, calculations, conflict escalation, compliance, Hybrid RAG, `robots.txt`, 360Q auto-fill, LangGraph failure recovery, and FastAPI endpoints |

---

## 6. Docker & Cloud Deployment (Render / Railway)

The repository includes a single-container `Dockerfile` and `start.sh` that boots FastAPI (`127.0.0.1:8000`) and Streamlit (`0.0.0.0:$PORT`) together so cloud platforms exposing a single `$PORT` work out of the box.

### Run Locally with Docker
```bash
docker compose up --build
```

### Deploy to Render (Recommended)
1. Push this repository to a public GitHub repository.
2. In Render, click **New + -> Web Service** and connect your GitHub repo.
3. Choose **Environment: Docker** (`Dockerfile` is auto-detected).
4. Add environment variables `GEMINI_API_KEY` and `TAVILY_API_KEY` under **Environment**.
5. Deploy — Render injects `$PORT`, and `start.sh` automatically binds Streamlit to `$PORT` backed by FastAPI.
