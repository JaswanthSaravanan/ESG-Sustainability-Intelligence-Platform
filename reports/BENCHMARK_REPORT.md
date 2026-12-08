# ESG Sustainability Intelligence Platform — Benchmark & Evaluation Report

**Evaluation Date:** December 8, 2026  
**Raw Telemetry Artifact:** [`reports/evaluation_results.json`](evaluation_results.json)  
**Test Suite:** [`tests/test_platform.py`](../tests/test_platform.py) & [`tests/evaluate_accuracy.py`](../tests/evaluate_accuracy.py)

---

## 1. Executive Summary

| Benchmark Dimension | Measured Score | Ground Truth / Verification Basis |
| --- | --- | --- |
| **Extraction Accuracy (Public Corporate PDF)** | **100.0% (10/10)** | Microsoft 2024 Environmental Data Fact Sheet (23 pages, FY23 disclosures) |
| **Questionnaire Auto-Fill Accuracy (360 Questions)** | **83.33% (`0.161s`)** | [`esg_benchmark_360_ground_truth.json`](../data/questionnaires/esg_benchmark_360_ground_truth.json) across BRSR, GRI, IFRS S1/S2, ESRS, GHG Protocol |
| **Evidence Coverage** | **98.48%** | Answered questions anchored to verbatim source citations or deterministic calculation formulas |
| **Deterministic Calculation Validation Pass Rate** | **100.0% (6/6)** | Python `Decimal` totals, dual Scope 2 (Location & Market), GJ-to-MWh & megaliter conversions |
| **1,000-Question Scale Stress Test** | **0.166s (`6,024.1` Q/s)** | Schema-agnostic auto-fill across 1,000 multi-framework questions |
| **End-to-End Pytest Suite** | **12/12 Passed (`11.41s`)** | 12-agent registry, Excel/Word/OCR, conflict escalation, compliance, Hybrid RAG, `robots.txt`, LangGraph failure recovery, FastAPI |

---

## 2. Real Public ESG Dataset Evaluation (Microsoft 2024 Environmental Data Fact Sheet)

Source document: [`data/documents/public/microsoft_2024_data_fact_sheet.pdf`](../data/documents/public/microsoft_2024_data_fact_sheet.pdf) (23 pages, FY20–FY23).

### A. Indicator-Level Extraction Accuracy (`10/10` = `100.0%`)

| Indicator ID | ESG Metric | Ground Truth (FY23) | Normalized Extracted Value | Status |
| --- | --- | --- | --- | --- |
| `ENV-EMISSIONS-001` | Scope 1 Emissions | `144,960 mtCO2e` | `144,960.0 tonnes CO2e` | Matched |
| `ENV-EMISSIONS-002` | Scope 2 (Location-Based) | `8,077,403 mtCO2e` | `8,077,403.0 tonnes CO2e` | Matched |
| `ENV-EMISSIONS-002M` | Scope 2 (Market-Based) | `393,134 mtCO2e` | `393,134.0 tonnes CO2e` | Matched |
| `ENV-EMISSIONS-003` | Scope 3 Subtotal | `16,624,000 mtCO2e` | `16,624,000.0 tonnes CO2e` | Matched |
| `ENV-ENERGY-001` | Electricity Consumption | `23,567,502 MWh` | `23,567,502.0 MWh` | Matched |
| `ENV-ENERGY-002` | Renewable Energy Consumption | `23,567,502 MWh` | `23,567,502.0 MWh` | Matched |
| `ENV-WATER-001` | Water Consumption | `7,844 megaliters` | `7,844,000.0 kilolitres` | Matched |
| `ENV-WATER-002` | Water Withdrawal | `12,951 megaliters` | `12,951,000.0 kilolitres` | Matched |
| `ENV-WASTE-001` | Waste Generated | `36,392 metric tons` | `36,392.0 tonnes` | Matched |
| `ENV-WASTE-002` | Waste Diverted / Recycled | `24,663 metric tons` | `24,663.0 tonnes` | Matched |

### B. Deterministic GHG & Intensity Calculations (`6/6` = `100.0%`)

- **Total Emissions (Location-Based):** `24,846,363.0 tonnes CO2e`
- **Total Emissions (Market-Based):** `17,162,094.0 tonnes CO2e`
- **Total Energy (GJ → MWh conversion):** `86,428,325 GJ` → `24,007,868.0575 MWh`
- **Renewable Energy Share (% of Total Energy):** `98.1657%`
- **Waste Diversion Rate:** `67.7704%`
- **GHG Intensity per \$M Revenue (`\$211,915M`):** `38.8003 tCO2e / \$M`

---

## 3. Multi-Format Extraction, OCR & Conflict Escalation

Verified across [`horizon_esg_workbook.xlsx`](../data/documents/fixtures/horizon_esg_workbook.xlsx), [`horizon_esg_supplement.docx`](../data/documents/fixtures/horizon_esg_supplement.docx), and [`scanned_utility_invoice.pdf`](../data/documents/fixtures/scanned_utility_invoice.pdf):

- **Excel Workbook:** 2 sheets parsed including 1 hidden sheet (`Hidden_Social_Gov_Audit`), merged banner (`A1:E1`) resolved cleanly, Excel formula `=SUM(C6:C7)` evaluated deterministically to `6,200.0`.
- **OCR Scanned PDF:** RapidOCR activated (`ocr_used: true`) on zero-text image PDF.
- **Conflict Escalation:** `4` conflicts automatically detected and escalated without silent selection (`boundary_mismatch`, `actual_vs_estimated`, `value_discrepancy`).

---

## 4. 1,000-Question Schema-Agnostic Stress Test

- **Dataset:** [`data/questionnaires/esg_stress_test_1000.csv`](../data/questionnaires/esg_stress_test_1000.csv) (1,000 rows)
- **Schema-Agnostic Column Detection:** Automatically mapped `QID` → `question_id`, `Metric_Requested` → `question_text`, `Pillar_Topic` → `section`, `Framework_Reference` → `framework_hint`, `Unit` → `unit_hint`
- **Results:** `758` answered, `123` conflict-escalated (refused silent selection), `119` flagged as missing disclosure (zero fabricated answers)
- **Latency & Throughput:** **`0.166 seconds`** (**`6,024.1 questions/sec`**)

---

## 5. Live Multi-Agent Gemini Execution Telemetry

Verified end-to-end live run (`run_c0e38eff4306`) against Microsoft 2024 Data Fact Sheet + 360-question benchmark via FastAPI:

- **Total Orchestrator Execution Time:** `13.10s` (`completed`)
- **Active Model:** `gemini-3.5-flash` (`thinkingBudget=0`)
- **LLM Usage:** `3` calls (`Planner Agent`: `1.91s`, `Research Agent`: `3.73s`, `Report Generation Agent`: `1.85s`) | **`2,322` total tokens** | **`\$0.000885` total cost**
