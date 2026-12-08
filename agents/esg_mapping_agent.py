"""ESG Mapping Agent & Schema-Agnostic Questionnaire Intelligence (300-1,000+ questions)."""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from database.db import new_id
from services.llm_service import call_gemini_json, is_llm_configured
from services.units import normalize_unit_value

FRAMEWORKS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "frameworks" / "esg_frameworks.json"
)


def _load_indicators() -> List[Dict[str, Any]]:
    data = json.loads(FRAMEWORKS_PATH.read_text(encoding="utf-8"))
    return data.get("indicators", [])


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _jaccard_or_overlap(q_tokens: set, target_tokens: set) -> float:
    if not q_tokens or not target_tokens:
        return 0.0
    inter = len(q_tokens & target_tokens)
    if inter == 0:
        return 0.0
    return inter / math.sqrt(len(q_tokens) * len(target_tokens))


def map_esg_records(esg_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Map extracted ESG metrics to standardized ESG indicators & BRSR/GRI/IFRS/ESRS/GHG codes."""
    indicators = _load_indicators()
    alias_lookup: Dict[str, Dict[str, Any]] = {}
    for ind in indicators:
        for alias in ind.get("aliases", []):
            alias_lookup[alias.lower()] = ind
        alias_lookup[ind["indicator_name"].lower()] = ind

    unit_fallback_re = re.compile(
        r"\b(MWh|kWh|GWh|GJ|tonnes\s*CO2e|tCO2e|kg\s*CO2e|kilolitres|kiloliters|megalitres|m3|tonnes|kg|employees|hours|%)\b",
        re.IGNORECASE,
    )

    mapped_records: List[Dict[str, Any]] = []
    for record in esg_records:
        mapped = record.copy()
        keyword = str(record.get("keyword", "")).lower().strip()
        ind = alias_lookup.get(keyword)
        if not ind:
            # Fuzzy token fallback across aliases
            kw_toks = set(_tokenize(keyword))
            best_score = 0.0
            for candidate in indicators:
                cand_toks = set(_tokenize(candidate["indicator_name"] + " " + " ".join(candidate.get("aliases", []))))
                score = _jaccard_or_overlap(kw_toks, cand_toks)
                if score > best_score:
                    best_score = score
                    if score >= 0.45:
                        ind = candidate

        if ind:
            mapped["indicator_id"] = ind["indicator_id"]
            mapped["indicator_name"] = ind["indicator_name"]
            mapped["esg_pillar"] = ind["esg_pillar"]
            mapped["framework_refs"] = [f"{k}: {v}" for k, v in ind.get("frameworks", {}).items()]
            mapped["mapping_status"] = "mapped"
        else:
            mapped["indicator_id"] = None
            mapped["indicator_name"] = "Unknown Indicator"
            mapped["esg_pillar"] = "Unclassified"
            mapped["framework_refs"] = []
            mapped["mapping_status"] = "unmapped"

        if not mapped.get("unit"):
            m = unit_fallback_re.search(str(mapped.get("evidence", "")))
            mapped["unit"] = m.group(1) if m else None

        norm_val, norm_unit, _ = normalize_unit_value(
            mapped.get("value"),
            mapped.get("unit"),
            expected_dimension=ind.get("expected_dimension") if ind else None,
        )
        if norm_val is not None:
            mapped["normalized_value"] = norm_val
            mapped["normalized_unit"] = norm_unit

        mapped_records.append(mapped)

    mapped_count = sum(1 for r in mapped_records if r["mapping_status"] == "mapped")
    return {
        "total_records": len(mapped_records),
        "mapped_records": mapped_count,
        "unmapped_records": len(mapped_records) - mapped_count,
        "mapping_results": mapped_records,
    }


# ---------------------------------------------------------------------------
# SCHEMA-AGNOSTIC QUESTIONNAIRE PARSER & SEMANTIC AUTO-FILL
# ---------------------------------------------------------------------------

def detect_questionnaire_columns(columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Semantically identify question_id, question_text, section, framework_hint, and target_unit
    without relying on fixed column names.
    """
    col_lower = {c: re.sub(r"[_-]+", " ", str(c)).strip().lower() for c in columns}

    def _find(patterns: List[str], exclude: Optional[set] = None) -> Optional[str]:
        excl = exclude or set()
        for pat in patterns:
            for orig, low in col_lower.items():
                if orig in excl:
                    continue
                if re.search(pat, low):
                    return orig
        return None

    unit_col = _find([r"^expected\s*unit$", r"^target\s*uom$", r"\buom\b", r"^unit$"])
    used = {unit_col} if unit_col else set()

    q_text_col = _find(
        [
            r"question\s*text",
            r"disclosure\s*prompt",
            r"\bquestion\b",
            r"\bprompt\b",
            r"disclosure\s*(?:requirement|item|query)",
            r"\bquery\b",
            r"metric\s*requested",
            r"indicator\s*description",
            r"description",
            r"\bitem\b",
        ],
        exclude=used,
    )
    if q_text_col:
        used.add(q_text_col)

    q_id_col = _find([r"question\s*id", r"\bqid\b", r"item\s*ref", r"\bid\b", r"code", r"\bref\b", r"number", r"#"], exclude=used)
    if q_id_col:
        used.add(q_id_col)

    section_col = _find([r"section", r"pillar", r"domain", r"category", r"topic", r"theme"], exclude=used)
    if section_col:
        used.add(section_col)

    fw_col = _find([r"framework", r"standard", r"brsr", r"gri", r"esrs", r"ifrs", r"ghg"], exclude=used)

    if not q_text_col and columns:
        remaining = [c for c in columns if c not in used]
        q_text_col = remaining[-1] if remaining else columns[-1]

    return {
        "question_id": q_id_col,
        "question_text": q_text_col,
        "section": section_col,
        "framework_hint": fw_col,
        "unit_hint": unit_col,
    }


def load_questionnaire_file(file_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[str]]]:
    """Read CSV, XLSX, or JSON questionnaire into standardized question dicts."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path).fillna("")
    elif ext in (".xlsx", ".xlsm"):
        df = pd.read_excel(path).fillna("")
    elif ext == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw).fillna("")
    else:
        raise ValueError(f"Unsupported questionnaire file format: {ext}")

    detected = detect_questionnaire_columns(list(df.columns))
    rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        q_text = str(row.get(detected["question_text"], "")).strip() if detected["question_text"] else ""
        if not q_text:
            continue
        rows.append(
            {
                "row_index": int(idx) + 1,
                "question_id": str(row.get(detected["question_id"], f"Q-{idx+1}")).strip()
                if detected["question_id"]
                else f"Q-{idx+1}",
                "section": str(row.get(detected["section"], "")).strip() if detected["section"] else "",
                "framework_hint": str(row.get(detected["framework_hint"], "")).strip()
                if detected["framework_hint"]
                else "",
                "unit_hint": str(row.get(detected["unit_hint"], "")).strip() if detected["unit_hint"] else "",
                "question_text": q_text,
            }
        )
    return rows, detected


def autofill_questionnaire(
    questions: List[Dict[str, Any]],
    mapped_records: List[Dict[str, Any]],
    calculation_result: Optional[Dict[str, Any]] = None,
    conflicts: Optional[List[Dict[str, Any]]] = None,
    rag_retriever=None,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Auto-fill 300-1,000+ ESG questionnaire items semantically with source citations,
    deterministic calculation lineage, and conflict escalation safety.
    """
    indicators = _load_indicators()
    calc = calculation_result or {}
    calc_id = calc.get("calc_id")

    # Index records by indicator_id
    by_indicator: Dict[str, List[Dict[str, Any]]] = {}
    for rec in mapped_records:
        ind_id = rec.get("indicator_id")
        if ind_id:
            by_indicator.setdefault(ind_id, []).append(rec)

    # Index conflicts by indicator_id
    conflict_by_ind: Dict[str, Dict[str, Any]] = {}
    for conf in conflicts or []:
        if conf.get("indicator_id") and conf.get("status") in ("escalated", "evidence_requested"):
            conflict_by_ind[conf["indicator_id"]] = conf

    # Pre-tokenize indicators for O(Q * I) sub-second mapping across 1,000 questions
    ind_profiles = []
    for ind in indicators:
        fw_text = " ".join(f"{k} {v}" for k, v in ind.get("frameworks", {}).items())
        alias_text = " ".join(ind.get("aliases", []))
        full_tokens = set(_tokenize(f"{ind['indicator_name']} {ind['category']} {alias_text} {fw_text}"))
        ind_profiles.append((ind, full_tokens, [a.lower() for a in ind.get("aliases", [])]))

    # Special calculated KPI matchers
    calc_mappings = [
        (["total ghg", "total emissions", "scope 1 2 3", "combined emissions", "overall carbon footprint"], "total_location_based", "tonnes CO2e", "Deterministic Total GHG (Location-Based)"),
        (["total market-based", "market based total emissions"], "total_market_based", "tonnes CO2e", "Deterministic Total GHG (Market-Based)"),
        (["scope 2 market", "market-based scope 2", "market based scope 2"], "scope_2_market", "tonnes CO2e", "Deterministic Scope 2 Market-Based"),
        (["renewable energy share", "renewable percentage", "% renewable", "renewable energy %"], "intensity:renewable_energy_share_pct", "%", "Deterministic Renewable Share KPI"),
        (["waste recycling rate", "% waste recycled", "recycling rate"], "intensity:waste_recycling_rate_pct", "%", "Deterministic Waste Recycling Rate KPI"),
        (["water recycling rate", "water reuse rate", "% water recycled"], "intensity:water_recycling_rate_pct", "%", "Deterministic Water Recycling Rate KPI"),
        (["emissions intensity per employee", "ghg per employee"], "intensity:ghg_intensity_per_employee_tco2e", "tCO2e/employee", "Deterministic GHG Intensity per Employee"),
    ]

    answers: List[Dict[str, Any]] = []
    unmatched_for_llm: List[int] = []

    for q_idx, q in enumerate(questions):
        q_text = q["question_text"]
        q_low = q_text.lower()
        q_full = f"{q_text} {q.get('section', '')} {q.get('framework_hint', '')}".strip()
        q_toks = set(_tokenize(q_full))

        # 1. Check calculated KPI match first when asking for totals/shares/intensities
        matched_calc_key = None
        matched_calc_unit = None
        matched_calc_label = None
        for phrases, c_key, c_unit, c_label in calc_mappings:
            if any(p in q_low for p in phrases):
                matched_calc_key = c_key
                matched_calc_unit = c_unit
                matched_calc_label = c_label
                break

        if matched_calc_key:
            if matched_calc_key.startswith("intensity:"):
                k_name = matched_calc_key.split(":", 1)[1]
                val = calc.get("intensity_kpis", {}).get(k_name)
            else:
                val = calc.get(matched_calc_key)

            if val is not None:
                formula = calc.get("formulas", {}).get(
                    matched_calc_key.replace("intensity:", ""), "Deterministic Python Decimal Calculation"
                )
                answers.append(
                    {
                        "answer_id": new_id("ans"),
                        "row_index": q["row_index"],
                        "question_id": q.get("question_id"),
                        "section": q.get("section"),
                        "framework_hint": q.get("framework_hint"),
                        "question_text": q_text,
                        "mapped_indicator_id": "CALC-KPI",
                        "answer_value": f"{val}",
                        "answer_unit": matched_calc_unit,
                        "confidence": 0.96,
                        "status": "answered",
                        "source_reference": f"{matched_calc_label} (EF v{calc.get('emission_factor_version', '2026.1')})",
                        "source_type": "primary_calculation",
                        "evidence_excerpt": formula,
                        "calculation_id": calc_id,
                        "exec_id": exec_id,
                        "approval_status": "pending_review",
                        "audit_lineage": {
                            "question_id": q.get("question_id"),
                            "agent_exec_id": exec_id,
                            "calculation_id": calc_id,
                            "formula": formula,
                            "emission_factor_version": calc.get("emission_factor_version"),
                        },
                    }
                )
                continue

        # 2. Semantic + alias match against taxonomy indicators
        best_ind = None
        best_score = 0.0
        for ind, ind_toks, aliases in ind_profiles:
            score = _jaccard_or_overlap(q_toks, ind_toks)
            if any(a in q_low for a in aliases):
                score += 0.45
            fw_hint = str(q.get("framework_hint", "")).lower()
            if fw_hint and any(fw_hint in str(v).lower() for v in ind.get("frameworks", {}).values()):
                score += 0.30
            if score > best_score:
                best_score = score
                best_ind = ind

        if best_ind and best_score >= 0.28:
            ind_id = best_ind["indicator_id"]

            # Never silently pick a value if this indicator has an active escalated conflict!
            if ind_id in conflict_by_ind:
                conf = conflict_by_ind[ind_id]
                answers.append(
                    {
                        "answer_id": new_id("ans"),
                        "row_index": q["row_index"],
                        "question_id": q.get("question_id"),
                        "section": q.get("section"),
                        "framework_hint": q.get("framework_hint"),
                        "question_text": q_text,
                        "mapped_indicator_id": ind_id,
                        "answer_value": "ESCALATED: CONFLICT DETECTED",
                        "answer_unit": best_ind.get("canonical_unit"),
                        "confidence": round(min(0.95, best_score), 2),
                        "status": "conflict_escalated",
                        "source_reference": f"Conflict {conf['conflict_id']} ({conf['conflict_type']})",
                        "source_type": "conflict",
                        "evidence_excerpt": conf["description"],
                        "calculation_id": None,
                        "exec_id": exec_id,
                        "approval_status": "escalated",
                        "audit_lineage": {
                            "question_id": q.get("question_id"),
                            "mapped_indicator": ind_id,
                            "conflict_id": conf["conflict_id"],
                            "candidate_values": conf.get("values", []),
                        },
                    }
                )
                continue

            matched_recs = by_indicator.get(ind_id, [])
            if matched_recs:
                best_rec = max(matched_recs, key=lambda r: float(r.get("confidence") or 0.5))
                ans_val = best_rec.get("normalized_value") if best_rec.get("normalized_value") is not None else best_rec.get("value")
                ans_unit = best_rec.get("normalized_unit") or best_rec.get("unit") or best_ind.get("canonical_unit")
                src_ref = best_rec.get("page_or_cell_ref") or (f"Page {best_rec.get('page')}" if best_rec.get("page") else "Document")
                answers.append(
                    {
                        "answer_id": new_id("ans"),
                        "row_index": q["row_index"],
                        "question_id": q.get("question_id"),
                        "section": q.get("section"),
                        "framework_hint": q.get("framework_hint"),
                        "question_text": q_text,
                        "mapped_indicator_id": ind_id,
                        "answer_value": str(ans_val),
                        "answer_unit": ans_unit,
                        "confidence": round(min(0.98, 0.55 + best_score * 0.4), 2),
                        "status": "answered",
                        "source_reference": src_ref,
                        "source_type": best_rec.get("source_type", "primary"),
                        "evidence_excerpt": str(best_rec.get("evidence", ""))[:300],
                        "calculation_id": None,
                        "exec_id": exec_id,
                        "approval_status": "pending_review",
                        "audit_lineage": {
                            "question_id": q.get("question_id"),
                            "agent_exec_id": exec_id,
                            "mapped_indicator": ind_id,
                            "metric_id": best_rec.get("metric_id"),
                            "source_reference": src_ref,
                            "evidence_hash": best_rec.get("evidence_hash"),
                            "reporting_period": best_rec.get("reporting_period"),
                            "facility": best_rec.get("facility"),
                        },
                    }
                )
                continue

        # 3. Fallback to Hybrid RAG Evidence search if available
        if rag_retriever is not None:
            rag_res = rag_retriever(q_text, mapped_records, top_k=2)
            hits = rag_res.get("retrieved_evidence", [])
            if hits and hits[0].get("relevance_score", 0) >= 2.0:
                top_hit = hits[0]
                answers.append(
                    {
                        "answer_id": new_id("ans"),
                        "row_index": q["row_index"],
                        "question_id": q.get("question_id"),
                        "section": q.get("section"),
                        "framework_hint": q.get("framework_hint"),
                        "question_text": q_text,
                        "mapped_indicator_id": best_ind["indicator_id"] if best_ind else None,
                        "answer_value": str(top_hit.get("value") or top_hit.get("evidence", "")[:120]),
                        "answer_unit": top_hit.get("unit"),
                        "confidence": 0.72,
                        "status": "answered",
                        "source_reference": top_hit.get("page_or_cell_ref") or f"Page {top_hit.get('page')}",
                        "source_type": top_hit.get("source_type", "primary"),
                        "evidence_excerpt": str(top_hit.get("evidence", ""))[:300],
                        "calculation_id": None,
                        "exec_id": exec_id,
                        "approval_status": "pending_review",
                        "audit_lineage": {
                            "question_id": q.get("question_id"),
                            "agent_exec_id": exec_id,
                            "retrieval_method": "hybrid_rag",
                            "relevance_score": top_hit.get("relevance_score"),
                        },
                    }
                )
                continue

        # Otherwise record missing disclosure (never fabricate!)
        ans_idx = len(answers)
        if is_llm_configured() and len(unmatched_for_llm) < 25:
            unmatched_for_llm.append(ans_idx)

        answers.append(
            {
                "answer_id": new_id("ans"),
                "row_index": q["row_index"],
                "question_id": q.get("question_id"),
                "section": q.get("section"),
                "framework_hint": q.get("framework_hint"),
                "question_text": q_text,
                "mapped_indicator_id": best_ind["indicator_id"] if best_ind else None,
                "answer_value": None,
                "answer_unit": best_ind.get("canonical_unit") if best_ind else q.get("unit_hint") or None,
                "confidence": 0.0,
                "status": "missing_disclosure",
                "source_reference": None,
                "source_type": None,
                "evidence_excerpt": "No verified disclosure found in provided evidence.",
                "calculation_id": None,
                "exec_id": exec_id,
                "approval_status": "missing",
                "audit_lineage": {
                    "question_id": q.get("question_id"),
                    "agent_exec_id": exec_id,
                    "mapped_indicator": best_ind["indicator_id"] if best_ind else None,
                    "reason": "Missing disclosure in source corpus",
                },
            }
        )

    # Optional LLM semantic refinement on unresolved questions (strictly grounded in mapped_records)
    if unmatched_for_llm and mapped_records and is_llm_configured():
        sample_questions = [
            {"index": idx, "question": answers[idx]["question_text"]} for idx in unmatched_for_llm[:20]
        ]
        available_facts = [
            {
                "indicator_id": r.get("indicator_id"),
                "indicator_name": r.get("indicator_name"),
                "value": r.get("value"),
                "unit": r.get("unit"),
                "ref": r.get("page_or_cell_ref"),
                "evidence": str(r.get("evidence", ""))[:180],
            }
            for r in mapped_records[:40]
        ]
        llm_res = call_gemini_json(
            prompt=(
                "Map these unresolved ESG questionnaire questions to available extracted facts ONLY if there is a genuine match. "
                "Never invent values. Return JSON list of {index, indicator_id, answer_value, answer_unit, source_reference, confidence}.\n"
                f"QUESTIONS: {json.dumps(sample_questions)}\nFACTS: {json.dumps(available_facts)}"
            ),
            agent_name="ESG Mapping Agent",
            run_id=run_id,
            exec_id=exec_id,
        )
        if llm_res.get("ok") and isinstance(llm_res.get("data"), list):
            valid_ids = {f["indicator_id"] for f in available_facts if f.get("indicator_id")}
            for item in llm_res["data"]:
                idx = item.get("index")
                ind_id = item.get("indicator_id")
                if isinstance(idx, int) and 0 <= idx < len(answers) and ind_id in valid_ids and item.get("answer_value"):
                    answers[idx]["mapped_indicator_id"] = ind_id
                    answers[idx]["answer_value"] = str(item["answer_value"])
                    answers[idx]["answer_unit"] = item.get("answer_unit")
                    answers[idx]["source_reference"] = item.get("source_reference")
                    answers[idx]["confidence"] = float(item.get("confidence", 0.78))
                    answers[idx]["status"] = "answered"
                    answers[idx]["approval_status"] = "pending_review"

    answered_count = sum(1 for a in answers if a["status"] in ("answered", "approved"))
    missing_count = sum(1 for a in answers if a["status"] == "missing_disclosure")
    conflict_count = sum(1 for a in answers if a["status"] == "conflict_escalated")

    return {
        "total_questions": len(answers),
        "answered_count": answered_count,
        "missing_count": missing_count,
        "conflict_count": conflict_count,
        "evidence_coverage_pct": round((answered_count / len(answers)) * 100.0, 2) if answers else 0.0,
        "answers": answers,
    }
