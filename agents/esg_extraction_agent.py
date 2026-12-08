"""Document Extraction Agent.
Extracts normalized ESG metrics across Environmental, Social, and Governance pillars
from digital PDFs, OCR'd scans, multi-year PDF tables, Excel workbooks, Word docs, and CSVs.
"""

import hashlib
import re
from typing import Any, Dict, List, Optional

from database.db import new_id
from services.llm_service import call_gemini_json, is_llm_configured
from services.units import normalize_unit_value

ESG_PATTERNS = [
    # Environmental - Emissions
    ("Emissions", "scope 2 market", r"\bscope\s*2\b.*\bmarket[\s-]*based\b|\bmarket[\s-]*based\b.*\bscope\s*2\b"),
    ("Emissions", "scope 2 location", r"\bscope\s*2\b.*\blocation[\s-]*based\b|\blocation[\s-]*based\b.*\bscope\s*2\b"),
    ("Emissions", "scope 1", r"\bscope\s*1\b(?:\s+emissions)?"),
    ("Emissions", "scope 2", r"\bscope\s*2\b(?:\s+emissions)?"),
    ("Emissions", "scope 3", r"\bscope\s*3\b(?:\s+(?:subtotal\s+)?emissions)?"),
    ("Emissions", "ghg intensity", r"\b(?:ghg|emissions|carbon)\s*intensity\b"),
    # Environmental - Energy
    ("Energy", "renewable energy consumption", r"\b(?:total\s+)?renewable\s+(?:energy|electricity|power)(?:\s+consumption)?\b"),
    ("Energy", "electricity consumption", r"\b(?:electricity|power)\s+(?:consumption|consumed|used|purchased)\b|\bpurchased\s+electricity\b"),
    ("Energy", "total energy consumption", r"\btotal\s+energy\s+consumption\b|\benergy\s+consumption\b"),
    ("Energy", "solar energy", r"\bsolar\s+energy\b"),
    # Environmental - Water
    ("Water", "water withdrawal", r"\b(?:total\s+)?water\s+withdrawal[s]?\b|\bfreshwater\s+withdrawal\b"),
    ("Water", "water recycled", r"\bwater\s+(?:recycled|reused)\b|\brecycled\s+water\b"),
    ("Water", "water consumption", r"\b(?:total\s+)?water\s+(?:consumption|usage)\b"),
    # Environmental - Waste
    ("Waste", "recycled waste", r"\brecycled\s+waste\b|\bwaste\s+(?:recycled|recovered|diverted)\b|\bdiverted\s+subtotal\b"),
    ("Waste", "waste generated", r"\b(?:total\s+)?waste\s+(?:generated|generation)\b|\btotal\s+waste\b"),
    # Social
    ("Workforce", "total employees", r"\b(?:total\s+employees|total\s+workforce|permanent\s+employees|headcount)\b"),
    ("Diversity", "women in workforce", r"\b(?:women\s+in\s+workforce|female\s+employees|women\s+employees|gender\s+diversity)\b"),
    ("Safety", "ltifr", r"\b(?:ltifr|lost\s+time\s+injury\s+frequency\s+rate|injury\s+frequency\s+rate)\b"),
    ("Training", "training hours", r"\b(?:training\s+hours|learning\s+hours|employee\s+training)\b"),
    # Governance
    ("Governance", "board independence", r"\b(?:independent\s+directors|board\s+independence)\b"),
    ("Governance", "anti-corruption", r"\b(?:anti[\s-]*corruption|bribery\s+incidents|ethics\s+complaints)\b"),
]

UNIT_REGEX = re.compile(
    r"(tonnes\s*CO2e|metric\s+tons\s+CO2e|metric\s+tonnes\s+CO2e|kg\s*CO2e|Mt\s*CO2e|kt\s*CO2e|"
    r"mtCO\s*(?:subscript\s*2\s*)?e|tCO2e|t\s*CO2e|MWh|kWh|GWh|GJ|TJ|MJ|MMBtu|"
    r"kilolitres|kiloliters|megalitres|megaliters|litres|liters|m3|cubic\s+met(?:er|re)s|"
    r"metric\s+tons|tonnes|kg|kilograms|employees|FTE|hours|%)",
    re.IGNORECASE,
)

YEAR_REGEX = re.compile(r"\b((?:FY\s*)?202[0-6](?:\s*[-–]\s*2?[0-9])?|FY2[0-6])\b", re.IGNORECASE)
FACILITY_REGEX = re.compile(
    r"\b([A-Z][A-Za-z0-9\s-]{2,25}(?:Plant|Campus|Facility|Hub|Site|Unit|Headquarters|Operations))\b"
)


def _normalize_extracted_unit(unit_raw: Optional[str]) -> Optional[str]:
    if not unit_raw:
        return None
    u = " ".join(unit_raw.split())
    if re.search(r"mtco\s*(?:subscript\s*2\s*)?e", u, re.IGNORECASE):
        return "mtCO2e"
    if u.lower() == "metric tons":
        return "metric tons"
    return u


def _detect_actual_or_estimated(text: str) -> str:
    lower = text.lower()
    if any(tok in lower for tok in ("estimated", "estimate", "extrapolated", "approx", "proxy", "projected")):
        return "estimated"
    return "actual"


def _detect_boundary(text: str, facility: Optional[str]) -> str:
    lower = text.lower()
    if any(tok in lower for tok in ("consolidated", "global", "group-wide", "all operations", "enterprise-wide")):
        return "consolidated_group"
    if facility:
        return f"facility:{facility}"
    return "operational_control"


def _match_esg_pattern(label: str) -> tuple:
    # Exclude composite sum rows (Scope 1 + 2, Scope 1 + 2 + 3) from matching bare Scope 1
    if re.search(r"scope\s*1\s*\+\s*2", label, re.IGNORECASE):
        return None, None
    for cat, kw, pattern in ESG_PATTERNS:
        if re.search(pattern, label, flags=re.IGNORECASE):
            return cat, kw
    return None, None


def _extract_number_and_unit(line: str, matched_keyword: str) -> tuple:
    cleaned = re.sub(r"\bscope\s*[123]\d*\b", " ", line, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:Table|Section|Note|Category|GRI|BRSR|ESRS|IFRS)\s*[A-Z0-9.-]*\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:FY\s*)?202[0-6](?:\s*[-–]\s*2?[0-9])?\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bFY2[0-6]\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bCO2e?\b", " ", cleaned, flags=re.IGNORECASE)
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    if not numbers:
        return None, None
    val = numbers[0]
    unit_match = UNIT_REGEX.search(line)
    unit = _normalize_extracted_unit(unit_match.group(1)) if unit_match else None
    return val, unit


def _infer_page_unit_hints(page_evidence: Optional[List[Dict[str, Any]]]) -> Dict[int, Dict[str, str]]:
    """Infer table-caption units per page (e.g., Table 1A (mtCO2e), Table 9 (megaliters), Table 10 (metric tons))."""
    hints: Dict[int, Dict[str, str]] = {}
    for blk in page_evidence or []:
        p = blk.get("page")
        txt = blk.get("text", "")
        if not p:
            continue
        p_map = hints.setdefault(p, {})
        low = txt.lower()
        if "mtco" in low or "tonnes co2e" in low or "tco2e" in low:
            p_map.setdefault("Emissions", "mtCO2e")
        if "mwh" in low:
            p_map.setdefault("Energy", "MWh")
        if "megaliter" in low or "megalitre" in low:
            p_map.setdefault("Water", "megaliters")
        elif "kilolitre" in low or "kiloliter" in low:
            p_map.setdefault("Water", "kilolitres")
        if "metric ton" in low or "tonnes" in low:
            if "co2" not in low:
                p_map.setdefault("Waste", "metric tons")
    return hints


def _is_toc_or_caption_noise(text: str) -> bool:
    low = text.lower()
    if re.search(r"\btable\s+\d+[a-z]?\b", low) and not re.search(r"\bFY\d{2}\b", text):
        return True
    if re.search(r"our\s+environmental\s+data:|section\s+\d+:", low):
        return True
    if any(
        tok in low
        for tok in (
            "revenue ($m)",
            "mwh per $m",
            "normalized by revenue",
            "intensity (mtco",
            "net of renewable electricity",
            "reporting criteria",
            "methodology",
        )
    ):
        return True
    return False


def _extract_from_structured_rows(
    structured_rows: List[Dict[str, Any]],
    page_unit_hints: Dict[int, Dict[str, str]],
    default_period: Optional[str],
    default_facility: Optional[str],
    company_name: Optional[str],
) -> List[Dict[str, Any]]:
    """Extract clean normalized metrics from structured PDF, Excel, and Word tables."""
    records: List[Dict[str, Any]] = []
    active_parent = ""
    last_page = None
    skip_intensity_table = False

    for row in structured_rows:
        page_num = row.get("page")
        if page_num != last_page:
            active_parent = ""
            skip_intensity_table = False
            last_page = page_num

        row_text = row.get("text", "")
        if _is_toc_or_caption_noise(row_text):
            if "revenue" in row_text.lower():
                skip_intensity_table = True
            continue

        row_dict: Dict[str, str] = row.get("row_dict", {})
        if not row_dict:
            continue

        items = list(row_dict.items())
        # Detect row label column key & value
        label_col_key = None
        label_val = None
        for k, v in items:
            if k.lower() in ("col_1", "metric", "indicator", "category", "item") or not re.match(
                r"^(FY\d+|20\d{2}|value|test\s*value|\d[\d,]*)$", k, re.I
            ):
                if not re.match(r"^-?\d[\d,]*(?:\.\d+)?%?$", str(v).strip()):
                    label_col_key = k
                    label_val = str(v).strip()
                    break
        if label_val is None:
            label_col_key = items[0][0]
            label_val = " ".join(f"{k} {v}" for k, v in items[:2])

        if "revenue ($m)" in label_val.lower():
            skip_intensity_table = True
            continue
        if skip_intensity_table and "scope" in label_val.lower():
            continue

        if label_val and len(label_val) > 95:
            continue

        # Clean footnote digits on parent headers like "Scope 31" -> "Scope 3"
        clean_label = re.sub(r"\b(Scope\s*[123])\d+\b", r"\1", label_val, flags=re.IGNORECASE)
        clean_label = re.sub(r"\bNote\s*\d+\b", "", clean_label, flags=re.IGNORECASE).strip()

        # Check numeric data cells strictly outside label_col_key
        numeric_cols: List[tuple] = []
        for k, v in items:
            if k == label_col_key:
                continue
            v_str = str(v).strip()
            if re.match(r"^(?:FY\d{2}|20\d{2}|actual|estimated)$", v_str, re.I):
                continue
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", v_str)
            if nums:
                numeric_cols.append((k, nums[-1]))

        if not numeric_cols:
            if re.search(r"\bscope\s*[123]\b|non-hazardous|hazardous|diverted", clean_label, re.I):
                active_parent = clean_label
            continue

        # Compose full contextual label if child row is Location-based / Market-based / Subtotal
        full_label = clean_label
        if active_parent and re.match(r"^(location[\s-]*based|market[\s-]*based|subtotal|diverted|recycled)", clean_label, re.I):
            full_label = f"{active_parent} {clean_label}"

        cat, kw = _match_esg_pattern(full_label)
        if not cat:
            continue

        # Skip sub-breakdowns (regional rows, gas sub-types, or management criteria footnote rows)
        if re.match(r"^(asia|europe|latin america|north america|scope\s*1\s*[–-]\s*co|management)", clean_label, re.I):
            continue
        if len(clean_label) > 60 and "renewable" in clean_label.lower() and "mtco" in row_text.lower():
            continue

        # Pick latest FY / Year column or explicit Value column
        year_cols = [
            (k, val)
            for k, val in numeric_cols
            if re.search(r"\b(FY\s*2[0-6]|202[0-6])\b", str(k), re.I)
        ]
        if year_cols:
            chosen_col_key, chosen_val = year_cols[-1]
            ym = YEAR_REGEX.search(str(chosen_col_key))
            period = ym.group(1) if ym else default_period
        else:
            val_cols = [
                (k, val)
                for k, val in numeric_cols
                if re.search(r"value|amount|total|qty", str(k), re.I)
            ]
            chosen_col_key, chosen_val = val_cols[0] if val_cols else numeric_cols[-1]
            period = str(row_dict.get("Reporting Year") or row_dict.get("Reporting year") or row_dict.get("Year") or default_period or "")
            if not period:
                period = default_period

        unit = row_dict.get("Unit") or row_dict.get("unit")
        if not unit:
            um = UNIT_REGEX.search(full_label) or UNIT_REGEX.search(row_text)
            unit = _normalize_extracted_unit(um.group(1)) if um else None
        if not unit and page_num in page_unit_hints:
            unit = page_unit_hints[page_num].get(cat)

        facility = row_dict.get("Facility") or row_dict.get("facility") or default_facility
        norm_val, norm_unit, _ = normalize_unit_value(chosen_val, unit)
        evidence_text = f"{full_label} | {chosen_col_key}: {chosen_val} {unit or ''}".strip()
        ref = row.get("page_or_cell_ref") or (f"Page {page_num}" if page_num else "Table")
        actual_est = _detect_actual_or_estimated(row_text)
        boundary = _detect_boundary(row_text, facility)

        records.append(
            {
                "metric_id": new_id("met"),
                "category": cat,
                "keyword": kw,
                "value": chosen_val,
                "unit": unit,
                "normalized_value": norm_val,
                "normalized_unit": norm_unit,
                "reporting_period": period,
                "facility": facility,
                "boundary": boundary,
                "actual_or_estimated": actual_est,
                "source_type": "primary",
                "page": page_num,
                "page_or_cell_ref": ref,
                "evidence": evidence_text,
                "evidence_hash": hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()[:16],
                "confidence": 0.98 if unit else 0.88,
                "company_name": company_name,
            }
        )
    return records


def _extract_multiline_pdf_metrics(
    extracted_text: str,
    page_unit_hints: Dict[int, Dict[str, str]],
    default_period: Optional[str],
    default_facility: Optional[str],
    company_name: Optional[str],
) -> List[Dict[str, Any]]:
    """Capture multi-line table rows where PDF puts label on line i and FY20..FY23 numbers on lines i+1..i+4."""
    records: List[Dict[str, Any]] = []
    lines = [ln.strip() for ln in extracted_text.splitlines()]
    current_page = 1
    active_headers: List[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        page_hdr = re.match(r"^---\s*(?:Page|Sheet)\s+(\d+)", line, re.IGNORECASE)
        if page_hdr:
            current_page = int(page_hdr.group(1))
            active_headers = []
            i += 1
            continue

        # Detect consecutive FY column header block (e.g., FY20, FY21, FY22, FY23)
        if re.match(r"^(?:FY\d{2}|202[0-6])$", line, re.I):
            hdrs = [line]
            j = i + 1
            while j < len(lines) and re.match(r"^(?:FY\d{2}|202[0-6])$", lines[j], re.I):
                hdrs.append(lines[j])
                j += 1
            if len(hdrs) >= 2:
                active_headers = hdrs
                i = j
                continue

        if active_headers and line:
            cat, kw = _match_esg_pattern(line)
            if cat:
                nums: List[str] = []
                j = i + 1
                while j < len(lines) and len(nums) < len(active_headers):
                    cand = lines[j]
                    if re.match(r"^-?\d[\d,]*(?:\.\d+)?%?$", cand):
                        nums.append(cand)
                        j += 1
                    elif cand in ("–", "-", "N/A"):
                        nums.append("")
                        j += 1
                    else:
                        break
                if len(nums) == len(active_headers) and nums[-1]:
                    val = nums[-1]
                    period = active_headers[-1]
                    um = UNIT_REGEX.search(line)
                    unit = _normalize_extracted_unit(um.group(1)) if um else page_unit_hints.get(current_page, {}).get(cat)
                    norm_val, norm_unit, _ = normalize_unit_value(val, unit)
                    ev = f"{line} ({period}: {val} {unit or ''})".strip()
                    records.append(
                        {
                            "metric_id": new_id("met"),
                            "category": cat,
                            "keyword": kw,
                            "value": val,
                            "unit": unit,
                            "normalized_value": norm_val,
                            "normalized_unit": norm_unit,
                            "reporting_period": period,
                            "facility": default_facility,
                            "boundary": _detect_boundary(line, default_facility),
                            "actual_or_estimated": _detect_actual_or_estimated(line),
                            "source_type": "primary",
                            "page": current_page,
                            "page_or_cell_ref": f"Page {current_page}",
                            "evidence": ev,
                            "evidence_hash": hashlib.sha256(ev.encode("utf-8")).hexdigest()[:16],
                            "confidence": 0.90 if unit else 0.80,
                            "company_name": company_name,
                        }
                    )
                    i = j
                    continue
        i += 1
    return records


def _match_page_evidence(
    line: str,
    matched_keyword: str,
    page_evidence: Optional[List[Dict[str, Any]]],
    default_period: Optional[str],
    default_facility: Optional[str],
) -> Dict[str, Any]:
    evidence_text = line
    page_number = None
    page_or_cell_ref = None

    if page_evidence:
        matching_blocks = [
            item for item in page_evidence if matched_keyword.lower() in item.get("text", "").lower()
        ]
        exact_blocks = [
            item for item in matching_blocks if line[:35].lower() in item.get("text", "").lower()
        ]
        narrative_blocks = [
            item
            for item in matching_blocks
            if re.search(
                r"\b(reported|consumption|withdrawal|emissions|generated|recycled|employees|hours|board)\b",
                item.get("text", ""),
                flags=re.IGNORECASE,
            )
        ]
        chosen = (
            exact_blocks[0]
            if exact_blocks
            else (narrative_blocks[0] if narrative_blocks else (matching_blocks[0] if matching_blocks else None))
        )
        if chosen:
            evidence_text = chosen["text"]
            page_number = chosen.get("page")
            page_or_cell_ref = chosen.get("page_or_cell_ref") or (f"Page {page_number}" if page_number else None)

    year_m = YEAR_REGEX.search(line) or YEAR_REGEX.search(evidence_text)
    period = year_m.group(1).strip() if year_m else default_period

    fac_m = FACILITY_REGEX.search(line) or FACILITY_REGEX.search(evidence_text)
    facility = fac_m.group(1).strip() if fac_m else default_facility

    return {
        "evidence": evidence_text,
        "page": page_number,
        "page_or_cell_ref": page_or_cell_ref,
        "reporting_period": period,
        "facility": facility,
    }


def extract_esg_information(
    extracted_text: str,
    page_evidence: Optional[List[Dict[str, Any]]] = None,
    structured_rows: Optional[List[Dict[str, Any]]] = None,
    run_id: Optional[str] = None,
    exec_id: Optional[str] = None,
    company_name: Optional[str] = None,
    reporting_year: Optional[str] = None,
    use_llm_enrichment: bool = True,
) -> List[Dict[str, Any]]:
    """
    Extract normalized ESG metrics from text, structured table rows, multi-year columns, and OCR blocks.
    """
    esg_records: List[Dict[str, Any]] = []
    seen_fingerprints = set()

    doc_year_m = YEAR_REGEX.search(extracted_text[:1500])
    default_period = reporting_year or (doc_year_m.group(1).strip() if doc_year_m else None)
    doc_fac_m = re.search(r"Facility\s*[:\-]\s*([^\n|]+)", extracted_text[:1500], re.IGNORECASE)
    default_facility = doc_fac_m.group(1).strip() if doc_fac_m else None

    page_unit_hints = _infer_page_unit_hints(page_evidence)

    def _add_record(rec: Dict[str, Any]):
        norm_val = rec.get("normalized_value")
        fp = (
            rec.get("keyword"),
            round(float(norm_val), 4) if norm_val is not None else rec.get("value"),
            rec.get("reporting_period"),
            rec.get("boundary"),
            rec.get("actual_or_estimated"),
        )
        if fp not in seen_fingerprints:
            seen_fingerprints.add(fp)
            esg_records.append(rec)

    # 1. Structured Table Rows (PDF tables, Excel sheets, Word tables)
    if structured_rows:
        for rec in _extract_from_structured_rows(
            structured_rows, page_unit_hints, default_period, default_facility, company_name
        ):
            _add_record(rec)

    # 2. Multi-line Columnar PDF Tables (for merged labels missed by table finder)
    for rec in _extract_multiline_pdf_metrics(
        extracted_text, page_unit_hints, default_period, default_facility, company_name
    ):
        existing_with_unit = [
            r
            for r in esg_records
            if r["keyword"] == rec["keyword"] and r.get("unit") and r.get("normalized_unit") != "%"
        ]
        if not existing_with_unit:
            rec["confidence"] = 0.96 if rec.get("unit") else 0.85
            _add_record(rec)

    # 3. Line-by-line Narrative / OCR / Inline Extraction
    current_page = None
    for raw_line in extracted_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        page_hdr = re.match(r"^---\s*(?:Page|Sheet)\s+(\d+)", line, re.IGNORECASE)
        if page_hdr:
            current_page = int(page_hdr.group(1))
            continue

        if _is_toc_or_caption_noise(line):
            continue

        matched_category, matched_keyword = _match_esg_pattern(line)
        if not matched_category:
            continue

        val, unit = _extract_number_and_unit(line, matched_keyword)
        if val is None:
            continue

        # Skip small footnote/section references without unit or when structured rows already extracted clean table metric
        if any(r["keyword"] == matched_keyword and r.get("normalized_unit") != "%" for r in esg_records):
            continue
        if not unit and re.match(r"^(?:\d{1,2}|20\d{2})$", val):
            continue
        if unit == "%" and matched_category in ("Emissions", "Energy", "Water", "Waste"):
            continue

        prov = _match_page_evidence(line, matched_keyword, page_evidence, default_period, default_facility)
        page_num = prov["page"] if prov["page"] is not None else current_page
        page_ref = prov["page_or_cell_ref"] or (f"Page {page_num}" if page_num else None)

        norm_val, norm_unit, _ = normalize_unit_value(val, unit)
        actual_est = _detect_actual_or_estimated(line)
        boundary = _detect_boundary(line, prov["facility"])

        conf = 0.72 + (0.12 if unit else 0.0) + (0.08 if page_num is not None else 0.0) + (0.05 if prov["reporting_period"] else 0.0)
        evidence_text = prov["evidence"]
        _add_record(
            {
                "metric_id": new_id("met"),
                "category": matched_category,
                "keyword": matched_keyword,
                "value": val,
                "unit": unit,
                "normalized_value": norm_val,
                "normalized_unit": norm_unit,
                "reporting_period": prov["reporting_period"],
                "facility": prov["facility"],
                "boundary": boundary,
                "actual_or_estimated": actual_est,
                "source_type": "primary",
                "page": page_num,
                "page_or_cell_ref": page_ref,
                "evidence": evidence_text,
                "evidence_hash": hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()[:16],
                "confidence": round(min(0.99, conf), 2),
                "company_name": company_name,
            }
        )

    # 4. Optional LLM Enrichment only when deterministic extraction finds sparse (< 5) metrics
    if use_llm_enrichment and len(esg_records) < 5 and is_llm_configured() and len(extracted_text) > 200:
        snippet = extracted_text[:10000]
        prompt = (
            "Extract any additional ESG quantitative metrics (Energy, Emissions Scope 1/2/3, Water, Waste, "
            "Workforce, Diversity, Safety LTIFR, Training, Board Independence, Ethics) from the document below "
            "that have an explicit number and verbatim evidence quote. Return a JSON list of objects with keys: "
            "category, keyword, value, unit, reporting_period, facility, actual_or_estimated, page, evidence_quote. "
            "Every evidence_quote MUST be copied verbatim from the text. Never invent numbers.\n\n"
            f"DOCUMENT:\n{snippet}"
        )
        llm_res = call_gemini_json(
            prompt=prompt,
            agent_name="Document Extraction Agent",
            run_id=run_id,
            exec_id=exec_id,
        )
        if llm_res.get("ok") and isinstance(llm_res.get("data"), list):
            lower_doc = " ".join(extracted_text.lower().split())
            for item in llm_res["data"]:
                if not isinstance(item, dict):
                    continue
                quote = str(item.get("evidence_quote", "")).strip()
                val = str(item.get("value", "")).strip()
                kw = str(item.get("keyword", "")).strip().lower()
                if not quote or not val or len(quote) < 10:
                    continue
                if " ".join(quote.lower().split())[:40] not in lower_doc:
                    continue
                norm_val, norm_unit, _ = normalize_unit_value(val, item.get("unit"))
                _add_record(
                    {
                        "metric_id": new_id("met"),
                        "category": item.get("category", "General"),
                        "keyword": kw,
                        "value": val,
                        "unit": item.get("unit"),
                        "normalized_value": norm_val,
                        "normalized_unit": norm_unit,
                        "reporting_period": item.get("reporting_period") or default_period,
                        "facility": item.get("facility") or default_facility,
                        "boundary": _detect_boundary(quote, item.get("facility")),
                        "actual_or_estimated": item.get("actual_or_estimated", "actual"),
                        "source_type": "primary",
                        "page": item.get("page"),
                        "page_or_cell_ref": f"Page {item['page']}" if item.get("page") else "Document Text",
                        "evidence": quote,
                        "evidence_hash": hashlib.sha256(quote.encode("utf-8")).hexdigest()[:16],
                        "confidence": 0.85,
                        "company_name": company_name,
                    }
                )

    return esg_records
