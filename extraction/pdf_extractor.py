"""Digital + OCR PDF extractor using PyMuPDF and RapidOCR (with optional Gemini Vision fallback)."""

import hashlib
import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf

_RAPID_OCR_ENGINE = None


def _get_ocr_engine():
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_ENGINE = RapidOCR()
        except Exception:
            _RAPID_OCR_ENGINE = False
    return _RAPID_OCR_ENGINE if _RAPID_OCR_ENGINE is not False else None


def _run_ocr_on_pixmap_bytes(img_bytes: bytes) -> str:
    """Run local ONNX OCR on rendered page bytes, falling back to Gemini Vision if available."""
    engine = _get_ocr_engine()
    if engine is not None:
        try:
            result, _ = engine(img_bytes)
            if result:
                lines = [item[1] for item in result if len(item) >= 2 and str(item[1]).strip()]
                if lines:
                    return "\n".join(lines)
        except Exception:
            pass

    try:
        from services.llm_service import is_llm_configured, ocr_image_bytes_with_gemini

        if is_llm_configured():
            res = ocr_image_bytes_with_gemini(img_bytes)
            if res.get("ok") and res.get("text"):
                return res["text"]
    except Exception:
        pass
    return ""


def _infer_doc_metadata(text: str) -> Dict[str, Optional[str]]:
    company_name = None
    reporting_year = None
    head = text[:2500]

    comp_match = re.search(
        r"(?:Company|Organization|Entity)\s*[:\-]\s*([^\n|]+?)(?:\s{2,}|Reporting\s*year|Fiscal|FY|$)",
        head,
        re.IGNORECASE,
    )
    if comp_match:
        company_name = comp_match.group(1).strip()
    else:
        corp_match = re.search(
            r"\b([A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,2})[’']?s?\s+(?:Environmental\s+)?Sustainability\s+Report",
            text[:6000],
        )
        if corp_match:
            company_name = corp_match.group(1).strip()

    year_match = re.search(
        r"(?:Reporting\s+(?:on\s+our\s+)?|Fiscal\s+Year|FY)\s*[:\-]?\s*((?:20\d{2}\s*[-–]\s*\d{2,4})|20\d{2})",
        head,
        re.IGNORECASE,
    ) or re.search(r"\b(202[0-6])\s+fiscal\s+year\b", head, re.IGNORECASE)
    if year_match:
        reporting_year = year_match.group(1).strip()
    else:
        any_year = re.search(r"\b(202[0-6])\b", head)
        if any_year:
            reporting_year = any_year.group(1)

    return {"company_name": company_name, "reporting_year": reporting_year}


def extract_pdf_text(file_path: str, max_ocr_pages: int = 25) -> Dict[str, Any]:
    """
    Extract text, table rows, page blocks, and OCR text (for scanned pages) from a PDF.
    Preserves exact page numbers and table references for audit provenance.
    """
    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    document = pymupdf.open(str(path))
    page_count = len(document)

    extracted_segments: List[str] = []
    page_evidence: List[Dict[str, Any]] = []
    structured_rows: List[Dict[str, Any]] = []

    scanned_pages = 0
    ocr_used = False
    ocr_pages_processed = 0

    for page_number, page in enumerate(document, start=1):
        page_text = (page.get_text("text") or "").strip()
        images_on_page = page.get_images(full=False)
        page_ocr_applied = False

        # Detect scanned / image-only PDF pages
        if len(page_text) < 40 and (images_on_page or len(page.get_drawings()) > 0):
            scanned_pages += 1
            if ocr_pages_processed < max_ocr_pages:
                pix = page.get_pixmap(dpi=250)
                ocr_text = _run_ocr_on_pixmap_bytes(pix.tobytes("png"))
                ocr_text = re.sub(r"(?<=\d)[oO]+(?=\d|\s|\b|[A-Za-z])", lambda m: "0" * len(m.group(0)), ocr_text)
                ocr_pages_processed += 1
                if ocr_text.strip():
                    page_text = ocr_text.strip()
                    ocr_used = True
                    page_ocr_applied = True
                    for idx, line in enumerate(page_text.splitlines(), start=1):
                        clean_line = " ".join(line.split())
                        if clean_line:
                            page_evidence.append(
                                {
                                    "page": page_number,
                                    "page_or_cell_ref": f"Page {page_number} (OCR L{idx})",
                                    "text": clean_line,
                                    "is_table_row": False,
                                    "ocr_used": True,
                                }
                            )

        extracted_segments.append(f"\n--- Page {page_number} ---\n{page_text}")

        # Extract native blocks when digital text exists
        if not page_ocr_applied:
            for block in page.get_text("blocks"):
                block_text = (block[4] or "").strip() if len(block) > 4 else ""
                if block_text:
                    complete_text = " ".join(block_text.split())
                    page_evidence.append(
                        {
                            "page": page_number,
                            "page_or_cell_ref": f"Page {page_number}",
                            "text": complete_text,
                            "is_table_row": False,
                            "ocr_used": False,
                        }
                    )

        # Extract structured tables using PyMuPDF find_tables()
        try:
            tables = page.find_tables()
            for t_idx, table in enumerate(tables.tables, start=1):
                rows = table.extract() or []
                if len(rows) < 2:
                    continue
                headers = [
                    " ".join(str(cell or "").split()) or f"Col_{c_idx+1}"
                    for c_idx, cell in enumerate(rows[0])
                ]
                for r_idx, row in enumerate(rows[1:], start=2):
                    cleaned_cells = [" ".join(str(c or "").split()) for c in row]
                    if not any(cleaned_cells):
                        continue
                    row_pairs = {
                        headers[i]: cleaned_cells[i]
                        for i in range(min(len(headers), len(cleaned_cells)))
                        if cleaned_cells[i]
                    }
                    if not row_pairs:
                        continue
                    row_summary = " | ".join(f"{k}: {v}" for k, v in row_pairs.items())
                    ref = f"Page {page_number} Table {t_idx} Row {r_idx}"
                    structured_rows.append(
                        {
                            "page": page_number,
                            "page_or_cell_ref": ref,
                            "row_dict": row_pairs,
                            "text": row_summary,
                        }
                    )
                    page_evidence.append(
                        {
                            "page": page_number,
                            "page_or_cell_ref": ref,
                            "text": row_summary,
                            "is_table_row": True,
                            "ocr_used": False,
                        }
                    )
        except Exception:
            pass

    document.close()
    extracted_text = "\n".join(extracted_segments)
    meta = _infer_doc_metadata(extracted_text)

    return {
        "filename": path.name,
        "file_type": "pdf",
        "file_hash": file_hash,
        "pages": page_count,
        "pages_or_sheets": page_count,
        "is_scanned": scanned_pages > 0,
        "ocr_used": ocr_used,
        "company_name": meta["company_name"],
        "reporting_year": meta["reporting_year"],
        "extracted_text": extracted_text,
        "page_evidence": page_evidence,
        "structured_rows": structured_rows,
    }


def extract_image_ocr(file_path: str) -> Dict[str, Any]:
    """Extract text from standalone scanned image files (PNG/JPG/TIFF) via OCR."""
    path = Path(file_path)
    raw = path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()[:16]
    text = _run_ocr_on_pixmap_bytes(raw)
    evidence = []
    for idx, line in enumerate(text.splitlines(), start=1):
        clean = " ".join(line.split())
        if clean:
            evidence.append(
                {
                    "page": 1,
                    "page_or_cell_ref": f"Image OCR Line {idx}",
                    "text": clean,
                    "is_table_row": False,
                    "ocr_used": True,
                }
            )
    meta = _infer_doc_metadata(text)
    return {
        "filename": path.name,
        "file_type": "image",
        "file_hash": file_hash,
        "pages": 1,
        "pages_or_sheets": 1,
        "is_scanned": True,
        "ocr_used": bool(text.strip()),
        "company_name": meta["company_name"],
        "reporting_year": meta["reporting_year"],
        "extracted_text": text,
        "page_evidence": evidence,
        "structured_rows": [],
    }
