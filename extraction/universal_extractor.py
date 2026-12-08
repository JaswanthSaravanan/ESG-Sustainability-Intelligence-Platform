"""Universal ESG document extraction router across PDF, Excel, Word, CSV, and Images."""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from extraction.docx_extractor import extract_docx_document
from extraction.excel_extractor import extract_excel_workbook
from extraction.pdf_extractor import extract_image_ocr, extract_pdf_text


def _extract_csv_document(file_path: str) -> Dict[str, Any]:
    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    df = pd.read_csv(path).fillna("")
    lines: List[str] = []
    evidence: List[Dict[str, Any]] = []
    structured_rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        row_dict = {str(k): " ".join(str(v).split()) for k, v in row.items() if str(v).strip()}
        if not row_dict:
            continue
        summary = " | ".join(f"{k}: {v}" for k, v in row_dict.items())
        ref = f"CSV Row {idx + 2}"
        lines.append(summary)
        structured_rows.append({"page": 1, "page_or_cell_ref": ref, "row_dict": row_dict, "text": summary})
        evidence.append({"page": 1, "page_or_cell_ref": ref, "text": summary, "is_table_row": True, "ocr_used": False})
    return {
        "filename": path.name,
        "file_type": "csv",
        "file_hash": file_hash,
        "pages": 1,
        "pages_or_sheets": 1,
        "is_scanned": False,
        "ocr_used": False,
        "company_name": None,
        "reporting_year": None,
        "extracted_text": "\n".join(lines),
        "page_evidence": evidence,
        "structured_rows": structured_rows,
    }


def extract_any_document(file_path: str) -> Dict[str, Any]:
    """Dispatch extraction by file extension and enrich missing company/year metadata."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        result = extract_pdf_text(file_path)
    elif ext in (".xlsx", ".xlsm"):
        result = extract_excel_workbook(file_path)
    elif ext == ".docx":
        result = extract_docx_document(file_path)
    elif ext == ".csv":
        result = _extract_csv_document(file_path)
    elif ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        result = extract_image_ocr(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Infer company/year across any format if not already detected
    text = result.get("extracted_text", "")
    if not result.get("company_name"):
        m = re.search(
            r"(?:Company|Organization|Entity)\s*[:\-]\s*([^\n|]+?)(?:\s{2,}|Reporting\s*year|\||$)",
            text,
            re.IGNORECASE,
        )
        if m:
            result["company_name"] = m.group(1).strip()
    if not result.get("reporting_year"):
        y = re.search(
            r"(?:Reporting\s*year|Fiscal\s*Year|FY)\s*[:\-]?\s*((?:20\d{2}\s*[-–]\s*\d{2,4})|20\d{2})",
            text,
            re.IGNORECASE,
        )
        if y:
            result["reporting_year"] = y.group(1).strip()
        else:
            y2 = re.search(r"\b(202[0-6])\b", text)
            if y2:
                result["reporting_year"] = y2.group(1)

    return result
