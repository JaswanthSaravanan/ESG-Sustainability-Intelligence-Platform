"""Word (.docx) extractor reading narrative paragraphs, headings, and structured tables."""

import hashlib
from pathlib import Path
from typing import Any, Dict, List

from docx import Document


def extract_docx_document(file_path: str) -> Dict[str, Any]:
    """Extract paragraphs and tables from a .docx file with section/table provenance."""
    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    doc = Document(str(path))

    extracted_lines: List[str] = []
    page_evidence: List[Dict[str, Any]] = []
    structured_rows: List[Dict[str, Any]] = []

    current_section = "Document Body"
    for idx, para in enumerate(doc.paragraphs, start=1):
        text = " ".join((para.text or "").split())
        if not text:
            continue
        style_name = para.style.name if para.style else ""
        if style_name.lower().startswith("heading"):
            current_section = text
        ref = f"Paragraph {idx} ({current_section[:40]})"
        extracted_lines.append(text)
        page_evidence.append(
            {
                "page": 1,
                "page_or_cell_ref": ref,
                "text": text,
                "is_table_row": False,
                "ocr_used": False,
            }
        )

    for t_idx, table in enumerate(doc.tables, start=1):
        rows = table.rows
        if not rows:
            continue
        headers = [
            " ".join((cell.text or "").split()) or f"Col_{c_idx+1}"
            for c_idx, cell in enumerate(rows[0].cells)
        ]
        for r_idx, row in enumerate(rows[1:], start=2):
            vals = [" ".join((cell.text or "").split()) for cell in row.cells]
            if not any(vals):
                continue
            row_dict = {
                headers[i]: vals[i]
                for i in range(min(len(headers), len(vals)))
                if vals[i]
            }
            summary = " | ".join(f"{k}: {v}" for k, v in row_dict.items())
            ref = f"Table {t_idx} Row {r_idx}"
            extracted_lines.append(summary)
            structured_rows.append(
                {
                    "page": 1,
                    "page_or_cell_ref": ref,
                    "row_dict": row_dict,
                    "text": summary,
                }
            )
            page_evidence.append(
                {
                    "page": 1,
                    "page_or_cell_ref": ref,
                    "text": summary,
                    "is_table_row": True,
                    "ocr_used": False,
                }
            )

    return {
        "filename": path.name,
        "file_type": "docx",
        "file_hash": file_hash,
        "pages": 1,
        "pages_or_sheets": max(1, len(doc.tables)),
        "is_scanned": False,
        "ocr_used": False,
        "company_name": None,
        "reporting_year": None,
        "extracted_text": "\n".join(extracted_lines),
        "page_evidence": page_evidence,
        "structured_rows": structured_rows,
    }
