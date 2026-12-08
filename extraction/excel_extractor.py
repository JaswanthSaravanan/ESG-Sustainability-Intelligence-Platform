"""Multi-sheet Excel extractor supporting merged cells, hidden sheets, and Excel formulas."""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import openpyxl
from openpyxl.utils import get_column_letter


def _evaluate_basic_formula(formula: str, val_grid: Dict[tuple, Any], sheet_obj) -> Optional[float]:
    """Evaluate simple Excel formulas (=SUM(A1:A5), =AVERAGE(...), simple arithmetic) when cached value is missing."""
    if not isinstance(formula, str) or not formula.startswith("="):
        return None
    expr = formula[1:].strip()
    m = re.match(r"^(SUM|AVERAGE|AVG|MIN|MAX)\(([A-Z]+\d+):([A-Z]+\d+)\)$", expr, re.IGNORECASE)
    if m:
        func, start_ref, end_ref = m.group(1).upper(), m.group(2), m.group(3)
        try:
            min_col, min_row, max_col, max_row = openpyxl.utils.cell.range_boundaries(f"{start_ref}:{end_ref}")
            nums: List[float] = []
            for r in range(min_row, max_row + 1):
                for c in range(min_col, max_col + 1):
                    v = val_grid.get((r, c))
                    if isinstance(v, (int, float)):
                        nums.append(float(v))
            if not nums:
                return None
            if func == "SUM":
                return round(sum(nums), 4)
            if func in ("AVERAGE", "AVG"):
                return round(sum(nums) / len(nums), 4)
            if func == "MIN":
                return min(nums)
            if func == "MAX":
                return max(nums)
        except Exception:
            return None
    return None


def extract_excel_workbook(file_path: str) -> Dict[str, Any]:
    """
    Parse .xlsx/.xlsm workbooks across all visible and hidden sheets.
    Expands merged cell values, preserves formula definitions, and records exact Sheet!Cell references.
    """
    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    wb_formulas = openpyxl.load_workbook(str(path), data_only=False)
    wb_values = openpyxl.load_workbook(str(path), data_only=True)

    extracted_segments: List[str] = []
    page_evidence: List[Dict[str, Any]] = []
    structured_rows: List[Dict[str, Any]] = []
    sheet_summaries: List[Dict[str, Any]] = []

    for sheet_idx, sheet_name in enumerate(wb_formulas.sheetnames, start=1):
        ws_f = wb_formulas[sheet_name]
        ws_v = wb_values[sheet_name]
        is_hidden = ws_f.sheet_state != "visible"

        # Build merged-cell lookup so merged headers/labels propagate to every covered cell
        merged_map: Dict[tuple, Any] = {}
        for merged_range in ws_f.merged_cells.ranges:
            top_left_val = ws_v.cell(merged_range.min_row, merged_range.min_col).value
            if top_left_val is None:
                top_left_val = ws_f.cell(merged_range.min_row, merged_range.min_col).value
            for r in range(merged_range.min_row, merged_range.max_row + 1):
                for c in range(merged_range.min_col, merged_range.max_col + 1):
                    merged_map[(r, c)] = top_left_val

        max_row = ws_f.max_row or 0
        max_col = ws_f.max_column or 0

        # Build resolved value + formula grids
        val_grid: Dict[tuple, Any] = {}
        formula_grid: Dict[tuple, str] = {}
        for r in range(1, max_row + 1):
            for c in range(1, max_col + 1):
                raw_f = ws_f.cell(r, c).value
                raw_v = ws_v.cell(r, c).value
                if isinstance(raw_f, str) and raw_f.startswith("="):
                    formula_grid[(r, c)] = raw_f
                    if raw_v is None:
                        raw_v = _evaluate_basic_formula(raw_f, val_grid, ws_v)
                if raw_v is None and (r, c) in merged_map:
                    raw_v = merged_map[(r, c)]
                val_grid[(r, c)] = raw_v

        sheet_header = f"\n--- Sheet {sheet_idx}: {sheet_name} (state={ws_f.sheet_state}) ---\n"
        sheet_lines: List[str] = [sheet_header]

        # Detect header row (first row with >= 2 distinct non-empty string headers, avoiding merged title banners)
        headers: Dict[int, str] = {}
        header_row_idx = 1
        for r in range(1, min(max_row, 15) + 1):
            row_vals = [val_grid.get((r, c)) for c in range(1, max_col + 1)]
            non_empty = [v for v in row_vals if v is not None and str(v).strip()]
            distinct_strs = {str(v).strip() for v in non_empty if isinstance(v, str)}
            if len(non_empty) >= 2 and len(distinct_strs) >= 2:
                header_row_idx = r
                for c in range(1, max_col + 1):
                    v = val_grid.get((r, c))
                    headers[c] = " ".join(str(v).split()) if v is not None else f"Col_{get_column_letter(c)}"
                break

        formula_count = len(formula_grid)
        merged_count = len(ws_f.merged_cells.ranges)
        sheet_summaries.append(
            {
                "sheet_name": sheet_name,
                "sheet_state": ws_f.sheet_state,
                "is_hidden": is_hidden,
                "rows": max_row,
                "cols": max_col,
                "merged_ranges": merged_count,
                "formulas": formula_count,
            }
        )

        for r in range(1, max_row + 1):
            row_cells = []
            row_dict = {}
            row_formulas = []
            first_nonempty_col = None
            for c in range(1, max_col + 1):
                val = val_grid.get((r, c))
                if val is not None and str(val).strip():
                    if first_nonempty_col is None:
                        first_nonempty_col = c
                    text_val = " ".join(str(val).split())
                    col_label = headers.get(c, f"Col_{get_column_letter(c)}")
                    row_cells.append(f"{col_label}: {text_val}" if r > header_row_idx else text_val)
                    row_dict[col_label] = text_val
                    if (r, c) in formula_grid:
                        row_formulas.append(f"{get_column_letter(c)}{r}={formula_grid[(r, c)]}")

            if not row_cells:
                continue

            line_str = " | ".join(row_cells)
            if row_formulas:
                line_str += f" [Formulas: {', '.join(row_formulas)}]"
            if is_hidden:
                line_str += " [Hidden Sheet]"

            cell_ref = f"{sheet_name}!{get_column_letter(first_nonempty_col or 1)}{r}"
            sheet_lines.append(line_str)
            page_evidence.append(
                {
                    "page": sheet_idx,
                    "page_or_cell_ref": cell_ref,
                    "sheet_name": sheet_name,
                    "hidden_sheet": is_hidden,
                    "formulas": row_formulas,
                    "text": line_str,
                    "is_table_row": r > header_row_idx,
                    "ocr_used": False,
                }
            )
            if r > header_row_idx and row_dict:
                structured_rows.append(
                    {
                        "page": sheet_idx,
                        "page_or_cell_ref": cell_ref,
                        "sheet_name": sheet_name,
                        "hidden_sheet": is_hidden,
                        "formulas": row_formulas,
                        "row_dict": row_dict,
                        "text": line_str,
                    }
                )

        extracted_segments.append("\n".join(sheet_lines))

    wb_formulas.close()
    wb_values.close()

    extracted_text = "\n".join(extracted_segments)
    return {
        "filename": path.name,
        "file_type": "xlsx",
        "file_hash": file_hash,
        "pages": len(sheet_summaries),
        "pages_or_sheets": len(sheet_summaries),
        "is_scanned": False,
        "ocr_used": False,
        "sheet_summaries": sheet_summaries,
        "company_name": None,
        "reporting_year": None,
        "extracted_text": extracted_text,
        "page_evidence": page_evidence,
        "structured_rows": structured_rows,
    }
