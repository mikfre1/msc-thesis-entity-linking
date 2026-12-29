"""Chemical inventories from XLSX (auxiliary).

Library:      openpyxl
Keeps:        the value of every non-empty cell on every sheet (for formulas,
              the value last calculated, not the formula)
Drops:        formatting, comments, charts, images, formulas themselves, sheet
              names
Blocks:       one ``table`` per non-empty sheet: cells joined by " | ", rows
              by newline, fully empty rows and trailing empty columns
              dropped, empty cells inside a row kept
Limitations:  a formula that no spreadsheet application ever calculated has no
              stored value and reads as empty. Role is ``auxiliary``: these
              are stock lists, converted and counted but kept out of the main
              records unless ``include_auxiliary`` is set

Why sheet names are dropped
---------------------------

They go nowhere near a report as it is, but the masked structure peek prints
locators unmasked, and a sheet name is text somebody typed. The locator is the
sheet's index, which is enough to find it again.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from ..normalize import linearize_table
from .base import Converter, Part, register


class SdsXlsx(Converter):
    name = "sds_xlsx"
    version = "0.1.0"
    library = "openpyxl"
    extensions = (".xlsx",)
    role = "auxiliary"

    def extract(self, path: Path, cfg: Any) -> tuple[list[Part], dict[str, Any]]:
        from openpyxl import load_workbook

        # read_only streams rows instead of building the whole grid in memory;
        # data_only returns stored formula results instead of formula strings.
        wb = load_workbook(str(path), read_only=True, data_only=True)
        try:
            parts: list[Part] = []
            empty_sheets = 0
            cells = 0
            sheets = wb.worksheets
            for si, ws in enumerate(sheets):
                rows = []
                for row in ws.iter_rows(values_only=True):
                    values = ["" if v is None else _cell(v) for v in row]
                    if any(v.strip() for v in values):
                        rows.append(values)
                rows = _trim_trailing_columns(rows)
                if not rows:
                    empty_sheets += 1
                    continue
                cells += sum(1 for r in rows for v in r if v.strip())
                parts.append(("table", linearize_table(rows), {"sheet": si}))
            meta = {
                "n_sheets": len(sheets),
                "sheets_empty": empty_sheets,
                "cells_nonempty": cells,
            }
        finally:
            wb.close()
        return parts, meta


def _cell(value: Any) -> str:
    """A cell as text. 8.0 reads as "8", a date as its ISO form."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    return str(value)


def _trim_trailing_columns(rows: list[list[str]]) -> list[list[str]]:
    """Drop columns to the right of the last non-empty cell in any row.

    A sheet whose used range was once wider leaves a run of empty columns, and
    linearized they become " |  |  |  | " on every row.
    """
    if not rows:
        return rows
    width = max((max((i for i, v in enumerate(r) if v.strip()), default=-1) + 1)
                for r in rows)
    return [r[:width] for r in rows]


register(SdsXlsx(), folders=["Data Safety Sheets"])
