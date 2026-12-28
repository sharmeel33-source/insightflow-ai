"""Safe loading of CSV and .xlsx files. Nothing in a file is ever executed."""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

MAX_BYTES = 10 * 1024 * 1024  # about 460 MB of memory at this size on a small host
MAX_UNZIPPED = 250 * 1024 * 1024
MAX_ROWS = 500_000
MAX_COLUMNS = 200
SUPPORTED = (".csv", ".xlsx")


class IngestionError(ValueError):
    """A file that cannot be used, with a message meant for the user."""


def _check_size(name: str, content: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestionError(f"Unsupported format '{suffix or name}'. Use CSV or .xlsx "
                             "(macro-enabled and old .xls files are not accepted).")
    if not content:
        raise IngestionError("The file is empty.")
    if len(content) > MAX_BYTES:
        raise IngestionError(f"The file exceeds {MAX_BYTES // 1024 // 1024} MB.")
    return suffix


def _open_workbook(content: bytes) -> pd.ExcelFile:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_UNZIPPED:
                raise IngestionError("The workbook expands to an unreasonable size.")
        return pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    except IngestionError:
        raise
    except Exception as exc:  # openpyxl raises many types for damaged files
        raise IngestionError("The workbook is corrupted or is not a real .xlsx file.") from exc


def sheet_names(name: str, content: bytes) -> list[str]:
    if _check_size(name, content) != ".xlsx":
        return []
    return _open_workbook(content).sheet_names


def _decode(content: bytes) -> tuple[str, str]:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16"), "utf-16"
    if b"\x00" in content:
        raise IngestionError("The file looks binary, not a text CSV.")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise IngestionError("Could not work out the text encoding.")


def load(name: str, content: bytes, sheet: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Return the table and information about how it was read."""
    suffix = _check_size(name, content)
    info = {"file": name, "format": suffix[1:]}
    if suffix == ".xlsx":
        book = _open_workbook(content)
        sheet = sheet or book.sheet_names[0]
        if sheet not in book.sheet_names:
            raise IngestionError(f"No sheet called '{sheet}'.")
        frame = book.parse(sheet, nrows=MAX_ROWS + 1)
        info["sheet"] = sheet
    else:
        text, info["encoding"] = _decode(content)
        try:
            delimiter = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
        info["delimiter"] = delimiter
        try:
            frame = pd.read_csv(io.StringIO(text), sep=delimiter, nrows=MAX_ROWS + 1,
                                low_memory=False)
        except pd.errors.EmptyDataError as exc:
            raise IngestionError("The file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise IngestionError(f"The CSV is malformed: {exc}") from exc
    if frame.empty or frame.shape[1] == 0:
        raise IngestionError("The dataset has no rows.")
    if len(frame) > MAX_ROWS:
        raise IngestionError(f"More than {MAX_ROWS:,} rows.")
    if frame.shape[1] > MAX_COLUMNS:
        raise IngestionError(f"More than {MAX_COLUMNS} columns.")
    frame.columns = _unique_names(frame.columns)
    return frame.reset_index(drop=True), info


def _unique_names(columns) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for raw in columns:
        base = str(raw).strip() or "column"
        name = base
        while name.lower() in seen:  # DuckDB identifiers ignore case
            seen[base.lower()] += 1
            name = f"{base}_{seen[base.lower()]}"
        seen.setdefault(name.lower(), 1)
        names.append(name)
    return names
