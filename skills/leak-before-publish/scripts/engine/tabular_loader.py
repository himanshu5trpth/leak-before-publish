"""Zero-dependency CSV/TSV/JSONL loader with optional pandas adapter and default redaction."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class TabularLoadError(ValueError):
    """Raised when an input dataset is missing, empty, or structurally malformed."""


@dataclass
class TabularDataset:
    name: str
    path: str
    columns: list[str]
    rows: list[dict[str, str]]
    loader_backend: str = "stdlib-csv"
    warnings: list[str] = field(default_factory=list)


def optional_pandas_available() -> bool:
    return importlib.util.find_spec("pandas") is not None


def optional_sklearn_available() -> bool:
    return importlib.util.find_spec("sklearn") is not None


def short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:8]


def redact_value(value: Any, *, kind: str = "generic", redact: bool = True) -> str:
    """Mask IDs and clinical/private text unless `--no-redact` is explicitly passed."""
    text = "" if value is None else str(value)
    if not redact:
        if len(text) > 120:
            return text[:117] + "..."
        return text

    digest = short_hash(text)
    if kind == "id":
        clean = text.strip()
        if len(clean) >= 4:
            return f"{clean[0]}***{clean[-1]} [sha256:{digest}]"
        return f"*** [sha256:{digest}]"
    if kind == "text":
        words = len(text.split())
        return f"[REDACTED TEXT len={len(text)} words={words} sha256:{digest}]"
    return f"[REDACTED sha256:{digest}]"


def _load_delimited(path: Path, split_name: str, delimiter: str) -> TabularDataset:
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as err:
        raise TabularLoadError(f"{split_name} file '{path}' is not valid UTF-8: {err}") from err

    if not raw_text.strip():
        raise TabularLoadError(f"{split_name} file '{path}' is empty.")

    lines = raw_text.splitlines()
    try:
        reader = csv.reader(lines, delimiter=delimiter)
        parsed = list(reader)
    except csv.Error as err:
        raise TabularLoadError(f"Malformed delimited data in '{path}': {err}") from err

    if not parsed:
        raise TabularLoadError(f"{split_name} file '{path}' contains no rows.")

    header = [col.strip() for col in parsed[0]]
    if not header or any(col == "" for col in header):
        raise TabularLoadError(f"{split_name} file '{path}' has an empty or missing column name in header.")
    if len(set(header)) != len(header):
        raise TabularLoadError(f"{split_name} file '{path}' has duplicate column names in header: {header}")

    rows: list[dict[str, str]] = []
    expected_len = len(header)
    for idx, row in enumerate(parsed[1:], start=2):
        if not row or all(cell == "" for cell in row):
            continue
        if len(row) != expected_len:
            raise TabularLoadError(
                f"Malformed row in '{path}' at line {idx}: expected {expected_len} column(s), found {len(row)}."
            )
        rows.append(dict(zip(header, row)))

    if not rows:
        raise TabularLoadError(f"{split_name} file '{path}' contains a header but zero data rows.")

    backend = "stdlib-tsv" if delimiter == "\t" else "stdlib-csv"
    return TabularDataset(
        name=split_name,
        path=str(path),
        columns=header,
        rows=rows,
        loader_backend=backend,
    )


def _load_jsonl(path: Path, split_name: str) -> TabularDataset:
    try:
        raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as err:
        raise TabularLoadError(f"{split_name} JSONL '{path}' is not valid UTF-8: {err}") from err

    records: list[dict[str, Any]] = []
    columns_order: list[str] = []
    seen_cols: set[str] = set()

    for idx, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as err:
            raise TabularLoadError(f"Malformed JSONL in '{path}' at line {idx}: {err}") from err
        if not isinstance(obj, dict):
            raise TabularLoadError(f"JSONL line {idx} in '{path}' must be a JSON object, got {type(obj).__name__}.")
        records.append(obj)
        for key in obj.keys():
            skey = str(key)
            if skey not in seen_cols:
                seen_cols.add(skey)
                columns_order.append(skey)

    if not records:
        raise TabularLoadError(f"{split_name} JSONL '{path}' contains zero records.")

    rows: list[dict[str, str]] = []
    for rec in records:
        rows.append({col: "" if rec.get(col) is None else str(rec.get(col)) for col in columns_order})

    return TabularDataset(
        name=split_name,
        path=str(path),
        columns=columns_order,
        rows=rows,
        loader_backend="stdlib-jsonl",
    )


def _load_with_pandas(path: Path, split_name: str) -> TabularDataset:
    import pandas as pd  # type: ignore

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        backend = "pandas-parquet"
    elif suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        backend = "pandas-csv"
    elif suffix in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True, dtype=False)
        backend = "pandas-jsonl"
    else:
        raise TabularLoadError(f"Unsupported format '{suffix}' for optional pandas adapter.")

    if df.empty:
        raise TabularLoadError(f"{split_name} file '{path}' contains zero rows.")

    columns = [str(c) for c in df.columns]
    rows = [{col: "" if row.get(col) is None else str(row.get(col)) for col in columns} for row in df.to_dict(orient="records")]
    return TabularDataset(
        name=split_name,
        path=str(path),
        columns=columns,
        rows=rows,
        loader_backend=backend,
    )


def load_tabular(path: str | Path, split_name: str, *, prefer_pandas: bool = False) -> TabularDataset:
    """Load CSV, TSV, JSONL, or optional Parquet into normalized string-cell records."""
    p = Path(path)
    if not p.is_file():
        raise TabularLoadError(f"{split_name} file does not exist: '{p}'")

    suffix = p.suffix.lower()
    if suffix == ".parquet":
        if not optional_pandas_available():
            raise TabularLoadError(
                f"Cannot read Parquet file '{p}' without optional 'pandas'/'pyarrow'. Export to CSV/TSV/JSONL or install pandas."
            )
        return _load_with_pandas(p, split_name)

    if prefer_pandas and optional_pandas_available() and suffix in (".csv", ".tsv", ".jsonl", ".ndjson"):
        return _load_with_pandas(p, split_name)

    if suffix == ".tsv":
        return _load_delimited(p, split_name, "\t")
    if suffix in (".jsonl", ".ndjson"):
        return _load_jsonl(p, split_name)
    if suffix == ".csv" or suffix == "":
        return _load_delimited(p, split_name, ",")

    # Fallback: try comma-delimited for unknown text extensions
    return _load_delimited(p, split_name, ",")
