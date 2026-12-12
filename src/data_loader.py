"""Read and profile datasets without normalizing the source cells."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "TelCo-QA-Dataset.xlsx"


class DatasetValidationError(ValueError):
    """Displayable error with mapping hints for a client that can retry."""

    def __init__(self, message, *, suggestions=None):
        super().__init__(message)
        self.suggestions = suggestions or {}


@dataclass(frozen=True)
class Dataset:
    name: str
    digest: str
    sheet: str | None
    frame: pd.DataFrame
    profile: dict

    def keys(self):
        # Source IDs can be blank or duplicated. Keep them as separate metadata.
        return pd.Series(range(1, len(self.frame) + 1), name="record_id")


ALIASES = {
    "text": {"text", "sentence", "utterance", "message", "comment", "content",
             "body", "tweet", "post", "review", "query", "description", "transcript"},
    "source_id": {"id", "record_id", "row_id", "uid", "key"},
    "script": {"script", "writing_system", "script_type"},
    "annotations": {"label", "labels", "annotation", "sentiment", "emotion", "intent",
                    "category", "rating", "topic", "class", "tag", "tags"},
    "domain": {"domain", "topic", "category"},
}


def suggest_columns(frame):
    """Prefer recognizable headers, then suggest free text from a bounded sample."""
    hints = {role: [] for role in ALIASES}
    for column in frame.columns:
        name = re.sub(r"[^\w]+", "_", str(column).strip().casefold()).strip("_")
        for role, names in ALIASES.items():
            if name in names or (role == "text" and name.endswith("_text")):
                hints[role].append(column)
    if not hints["text"]:
        metadata = {column for matches in hints.values() for column in matches}
        for column in frame.columns:
            if column in metadata:
                continue
            sample = frame[column].head(100).dropna()
            if any(isinstance(value, str) and len(value.split()) > 1 for value in sample):
                hints["text"].append(column)
    return hints


def profile_dataset(frame, text_column=None):
    """Validate a source frame and return JSON-ready counts. Duplicate rate is a fraction."""
    if frame.empty:
        raise DatasetValidationError("Dataset has no records. Include a header and at least one data row.")
    columns = frame.columns.tolist()
    if any(pd.isna(c) or not str(c).strip() for c in columns) or not frame.columns.is_unique:
        raise DatasetValidationError("Column names must be nonblank and unique.")

    hints = suggest_columns(frame)
    if text_column is None:
        if "text" in columns:
            text_column = "text"
        elif len(hints["text"]) == 1:
            text_column = hints["text"][0]
    if text_column not in columns:
        reason = ("Select a text column" if text_column is None
                  else f"Text column {text_column!r} was not found")
        raise DatasetValidationError(
            f"{reason}. Set --text or Options(text=...) using an exact header. "
            f"Available columns: {', '.join(map(repr, columns))}.",
            suggestions=hints,
        )

    values = frame[text_column].dropna()
    valid = values[values.astype(str).str.strip().ne("")]
    if valid.empty:
        raise DatasetValidationError(
            f"Text column {text_column!r} contains no nonblank text. "
            "Select another column or provide at least one nonblank value.",
            suggestions=hints,
        )
    unique = int(valid.nunique())
    duplicates = len(valid) - unique
    return {
        "total_records": len(frame),
        "columns": columns,
        "column_count": len(columns),
        "text_column": text_column,
        "empty_text_count": len(frame) - len(valid),
        "valid_text_count": len(valid),
        "unique_nonblank_text_count": unique,
        "duplicate_text_count": duplicates,
        "duplicate_rate": duplicates / len(valid),
        "suggestions": hints,
    }


def read_source(path=DATASET_PATH, sheet=0, *, text_column=None):
    """Read one snapshot. Preserve missing cells and literal strings such as NA."""
    path = Path(path)
    raw = path.read_bytes()
    if not raw:
        raise DatasetValidationError(f"{path.name} is empty. Choose a file containing data.")
    options = dict(keep_default_na=False, na_values=[""], header=None)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if sheet != 0:
            raise DatasetValidationError("CSV files do not have worksheets. Omit --sheet.")
        sheet = None
        try:
            rows = pd.read_csv(BytesIO(raw), encoding="utf-8-sig", dtype=str,
                               skip_blank_lines=False, **options)
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError("The CSV contains no columns or records.") from exc
        except UnicodeDecodeError as exc:
            raise DatasetValidationError("Cannot decode the CSV. Save it as UTF-8 and retry.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError("Cannot parse the CSV. Check field counts and quoting.") from exc
    elif suffix in {".xlsx", ".xls"}:
        try:
            with pd.ExcelFile(BytesIO(raw)) as book:
                if isinstance(sheet, int) and 0 <= sheet < len(book.sheet_names):
                    sheet = book.sheet_names[sheet]
                if sheet not in book.sheet_names:
                    raise DatasetValidationError(
                        f"Worksheet {sheet!r} was not found. Available sheets: {book.sheet_names}."
                    )
                rows = pd.read_excel(book, sheet_name=sheet, dtype=object, **options)
        except DatasetValidationError:
            raise
        except (BadZipFile, ValueError, KeyError) as exc:
            raise DatasetValidationError("Cannot read this workbook. Check the Excel file format.") from exc
    else:
        raise DatasetValidationError("Unsupported file type. Choose a CSV, XLSX or XLS file.")
    if len(rows) < 2:
        raise DatasetValidationError("Dataset has no records. Include a header and at least one data row.")
    header = rows.iloc[0]
    if header.isna().any():
        raise DatasetValidationError("Column names must be nonblank and unique.")
    frame = rows.iloc[1:].reset_index(drop=True)
    frame.columns = header.astype(str).tolist()
    profile = profile_dataset(frame, text_column)
    return Dataset(path.name, sha256(raw).hexdigest(), sheet, frame, profile)


def load_dataset(path=DATASET_PATH, sheet=0, *, text_column=None):
    """Compatibility entry point returning the original DataFrame."""
    return read_source(path, sheet, text_column=text_column).frame


if __name__ == "__main__":
    dataset = load_dataset()

    print("\nDataset loaded successfully!")
    print("-" * 40)

    print(f"Total records: {len(dataset)}")
    print(f"Total columns: {len(dataset.columns)}")

    print("\nColumn names:")
    print(dataset.columns.tolist())

    print("\nFirst 5 records:")
    print(dataset.head())
