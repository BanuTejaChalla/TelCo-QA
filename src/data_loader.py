
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "TelCo-QA-Dataset.xlsx"


@dataclass(frozen=True)
class Dataset:
    name: str
    digest: str
    sheet: str | None
    frame: pd.DataFrame

    def keys(self):
        # Source IDs can be blank or duplicated. Keep them as separate metadata.
        return pd.Series(range(1, len(self.frame) + 1), name="record_id")


def read_source(path=DATASET_PATH, sheet=0):
    """Read an immutable file snapshot. Empty cells are missing, literal NA is text."""
    path = Path(path)
    raw = path.read_bytes()
    options = dict(keep_default_na=False, na_values=[""], header=None)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if sheet != 0:
            raise ValueError("CSV has no worksheet selection")
        sheet = None
        rows = pd.read_csv(BytesIO(raw), encoding="utf-8-sig", dtype=str,
                           skip_blank_lines=False, **options)
    elif suffix in {".xlsx", ".xls"}:
        with pd.ExcelFile(BytesIO(raw)) as book:
            if isinstance(sheet, int):
                sheet = book.sheet_names[sheet]
            rows = pd.read_excel(book, sheet_name=sheet, dtype=object, **options)
    else:
        raise ValueError("Expected CSV, XLSX or XLS")
    if len(rows) < 2:
        raise ValueError("Dataset has no records")
    header = rows.iloc[0]
    if header.isna().any() or header.astype(str).duplicated().any():
        raise ValueError("Column names must be present and unique")
    frame = rows.iloc[1:].reset_index(drop=True)
    frame.columns = header.astype(str).tolist()
    return Dataset(path.name, sha256(raw).hexdigest(), sheet, frame)


def load_dataset():
    """
    Load the Telugu-English dataset from the Excel file.

    Returns:
        pandas.DataFrame: Loaded dataset.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    df = pd.read_excel(DATASET_PATH)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if "text" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'text' column."
        )

    return df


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
