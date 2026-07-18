"""Load and inspect the house prices dataset."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.config import DATA_PATH, ID_COLUMN, RAW_TARGET_COLUMN, TARGET_COLUMN


def load_data(filepath: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Read the house prices CSV and normalise column names.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to the CSV file. Defaults to ``data/house_prices.csv``.

    Returns
    -------
    pd.DataFrame
        Raw dataset with the target renamed to ``Price``.
    """
    path = Path(filepath) if filepath is not None else DATA_PATH
    df = pd.read_csv(path)

    # Align with project plan: target column is Price
    if RAW_TARGET_COLUMN in df.columns and TARGET_COLUMN not in df.columns:
        df = df.rename(columns={RAW_TARGET_COLUMN: TARGET_COLUMN})

    return df


def inspect_data(df: pd.DataFrame) -> dict:
    """
    Summarise shape, dtypes, missing values, and basic statistics.

    Returns
    -------
    dict
        Inspection summary suitable for printing or notebook display.
    """
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().to_dict(),
        "categorical_summary": (
            df.select_dtypes(include=["object", "category"])
            .describe()
            .to_dict()
            if not df.select_dtypes(include=["object", "category"]).empty
            else {}
        ),
    }
    return summary


def print_inspection(df: pd.DataFrame) -> None:
    """Pretty-print a short dataset inspection report."""
    info = inspect_data(df)
    print(f"Shape: {info['shape'][0]} rows x {info['shape'][1]} columns")
    print(f"Duplicate rows: {info['duplicate_rows']}")
    print("\nMissing values (non-zero):")
    missing = {
        k: v for k, v in info["missing_counts"].items() if v > 0
    }
    if missing:
        for col, count in missing.items():
            pct = info["missing_pct"][col]
            print(f"  {col}: {count} ({pct}%)")
    else:
        print("  None")
    print(f"\nTarget column '{TARGET_COLUMN}' present:", TARGET_COLUMN in df.columns)
    if ID_COLUMN in df.columns:
        print(f"ID column '{ID_COLUMN}' will be dropped during feature engineering.")
