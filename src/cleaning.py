"""Data cleaning utilities for the house price dataset."""

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce obviously numeric columns and convert object columns to category
    where appropriate.
    """
    cleaned = df.copy()

    # Columns that look numeric but may arrive as object
    for col in cleaned.columns:
        if cleaned[col].dtype == object:
            converted = pd.to_numeric(cleaned[col], errors="coerce")
            # Keep conversion only when most values parse as numbers
            if converted.notna().mean() >= 0.9:
                cleaned[col] = converted

    return cleaned


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - numeric columns  -> median
    - categorical/object columns -> mode (or 'None' if mode unavailable)
    """
    cleaned = df.copy()

    # Domain-aware fill for features where NaN usually means "absent"
    absence_cols = [
        "Alley",
        "ExteriorCladdingType",
        "QualFireplace",
        "PoolQC",
        "BoundaryFeatures",
        "AddFeatures",
        "BasementType",
        "BasementFinish",
        "BasementQual",
        "BasementCond",
        "BsmntFinish",
        "BsmntMaintenance",
        "BsmntVisibility",
        "BsmntFinRat1",
        "BsmntFinQual1",
    ]
    for col in absence_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("None")

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cat_cols = cleaned.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if cleaned[col].isnull().any():
            mode_vals = cleaned[col].mode(dropna=True)
            fill_value = mode_vals.iloc[0] if len(mode_vals) else "None"
            cleaned[col] = cleaned[col].fillna(fill_value)

    return cleaned


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def cap_outliers_iqr(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    factor: float = 1.5,
    exclude: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Cap outliers using the IQR rule (winsorisation).

    Values below Q1 - factor*IQR or above Q3 + factor*IQR are clipped
    to those bounds. The target column is excluded by default.
    """
    cleaned = df.copy()
    exclude_set = set(exclude or [])
    exclude_set.add(TARGET_COLUMN)

    if columns is None:
        columns = cleaned.select_dtypes(include=[np.number]).columns

    for col in columns:
        if col in exclude_set or col not in cleaned.columns:
            continue
        q1 = cleaned[col].quantile(0.25)
        q3 = cleaned[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)

    return cleaned


def clean_data(df: pd.DataFrame, cap_outliers: bool = True) -> pd.DataFrame:
    """
    Run the full cleaning pipeline.

    Steps
    -----
    1. Fix dtypes
    2. Remove duplicates
    3. Handle missing values
    4. Cap outliers via IQR (optional)
    """
    cleaned = fix_dtypes(df)
    cleaned = remove_duplicates(cleaned)
    cleaned = handle_missing_values(cleaned)
    if cap_outliers:
        cleaned = cap_outliers_iqr(cleaned)
    return cleaned.reset_index(drop=True)
