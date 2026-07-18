"""Feature engineering: derived features, encoding, scaling, correlation filter."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CORRELATION_THRESHOLD, ID_COLUMN, TARGET_COLUMN


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create useful derived features from existing columns."""
    featured = df.copy()

    if {"1stFlrSF", "2ndFlrSF"}.issubset(featured.columns):
        featured["TotalFlrSF"] = featured["1stFlrSF"] + featured["2ndFlrSF"]

    if {"TotalFlrSF", "BsmntSqFtage"}.issubset(featured.columns):
        featured["TotalSF"] = featured["TotalFlrSF"] + featured["BsmntSqFtage"]
    elif "BsmntSqFtage" in featured.columns and "1stFlrSF" in featured.columns:
        featured["TotalSF"] = featured["1stFlrSF"] + featured["BsmntSqFtage"]

    if {"Bath1", "Bath2", "BsmtFullBath", "BsmtHalfBath"}.issubset(
        featured.columns
    ):
        featured["TotalBath"] = (
            featured["Bath1"]
            + 0.5 * featured["Bath2"]
            + featured["BsmtFullBath"]
            + 0.5 * featured["BsmtHalfBath"]
        )

    if {"SaleYr", "YearBuilt"}.issubset(featured.columns):
        featured["HouseAge"] = featured["SaleYr"] - featured["YearBuilt"]

    if {"SaleYr", "YearRemodAdd"}.issubset(featured.columns):
        featured["RemodAge"] = featured["SaleYr"] - featured["YearRemodAdd"]

    porch_cols = [
        c
        for c in [
            "WoodDeckSF",
            "OpenPorchSF",
            "EnclosedPorch",
            "3SsnPorch",
            "ScreenPorch",
        ]
        if c in featured.columns
    ]
    if porch_cols:
        featured["TotalPorchSF"] = featured[porch_cols].sum(axis=1)

    if "GrLivArea" in featured.columns and "CntRmsUpLev" in featured.columns:
        featured["AvgRoomSize"] = featured["GrLivArea"] / featured[
            "CntRmsUpLev"
        ].replace(0, np.nan)
        featured["AvgRoomSize"] = featured["AvgRoomSize"].fillna(
            featured["AvgRoomSize"].median()
        )

    return featured


def drop_highly_correlated(
    df: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
    target: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop numeric features with pairwise |correlation| above ``threshold``.

    When two features are highly correlated, keep the one more correlated
    with the target (if available).
    """
    featured = df.copy()
    numeric = featured.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric:
        numeric_features = [c for c in numeric if c != target]
    else:
        numeric_features = numeric

    if len(numeric_features) < 2:
        return featured, []

    corr = featured[numeric_features].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    to_drop: List[str] = []
    target_corr = (
        featured[numeric_features + [target]].corr()[target].abs()
        if target in featured.columns
        else None
    )

    for col in upper.columns:
        partners = upper.index[upper[col] > threshold].tolist()
        for partner in partners:
            if partner in to_drop or col in to_drop:
                continue
            if target_corr is not None:
                # Drop the feature less correlated with the target
                drop_col = (
                    partner
                    if target_corr.get(col, 0) >= target_corr.get(partner, 0)
                    else col
                )
            else:
                drop_col = partner
            if drop_col not in to_drop:
                to_drop.append(drop_col)

    featured = featured.drop(columns=to_drop, errors="ignore")
    return featured, to_drop


def prepare_features(
    df: pd.DataFrame,
    drop_id: bool = True,
    correlation_threshold: float = CORRELATION_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Build the modelling frame: derive features, drop ID / high-corr cols.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (still containing categoricals).
    y : pd.Series
        Target vector.
    dropped_corr : list of str
        Columns removed for high correlation.
    """
    featured = create_derived_features(df)

    if drop_id and ID_COLUMN in featured.columns:
        featured = featured.drop(columns=[ID_COLUMN])

    if TARGET_COLUMN not in featured.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    featured, dropped_corr = drop_highly_correlated(
        featured, threshold=correlation_threshold
    )

    y = featured[TARGET_COLUMN]
    X = featured.drop(columns=[TARGET_COLUMN])
    return X, y, dropped_corr


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that one-hot encodes categoricals and
    standard-scales numeric features.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return output feature names from a fitted ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())
