"""Predict house prices for new data using the saved best model."""

from pathlib import Path
from typing import Optional, Union

import joblib
import pandas as pd

from src.cleaning import clean_data
from src.config import BEST_MODEL_PATH, RAW_TARGET_COLUMN, TARGET_COLUMN
from src.features import create_derived_features, prepare_features
from src.modeling import load_model


def _align_raw_target(df: pd.DataFrame) -> pd.DataFrame:
    """Rename PropPrice -> Price if needed (matches training load)."""
    out = df.copy()
    if RAW_TARGET_COLUMN in out.columns and TARGET_COLUMN not in out.columns:
        out = out.rename(columns={RAW_TARGET_COLUMN: TARGET_COLUMN})
    return out


def predict_prices(
    new_data: Union[pd.DataFrame, str, Path],
    model_path: Path = BEST_MODEL_PATH,
    clean: bool = True,
) -> pd.Series:
    """
    Predict prices for new house records.

    Parameters
    ----------
    new_data : DataFrame or path
        Raw feature rows (with or without Price). If a path is given, the CSV
        is loaded first.
    model_path : Path
        Path to the saved joblib pipeline.
    clean : bool
        Whether to run the cleaning pipeline before feature engineering.

    Returns
    -------
    pd.Series
        Predicted prices.
    """
    if isinstance(new_data, (str, Path)):
        df = pd.read_csv(new_data)
    else:
        df = new_data.copy()

    df = _align_raw_target(df)

    if clean:
        # Cap outliers only when Price is present; for pure inference skip
        # target-dependent steps by ensuring Price exists as placeholder
        has_target = TARGET_COLUMN in df.columns
        if not has_target:
            df[TARGET_COLUMN] = 0.0
        df = clean_data(df, cap_outliers=True)
        if not has_target:
            df = df.drop(columns=[TARGET_COLUMN])

    # Derive the same features used in training; drop target if present
    featured = create_derived_features(df)
    if TARGET_COLUMN in featured.columns:
        featured = featured.drop(columns=[TARGET_COLUMN])

    pipeline = load_model(model_path)
    predictions = pipeline.predict(featured)
    return pd.Series(predictions, name="PredictedPrice", index=featured.index)


def predict_from_sample(
    reference_csv: Union[str, Path],
    n: int = 5,
    model_path: Path = BEST_MODEL_PATH,
) -> pd.DataFrame:
    """
    Demo helper: take ``n`` rows from a CSV, drop Price, and predict.
    """
    df = pd.read_csv(reference_csv)
    df = _align_raw_target(df)
    sample = df.sample(n=min(n, len(df)), random_state=42).copy()
    actual = sample[TARGET_COLUMN] if TARGET_COLUMN in sample.columns else None
    features = sample.drop(columns=[TARGET_COLUMN], errors="ignore")

    preds = predict_prices(features, model_path=model_path, clean=True)
    result = features.copy()
    result["PredictedPrice"] = preds.values
    if actual is not None:
        result["ActualPrice"] = actual.values
        result["AbsError"] = (result["PredictedPrice"] - result["ActualPrice"]).abs()
    return result
