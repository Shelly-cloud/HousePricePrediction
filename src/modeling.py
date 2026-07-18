"""Model training, evaluation, selection, and persistence."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    BEST_MODEL_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.features import build_preprocessor


def get_models(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """Return the candidate regressors from the project plan."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80/20 train-test split."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


def evaluate_predictions(y_true, y_pred) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R²."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    models: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], str]:
    """
    Fit each model inside a preprocessing pipeline and evaluate on the test set.

    Returns
    -------
    results_df : pd.DataFrame
        Metrics table sorted by R² descending.
    pipelines : dict
        Fitted pipelines keyed by model name.
    best_name : str
        Name of the best model by R².
    """
    if models is None:
        models = get_models()

    rows = []
    pipelines: Dict[str, Pipeline] = {}

    for name, model in models.items():
        preprocessor = build_preprocessor(X_train)
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)
        metrics["Model"] = name
        rows.append(metrics)
        pipelines[name] = pipe

    results_df = (
        pd.DataFrame(rows)
        .set_index("Model")
        .sort_values("R2", ascending=False)
    )
    best_name = results_df.index[0]
    return results_df, pipelines, best_name


def save_best_model(
    pipeline: Pipeline,
    model_path: Path = BEST_MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
) -> Path:
    """
    Persist the best pipeline with joblib.

    Also saves the fitted preprocessor separately for convenience.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    preprocessor = pipeline.named_steps.get("preprocessor")
    if isinstance(preprocessor, ColumnTransformer):
        joblib.dump(preprocessor, preprocessor_path)

    return model_path


def load_model(model_path: Path = BEST_MODEL_PATH) -> Pipeline:
    """Load a saved pipeline from disk."""
    return joblib.load(model_path)
