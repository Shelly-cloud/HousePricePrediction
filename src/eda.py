"""Exploratory data analysis and plot generation."""

from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PLOTS_DIR, TARGET_COLUMN


def _save_fig(fig: plt.Figure, name: str, plots_dir: Path) -> Path:
    """Save a matplotlib figure and close it."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / name
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact numeric + categorical overview table."""
    rows = []
    for col in df.columns:
        row = {
            "column": col,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "nunique": int(df[col].nunique()),
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            row.update(
                {
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                    "min": df[col].min(),
                    "max": df[col].max(),
                }
            )
        else:
            mode = df[col].mode(dropna=True)
            row["top"] = mode.iloc[0] if len(mode) else None
        rows.append(row)
    return pd.DataFrame(rows)


def plot_histograms(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    plots_dir: Path = PLOTS_DIR,
    max_cols: int = 12,
) -> Path:
    """Plot histograms for numeric features and save to disk."""
    if columns is None:
        columns = list(
            df.select_dtypes(include=[np.number]).columns[:max_cols]
        )
    else:
        columns = list(columns)[:max_cols]

    n = len(columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, col in zip(axes, columns):
        ax.hist(df[col].dropna(), bins=30, color="#2c6e49", edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Numeric Feature Histograms", fontsize=14, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "histograms.png", plots_dir)


def plot_boxplots(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    plots_dir: Path = PLOTS_DIR,
    max_cols: int = 12,
) -> Path:
    """Plot boxplots for numeric features and save to disk."""
    if columns is None:
        columns = list(
            df.select_dtypes(include=[np.number]).columns[:max_cols]
        )
    else:
        columns = list(columns)[:max_cols]

    n = len(columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, col in zip(axes, columns):
        ax.boxplot(df[col].dropna(), vert=True, patch_artist=True)
        ax.set_title(col)
        ax.set_xticks([])

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Numeric Feature Boxplots", fontsize=14, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "boxplots.png", plots_dir)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    plots_dir: Path = PLOTS_DIR,
    top_n: int = 20,
) -> Path:
    """
    Plot a correlation heatmap for the top features most correlated with Price.
    """
    numeric = df.select_dtypes(include=[np.number])
    if TARGET_COLUMN not in numeric.columns:
        raise ValueError(f"Target '{TARGET_COLUMN}' not found in numeric columns.")

    corr = numeric.corr()
    top_features = (
        corr[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .abs()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )
    cols = top_features + [TARGET_COLUMN]
    subset = corr.loc[cols, cols]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        subset,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        ax=ax,
        square=True,
    )
    ax.set_title(f"Correlation Heatmap (Top {top_n} vs {TARGET_COLUMN})")
    fig.tight_layout()
    return _save_fig(fig, "correlation_heatmap.png", plots_dir)


def plot_price_vs_features(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    plots_dir: Path = PLOTS_DIR,
) -> Path:
    """Scatter plots of Price against key numeric predictors."""
    if features is None:
        candidates = [
            "OverallQual",
            "GrLivArea",
            "BasementCars",
            "BasementSqFootage",
            "1stFlrSF",
            "YearBuilt",
        ]
        features = [c for c in candidates if c in df.columns]

    n = len(features)
    ncols = 3
    nrows = int(np.ceil(n / ncols)) if n else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, col in zip(axes, features):
        ax.scatter(df[col], df[TARGET_COLUMN], alpha=0.4, s=15, c="#1b4332")
        ax.set_xlabel(col)
        ax.set_ylabel(TARGET_COLUMN)
        ax.set_title(f"{TARGET_COLUMN} vs {col}")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"{TARGET_COLUMN} vs Important Features", fontsize=14, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "price_vs_features.png", plots_dir)


def plot_pairplot(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    plots_dir: Path = PLOTS_DIR,
    sample_size: int = 400,
) -> Path:
    """Optional pairplot on a sample of key features."""
    if features is None:
        candidates = ["OverallQual", "GrLivArea", "BasementCars", TARGET_COLUMN]
        features = [c for c in candidates if c in df.columns]

    sample = df[features].sample(
        n=min(sample_size, len(df)), random_state=42
    )
    g = sns.pairplot(sample, corner=True, diag_kind="hist")
    g.fig.suptitle("Pairplot of Key Features", y=1.02)
    out_path = plots_dir / "pairplot.png"
    plots_dir.mkdir(parents=True, exist_ok=True)
    g.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close("all")
    return out_path


def run_eda(df: pd.DataFrame, plots_dir: Path = PLOTS_DIR) -> dict:
    """
    Run the full EDA suite and return paths to saved plots plus a summary.
    """
    summary = dataset_summary(df)
    important_numeric = [
        c
        for c in [
            TARGET_COLUMN,
            "OverallQual",
            "GrLivArea",
            "BasementCars",
            "BasementSqFootage",
            "1stFlrSF",
            "YearBuilt",
            "PropertySize",
            "Bath1",
            "CntRmsUpLev",
            "PropertyFrontage",
            "ExteriorCladdingArea",
        ]
        if c in df.columns
    ]

    paths = {
        "histograms": plot_histograms(df, important_numeric, plots_dir),
        "boxplots": plot_boxplots(df, important_numeric, plots_dir),
        "correlation_heatmap": plot_correlation_heatmap(df, plots_dir),
        "price_vs_features": plot_price_vs_features(df, plots_dir=plots_dir),
        "pairplot": plot_pairplot(df, plots_dir=plots_dir),
    }
    return {"summary": summary, "plot_paths": paths}
