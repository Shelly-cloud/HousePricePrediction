"""
End-to-end house price prediction pipeline.

Run from the project root:
    python -m src.pipeline
"""

from src.cleaning import clean_data
from src.config import BEST_MODEL_PATH, DATA_PATH
from src.data_loader import load_data, print_inspection
from src.eda import run_eda
from src.features import prepare_features
from src.modeling import save_best_model, split_data, train_and_evaluate
from src.predict import predict_from_sample


def main() -> None:
    """Execute the full workflow defined in project_plan.md."""
    print("=" * 60)
    print("House Price Prediction Pipeline")
    print("=" * 60)

    # 1. Load & inspect
    print("\n[1] Loading data...")
    df = load_data()
    print_inspection(df)

    # 2. Clean
    print("\n[2] Cleaning data...")
    df_clean = clean_data(df)
    print(f"Cleaned shape: {df_clean.shape}")

    # 3. EDA
    print("\n[3] Running EDA (saving plots)...")
    eda_result = run_eda(df_clean)
    for name, path in eda_result["plot_paths"].items():
        print(f"  Saved {name}: {path}")

    # 4. Feature engineering
    print("\n[4] Feature engineering...")
    X, y, dropped = prepare_features(df_clean)
    print(f"Features: {X.shape[1]} | Samples: {X.shape[0]}")
    if dropped:
        print(f"Dropped highly correlated: {dropped}")

    # 5–7. Split, train, evaluate
    print("\n[5-7] Train/test split, train models, evaluate...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    results, pipelines, best_name = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )
    print("\nModel comparison:")
    print(results.round(4).to_string())
    print(f"\nBest model: {best_name}")

    # 8. Save best model
    print("\n[8] Saving best model...")
    path = save_best_model(pipelines[best_name])
    print(f"  Saved to: {path}")

    # 9. Predict on sample rows
    print("\n[9] Sample predictions...")
    sample_preds = predict_from_sample(DATA_PATH, n=5, model_path=BEST_MODEL_PATH)
    cols = [
        c
        for c in ["PredictedPrice", "ActualPrice", "AbsError", "OverallQual", "GrLivArea"]
        if c in sample_preds.columns
    ]
    print(sample_preds[cols].round(2).to_string())

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
