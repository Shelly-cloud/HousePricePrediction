"""Project-wide configuration constants and paths."""

from pathlib import Path

# Resolve project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "house_prices.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

TARGET_COLUMN = "Price"
RAW_TARGET_COLUMN = "PropPrice"
ID_COLUMN = "PropertyID"

TEST_SIZE = 0.20
RANDOM_STATE = 42
CORRELATION_THRESHOLD = 0.90

# Ensure output directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
