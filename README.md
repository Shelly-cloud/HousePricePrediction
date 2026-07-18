# House Price Prediction

Complete Python machine learning project that predicts house prices from a CSV
dataset, following the workflow in `project_plan.md`.

## Project Structure

```text
CapstoneHousePricePrediction/
├── data/
│   └── house_prices.csv
├── notebooks/
│   └── house_price_prediction.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── cleaning.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   ├── predict.py
│   └── pipeline.py
├── models/
├── outputs/plots/
├── requirements.txt
├── project_plan.md
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Run all commands from the project root so `src` imports resolve.

## Quick Start

Train models, save plots, and persist the best model:

```bash
python -m src.pipeline
```

Or walk through the full workflow interactively:

```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```

## Workflow

1. **Load** – read `data/house_prices.csv` (`PropPrice` renamed to `Price`)
2. **Clean** – missing-value imputation, deduplication, IQR outlier capping
3. **EDA** – histograms, boxplots, correlation heatmap, pairplot, price vs features
4. **Features** – derived features, one-hot encoding, scaling, drop |corr| > 0.90
5. **Models** – Linear Regression, Decision Tree, Random Forest
6. **Split** – 80% train / 20% test
7. **Evaluate** – MAE, MSE, RMSE, R²; select best model
8. **Save** – best pipeline via joblib to `models/best_model.joblib`
9. **Predict** – score new house records with the saved model

## Example Prediction

```python
from src.predict import predict_prices
import pandas as pd

new_homes = pd.read_csv("data/house_prices.csv").head(3)
# Drop target if present when scoring new data
preds = predict_prices(new_homes.drop(columns=["PropPrice"], errors="ignore"))
print(preds)
```

## Outputs

| Path | Description |
|------|-------------|
| `outputs/plots/*.png` | EDA figures |
| `models/best_model.joblib` | Best trained pipeline |
| `models/preprocessor.joblib` | Fitted preprocessor |
