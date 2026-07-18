# House Price Prediction Project Plan

## Objective

Build a complete Python machine learning project that predicts house
prices from a CSV dataset.

## Dataset

-   Input: `data/house_prices.csv`
-   Target column: `Price`

## Project Structure

``` text
HousePricePrediction/
├── data/
├── notebooks/
├── src/
├── models/
├── outputs/plots/
├── requirements.txt
└── README.md
```

## Workflow

1.  Read CSV using pandas and inspect the dataset.
2.  Clean data:
    -   Handle missing values (median for numeric, mode for categorical)
    -   Remove duplicates
    -   Detect/remove or cap outliers (IQR)
    -   Fix data types
3.  Perform EDA:
    -   Dataset summary
    -   Histograms
    -   Boxplots
    -   Correlation heatmap
    -   Pairplot (optional)
    -   Price vs important features
4.  Feature Engineering:
    -   Encode categorical variables
    -   Scale numeric features
    -   Create useful derived features
    -   Remove highly correlated features (\>0.90)
5.  Model Selection:
    -   Linear Regression
    -   Decision Tree Regressor
    -   Random Forest Regressor
6.  Train/Test Split:
    -   80% training
    -   20% testing
7.  Evaluate Models:
    -   MAE
    -   MSE
    -   RMSE
    -   R² Score
    -   Select best model
8.  Save best model with joblib.
9.  Predict prices for new house data.
10. Create a Jupyter notebook documenting the complete workflow.

## Coding Standards

-   Modular functions
-   PEP 8 compliant
-   Well-commented
-   Save plots under `outputs/plots`
-   Notebook should run from start to finish without manual edits.
