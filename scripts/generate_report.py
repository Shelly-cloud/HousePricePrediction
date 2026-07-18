"""Generate Project Summary Report PDF for submission."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / "outputs" / "plots"
OUT = ROOT / "submissions" / "Project_Summary_Report.pdf"


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Title"],
            fontSize=22,
            spaceAfter=6,
            textColor=colors.HexColor("#1b4332"),
            alignment=TA_CENTER,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontSize=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceAfter=20,
        ),
        "h1": ParagraphStyle(
            "H1Custom",
            parent=base["Heading1"],
            fontSize=14,
            textColor=colors.HexColor("#1b4332"),
            spaceBefore=16,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#2d6a4f"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=8,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontSize=10,
            leading=13,
            leftIndent=10,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontSize=9,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=12,
        ),
        "footer": ParagraphStyle(
            "Footer",
            parent=base["Normal"],
            fontSize=8,
            alignment=TA_CENTER,
            textColor=colors.grey,
        ),
    }


def bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=15, bulletColor=colors.HexColor("#1b4332")) for i in items],
        bulletType="bullet",
        start="•",
    )


def maybe_image(path: Path, width=6.2 * inch):
    if not path.exists():
        return None
    # Preserve aspect roughly for landscape plots
    img = Image(str(path), width=width, height=3.4 * inch)
    img.hAlign = "CENTER"
    return img


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s = styles()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="House Price Prediction - Project Summary Report",
        author="Capstone Project",
    )

    story = []

    # Cover
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph("House Price Prediction", s["title"]))
    story.append(Paragraph("Machine Learning Capstone Project", s["subtitle"]))
    story.append(Paragraph("Project Summary Report", s["subtitle"]))
    story.append(Spacer(1, 0.3 * inch))

    meta = [
        ["Course / Program", "Digicrome AI Course Capstone"],
        ["Project Type", "Supervised Regression (House Price Prediction)"],
        ["Primary Language", "Python"],
        ["Key Libraries", "pandas, scikit-learn, matplotlib, seaborn, joblib"],
        ["Repository", "github.com/Shelly-cloud/HousePricePrediction"],
    ]
    t = Table(meta, colWidths=[2.0 * inch, 4.2 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#d8f3dc")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#95d5b2")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t)
    story.append(PageBreak())

    # 1. Objective
    story.append(Paragraph("1. Objective", s["h1"]))
    story.append(
        Paragraph(
            "The goal of this project is to build a complete, modular Python machine "
            "learning pipeline that predicts residential property prices from tabular "
            "CSV features. The solution covers data inspection, cleaning, exploratory "
            "data analysis (EDA), feature engineering, model comparison, evaluation, "
            "model persistence, and inference on new house records.",
            s["body"],
        )
    )

    # 2. Dataset
    story.append(Paragraph("2. Dataset", s["h1"]))
    story.append(
        Paragraph(
            "The input dataset is <b>data/house_prices.csv</b> (Ames-style housing data). "
            "The raw target column <b>PropPrice</b> is renamed to <b>Price</b> to match "
            "the project plan. The dataset contains <b>1,460 rows</b> and <b>81 columns</b> "
            "(including the target), covering property size, quality, neighborhood, "
            "basement/garage attributes, sale conditions, and related features.",
            s["body"],
        )
    )
    story.append(bullets([
        "Target variable: <b>Price</b> (continuous; mean ≈ 180,921)",
        "Price range observed: about 34,900 to 755,000",
        "Mix of numeric and categorical predictors",
        "Notable missingness in features such as Alley, PoolQC, BoundaryFeatures, and PropertyFrontage",
    ], s["bullet"]))

    # 3. Methodology
    story.append(Paragraph("3. Methodology", s["h1"]))

    story.append(Paragraph("3.1 Data Cleaning", s["h2"]))
    story.append(bullets([
        "Fix / coerce data types where appropriate",
        "Remove duplicate rows",
        "Impute numeric missing values with the median",
        "Impute categorical missing values with the mode (domain \"None\" for absence-like features such as Alley/PoolQC)",
        "Cap outliers using the IQR rule (winsorisation) on numeric predictors",
    ], s["bullet"]))

    story.append(Paragraph("3.2 Exploratory Data Analysis", s["h2"]))
    story.append(bullets([
        "Dataset summary (dtypes, uniqueness, missingness, basic stats)",
        "Histograms and boxplots for key numeric features",
        "Correlation heatmap of top features vs Price",
        "Scatter plots of Price vs important predictors (e.g., OverallQual, GrLivArea)",
        "Optional pairplot on a sample of key features",
        "All plots saved under <b>outputs/plots/</b>",
    ], s["bullet"]))

    story.append(Paragraph("3.3 Feature Engineering", s["h2"]))
    story.append(bullets([
        "Derived features: TotalSF, TotalBath, HouseAge, RemodAge, TotalPorchSF, AvgRoomSize, etc.",
        "One-hot encoding of categorical variables",
        "Standard scaling of numeric features",
        "Removal of highly correlated features (|r| &gt; 0.90)",
        "Drop identifier column PropertyID",
    ], s["bullet"]))

    story.append(Paragraph("3.4 Modelling & Evaluation", s["h2"]))
    story.append(
        Paragraph(
            "An 80/20 train–test split (random_state=42) was used. Three regressors were "
            "trained inside a scikit-learn Pipeline (preprocessing + model):",
            s["body"],
        )
    )
    story.append(bullets([
        "Linear Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor (200 trees)",
    ], s["bullet"]))
    story.append(
        Paragraph(
            "Evaluation metrics: <b>MAE</b>, <b>MSE</b>, <b>RMSE</b>, and <b>R²</b>. "
            "The best model by R² was saved with joblib for reuse.",
            s["body"],
        )
    )

    # 4. Results
    story.append(Paragraph("4. Results", s["h1"]))
    story.append(
        Paragraph(
            "Model comparison on the held-out test set:",
            s["body"],
        )
    )

    results = [
        ["Model", "MAE", "RMSE", "R²"],
        ["Random Forest (Best)", "16,930.93", "28,447.96", "0.8945"],
        ["Decision Tree", "23,001.99", "34,670.48", "0.8433"],
        ["Linear Regression", "21,788.66", "67,181.72", "0.4116"],
    ]
    rt = Table(results, colWidths=[2.2 * inch, 1.3 * inch, 1.3 * inch, 1.0 * inch])
    rt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b4332")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#d8f3dc")),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#95d5b2")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(rt)
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>Selected model:</b> Random Forest Regressor — highest R² (≈ 0.89) and "
            "lowest RMSE among the three candidates. Highly correlated features dropped "
            "during engineering included GrLivArea, YearBuilt, and YearRemodAdd "
            "(information retained via derived/related features such as TotalSF and HouseAge).",
            s["body"],
        )
    )

    # 5. Key findings / EDA visuals
    story.append(Paragraph("5. Key EDA Insights", s["h1"]))
    story.append(bullets([
        "Overall quality (OverallQual) and living area related features show strong association with Price",
        "Garage capacity / garage area and first-floor square footage are useful predictors",
        "Many categorical fields encode physical absence (e.g., no pool, no alley) rather than true data loss",
        "IQR capping reduces the influence of extreme numeric outliers before modelling",
    ], s["bullet"]))

    for fname, caption in [
        ("correlation_heatmap.png", "Figure 1. Correlation heatmap (top features vs Price)"),
        ("price_vs_features.png", "Figure 2. Price vs important features"),
        ("histograms.png", "Figure 3. Histograms of key numeric features"),
    ]:
        img = maybe_image(PLOTS / fname)
        if img:
            story.append(Spacer(1, 6))
            story.append(img)
            story.append(Paragraph(caption, s["caption"]))

    # 6. Project structure
    story.append(Paragraph("6. Project Deliverables & Structure", s["h1"]))
    story.append(
        Paragraph(
            "The codebase is modular and PEP 8 oriented:",
            s["body"],
        )
    )
    story.append(bullets([
        "<b>src/</b> — data_loader, cleaning, eda, features, modeling, predict, pipeline",
        "<b>notebooks/house_price_prediction.ipynb</b> — full documented workflow",
        "<b>models/best_model.joblib</b> — persisted best pipeline",
        "<b>outputs/plots/</b> — EDA figures",
        "<b>requirements.txt</b> / <b>README.md</b> — setup and usage",
    ], s["bullet"]))

    # 7. How to run
    story.append(Paragraph("7. How to Reproduce", s["h1"]))
    story.append(bullets([
        "Install dependencies: <font face='Courier'>pip install -r requirements.txt</font>",
        "Run end-to-end pipeline: <font face='Courier'>python -m src.pipeline</font>",
        "Or open and run all cells in <font face='Courier'>notebooks/house_price_prediction.ipynb</font>",
    ], s["bullet"]))

    # 8. Conclusion
    story.append(Paragraph("8. Conclusion", s["h1"]))
    story.append(
        Paragraph(
            "This capstone delivers a complete house price prediction system from raw CSV "
            "to deployable model. After cleaning, EDA, and feature engineering, Random Forest "
            "was selected as the best model with an R² of approximately <b>0.89</b> on the "
            "test set. The saved joblib pipeline supports scoring new house records without "
            "retraining. Future improvements could include hyperparameter tuning "
            "(e.g., GridSearchCV), gradient boosting models (XGBoost/LightGBM), and "
            "cross-validation for more robust performance estimates.",
            s["body"],
        )
    )

    story.append(Spacer(1, 20))
    story.append(
        Paragraph(
            "— End of Project Summary Report —",
            s["footer"],
        )
    )

    doc.build(story)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
