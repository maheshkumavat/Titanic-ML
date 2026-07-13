import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

for folder in ["data", "models", "outputs", "notebooks"]:
    os.makedirs(folder, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.visualization import (
    plot_survival_count,
    plot_gender_vs_survival,
    plot_pclass_vs_survival,
    plot_age_distribution,
    plot_fare_distribution,
    plot_correlation_heatmap,
    plot_pairplot,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
)
from src.model_training import ModelTrainer
from src.evaluation import ModelEvaluator
from src.prediction import PredictionEngine


TRAIN_PATH = "data/train.csv"
TEST_PATH  = "data/test.csv"


def banner(text):
    width = 60
    print(f"\n{'─'*width}")
    print(f"  {text}")
    print(f"{'─'*width}")


def validate_data_files():
    missing = [p for p in [TRAIN_PATH, TEST_PATH] if not os.path.isfile(p)]
    if not missing:
        return

    print(f"\n{'═'*60}")
    print("  DATASET NOT FOUND")
    print(f"{'═'*60}")
    print("\n  The following required file(s) are missing:\n")
    for path in missing:
        print(f"    ✘  {path}")
    print()
    print("  This project requires the official Kaggle Titanic dataset.")
    print("  Download it from:")
    print()
    print("    https://www.kaggle.com/competitions/titanic/data")
    print()
    print("  After downloading, place both files inside the data/ folder:")
    print()
    print("    Titanic-ML/")
    print("    └── data/")
    print("        ├── train.csv   ← training set (891 rows)")
    print("        └── test.csv    ← test set    (418 rows)")
    print()
    print("  Then run the project again:")
    print()
    print("    python app.py")
    print(f"\n{'═'*60}\n")
    sys.exit(1)


def run_pipeline():
    validate_data_files()

    print("\n" + "═"*60)
    print("   TITANIC SURVIVAL PREDICTION SYSTEM")
    print("   A Complete Machine Learning Pipeline")
    print("═"*60)

    banner("Loading Dataset...")
    preprocessor = DataPreprocessor()
    train_raw, test_raw = preprocessor.load_data(TRAIN_PATH, TEST_PATH)
    preprocessor.display_info(train_raw, "Training Dataset")
    preprocessor.display_info(test_raw, "Test Dataset")

    banner("Cleaning Data...")
    preprocessor.fit(train_raw)
    outlier_report = preprocessor.get_outlier_report(train_raw)
    print("\n  Outlier Detection Report:")
    for col, info in outlier_report.items():
        print(f"    {col:<12} Count: {info['count']:>4}  Bounds: [{info['lower_bound']}, {info['upper_bound']}]")

    train_clean = preprocessor.fit_transform(train_raw.copy())
    test_clean = preprocessor.transform(test_raw.copy())
    print(f"\n  Train shape after cleaning : {train_clean.shape}")
    print(f"  Test shape after cleaning  : {test_clean.shape}")

    banner("Performing Feature Engineering...")
    engineer = FeatureEngineer()
    train_engineered = engineer.fit_transform(train_clean.copy())

    test_passenger_ids = test_clean["PassengerId"].values
    test_for_fe = test_clean.copy()
    test_engineered = engineer.transform(test_for_fe)
    if "PassengerId" in test_engineered.columns:
        test_engineered = test_engineered.drop(columns=["PassengerId"])

    feature_cols = [c for c in train_engineered.columns if c != "Survived"]
    X = train_engineered[feature_cols].values
    y = train_engineered["Survived"].values
    X_test = test_engineered[feature_cols].values

    print(f"\n  Features used ({len(feature_cols)}):")
    for i, f in enumerate(feature_cols, 1):
        print(f"    {i:>2}. {f}")

    banner("Generating Visualizations...")
    vis_df = train_clean.copy()
    vis_df["FamilySize"] = vis_df["SibSp"] + vis_df["Parch"] + 1

    plot_survival_count(vis_df)
    print("  ✔  survival_count.png")
    plot_gender_vs_survival(vis_df)
    print("  ✔  gender_vs_survival.png")
    plot_pclass_vs_survival(vis_df)
    print("  ✔  pclass_vs_survival.png")
    plot_age_distribution(vis_df)
    print("  ✔  age_distribution.png")
    plot_fare_distribution(vis_df)
    print("  ✔  fare_distribution.png")
    plot_correlation_heatmap(train_engineered)
    print("  ✔  correlation_heatmap.png")
    plot_pairplot(train_engineered)
    print("  ✔  pairplot.png")
    print("\n  All visualizations saved to outputs/")

    banner("Training Models...")
    trainer = ModelTrainer(random_state=42)
    X_train, X_val, y_train, y_val = trainer.split_data(X, y, test_size=0.2)
    trainer.train_all(X_train, y_train)
    print("  All models trained with 5-fold cross-validation.")

    banner("Evaluating Models...")
    best_name, best_model = trainer.select_best_model()
    trainer.print_comparison_table()

    banner(f"Selecting Best Model...")
    print(f"\n  Best Model Selected : {best_name}")

    evaluator = ModelEvaluator()
    report = evaluator.evaluate(best_model, X_val, y_val)
    evaluator.print_metrics(best_name)

    print(f"\n  Classification Report:\n")
    print(report)

    plot_confusion_matrix(evaluator.cm)
    print("  ✔  confusion_matrix.png saved")

    plot_roc_curve(evaluator.fpr, evaluator.tpr, evaluator.auc, best_name)
    print("  ✔  roc_curve.png saved")

    importances = evaluator.get_feature_importance(best_model)
    if importances is not None:
        plot_feature_importance(importances, feature_cols, best_name)
        print("  ✔  feature_importance.png saved")

    banner("Saving Model...")
    engine = PredictionEngine(model_path="models/trained_model.pkl")
    engine.save_model(best_model)
    print(f"  Model saved to models/trained_model.pkl")

    banner("Making Predictions...")
    engine.load_model()
    print(f"  Model loaded from models/trained_model.pkl")

    submission = engine.generate_submission(
        passenger_ids=test_passenger_ids,
        X=X_test,
        output_path="outputs/submission.csv",
    )

    print(f"\n  Submission Preview (first 5 rows):")
    print(f"  {submission.head().to_string(index=False)}")

    survived_count = submission["Survived"].sum()
    total = len(submission)
    print(f"\n  Total Passengers : {total}")
    print(f"  Predicted Survived  : {survived_count} ({survived_count/total*100:.1f}%)")
    print(f"  Predicted Not Survived : {total - survived_count} ({(total-survived_count)/total*100:.1f}%)")

    print(f"\n{'═'*60}")
    print(f"  ✔  submission.csv Generated Successfully.")
    print(f"  ✔  All outputs saved to outputs/")
    print(f"  ✔  Pipeline Completed.")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    try:
        run_pipeline()
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        print(f"\n{'═'*60}")
        print(f"  [ERROR] An unexpected error occurred:")
        print(f"{'═'*60}")
        traceback.print_exc()
        sys.exit(1)
