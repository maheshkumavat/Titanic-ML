import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


class ModelEvaluator:
    def __init__(self):
        self.metrics = {}
        self.cm = None
        self.fpr = None
        self.tpr = None
        self.auc = None

    def _get_probabilities(self, model, X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        raw = model.predict(X)
        return np.clip(raw, 0, 1)

    def evaluate(self, model, X_val, y_val):
        y_pred = model.predict(X_val)
        y_prob = self._get_probabilities(model, X_val)
        y_pred_binary = np.clip(np.round(y_pred), 0, 1).astype(int)

        self.metrics = {
            "Accuracy": accuracy_score(y_val, y_pred_binary),
            "Precision": precision_score(y_val, y_pred_binary, zero_division=0),
            "Recall": recall_score(y_val, y_pred_binary, zero_division=0),
            "F1 Score": f1_score(y_val, y_pred_binary, zero_division=0),
            "ROC AUC": roc_auc_score(y_val, y_prob),
        }

        self.cm = confusion_matrix(y_val, y_pred_binary)
        self.fpr, self.tpr, _ = roc_curve(y_val, y_prob)
        self.auc = self.metrics["ROC AUC"]

        report = classification_report(
            y_val, y_pred_binary,
            target_names=["Did Not Survive", "Survived"],
            zero_division=0,
        )
        return report

    def print_metrics(self, model_name="Best Model"):
        print(f"\n{'='*55}")
        print(f"  Evaluation Results — {model_name}")
        print(f"{'='*55}")
        for metric, value in self.metrics.items():
            print(f"  {metric:<20} {value:.4f}")
        print(f"{'='*55}")

    def get_feature_importance(self, model):
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf", model)
        else:
            clf = model

        if hasattr(clf, "feature_importances_"):
            return clf.feature_importances_
        if hasattr(clf, "coef_"):
            return np.abs(clf.coef_[0])
        return None
