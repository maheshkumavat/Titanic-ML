import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def _split_pipeline(model):
    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.values())
        clf = steps[-1]
        transformers = steps[:-1]
        return clf, transformers
    return model, []


def _apply_transforms(X, transformers):
    X_out = X.copy()
    for step in transformers:
        X_out = step.transform(X_out)
    return X_out


class ShapExplainer:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
        self.clf = None
        self.transformers = []
        self.explainer = None

    def fit(self, X_background):
        import shap
        self.clf, self.transformers = _split_pipeline(self.model)
        X_bg = _apply_transforms(X_background, self.transformers)

        if hasattr(self.clf, "feature_importances_"):
            self.explainer = shap.TreeExplainer(self.clf)
        elif hasattr(self.clf, "coef_"):
            self.explainer = shap.LinearExplainer(
                self.clf, X_bg, feature_perturbation="correlation_dependent"
            )
        else:
            background = shap.sample(X_bg, min(50, len(X_bg)))
            self.explainer = shap.KernelExplainer(
                lambda x: self.clf.predict_proba(x)[:, 1], background
            )
        return self

    def _get_shap_values(self, X_transformed):
        sv = self.explainer.shap_values(X_transformed)
        if isinstance(sv, list):
            if len(sv) == 2:
                return sv[1]
            return sv[0]
        if isinstance(sv, np.ndarray):
            if sv.ndim == 3 and sv.shape[-1] == 2:
                return sv[:, :, 1]
            return sv
        if hasattr(sv, "values"):
            val = sv.values
            if isinstance(val, np.ndarray):
                if val.ndim == 3 and val.shape[-1] == 2:
                    return val[:, :, 1]
                return val
            return val
        return sv

    def get_transformed_X(self, X_raw):
        return _apply_transforms(X_raw, self.transformers)

    def explain_single(self, X_raw):
        X_t = self.get_transformed_X(X_raw)
        sv = self._get_shap_values(X_t)
        sv_row = sv[0] if sv.ndim > 1 else sv
        X_row = X_t[0]

        contributions = []
        for fname, feat_val, shap_val in zip(self.feature_names, X_row, sv_row):
            contributions.append({
                "feature": fname,
                "value": float(feat_val),
                "shap_value": float(shap_val),
            })
        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions

    def get_mean_abs_shap(self, X_raw):
        X_t = self.get_transformed_X(X_raw)
        sv = self._get_shap_values(X_t)
        return np.abs(sv).mean(axis=0)

    def plot_summary(self, X_raw, output_path="outputs/summary_plot.png"):
        import shap
        X_t = self.get_transformed_X(X_raw)
        sv = self._get_shap_values(X_t)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(sv, X_t, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_waterfall(self, X_raw, index=0, output_path="outputs/waterfall_plot.png"):
        X_t = self.get_transformed_X(X_raw)
        sv = self._get_shap_values(X_t)
        sv_row = sv[index] if sv.ndim > 1 else sv

        top = sorted(zip(self.feature_names, sv_row), key=lambda x: abs(x[1]), reverse=True)[:10]
        feats = [c[0] for c in top]
        vals = [c[1] for c in top]
        colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in vals]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(feats[::-1], vals[::-1], color=colors[::-1])
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("SHAP Value (impact on model output)", fontsize=12)
        ax.set_title("SHAP Waterfall — Feature Contributions", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_feature_importance(self, X_raw, output_path="outputs/feature_importance_shap.png"):
        mean_abs = self.get_mean_abs_shap(X_raw)
        order = np.argsort(mean_abs)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(order)))
        ax.barh([self.feature_names[i] for i in order], mean_abs[order], color=colors)
        ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title("SHAP Feature Importance", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
