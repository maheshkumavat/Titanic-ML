import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = "viridis"
STYLE = "whitegrid"
OUTPUT_DIR = "outputs"


def _save(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_survival_count(df):
    sns.set_style(STYLE)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["Survived"].value_counts()
    bars = ax.bar(
        ["Did Not Survive", "Survived"],
        counts.values,
        color=["#e74c3c", "#2ecc71"],
        edgecolor="white",
        linewidth=1.2,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, str(val),
                ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_title("Survival Count", fontsize=16, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.set_ylim(0, counts.max() + 60)
    sns.despine()
    _save(fig, "survival_count.png")


def plot_gender_vs_survival(df):
    sns.set_style(STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    gender_labels = {0: "Male", 1: "Female"}
    plot_df = df.copy()
    plot_df["Gender"] = plot_df["Sex"].map(gender_labels)
    grouped = plot_df.groupby(["Gender", "Survived"]).size().unstack(fill_value=0)
    grouped.plot(kind="bar", ax=ax, color=["#e74c3c", "#2ecc71"], edgecolor="white", linewidth=1.2)
    ax.set_title("Gender vs Survival", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Gender", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_xticklabels(grouped.index, rotation=0)
    ax.legend(["Did Not Survive", "Survived"], fontsize=10)
    sns.despine()
    _save(fig, "gender_vs_survival.png")


def plot_pclass_vs_survival(df):
    sns.set_style(STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped = df.groupby(["Pclass", "Survived"]).size().unstack(fill_value=0)
    grouped.plot(kind="bar", ax=ax, color=["#e74c3c", "#2ecc71"], edgecolor="white", linewidth=1.2)
    ax.set_title("Passenger Class vs Survival", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Passenger Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_xticklabels([f"Class {c}" for c in grouped.index], rotation=0)
    ax.legend(["Did Not Survive", "Survived"], fontsize=10)
    sns.despine()
    _save(fig, "pclass_vs_survival.png")


def plot_age_distribution(df):
    sns.set_style(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["Age"].dropna(), bins=30, color="#3498db", edgecolor="white", linewidth=0.8)
    axes[0].set_title("Age Distribution (Histogram)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Age", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)

    survived = df[df["Survived"] == 1]["Age"].dropna()
    not_survived = df[df["Survived"] == 0]["Age"].dropna()
    axes[1].hist(not_survived, bins=25, alpha=0.6, color="#e74c3c", label="Did Not Survive", edgecolor="white")
    axes[1].hist(survived, bins=25, alpha=0.6, color="#2ecc71", label="Survived", edgecolor="white")
    axes[1].set_title("Age Distribution by Survival", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Age", fontsize=12)
    axes[1].set_ylabel("Count", fontsize=12)
    axes[1].legend(fontsize=10)

    fig.tight_layout()
    _save(fig, "age_distribution.png")


def plot_fare_distribution(df):
    sns.set_style(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["Fare"].dropna(), bins=40, color="#9b59b6", edgecolor="white", linewidth=0.8)
    axes[0].set_title("Fare Distribution (Histogram)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Fare", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)

    sns.boxplot(x="Survived", y="Fare", data=df, palette=["#e74c3c", "#2ecc71"], ax=axes[1])
    axes[1].set_title("Fare Distribution by Survival (Boxplot)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Survived", fontsize=12)
    axes[1].set_ylabel("Fare", fontsize=12)
    axes[1].set_xticklabels(["Did Not Survive", "Survived"])

    fig.tight_layout()
    _save(fig, "fare_distribution.png")


def plot_correlation_heatmap(df):
    sns.set_style(STYLE)
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_title("Correlation Matrix Heatmap", fontsize=16, fontweight="bold", pad=14)
    fig.tight_layout()
    _save(fig, "correlation_heatmap.png")


def plot_pairplot(df):
    sns.set_style(STYLE)
    cols = ["Age", "Fare", "Pclass", "FamilySize", "Survived"]
    available = [c for c in cols if c in df.columns]
    pair_df = df[available].dropna()
    fig = sns.pairplot(
        pair_df,
        hue="Survived",
        palette={0: "#e74c3c", 1: "#2ecc71"},
        plot_kws={"alpha": 0.5, "s": 20},
        diag_kind="kde",
    )
    fig.fig.suptitle("Pairplot of Key Features", y=1.02, fontsize=15, fontweight="bold")
    _save(fig.fig, "pairplot.png")


def plot_confusion_matrix(cm, labels=None):
    sns.set_style("white")
    if labels is None:
        labels = ["Did Not Survive", "Survived"]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold", pad=14)
    fig.tight_layout()
    _save(fig, "confusion_matrix.png")


def plot_roc_curve(fpr, tpr, auc_score, model_name="Best Model"):
    sns.set_style(STYLE)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#3498db", lw=2.5, label=f"{model_name}  (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="#e74c3c", lw=1.5, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#3498db")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve", fontsize=16, fontweight="bold", pad=14)
    ax.legend(loc="lower right", fontsize=11)
    sns.despine()
    _save(fig, "roc_curve.png")


def plot_feature_importance(importances, feature_names, model_name="Model"):
    sns.set_style(STYLE)
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(sorted_features))
    bars = ax.barh(sorted_features[::-1], sorted_importances[::-1], color=colors, edgecolor="white")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Feature Importance — {model_name}", fontsize=16, fontweight="bold", pad=14)
    for bar, val in zip(bars, sorted_importances[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    sns.despine()
    fig.tight_layout()
    _save(fig, "feature_importance.png")
