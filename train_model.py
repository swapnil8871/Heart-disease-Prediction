"""Training and evaluation pipeline for HeartPredict AI.

Converts the original Google Colab notebook (`Heart_Disease_Prediction.ipynb`)
into a reproducible local Python script that trains the Logistic Regression
classifier, saves model artifacts in `models/`, and generates EDA/evaluation
charts in `outputs/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heart_simple.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_PATH = MODELS_DIR / "logistic_regression.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

FEATURE_COLUMNS = ["age", "sex", "trestbps", "chol", "thalach"]
TARGET_COLUMN = "target"


def _save_plots(df: pd.DataFrame, cm: Any) -> None:
    """Generate and save EDA and evaluation charts matching the notebook."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Heart Disease Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.countplot(
        data=df,
        x=TARGET_COLUMN,
        hue=TARGET_COLUMN,
        palette=["#0d9488", "#dc2626"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Heart Disease Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Count")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Absent (0)", "Present (1)"])
    ax.margins(y=0.14)
    for container in ax.containers:
        ax.bar_label(container, padding=4)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "heart_disease_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Age Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.histplot(data=df, x="age", kde=True, color="#0891b2", ax=ax)
    ax.set_title("Age Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "age_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Cholesterol vs Heart Disease
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="chol",
        hue=TARGET_COLUMN,
        palette=["#0d9488", "#dc2626"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Cholesterol vs Heart Disease", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Serum Cholesterol (mg/dL)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Absent (0)", "Present (1)"])
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cholesterol_vs_heart_disease.png", dpi=150)
    plt.close(fig)

    # 4. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_and_save(verbose: bool = True) -> dict[str, Any]:
    """Load data, train Logistic Regression model, and persist artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(DATA_PATH)
    initial_rows = int(len(df_raw))
    missing_values = {col: int(cnt) for col, cnt in df_raw.isnull().sum().items()}

    df = df_raw.dropna().drop_duplicates().reset_index(drop=True)
    cleaned_rows = int(len(df))
    duplicates_removed = initial_rows - cleaned_rows

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred))
    recall = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)

    _save_plots(df, cm)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    metrics_payload: dict[str, Any] = {
        "model_name": "Logistic Regression",
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "dataset": {
            "initial_rows": initial_rows,
            "cleaned_rows": cleaned_rows,
            "duplicates_removed": duplicates_removed,
            "missing_values": missing_values,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "class_counts": {
                "negative_0": int((y == 0).sum()),
                "positive_1": int((y == 1).sum()),
            },
        },
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "coefficients": {
            feature: float(coef)
            for feature, coef in zip(FEATURE_COLUMNS, model.coef_[0])
        },
        "intercept": float(model.intercept_[0]),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if verbose:
        print(f"Dataset loaded: {DATA_PATH}")
        print(f"Dataset Shape (raw -> cleaned): {df_raw.shape} -> {df.shape}")
        print(f"Train / Test split: {len(X_train)} / {len(X_test)}")
        print("\nModel trained successfully!")
        print(f"Accuracy : {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall   : {recall * 100:.2f}%")
        print(f"F1 Score : {f1 * 100:.2f}%")
        print("\nClassification Report:")
        print(report_text)
        print(f"Saved model   -> {MODEL_PATH}")
        print(f"Saved scaler  -> {SCALER_PATH}")
        print(f"Saved metrics -> {METRICS_PATH}")
        print(f"Saved plots   -> {OUTPUTS_DIR}")

    return metrics_payload


if __name__ == "__main__":
    train_and_save(verbose=True)
