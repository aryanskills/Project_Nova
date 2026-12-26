"""
Training Script for Project Nova
================================

Loads the Grab partner dataset, fits DataProcessor on the training split only
(preventing data leakage), trains class-balanced credit scoring models,
evaluates on the held-out test set, and saves models + metadata.

Team: Professional Winners
Members: Aryan Singh, Arnavv Agnihotri
College: Birla Institute of Technology, Mesra
"""

import json
import os
import sys
from datetime import datetime, timezone

# Add src directory to sys.path for module resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data.data_processor import DataProcessor


def load_splits():
    """Load pre-split train/test CSVs if available, else create stratified 80/20 split."""
    train_path = "data/Project_Nova_GrabHack2025/data/processed/train_data.csv"
    test_path = "data/Project_Nova_GrabHack2025/data/processed/test_data.csv"
    raw_path = "data/raw/simulated_grab_partners.csv"

    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"Loaded train split {train_df.shape} and test split {test_df.shape}")
        return train_df, test_df

    df = pd.read_csv(raw_path)
    target_col = "credit_default" if "credit_default" in df.columns else "defaulted"
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[target_col]
    )
    print(f"Created stratified 80/20 split: train={train_df.shape}, test={test_df.shape}")
    return train_df, test_df


def evaluate_model(model, X_test, y_test):
    """Compute classification metrics on held-out test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def main():
    model_dir = "models/trained_models"
    os.makedirs(model_dir, exist_ok=True)

    train_df, test_df = load_splits()

    # Fit DataProcessor strictly on training data to avoid leakage
    processor = DataProcessor()
    X_train, y_train, _ = processor.process_data_pipeline(train_df, fit=True)
    X_test, y_test, _ = processor.process_data_pipeline(test_df, fit=False)

    feature_names = X_train.columns.tolist()
    print(f"Features ({len(feature_names)}): {feature_names}")

    processor_save_path = os.path.join(model_dir, "data_processor.pkl")
    joblib.dump(processor, processor_save_path)
    print(f"DataProcessor saved to {processor_save_path}")

    # Class-balanced models to address default rate imbalance
    model_list = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]

    metrics_summary = {}
    for name, model in model_list:
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        metrics_summary[name] = metrics
        print(
            f"{name} Test Metrics -> "
            f"accuracy={metrics['accuracy']:.4f}, precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}, "
            f"roc_auc={metrics['roc_auc']:.4f}, pr_auc={metrics['pr_auc']:.4f}"
        )

        model_save_path = os.path.join(model_dir, f"{name}_model.pkl")
        joblib.dump(model, model_save_path)
        print(f"{name} model saved to {model_save_path}")

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": feature_names,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "metrics": metrics_summary,
    }
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nModel metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
