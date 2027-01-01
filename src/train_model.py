"""
train_model.py
----------------
Trains a RandomForest classifier to predict Stockout_Risk and saves:
  - models/stockout_model.joblib      (trained model)
  - models/encoders.joblib            (fitted LabelEncoders, needed at inference)
  - models/feature_importance.csv     (for the report / app dashboard)
  - models/metrics.json               (accuracy, ROC-AUC, etc. for the dashboard)
  - models/fat_content_by_type.json   (most common fat content per item category,
                                        used by the app to auto-fill the form)
  - models/visibility_by_type.json    (avg shelf visibility per item category,
                                        used by the app to auto-fill the form)
  - models/subtypes_by_type.json      (which subcategories exist per category,
                                        drives the dependent subcategory dropdown)
  - models/fat_content_by_subtype.json    (fat content default per subcategory)
  - models/visibility_by_subtype.json     (visibility default per subcategory)
  - models/analytics.json             (dataset-level stats for the Data Analytics page)

Usage:
    python src/train_model.py data/bigmart.csv
"""

import sys
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix
)

# PROJECT_ROOT is the folder that contains src/, data/, models/, etc.
# Resolving paths against this (instead of the current working directory)
# means this script works whether you run it from the project root,
# from inside src/, or via PyCharm's "Run" button.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocessing import load_raw_data, clean_data
from feature_engineering import build_dataset, FEATURE_COLUMNS, create_stockout_target


def _resolve(path: str) -> str:
    """Return path unchanged if it already exists; otherwise try it
    relative to the project root."""
    if os.path.exists(path):
        return path
    candidate = os.path.join(PROJECT_ROOT, path)
    if os.path.exists(candidate):
        return candidate
    return path  # let the caller raise a clear FileNotFoundError


def train(data_path: str, model_dir: str = "models"):
    data_path = _resolve(data_path)
    if not os.path.isabs(model_dir):
        model_dir = os.path.join(PROJECT_ROOT, model_dir)
    os.makedirs(model_dir, exist_ok=True)

    print(f"Loading data from {data_path} ...")
    raw = load_raw_data(data_path)
    cleaned = clean_data(raw)

    X, y, encoders = build_dataset(cleaned, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training on {len(X_train)} rows, testing on {len(X_test)} rows...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Low Risk", "High Risk"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    importances = importances.sort_values(ascending=False)
    print("\n=== Feature Importances ===")
    print(importances)

    joblib.dump(model, os.path.join(model_dir, "stockout_model.joblib"))
    joblib.dump(encoders, os.path.join(model_dir, "encoders.joblib"))
    importances.to_csv(os.path.join(model_dir, "feature_importance.csv"), header=["importance"])

    report = classification_report(
        y_test, y_pred, target_names=["Low Risk", "High Risk"], output_dict=True
    )
    metrics = {
        "n_rows_total": int(len(cleaned)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": round(report["accuracy"], 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "high_risk_precision": round(report["High Risk"]["precision"], 4),
        "high_risk_recall": round(report["High Risk"]["recall"], 4),
        "high_risk_count_test": int(sum(y_test)),
        "low_risk_count_test": int(len(y_test) - sum(y_test)),
    }
    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Most common Item_Fat_Content per Item_Type, learned from the real
    # (cleaned) data — used by the app to auto-select a sensible fat
    # classification when the user picks a category, instead of guessing.
    fat_by_type = (
        cleaned.groupby("Item_Type")["Item_Fat_Content"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Regular")
        .to_dict()
    )
    with open(os.path.join(model_dir, "fat_content_by_type.json"), "w") as f:
        json.dump(fat_by_type, f, indent=2)

    # Average Item_Visibility per Item_Type, learned from the real (cleaned)
    # data — used by the app to set a sensible default shelf-visibility
    # value when the user picks a category.
    visibility_by_type = (
        cleaned.groupby("Item_Type")["Item_Visibility"]
        .mean()
        .round(4)
        .to_dict()
    )
    with open(os.path.join(model_dir, "visibility_by_type.json"), "w") as f:
        json.dump(visibility_by_type, f, indent=2)

    # Subcategory support: which Item_Sub_Type values exist for each
    # Item_Type (drives the dependent dropdown in the form), plus
    # subtype-level fat content / visibility defaults, which are more
    # specific than the type-level ones above.
    subtypes_by_type = (
        cleaned.groupby("Item_Type")["Item_Sub_Type"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    with open(os.path.join(model_dir, "subtypes_by_type.json"), "w") as f:
        json.dump(subtypes_by_type, f, indent=2)

    fat_by_subtype = (
        cleaned.groupby("Item_Sub_Type")["Item_Fat_Content"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Regular")
        .to_dict()
    )
    with open(os.path.join(model_dir, "fat_content_by_subtype.json"), "w") as f:
        json.dump(fat_by_subtype, f, indent=2)

    visibility_by_subtype = (
        cleaned.groupby("Item_Sub_Type")["Item_Visibility"].mean().round(4).to_dict()
    )
    with open(os.path.join(model_dir, "visibility_by_subtype.json"), "w") as f:
        json.dump(visibility_by_subtype, f, indent=2)

    # Dataset-level analytics (not model output) — for the Data Analytics
    # dashboard page. All computed directly from the real cleaned data.
    item_type_counts = cleaned["Item_Type"].value_counts().to_dict()
    avg_sales_by_outlet_type = (
        cleaned.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().round(2).to_dict()
    )
    avg_sales_by_location = (
        cleaned.groupby("Outlet_Location_Type")["Item_Outlet_Sales"].mean().round(2).to_dict()
    )
    avg_mrp_by_type = (
        cleaned.groupby("Item_Type")["Item_MRP"].mean().round(2).to_dict()
    )
    outlet_size_counts = cleaned["Outlet_Size"].value_counts().to_dict()
    fat_content_counts = cleaned["Item_Fat_Content"].value_counts().to_dict()
    high_risk_rate_by_outlet_type = (
        create_stockout_target(cleaned)
        .groupby("Outlet_Type")["Stockout_Risk"].mean().round(4).to_dict()
    )

    analytics = {
        "n_rows_total": int(len(cleaned)),
        "avg_item_mrp": round(float(cleaned["Item_MRP"].mean()), 2),
        "avg_item_weight": round(float(cleaned["Item_Weight"].mean()), 2),
        "avg_item_outlet_sales": round(float(cleaned["Item_Outlet_Sales"].mean()), 2),
        "item_type_counts": item_type_counts,
        "avg_sales_by_outlet_type": avg_sales_by_outlet_type,
        "avg_sales_by_location": avg_sales_by_location,
        "avg_mrp_by_type": avg_mrp_by_type,
        "outlet_size_counts": outlet_size_counts,
        "fat_content_counts": fat_content_counts,
        "high_risk_rate_by_outlet_type": high_risk_rate_by_outlet_type,
    }
    with open(os.path.join(model_dir, "analytics.json"), "w") as f:
        json.dump(analytics, f, indent=2)

    print(f"\nSaved model + encoders to {model_dir}/")
    return model, encoders


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/bigmart.csv"
    train(data_path)
