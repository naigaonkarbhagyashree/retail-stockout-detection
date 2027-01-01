"""
predict.py
-----------
Loads the trained model + encoders and exposes a predict_single() function
that the Flask app calls with form input.

Also computes a per-item SHAP explanation: which factors pushed THIS item's
risk score up or down, as opposed to the dashboard's global feature
importance (which only says what matters on average across all items).
"""

import os
import joblib
import pandas as pd
import shap

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_model = None
_encoders = None
_explainer = None

# Human-readable labels for the explanation panel.
FEATURE_LABELS = {
    "Item_Weight": "Item weight",
    "Item_Fat_Content": "Fat content",
    "Item_Visibility": "Shelf visibility",
    "Item_Type": "Item category",
    "Item_Sub_Type": "Item subcategory",
    "Item_MRP": "Price (MRP)",
    "Outlet_Identifier": "Outlet",
    "Outlet_Size": "Outlet size",
    "Outlet_Location_Type": "Outlet location tier",
    "Outlet_Type": "Outlet type",
    "Outlet_Age": "Outlet age",
}


def _load():
    global _model, _encoders, _explainer
    if _model is None:
        _model = joblib.load(os.path.join(MODEL_DIR, "stockout_model.joblib"))
        _encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.joblib"))
        _explainer = shap.TreeExplainer(_model)
    return _model, _encoders, _explainer


def _readable_value(item: dict, feature: str):
    """Show the value the user actually entered, not its encoded number."""
    if feature == "Outlet_Age":
        return f"{2013 - int(item['Outlet_Establishment_Year'])} yrs"
    return item.get(feature, "?")


def predict_proba_batch(df: pd.DataFrame):
    """High-risk probability for every row of an already-cleaned dataframe
    (must contain Outlet_Age). No SHAP, so it is fast enough for 10k rows."""
    from feature_engineering import encode_features, FEATURE_COLUMNS

    model, encoders, _ = _load()
    encoded, _ = encode_features(df, encoders=encoders, fit=False)
    return model.predict_proba(encoded[FEATURE_COLUMNS])[:, 1]


def predict_single(item: dict, skip_labels=()) -> dict:
    """
    item keys expected:
      Item_Weight, Item_Fat_Content, Item_Visibility, Item_Type, Item_Sub_Type,
      Item_MRP, Outlet_Identifier, Outlet_Size, Outlet_Location_Type,
      Outlet_Type, Outlet_Establishment_Year
    """
    from feature_engineering import encode_features, FEATURE_COLUMNS

    model, encoders, explainer = _load()

    row = pd.DataFrame([item])
    row["Outlet_Age"] = 2013 - int(row["Outlet_Establishment_Year"].iloc[0])
    row_encoded, _ = encode_features(row, encoders=encoders, fit=False)

    X = row_encoded[FEATURE_COLUMNS]
    proba = model.predict_proba(X)[0][1]
    pred = int(proba >= 0.5)

    # --- per-item SHAP explanation (class index 1 = High Risk) ---
    shap_result = explainer(X)
    contributions = shap_result.values[0, :, 1]  # one value per feature, this row
    base_value = float(shap_result.base_values[0][1])

    explanation = []
    for feature, contrib in zip(FEATURE_COLUMNS, contributions):
        explanation.append({
            "feature": FEATURE_LABELS.get(feature, feature),
            "value": _readable_value(item, feature),
            "impact": round(float(contrib), 4),
            "direction": "increases" if contrib > 0 else "decreases",
        })
    # Drop factors that make no sense for this item (e.g. fat content of a
    # detergent) so they never show up as a "driver".
    explanation = [e for e in explanation if e["feature"] not in skip_labels]
    explanation.sort(key=lambda e: abs(e["impact"]), reverse=True)

    return {
        "stockout_risk": pred,
        "risk_label": "High Risk" if pred == 1 else "Low Risk",
        "probability": round(float(proba), 4),
        "explanation": explanation[:5],
        "baseline_probability": round(base_value, 4),
    }
