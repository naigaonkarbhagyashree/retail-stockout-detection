"""
feature_engineering.py
------------------------
IMPORTANT ASSUMPTION (read this before trusting the model):

The BigMart dataset has no actual stock/inventory field — it only records
Item_Outlet_Sales for a single historical period. There is no ground-truth
"this item stocked out" label anywhere in the data.

To turn this into a stock-out PREDICTION project, we build a proxy target:

    Sales_to_Visibility_Ratio = Item_Outlet_Sales / (Item_Visibility)

Items with high sales relative to how little shelf space/visibility they
had are treated as "sold through fast relative to what was stocked" —
a reasonable stand-in for stock-out risk, computed per Outlet_Type so we're
comparing items within similar store formats. The top quartile per outlet
type is labeled Stockout_Risk = 1.

This is a heuristic, not a measured outcome. It's useful for demonstrating
a full ML pipeline (and is explainable), but if you present this as a
portfolio project, say plainly that the label is engineered from sales
velocity, not observed stock-outs. If you later get real inventory/stock
data, swap the label-creation function below for the real target and the
rest of the pipeline (features, training, app) keeps working unchanged.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLUMNS = [
    "Item_Fat_Content", "Item_Type", "Item_Sub_Type", "Outlet_Identifier",
    "Outlet_Size", "Outlet_Location_Type", "Outlet_Type",
]

FEATURE_COLUMNS = [
    "Item_Weight", "Item_Fat_Content", "Item_Visibility", "Item_Type",
    "Item_Sub_Type", "Item_MRP", "Outlet_Identifier", "Outlet_Size",
    "Outlet_Location_Type", "Outlet_Type", "Outlet_Age",
]

TARGET_COLUMN = "Stockout_Risk"


def create_stockout_target(df: pd.DataFrame, quantile: float = 0.75) -> pd.DataFrame:
    df = df.copy()
    df["Sales_to_Visibility_Ratio"] = df["Item_Outlet_Sales"] / df["Item_Visibility"]

    thresholds = df.groupby("Outlet_Type")["Sales_to_Visibility_Ratio"].transform(
        lambda s: s.quantile(quantile)
    )
    df[TARGET_COLUMN] = (df["Sales_to_Visibility_Ratio"] >= thresholds).astype(int)
    return df


def encode_features(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """
    Label-encodes categorical columns. Pass `encoders` (dict of fitted
    LabelEncoders) and fit=False at inference time to reuse training encodings.
    Unseen categories at inference fall back to -1.
    """
    df = df.copy()
    encoders = encoders or {}

    for col in CATEGORICAL_COLUMNS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v: le.transform([v])[0] if v in le.classes_ else -1
            )

    return df, encoders


def build_dataset(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """Full feature-engineering pipeline: target creation + encoding + feature selection."""
    df = create_stockout_target(df) if fit else df
    df_encoded, encoders = encode_features(df, encoders=encoders, fit=fit)

    X = df_encoded[FEATURE_COLUMNS]
    y = df_encoded[TARGET_COLUMN] if TARGET_COLUMN in df_encoded.columns else None
    return X, y, encoders
