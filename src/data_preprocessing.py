"""
data_preprocessing.py
----------------------
Loads the raw BigMart dataset and cleans it:
- fixes inconsistent category labels (e.g. Item_Fat_Content typos)
- imputes missing Item_Weight and Outlet_Size
- fixes zero Item_Visibility values (BigMart's known data quirk)
- derives Outlet_Age from Outlet_Establishment_Year
"""

import pandas as pd
import numpy as np


REQUIRED_COLUMNS = [
    "Item_Identifier", "Item_Weight", "Item_Fat_Content", "Item_Visibility",
    "Item_Type", "Item_MRP", "Outlet_Identifier",
    "Outlet_Establishment_Year", "Outlet_Size", "Outlet_Location_Type",
    "Outlet_Type", "Item_Outlet_Sales",
]


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}. "
            f"Found columns: {list(df.columns)}. "
            "If your Kaggle export uses different column names, rename them "
            "to match REQUIRED_COLUMNS in src/data_preprocessing.py."
        )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Item_Fat_Content has inconsistent labels in the raw BigMart data ---
    fat_content_map = {
        "low fat": "Low Fat", "LF": "Low Fat", "Low Fat": "Low Fat",
        "reg": "Regular", "Regular": "Regular",
    }
    df["Item_Fat_Content"] = (
        df["Item_Fat_Content"].astype(str).str.strip().map(fat_content_map)
        .fillna(df["Item_Fat_Content"])
    )
    # Note: this dataset doesn't label Household/Health & Hygiene items as
    # "Non-Edible" — it tags them Low Fat/Regular like everything else,
    # which is itself a data quirk. The app's form hides the Fat Content
    # question entirely for these non-food categories (since the question
    # doesn't make sense for them), so this field's real value for them
    # barely matters — but we keep it accurate to the real data rather
    # than inventing a label that was never actually observed.

    # --- Item_Weight: impute by mean weight per Item_Identifier, then overall mean ---
    item_avg_weight = df.groupby("Item_Identifier")["Item_Weight"].transform("mean")
    df["Item_Weight"] = df["Item_Weight"].fillna(item_avg_weight)
    df["Item_Weight"] = df["Item_Weight"].fillna(df["Item_Weight"].mean())

    # --- Outlet_Size: impute using the mode Outlet_Size for that Outlet_Type ---
    mode_by_type = df.groupby("Outlet_Type")["Outlet_Size"].agg(
        lambda s: s.mode().iloc[0] if not s.mode().empty else "Medium"
    )
    df["Outlet_Size"] = df.apply(
        lambda r: mode_by_type[r["Outlet_Type"]] if pd.isna(r["Outlet_Size"]) else r["Outlet_Size"],
        axis=1,
    )

    # --- Item_Visibility: 0 is a data artifact, not a real value. Replace with
    # the mean visibility for that item across other stores. ---
    df["Item_Visibility"] = df["Item_Visibility"].replace(0, np.nan)
    item_avg_vis = df.groupby("Item_Identifier")["Item_Visibility"].transform("mean")
    df["Item_Visibility"] = df["Item_Visibility"].fillna(item_avg_vis)
    df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].mean())

    # --- Derived feature: how long the outlet has existed ---
    current_year = 2013  # dataset's known reference year
    df["Outlet_Age"] = current_year - df["Outlet_Establishment_Year"]

    return df


if __name__ == "__main__":
    import sys
    import os

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = sys.argv[1] if len(sys.argv) > 1 else "data/bigmart.csv"
    if not os.path.exists(path):
        candidate = os.path.join(PROJECT_ROOT, path)
        if os.path.exists(candidate):
            path = candidate

    raw = load_raw_data(path)
    cleaned = clean_data(raw)
    print(cleaned.info())
    print(cleaned.head())
