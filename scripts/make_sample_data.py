"""
OPTIONAL — for testing the pipeline only.

Generates a synthetic file matching the BigMart column schema so you can
run training and try the app before your real Kaggle download is in place.
This is NOT real sales data and should not be used for any actual analysis
or portfolio numbers — swap in data/bigmart.csv (the real dataset) as soon
as you have it.

Usage:
    python scripts/make_sample_data.py
    python src/train_model.py data/_sample_for_testing.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Project root = parent of the "scripts" folder this file lives in.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_PATH = DATA_DIR / "_sample_for_testing.csv"

rng = np.random.default_rng(42)
n = 2000

item_ids = [f"FD{rng.integers(1000,9999)}" for _ in range(n)]
item_types = rng.choice(
    ["Fruits and Vegetables", "Snack Foods", "Household", "Frozen Foods",
     "Dairy", "Canned", "Baking Goods", "Health and Hygiene", "Soft Drinks",
     "Meat", "Breads", "Hard Drinks", "Others", "Starchy Foods", "Breakfast", "Seafood"],
    n
)
SUBTYPE_MAP = {
    "Dairy": ["Milk", "Cheese", "Butter & Ghee", "Yogurt & Curd"],
    "Snack Foods": ["Chips", "Biscuits", "Namkeen"],
    "Household": ["Air Fresheners", "Cleaning Supplies", "Detergents"],
}
item_sub_types = [
    rng.choice(SUBTYPE_MAP[t]) if t in SUBTYPE_MAP else "General"
    for t in item_types
]
fat_content = rng.choice(["Low Fat", "Regular", "low fat", "LF", "reg"], n)
outlet_ids = rng.choice(["OUT010","OUT013","OUT017","OUT018","OUT019","OUT027","OUT035","OUT045","OUT046","OUT049"], n)
outlet_sizes = rng.choice(["Small", "Medium", "High", np.nan], n, p=[0.3,0.4,0.2,0.1])
outlet_locations = rng.choice(["Tier 1", "Tier 2", "Tier 3"], n)
outlet_types = rng.choice(["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"], n, p=[0.15,0.6,0.15,0.1])
outlet_years = rng.choice([1985,1987,1997,1998,1999,2002,2004,2007,2009], n)

item_weight = np.round(rng.normal(12.8, 4.5, n).clip(4, 25), 2)
item_weight[rng.random(n) < 0.05] = np.nan

item_visibility = np.round(rng.exponential(0.06, n).clip(0, 0.3), 4)
item_visibility[rng.random(n) < 0.1] = 0  # known BigMart data quirk

item_mrp = np.round(rng.uniform(30, 270, n), 2)

base_sales = item_mrp * rng.uniform(1.5, 6, n)
outlet_boost = pd.Series(outlet_types).map({
    "Grocery Store": 0.5, "Supermarket Type1": 1.0,
    "Supermarket Type2": 1.3, "Supermarket Type3": 1.6
}).values
item_outlet_sales = np.round(base_sales * outlet_boost * rng.uniform(0.7, 1.3, n), 2)

df = pd.DataFrame({
    "Item_Identifier": item_ids,
    "Item_Weight": item_weight,
    "Item_Fat_Content": fat_content,
    "Item_Visibility": item_visibility,
    "Item_Type": item_types,
    "Item_Sub_Type": item_sub_types,
    "Item_MRP": item_mrp,
    "Outlet_Identifier": outlet_ids,
    "Outlet_Establishment_Year": outlet_years,
    "Outlet_Size": outlet_sizes,
    "Outlet_Location_Type": outlet_locations,
    "Outlet_Type": outlet_types,
    "Item_Outlet_Sales": item_outlet_sales,
})

# Create the data folder if it doesn't exist yet, then save.
DATA_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"Wrote {OUTPUT_PATH} with {len(df)} rows (synthetic — for pipeline testing only)")
