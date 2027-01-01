import os
import sys
import json
import math
import pandas as pd
from datetime import date
from flask import Flask, render_template, request, jsonify, Response

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(APP_DIR, "src"))
from predict import predict_single

app = Flask(__name__)

MODEL_PATH = os.path.join(APP_DIR, "models", "stockout_model.joblib")
IMPORTANCE_PATH = os.path.join(APP_DIR, "models", "feature_importance.csv")
METRICS_PATH = os.path.join(APP_DIR, "models", "metrics.json")
FAT_BY_TYPE_PATH = os.path.join(APP_DIR, "models", "fat_content_by_type.json")
VISIBILITY_BY_TYPE_PATH = os.path.join(APP_DIR, "models", "visibility_by_type.json")
ANALYTICS_PATH = os.path.join(APP_DIR, "models", "analytics.json")
SUBTYPES_BY_TYPE_PATH = os.path.join(APP_DIR, "models", "subtypes_by_type.json")
FAT_BY_SUBTYPE_PATH = os.path.join(APP_DIR, "models", "fat_content_by_subtype.json")
VISIBILITY_BY_SUBTYPE_PATH = os.path.join(APP_DIR, "models", "visibility_by_subtype.json")

ITEM_TYPES = [
    "Fruits and Vegetables", "Snack Foods", "Household", "Frozen Foods",
    "Dairy", "Canned", "Baking Goods", "Health and Hygiene", "Soft Drinks",
    "Meat", "Breads", "Hard Drinks", "Others", "Starchy Foods", "Breakfast",
    "Seafood",
]
OUTLET_SIZES = ["Small", "Medium", "High"]
OUTLET_LOCATIONS = ["Tier 1", "Tier 2", "Tier 3"]

# Real BigMart Outlet_Identifier -> Outlet_Type mapping (well-known dataset schema).
OUTLET_ID_TO_TYPE = {
    "OUT010": "Grocery Store",
    "OUT013": "Supermarket Type1",
    "OUT017": "Supermarket Type1",
    "OUT018": "Supermarket Type2",
    "OUT019": "Grocery Store",
    "OUT027": "Supermarket Type3",
    "OUT035": "Supermarket Type1",
    "OUT045": "Supermarket Type1",
    "OUT046": "Supermarket Type1",
    "OUT049": "Supermarket Type1",
}
OUTLET_IDS = [{"id": k, "type": v} for k, v in OUTLET_ID_TO_TYPE.items()]


def _row_count():
    for name in ("bigmart.csv", "_sample_for_testing.csv"):
        p = os.path.join(APP_DIR, "data", name)
        if os.path.exists(p):
            try:
                return sum(1 for _ in open(p, encoding="utf-8")) - 1
            except OSError:
                return None
    return None


def _top_features(n=3):
    if not os.path.exists(IMPORTANCE_PATH):
        return []
    df = pd.read_csv(IMPORTANCE_PATH)
    df.columns = ["feature", "importance"]
    df = df.sort_values("importance", ascending=False).head(n)
    total = df["importance"].sum() or 1
    return [
        {"feature": row.feature, "pct": round(row.importance / total * 100, 1)}
        for row in df.itertuples()
    ]


def _fat_by_type():
    if not os.path.exists(FAT_BY_TYPE_PATH):
        return {}
    with open(FAT_BY_TYPE_PATH) as f:
        return json.load(f)


def _visibility_by_type():
    if not os.path.exists(VISIBILITY_BY_TYPE_PATH):
        return {}
    with open(VISIBILITY_BY_TYPE_PATH) as f:
        return json.load(f)


def _load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Sales insights + reorder suggestions (computed from data/bigmart.csv)
# ---------------------------------------------------------------------------
_SALES_CACHE = {}


def _sales_df():
    if "df" not in _SALES_CACHE:
        p = os.path.join(APP_DIR, "data", "bigmart.csv")
        if not os.path.exists(p):
            _SALES_CACHE["df"] = None
        else:
            df = pd.read_csv(p)
            # BigMart sales are in currency; dividing by MRP gives an
            # estimate of units sold.
            df["units"] = df["Item_Outlet_Sales"] / df["Item_MRP"]
            _SALES_CACHE["df"] = df
    return _SALES_CACHE["df"]


def _rank_block(df, key, parent=None, min_listings=1, n=5):
    g = df.groupby(key).agg(
        sales=("Item_Outlet_Sales", "sum"),
        units=("units", "sum"),
        listings=("Item_Outlet_Sales", "size"),
    )
    if parent:
        g["parent"] = df.groupby(key)[parent].agg(lambda s: s.mode().iloc[0])
    g = g[g["listings"] >= min_listings].sort_values("sales", ascending=False)

    def rows(frame):
        out = []
        for name, r in frame.iterrows():
            out.append({
                "name": str(name),
                "parent": r["parent"] if parent else "",
                "sales": round(float(r["sales"]), 0),
                "units": int(round(r["units"])),
                "listings": int(r["listings"]),
            })
        return out

    return {"top": rows(g.head(n)), "bottom": rows(g.tail(n).iloc[::-1])}


def _sales_insights():
    df = _sales_df()
    if df is None:
        return None
    return {
        "category": _rank_block(df, "Item_Type"),
        "subcategory": _rank_block(df, "Item_Sub_Type", parent="Item_Type"),
        # Single-listing items would dominate the bottom of an item-level
        # ranking just for being listed once, so require 3+ listings.
        "item": _rank_block(df, "Item_Identifier", parent="Item_Type", min_listings=3),
    }


# ---------------------------------------------------------------------------
# Number formatting (Indian digit grouping: 12,34,567)
# ---------------------------------------------------------------------------
def _num(value):
    n = int(round(float(value)))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-" if n < 0 else "") + s


app.jinja_env.filters["num"] = _num
app.jinja_env.filters["inr"] = lambda v: "₹" + _num(v)


# ---------------------------------------------------------------------------
# Per-item sales analysis
# ---------------------------------------------------------------------------
def _mode(series):
    return series.mode().iloc[0]


def _items_index():
    """One row per item (best seller first). Cached."""
    if "items" in _SALES_CACHE:
        return _SALES_CACHE["items"]
    df = _sales_df()
    if df is None:
        return None
    g = df.groupby("Item_Identifier").agg(
        category=("Item_Type", _mode),
        subcategory=("Item_Sub_Type", _mode),
        outlets=("Outlet_Identifier", "nunique"),
        sales=("Item_Outlet_Sales", "sum"),
        units=("units", "sum"),
        mrp=("Item_MRP", "mean"),
    ).sort_values("sales", ascending=False)
    g["rank"] = range(1, len(g) + 1)
    _SALES_CACHE["items"] = g
    return g


def _item_analysis(item_id):
    idx = _items_index()
    df = _sales_df()
    if idx is None or item_id not in idx.index:
        return None
    me = idx.loc[item_id]
    rows = df[df["Item_Identifier"] == item_id]

    in_cat = idx[idx["category"] == me["category"]]
    cat_avg = float(in_cat["sales"].mean())
    cat_rank = int((in_cat["sales"] > me["sales"]).sum()) + 1

    by_outlet = (
        rows.groupby(["Outlet_Identifier", "Outlet_Type"])
        .agg(sales=("Item_Outlet_Sales", "sum"), units=("units", "sum"), mrp=("Item_MRP", "mean"))
        .reset_index()
        .sort_values("sales", ascending=False)
    )
    return {
        "id": item_id,
        "category": me["category"],
        "subcategory": me["subcategory"],
        "total_sales": round(float(me["sales"]), 2),
        "total_units": round(float(me["units"]), 1),
        "avg_mrp": round(float(me["mrp"]), 2),
        "n_outlets": int(me["outlets"]),
        "rank": int(me["rank"]),
        "n_items": int(len(idx)),
        "cat_rank": cat_rank,
        "n_cat_items": int(len(in_cat)),
        "cat_avg_sales": round(cat_avg, 2),
        "vs_category": round(float(me["sales"]) / cat_avg, 2) if cat_avg else None,
        "outlets": [
            {
                "outlet": r["Outlet_Identifier"], "type": r["Outlet_Type"],
                "sales": round(float(r["sales"]), 2),
                "units": round(float(r["units"]), 1),
                "mrp": round(float(r["mrp"]), 2),
            }
            for _, r in by_outlet.iterrows()
        ],
    }


# ---------------------------------------------------------------------------
# Reports page data
# ---------------------------------------------------------------------------
def _report_data():
    df = _sales_df()
    out = {"generated": date.today().strftime("%d %B %Y"), "sales": None, "model": None}

    if df is not None:
        total = float(df["Item_Outlet_Sales"].sum())
        out["sales"] = {
            "total": total,
            "units": float(df["units"].sum()),
            "listings": int(len(df)),
            "items": int(df["Item_Identifier"].nunique()),
            "outlets": int(df["Outlet_Identifier"].nunique()),
            "by_type": [
                {"name": n, "outlets": int(r["outlets"]), "sales": float(r["sales"]),
                 "share": round(float(r["sales"]) / total * 100, 1),
                 "avg": float(r["avg"])}
                for n, r in df.groupby("Outlet_Type").agg(
                    outlets=("Outlet_Identifier", "nunique"),
                    sales=("Item_Outlet_Sales", "sum"),
                    avg=("Item_Outlet_Sales", "mean"),
                ).sort_values("sales", ascending=False).iterrows()
            ],
            "by_outlet": [
                {"name": n, "type": r["type"], "sales": float(r["sales"]),
                 "units": float(r["units"]), "share": round(float(r["sales"]) / total * 100, 1)}
                for n, r in df.groupby("Outlet_Identifier").agg(
                    type=("Outlet_Type", _mode),
                    sales=("Item_Outlet_Sales", "sum"),
                    units=("units", "sum"),
                ).sort_values("sales", ascending=False).iterrows()
            ],
            "categories": _sales_insights()["category"],
        }

    metrics = _load_json(METRICS_PATH) if os.path.exists(METRICS_PATH) else None
    if metrics:
        top = []
        if os.path.exists(IMPORTANCE_PATH):
            imp = pd.read_csv(IMPORTANCE_PATH)
            imp.columns = ["feature", "importance"]
            imp = imp.sort_values("importance", ascending=False)
            tot = float(imp["importance"].sum()) or 1.0
            top = [{"feature": r["feature"], "pct": round(float(r["importance"]) / tot * 100, 1)}
                   for _, r in imp.head(5).iterrows()]
            out_features = int(len(imp))
        else:
            out_features = None
        out["model"] = {
            "metrics": metrics,
            "top_features": top,
            "n_features": out_features,
        }
    return out


def reorder_suggestion(sub_type, outlet_id, outlet_type):
    """Suggest a reorder quantity: ~1.5 months of the units this subcategory
    sells at this outlet (falls back to the outlet type, then all outlets).
    Assumes the sales column covers one year. It's an estimate - the UI lets
    the user edit it."""
    df = _sales_df()
    if df is None:
        return None
    sub = df[df["Item_Sub_Type"] == sub_type]
    scopes = [
        (sub[sub["Outlet_Identifier"] == outlet_id], "this outlet"),
        (sub[sub["Outlet_Type"] == outlet_type], "this outlet type"),
        (sub, "all outlets"),
    ]
    for frame, basis in scopes:
        if len(frame):
            n_outlets = frame["Outlet_Identifier"].nunique()
            monthly = frame["units"].sum() / 12 / n_outlets
            return {
                "monthly_units": round(float(monthly), 1),
                "suggested_qty": max(1, int(math.ceil(monthly * 1.5))),
                "basis": basis,
            }
    return None


@app.context_processor
def inject_reorder_data():
    # Available on every page so the Reorder button works everywhere.
    return {"reorder_data": {"subtypes": _load_json(SUBTYPES_BY_TYPE_PATH), "outlets": OUTLET_IDS}}


@app.route("/reorder-suggestion")
def reorder_suggestion_route():
    sub_type = request.args.get("sub_type", "")
    outlet_id = request.args.get("outlet_id", "")
    outlet_type = OUTLET_ID_TO_TYPE.get(outlet_id)
    return jsonify(reorder_suggestion(sub_type, outlet_id, outlet_type) or {})


@app.route("/")
def index():
    model_ready = os.path.exists(MODEL_PATH)
    return render_template(
        "index.html",
        model_ready=model_ready,
        active_page="scoring",
        row_count=_row_count(),
        item_types=ITEM_TYPES,
        outlet_sizes=OUTLET_SIZES,
        outlet_locations=OUTLET_LOCATIONS,
        outlet_ids=OUTLET_IDS,
        top_features=_top_features(),
        fat_by_type=_fat_by_type(),
        visibility_by_type=_visibility_by_type(),
        subtypes_by_type=_load_json(SUBTYPES_BY_TYPE_PATH),
        fat_by_subtype=_load_json(FAT_BY_SUBTYPE_PATH),
        visibility_by_subtype=_load_json(VISIBILITY_BY_SUBTYPE_PATH),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not trained yet. Run: python src/train_model.py data/bigmart.csv"}), 400

    try:
        item = {
            "Item_Weight": float(request.form["item_weight"]),
            "Item_Fat_Content": request.form["item_fat_content"],
            "Item_Visibility": float(request.form["item_visibility"]),
            "Item_Type": request.form["item_type"],
            "Item_Sub_Type": request.form["item_sub_type"],
            "Item_MRP": float(request.form["item_mrp"]),
            "Outlet_Identifier": request.form["outlet_id"],
            "Outlet_Size": request.form["outlet_size"],
            "Outlet_Location_Type": request.form["outlet_location"],
            "Outlet_Type": request.form["outlet_type"],
            "Outlet_Establishment_Year": int(request.form["outlet_year"]),
        }
        result = predict_single(item, skip_labels=("Fat content",))
        result["reorder"] = reorder_suggestion(
            item["Item_Sub_Type"], item["Outlet_Identifier"], item["Outlet_Type"]
        )
        return jsonify(result)
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400
    except Exception as e:
        # Catch-all so a bug never surfaces as Flask's HTML error page
        # (which breaks the frontend's JSON parsing). Full traceback still
        # prints to the terminal running `python app.py` for debugging.
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server error: {type(e).__name__}: {e}"}), 500


@app.route("/dashboard")
def dashboard():
    model_ready = os.path.exists(MODEL_PATH)
    if not os.path.exists(IMPORTANCE_PATH):
        return render_template("dashboard.html", ready=False, model_ready=model_ready, active_page="dashboard")

    importance_df = pd.read_csv(IMPORTANCE_PATH)
    importance_df.columns = ["feature", "importance"]
    importance_df = importance_df.sort_values("importance", ascending=False)

    features = importance_df["feature"].tolist()
    importances = [round(v, 4) for v in importance_df["importance"].tolist()]
    max_importance = importances[0] if importances else 1
    total_importance = sum(importances) or 1

    # Purple -> pink family, matching the app theme. Ordered so the biggest
    # slices get the strongest, most distinct shades.
    DONUT_COLORS = [
        "#790D16", "#a3262f", "#c0434c", "#5a0a10", "#d9707a",
        "#8f3a40", "#e8a0a6", "#b86a70", "#3d070b", "#f0c4c8", "#f7dcde",
    ]

    pairs = []
    cum_pct = 0.0
    gradient_stops = []
    for i, (f, v) in enumerate(zip(features, importances)):
        pie_pct = round(v * 100 / total_importance, 1)
        color = DONUT_COLORS[i % len(DONUT_COLORS)]
        pairs.append({
            "feature": f, "value": v,
            "pct": round(v * 100 / max_importance, 1),
            "pie_pct": pie_pct, "color": color,
        })
        gradient_stops.append(f"{color} {cum_pct:.2f}% {cum_pct + pie_pct:.2f}%")
        cum_pct += pie_pct
    donut_gradient = "conic-gradient(" + ", ".join(gradient_stops) + ")"

    metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    return render_template(
        "dashboard.html",
        ready=True,
        model_ready=model_ready,
        active_page="dashboard",
        pairs=pairs,
        donut_gradient=donut_gradient,
        metrics=metrics,
        row_count=_row_count(),
        sales_insights=_sales_insights(),
    )


@app.route("/items")
def items_page():
    return render_template(
        "items.html",
        model_ready=os.path.exists(MODEL_PATH),
        active_page="items",
        row_count=_row_count(),
    )


@app.route("/api/items")
def api_items():
    idx = _items_index()
    if idx is None:
        return jsonify([])
    return jsonify([
        {"id": i, "category": r["category"], "subcategory": r["subcategory"], "sales": round(float(r["sales"]), 0)}
        for i, r in idx.iterrows()
    ])


@app.route("/api/item/<item_id>")
def api_item(item_id):
    data = _item_analysis(item_id)
    if data is None:
        return jsonify({"error": "Item not found"}), 404
    return jsonify(data)


@app.route("/reports")
def reports_page():
    return render_template(
        "reports.html",
        model_ready=os.path.exists(MODEL_PATH),
        active_page="reports",
        row_count=_row_count(),
        report=_report_data(),
    )


@app.route("/reorder")
def reorder_page():
    return render_template(
        "reorder.html",
        model_ready=os.path.exists(MODEL_PATH),
        active_page="reorder",
        row_count=_row_count(),
    )


@app.route("/profile")
def profile():
    model_ready = os.path.exists(MODEL_PATH)
    return render_template(
        "profile.html",
        model_ready=model_ready,
        active_page="profile",
        row_count=_row_count(),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)