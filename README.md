<div align="center">

<img src="assets/repository-banner.svg" alt="StockSense AI — Retail Stockout Risk Analytics" width="100%">

# StockSense AI
### Retail Stockout Risk Prediction & Inventory Analytics

**Turn retail product and outlet data into explainable, actionable risk insights.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-7B61FF)](https://shap.readthedocs.io/)
[![Status](https://img.shields.io/badge/Project-Academic%20%2F%20Portfolio-790D16)](#)

</div>

---

## Overview

**StockSense AI** is a Flask-based retail analytics application built around the BigMart dataset. It uses a Random Forest classifier to estimate whether a product–outlet combination belongs to a higher stockout-risk group. The application combines a prediction form with item-level explanations, sales analytics, reports, and reorder-planning support.

The interface includes:

- **Risk scoring** — enter product and outlet attributes to receive a Low Risk / High Risk estimate and probability.
- **Explainable predictions** — SHAP highlights the strongest factors influencing an individual prediction.
- **Analytics dashboard** — explore product and outlet patterns derived from the retail dataset.
- **Item sales analysis** — inspect product-level sales and outlet comparisons.
- **Reorder support** — view estimated reorder quantities and manage browser-side reorder records.
- **Reports** — review model metrics, sales summaries, and report information.

> **Important data limitation:** The supplied BigMart dataset does not contain an observed stockout/inventory column. This project therefore creates a *proxy risk label* from the sales-to-shelf-visibility ratio: within each outlet type, the top quartile is labelled High Risk. This is a heuristic for an academic ML demonstration—not verified stockout history, and not proof that a product actually ran out of stock. Model metrics measure how well the classifier reproduces this engineered label.

## How it works

```mermaid
flowchart TD
    A[BigMart retail dataset] --> B[Data validation and cleaning]
    B --> C[Feature engineering]
    C --> D[Proxy risk-label generation]
    D --> E[Categorical encoding]
    E --> F[Random Forest training]
    F --> G[Evaluation and saved model]
    G --> H[Flask web application]
    H --> I[Risk probability and category]
    H --> J[SHAP explanation]
    H --> K[Dashboard, reports and reorder support]
```

## Tech stack

| Area | Technologies |
|---|---|
| Backend | Python, Flask |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, Random Forest |
| Explainable AI | SHAP |
| Model persistence | Joblib |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Data | BigMart retail dataset (CSV) |

## Repository structure

```text
retail-stockout-prediction/
├── app.py
├── data/
│   ├── bigmart.csv
│   └── _sample_for_testing.csv
├── models/
│   ├── stockout_model.joblib
│   ├── encoders.joblib
│   ├── metrics.json
│   ├── feature_importance.csv
│   └── ... supporting analytics and lookup files
├── scripts/
│   └── make_sample_data.py
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── predict.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── items.html
│   ├── reports.html
│   ├── reorder.html
│   └── profile.html
├── assets/
│   └── repository-banner.svg
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/naigaonkarbhagyashree/retail-stockout-detection.git
cd retail-stockout-detection
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

The repository includes trained model artifacts, so you can try the application without retraining first:

```bash
python app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000/`).

### 5. Retrain the model (optional)

To rebuild the model and generated analytics from the included BigMart CSV:

```bash
python src/train_model.py data/bigmart.csv
```

To test the training pipeline with the included synthetic sample instead:

```bash
python src/train_model.py data/_sample_for_testing.csv
```

The synthetic sample is generated for pipeline testing only. Do not use it to report real-world sales insights or portfolio performance.

## Model and evaluation

The training script uses a **Random Forest Classifier** with 300 trees, maximum depth 10, minimum leaf size 5, balanced class weights, and a reproducible 80/20 stratified train/test split.

The application stores evaluation results in `models/metrics.json`. The report page presents:

- Accuracy
- ROC-AUC
- High-risk precision
- High-risk recall
- Training and test sample counts

These are metrics against the engineered proxy target described above. They should not be interpreted as measured accuracy against real stockout events.

## Data preparation

The preprocessing pipeline:

1. Normalizes inconsistent `Item_Fat_Content` labels.
2. Fills missing item weights using item-level averages, then the overall mean.
3. Fills missing outlet sizes using the mode for the corresponding outlet type.
4. Replaces zero visibility values using item-level averages, then the overall mean.
5. Derives `Outlet_Age` using the dataset's 2013 reference year.

Feature engineering encodes categorical fields and constructs the proxy target from sales divided by shelf visibility.

## Notes and limitations

- This is an academic/portfolio demonstration, not a production inventory-control system.
- No live inventory feed, on-shelf sensor data, or confirmed stockout labels are included.
- Reorder quantities are estimates derived from historical sales and assumptions in the application; review them before making purchasing decisions.
- The bundled Joblib model was saved with the dependency versions listed in `requirements.txt`. If you change scikit-learn versions, retrain the model rather than assuming the serialized artifact is compatible.
- The source archive contained local IDE and virtual-environment files. Those have intentionally been excluded from this GitHub-ready package.

## Future improvements

- Train and validate against real inventory and stockout-event records.
- Add time-based sales and replenishment features.
- Compare additional models and calibrate predicted probabilities.
- Connect the application to a live inventory database.
- Add user authentication and server-side order persistence.
- Add automated tests and a deployment workflow.

## Acknowledgements

Built as an academic machine-learning and web-application project using the BigMart retail dataset and open-source Python tools.

---

<div align="center">

**If this project was useful, consider giving the repository a ⭐**

Made with Python · Flask · Machine Learning · Explainable AI

</div>
