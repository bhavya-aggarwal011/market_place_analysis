"""
MarketPulse — End-to-End Data Pipeline & Predictive Analytics
================================================================
Flask web app that ties all five pipeline stages together:
  1. Data Collection  -> data/raw/Stock_Market_Dataset.csv
  2. Data Engineering  -> etl/etl_pipeline.py (cleans + engineers features)
  3. EDA               -> /api/eda, /api/correlation
  4. Predictive Model  -> ml/train_model.py (models loaded here) /api/predict
  5. Dashboard/Report  -> templates rendered below + /api/insights

Run locally:   python app/app.py
Deploy:        gunicorn app.app:app   (see Procfile / render.yaml)
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_stock_data.csv")
FEATURED_PATH = os.path.join(BASE_DIR, "data", "processed", "featured_stock_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "ml", "models")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "Stock_Market_Dataset.csv")

app = Flask(__name__)

TARGETS = ["S&P_500", "Bitcoin", "Gold", "Apple", "Tesla", "Nvidia"]
FEATURE_SUFFIXES = ["_lag1", "_lag2", "_lag3", "_ma5", "_ma10", "_ma20", "_volatility5", "_return1"]
EXTRA_FEATURES = ["DayOfWeek", "Month"]

ASSET_LABELS = {
    "Natural_Gas": "Natural Gas", "Crude_oil": "Crude Oil", "Copper": "Copper",
    "Bitcoin": "Bitcoin", "Platinum": "Platinum", "Ethereum": "Ethereum",
    "S&P_500": "S&P 500", "Nasdaq_100": "Nasdaq 100", "Apple": "Apple",
    "Tesla": "Tesla", "Microsoft": "Microsoft", "Silver": "Silver",
    "Google": "Google", "Nvidia": "Nvidia", "Berkshire": "Berkshire Hathaway",
    "Netflix": "Netflix", "Amazon": "Amazon", "Meta": "Meta", "Gold": "Gold",
}

ALL_ASSETS = list(ASSET_LABELS.keys())


# --------------------------------------------------------------------------
# Data + model loading (once, at startup — kept in memory for fast responses)
# --------------------------------------------------------------------------
def _ensure_pipeline_has_run():
    """If the processed data / trained models are missing (e.g. first boot
    on a fresh Render deploy), run the ETL + training pipeline automatically."""
    if not os.path.exists(CLEAN_PATH) or not os.path.exists(FEATURED_PATH):
        from etl.etl_pipeline import run_pipeline
        run_pipeline()
    if not os.path.exists(METRICS_PATH):
        from ml.train_model import run_training
        run_training()


_ensure_pipeline_has_run()

df_clean = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
df_featured = pd.read_csv(FEATURED_PATH, parse_dates=["Date"])

with open(METRICS_PATH) as f:
    METRICS = json.load(f)

_MODEL_CACHE = {}


def get_model(asset):
    if asset not in _MODEL_CACHE:
        path = os.path.join(MODELS_DIR, f"{asset}_model.pkl")
        _MODEL_CACHE[asset] = joblib.load(path)
    return _MODEL_CACHE[asset]


# --------------------------------------------------------------------------
# Page routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", assets=ALL_ASSETS, labels=ASSET_LABELS, targets=TARGETS, active="home")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", assets=ALL_ASSETS, labels=ASSET_LABELS, active="dashboard")


@app.route("/predict")
def predict_page():
    return render_template("predict.html", targets=TARGETS, labels=ASSET_LABELS, metrics=METRICS, active="predict")


@app.route("/insights")
def insights_page():
    return render_template("insights.html", active="insights")


@app.route("/pipeline")
def pipeline_page():
    return render_template("pipeline.html", active="pipeline")



# --------------------------------------------------------------------------
# JSON API — powers the interactive charts / ticker / predictions
# --------------------------------------------------------------------------
@app.route("/api/overview")
def api_overview():
    latest = df_clean.iloc[-1]
    prev = df_clean.iloc[-2]
    ticker = []
    for asset, label in ASSET_LABELS.items():
        col = f"{asset}_Price"
        if col not in df_clean.columns:
            continue
        change_pct = (latest[col] - prev[col]) / prev[col] * 100
        ticker.append({
            "asset": asset,
            "label": label,
            "price": round(float(latest[col]), 2),
            "change_pct": round(float(change_pct), 2),
        })

    return jsonify({
        "rows": int(len(df_clean)),
        "columns": int(df_clean.shape[1]),
        "date_start": df_clean["Date"].min().strftime("%d %b %Y"),
        "date_end": df_clean["Date"].max().strftime("%d %b %Y"),
        "asset_count": len(ASSET_LABELS),
        "missing_values_raw": int(pd.read_csv(RAW_PATH).isna().sum().sum()),
        "ticker": ticker,
    })


@app.route("/api/eda")
def api_eda():
    asset = request.args.get("asset", "S&P_500")
    col = f"{asset}_Price"
    if col not in df_clean.columns:
        return jsonify({"error": "unknown asset"}), 400

    series = df_clean[["Date", col]].dropna()
    # Downsample for a snappy chart if long
    step = max(1, len(series) // 500)
    series = series.iloc[::step]

    returns = df_clean[col].pct_change().dropna() * 100
    first_price = float(df_clean[col].iloc[0])
    last_price = float(df_clean[col].iloc[-1])

    return jsonify({
        "asset": asset,
        "label": ASSET_LABELS.get(asset, asset),
        "dates": series["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "prices": series[col].round(2).tolist(),
        "stats": {
            "min": round(float(df_clean[col].min()), 2),
            "max": round(float(df_clean[col].max()), 2),
            "mean": round(float(df_clean[col].mean()), 2),
            "std": round(float(df_clean[col].std()), 2),
            "growth_pct": round((last_price - first_price) / first_price * 100, 2),
            "volatility_daily_pct": round(float(returns.std()), 3),
            "best_day_pct": round(float(returns.max()), 2),
            "worst_day_pct": round(float(returns.min()), 2),
        },
    })


@app.route("/api/correlation")
def api_correlation():
    price_cols = [f"{a}_Price" for a in ALL_ASSETS if f"{a}_Price" in df_clean.columns]
    corr = df_clean[price_cols].corr().round(2)
    labels = [ASSET_LABELS[c.replace("_Price", "")] for c in price_cols]
    return jsonify({
        "labels": labels,
        "matrix": corr.values.tolist(),
    })


@app.route("/api/growth")
def api_growth():
    rows = []
    for asset, label in ASSET_LABELS.items():
        col = f"{asset}_Price"
        if col not in df_clean.columns:
            continue
        first, last = float(df_clean[col].iloc[0]), float(df_clean[col].iloc[-1])
        rows.append({"asset": asset, "label": label, "growth_pct": round((last - first) / first * 100, 1)})
    rows.sort(key=lambda r: r["growth_pct"], reverse=True)
    return jsonify(rows)


@app.route("/api/predict")
def api_predict():
    asset = request.args.get("asset", "S&P_500")
    if asset not in TARGETS:
        return jsonify({"error": "no trained model for this asset"}), 400

    feature_cols = [f"{asset}{s}" for s in FEATURE_SUFFIXES] + EXTRA_FEATURES
    latest_row = df_featured[feature_cols].dropna().iloc[[-1]]

    model = get_model(asset)
    pred = float(model.predict(latest_row)[0])

    metrics = METRICS[asset]
    residual_std = metrics["residual_std"]
    current_price = float(df_clean[f"{asset}_Price"].iloc[-1])
    delta_pct = (pred - current_price) / current_price * 100

    signal = "Bullish" if delta_pct > 0.3 else ("Bearish" if delta_pct < -0.3 else "Neutral")

    return jsonify({
        "asset": asset,
        "label": ASSET_LABELS[asset],
        "current_price": round(current_price, 2),
        "predicted_next_price": round(pred, 2),
        "confidence_low": round(pred - 1.96 * residual_std, 2),
        "confidence_high": round(pred + 1.96 * residual_std, 2),
        "delta_pct": round(delta_pct, 2),
        "signal": signal,
        "model_used": metrics["model"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "mape_pct": metrics["mape_pct"],
        "as_of_date": df_clean["Date"].iloc[-1].strftime("%d %b %Y"),
    })


@app.route("/api/model-metrics")
def api_model_metrics():
    return jsonify(METRICS)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)