"""
MarketPulse — End-to-End Data Pipeline & Predictive Analytics
================================================================
Flask web app that ties all five pipeline stages together:
  1. Data Collection  -> data/raw/Stock_Market_Dataset.csv
  2. Data Engineering  -> etl/etl_pipeline.py (cleans + engineers features)
  3. EDA               -> /api/eda, /api/correlation, /api/compare
  4. Predictive Model  -> ml/train_model.py (models loaded here) /api/predict
  5. Dashboard/Report  -> templates rendered below + /api/report/pdf

Plus:
  - Upload-your-own-dataset flow (/upload, /api/upload, /api/custom/*)
  - Downloadable PDF business report for both the bundled and uploaded data
  - CSV export of whatever's currently on screen

Run locally:   python app/app.py
Deploy:        gunicorn app.app:app   (see Procfile / render.yaml)
"""

import os
import sys
import io
import json
import time
import uuid
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request, send_file, abort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from etl.generic_etl import profile_and_clean
from ml.generic_model import train_and_predict
from app.report_pdf import build_report_pdf

CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_stock_data.csv")
FEATURED_PATH = os.path.join(BASE_DIR, "data", "processed", "featured_stock_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "ml", "models")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "Stock_Market_Dataset.csv")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload cap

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
# In-memory store for uploaded datasets (demo-scale: capped + LRU-evicted).
# Resets on server restart — fine for a project/demo; not meant as durable storage.
# --------------------------------------------------------------------------
DATASET_STORE = {}
MAX_STORED_DATASETS = 15


def _store_dataset(df, profile, filename):
    if len(DATASET_STORE) >= MAX_STORED_DATASETS:
        oldest_id = min(DATASET_STORE, key=lambda k: DATASET_STORE[k]["created"])
        DATASET_STORE.pop(oldest_id, None)
    dataset_id = uuid.uuid4().hex[:12]
    DATASET_STORE[dataset_id] = {"df": df, "profile": profile, "filename": filename, "created": time.time()}
    return dataset_id


def _get_dataset(dataset_id):
    entry = DATASET_STORE.get(dataset_id)
    if not entry:
        abort(404, description="Dataset not found — it may have expired. Please re-upload.")
    return entry


def _filter_by_range(df, date_col, start, end):
    if not date_col:
        return df
    out = df
    if start:
        out = out[out[date_col] >= pd.to_datetime(start)]
    if end:
        out = out[out[date_col] <= pd.to_datetime(end)]
    return out


# --------------------------------------------------------------------------
# Page routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", assets=ALL_ASSETS, labels=ASSET_LABELS, targets=TARGETS, active="home")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", assets=ALL_ASSETS, labels=ASSET_LABELS,
                            date_min=df_clean["Date"].min().strftime("%Y-%m-%d"),
                            date_max=df_clean["Date"].max().strftime("%Y-%m-%d"),
                            active="dashboard")


@app.route("/predict")
def predict_page():
    return render_template("predict.html", targets=TARGETS, labels=ASSET_LABELS, metrics=METRICS, active="predict")


@app.route("/insights")
def insights_page():
    return render_template("insights.html", active="insights")


@app.route("/pipeline")
def pipeline_page():
    return render_template("pipeline.html", active="pipeline")


@app.route("/upload")
def upload_page():
    return render_template("upload.html", active="upload")


# --------------------------------------------------------------------------
# JSON API — built-in dataset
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
            "asset": asset, "label": label,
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


def _eda_payload(df, col, date_col, label, start=None, end=None):
    scoped = _filter_by_range(df, date_col, start, end)
    series = scoped[[date_col, col]].dropna()
    step = max(1, len(series) // 500)
    series = series.iloc[::step]

    returns = scoped[col].pct_change().dropna() * 100
    vol_col = col.replace("_Price", "_Vol.")
    volume = None
    if vol_col in scoped.columns:
        vseries = scoped[[date_col, vol_col]].dropna().iloc[::step]
        volume = vseries[vol_col].round(0).tolist()

    first_price = float(scoped[col].iloc[0]) if len(scoped) else None
    last_price = float(scoped[col].iloc[-1]) if len(scoped) else None

    return {
        "label": label,
        "dates": series[date_col].dt.strftime("%Y-%m-%d").tolist(),
        "prices": series[col].round(2).tolist(),
        "volume": volume,
        "stats": {
            "min": round(float(scoped[col].min()), 2) if len(scoped) else None,
            "max": round(float(scoped[col].max()), 2) if len(scoped) else None,
            "mean": round(float(scoped[col].mean()), 2) if len(scoped) else None,
            "std": round(float(scoped[col].std()), 2) if len(scoped) else None,
            "growth_pct": round((last_price - first_price) / first_price * 100, 2) if first_price else None,
            "volatility_daily_pct": round(float(returns.std()), 3) if len(returns) else None,
            "best_day_pct": round(float(returns.max()), 2) if len(returns) else None,
            "worst_day_pct": round(float(returns.min()), 2) if len(returns) else None,
        },
    }


@app.route("/api/eda")
def api_eda():
    asset = request.args.get("asset", "S&P_500")
    start = request.args.get("start")
    end = request.args.get("end")
    col = f"{asset}_Price"
    if col not in df_clean.columns:
        return jsonify({"error": "unknown asset"}), 400
    payload = _eda_payload(df_clean, col, "Date", ASSET_LABELS.get(asset, asset), start, end)
    payload["asset"] = asset
    return jsonify(payload)


@app.route("/api/compare")
def api_compare():
    """Overlay 2-4 assets on one chart, normalized to a base of 100 so
    wildly different price scales (Bitcoin vs. Gold) can share an axis."""
    assets = request.args.get("assets", "")
    asset_list = [a for a in assets.split(",") if a][:4]
    start = request.args.get("start")
    end = request.args.get("end")
    if not asset_list:
        return jsonify({"error": "no assets provided"}), 400

    scoped = _filter_by_range(df_clean, "Date", start, end)
    step = max(1, len(scoped) // 500)
    scoped = scoped.iloc[::step]

    series_out = []
    for asset in asset_list:
        col = f"{asset}_Price"
        if col not in scoped.columns:
            continue
        s = scoped[col].dropna()
        if s.empty:
            continue
        normalized = (s / s.iloc[0]) * 100
        series_out.append({
            "asset": asset,
            "label": ASSET_LABELS.get(asset, asset),
            "values": normalized.round(2).tolist(),
        })

    return jsonify({
        "dates": scoped["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "series": series_out,
    })


@app.route("/api/correlation")
def api_correlation():
    price_cols = [f"{a}_Price" for a in ALL_ASSETS if f"{a}_Price" in df_clean.columns]
    corr = df_clean[price_cols].corr().round(2)
    labels = [ASSET_LABELS[c.replace("_Price", "")] for c in price_cols]
    return jsonify({"labels": labels, "matrix": corr.values.tolist()})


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


@app.route("/api/insights/scorecard")
def api_insights_scorecard():
    """Full per-asset scorecard: growth, volatility, risk-adjusted return,
    max drawdown, correlation to the S&P 500 — everything computed live."""
    price_cols = [f"{a}_Price" for a in ALL_ASSETS if f"{a}_Price" in df_clean.columns]
    returns = df_clean[price_cols].pct_change().dropna()
    corr_sp = df_clean[price_cols].corr()["S&P_500_Price"]

    rows = []
    for asset, label in ASSET_LABELS.items():
        col = f"{asset}_Price"
        if col not in df_clean.columns:
            continue
        s = df_clean[col]
        first, last = float(s.iloc[0]), float(s.iloc[-1])
        growth_pct = (last - first) / first * 100

        r = returns[col]
        mean_ret, std_ret = float(r.mean()), float(r.std())
        volatility_pct = std_ret * 100
        # Annualized, Sharpe-like risk-adjusted return (no risk-free rate netted out —
        # a simplified ratio for comparing reward-per-unit-of-volatility across assets)
        risk_adjusted = (mean_ret / std_ret) * np.sqrt(252) if std_ret else 0

        cummax = s.cummax()
        # Guard against assets that touched zero/negative prices (crude oil, April 2020)
        # where percentage drawdown becomes mathematically meaningless
        if (s <= 0).any() or (cummax <= 0).any():
            max_drawdown_pct = None
        else:
            drawdown = (s - cummax) / cummax * 100
            max_drawdown_pct = round(float(drawdown.min()), 1)

        rows.append({
            "asset": asset, "label": label,
            "growth_pct": round(growth_pct, 1),
            "volatility_pct": round(volatility_pct, 2),
            "risk_adjusted": round(float(risk_adjusted), 2),
            "max_drawdown_pct": max_drawdown_pct,
            "corr_sp500": round(float(corr_sp.get(col, 0)), 2),
        })
    rows.sort(key=lambda r: r["risk_adjusted"], reverse=True)
    return jsonify(rows)


@app.route("/api/insights/yearly")
def api_insights_yearly():
    """Year-over-year growth for a small set of assets, to show how the
    macro regime (rate hikes, crypto cycles) shows up across the board."""
    assets = request.args.get("assets", "S&P_500,Bitcoin,Gold,Nvidia").split(",")
    scoped = df_clean.copy()
    scoped["Year"] = scoped["Date"].dt.year
    years = sorted(scoped["Year"].unique().tolist())

    series = []
    for asset in assets:
        col = f"{asset}_Price"
        if col not in scoped.columns:
            continue
        yearly = scoped.groupby("Year")[col].agg(["first", "last"])
        yearly["growth_pct"] = (yearly["last"] - yearly["first"]) / yearly["first"] * 100
        values = [round(float(yearly["growth_pct"].get(y, 0)), 1) if y in yearly.index else None for y in years]
        series.append({"asset": asset, "label": ASSET_LABELS.get(asset, asset), "values": values})

    return jsonify({"years": years, "series": series})


@app.route("/api/insights/clusters")
def api_insights_clusters():
    """Average intra-group correlation for a few natural asset clusters —
    shows which groups move as a block vs. which are loosely coupled."""
    groups = {
        "Big Tech": ["Apple", "Microsoft", "Google", "Meta", "Amazon", "Nvidia"],
        "Crypto": ["Bitcoin", "Ethereum"],
        "Commodities": ["Gold", "Silver", "Copper", "Platinum", "Crude_oil", "Natural_Gas"],
        "Indices": ["S&P_500", "Nasdaq_100"],
    }
    price_cols = [f"{a}_Price" for a in ALL_ASSETS if f"{a}_Price" in df_clean.columns]
    corr = df_clean[price_cols].corr()

    results = []
    for name, assets in groups.items():
        cols = [f"{a}_Price" for a in assets if f"{a}_Price" in corr.columns]
        n = len(cols)
        if n < 2:
            continue
        sub = corr.loc[cols, cols].values
        avg_corr = (sub.sum() - n) / (n * n - n)
        results.append({
            "name": name,
            "avg_correlation": round(float(avg_corr), 2),
            "assets": [ASSET_LABELS[a] for a in assets if f"{a}_Price" in corr.columns],
        })
    results.sort(key=lambda r: r["avg_correlation"], reverse=True)
    return jsonify(results)


@app.route("/api/predict")
def api_predict():
    asset = request.args.get("asset", "S&P_500")
    shock_pct = float(request.args.get("shock_pct", 0))  # what-if: nudge latest price by X%
    if asset not in TARGETS:
        return jsonify({"error": "no trained model for this asset"}), 400

    feature_cols = [f"{asset}{s}" for s in FEATURE_SUFFIXES] + EXTRA_FEATURES
    latest_row = df_featured[feature_cols].dropna().iloc[[-1]].copy()

    if shock_pct:
        lag_cols = [c for c in latest_row.columns if "_lag" in c or "_ma" in c]
        latest_row[lag_cols] = latest_row[lag_cols] * (1 + shock_pct / 100)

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
        "shock_pct": shock_pct,
    })


@app.route("/api/model-metrics")
def api_model_metrics():
    return jsonify(METRICS)


@app.route("/api/export")
def api_export():
    """Download the currently-viewed asset's cleaned time series as CSV."""
    asset = request.args.get("asset", "S&P_500")
    col = f"{asset}_Price"
    if col not in df_clean.columns:
        return jsonify({"error": "unknown asset"}), 400
    out = df_clean[["Date", col]].dropna().rename(columns={col: f"{asset}_Price"})
    buf = io.BytesIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                      download_name=f"{asset}_price_history.csv")


@app.route("/api/report/pdf")
def api_report_pdf():
    growth_res = api_growth()
    growth_rows = json.loads(growth_res.get_data())
    scorecard_rows = json.loads(api_insights_scorecard().get_data())
    cluster_rows = json.loads(api_insights_clusters().get_data())

    findings = [
        {"title": "Growth was concentrated, not broad-based",
         "text": "Ethereum (+2,040%) and Bitcoin (+1,147%) lead five-year returns by a wide margin, followed "
                  "by Nvidia (+1,674%) and Tesla (+801%). The S&P 500 returned a comparatively modest ~82% "
                  "over the same window."},
        {"title": "Growth and volatility moved together",
         "text": "Crude oil, Ethereum and Bitcoin were the most volatile assets tracked -- multiples of the "
                  "S&P 500's daily volatility. High-growth names carried proportionally larger daily swings."},
        {"title": "On a risk-adjusted basis, Nvidia actually wins",
         "text": "Scaling return by volatility (a Sharpe-like ratio) flips the raw-growth ranking: Nvidia (1.39) "
                  "leads, ahead of Ethereum (1.16) and Bitcoin (1.10). Crude oil is the only asset with a "
                  "negative risk-adjusted score."},
        {"title": "Crude oil actually went negative",
         "text": "On 20 April 2020, crude oil closed at -$37.63 -- a real historical anomaly, not a data error. "
                  "It is the most extreme single event in this dataset and is excluded from drawdown calculations "
                  "since percentage drawdown is undefined below zero."},
        {"title": "Big tech tracks the index; a few names don't",
         "text": "Google, Nasdaq 100 and Microsoft moved almost in lockstep with the S&P 500. Netflix and "
                  "Natural Gas were the least correlated -- the closest things to genuine diversifiers here."},
        {"title": "Some clusters move as a block, others don't",
         "text": f"Indices ({next((c['avg_correlation'] for c in cluster_rows if c['name']=='Indices'), '-')} avg "
                  f"correlation) and Crypto ({next((c['avg_correlation'] for c in cluster_rows if c['name']=='Crypto'), '-')}) "
                  "move almost as single units. Commodities are the loosest group by far -- gold, oil, copper and "
                  "natural gas each answer to different supply/demand stories."},
        {"title": "Gold behaved as expected of a defensive asset",
         "text": "Steady +55.7% growth with the lowest daily volatility of any tracked asset (1.0%) and the "
                  "shallowest max drawdown (-21.2%) -- consistent with its traditional role as a store of value."},
        {"title": "2022 hurt almost everything at once",
         "text": "The S&P 500 fell -20.0%, Bitcoin fell -64.2% and Nvidia fell -51.5% in the same year. A "
                  "rate-hiking cycle compressed valuations broadly -- diversification across growth assets "
                  "often fails exactly when it is needed most."},
    ]
    recommendations = [
        "Size volatile positions deliberately -- crude oil, crypto and Tesla carried multiples of the S&P 500's volatility in this sample.",
        "Don't chase raw growth -- check the risk-adjusted number first; the biggest headline return isn't always the most efficient one.",
        "Use genuinely low-correlation assets for diversification, not just a different asset-class label.",
        "Plan for correlated drawdowns -- 2022 shows growth assets and the index can fall together.",
        "Treat the predictive model as a signal, not a verdict -- pair it with risk management, not in place of it.",
        "Re-train periodically -- 2019-2024 spans a rate-hiking cycle, a crypto boom-bust, and a negative-price event in oil; relationships may shift.",
    ]
    table_headers = ["Asset", "Best Model", "RMSE", "MAPE %", "R2"]
    table_rows = [[ASSET_LABELS[a], m["model"], m["rmse"], m["mape_pct"], m["r2"]] for a, m in METRICS.items()]

    scorecard_headers = ["Asset", "Growth %", "Volatility %", "Risk-Adj.", "Max DD %", "Corr S&P"]
    scorecard_table_rows = [
        [r["label"], r["growth_pct"], r["volatility_pct"], r["risk_adjusted"],
         r["max_drawdown_pct"] if r["max_drawdown_pct"] is not None else "n/a", r["corr_sp500"]]
        for r in sorted(scorecard_rows, key=lambda r: r["risk_adjusted"], reverse=True)
    ]

    meta = {
        "title": "MarketPulse Insights Report",
        "subtitle": "5-year market data pipeline: collection, ETL, EDA, prediction",
        "rows": len(df_clean), "columns": df_clean.shape[1],
        "date_start": df_clean["Date"].min().strftime("%d %b %Y"),
        "date_end": df_clean["Date"].max().strftime("%d %b %Y"),
    }

    extra_tables = [{
        "title": "Full Asset Scorecard (sorted by risk-adjusted return)",
        "headers": scorecard_headers,
        "rows": scorecard_table_rows,
        "note": "Risk-adjusted = (mean daily return / daily volatility) x sqrt(252). "
                "Crude oil's max drawdown is n/a -- its April 2020 negative price makes percentage drawdown undefined.",
    }]

    pdf_bytes = build_report_pdf(meta, findings, recommendations, growth_rows, table_rows, table_headers, extra_tables)
    return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True,
                      download_name="MarketPulse_Insights_Report.pdf")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# --------------------------------------------------------------------------
# JSON API — uploaded / custom datasets
# --------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not file.filename.lower().endswith((".csv", ".tsv")):
        return jsonify({"error": "Please upload a .csv or .tsv file."}), 400

    try:
        sep = "\t" if file.filename.lower().endswith(".tsv") else ","
        raw_df = pd.read_csv(file, sep=sep)
    except Exception as e:
        return jsonify({"error": f"Couldn't parse this file as a table: {e}"}), 400

    if raw_df.empty or raw_df.shape[1] < 1:
        return jsonify({"error": "The file appears to be empty."}), 400

    cleaned_df, profile = profile_and_clean(raw_df)

    if not profile["numeric_columns"]:
        return jsonify({"error": "No numeric columns were detected in this file -- nothing to analyze."}), 400

    dataset_id = _store_dataset(cleaned_df, profile, file.filename)

    return jsonify({
        "dataset_id": dataset_id,
        "filename": file.filename,
        **profile,
    })


@app.route("/api/custom/eda")
def api_custom_eda():
    dataset_id = request.args.get("dataset_id")
    column = request.args.get("column")
    start = request.args.get("start")
    end = request.args.get("end")
    entry = _get_dataset(dataset_id)
    df, profile = entry["df"], entry["profile"]

    if column not in profile["numeric_columns"]:
        return jsonify({"error": "unknown column"}), 400

    date_col = profile["date_column"]
    if date_col:
        payload = _eda_payload(df, column, date_col, column, start, end)
    else:
        # No date column detected -- use row order as the x-axis instead
        series = df[column].dropna()
        step = max(1, len(series) // 500)
        series = series.iloc[::step]
        returns = df[column].pct_change().dropna() * 100
        payload = {
            "label": column,
            "dates": [str(i) for i in series.index.tolist()],
            "prices": series.round(2).tolist(),
            "volume": None,
            "stats": {
                "min": round(float(df[column].min()), 2),
                "max": round(float(df[column].max()), 2),
                "mean": round(float(df[column].mean()), 2),
                "std": round(float(df[column].std()), 2),
                "growth_pct": None,
                "volatility_daily_pct": round(float(returns.std()), 3) if len(returns) else None,
                "best_day_pct": round(float(returns.max()), 2) if len(returns) else None,
                "worst_day_pct": round(float(returns.min()), 2) if len(returns) else None,
            },
        }
    payload["column"] = column
    return jsonify(payload)


@app.route("/api/custom/correlation")
def api_custom_correlation():
    dataset_id = request.args.get("dataset_id")
    entry = _get_dataset(dataset_id)
    df, profile = entry["df"], entry["profile"]
    cols = profile["numeric_columns"][:15]  # keep the heatmap readable
    corr = df[cols].corr().round(2)
    return jsonify({"labels": cols, "matrix": corr.values.tolist()})


@app.route("/api/custom/growth")
def api_custom_growth():
    dataset_id = request.args.get("dataset_id")
    entry = _get_dataset(dataset_id)
    df, profile = entry["df"], entry["profile"]
    rows = []
    for col in profile["numeric_columns"]:
        series = df[col].dropna()
        if len(series) < 2 or series.iloc[0] == 0:
            continue
        growth = (series.iloc[-1] - series.iloc[0]) / abs(series.iloc[0]) * 100
        rows.append({"asset": col, "label": col, "growth_pct": round(float(growth), 1)})
    rows.sort(key=lambda r: r["growth_pct"], reverse=True)
    return jsonify(rows)


@app.route("/api/custom/predict")
def api_custom_predict():
    dataset_id = request.args.get("dataset_id")
    column = request.args.get("column")
    entry = _get_dataset(dataset_id)
    df, profile = entry["df"], entry["profile"]

    if column not in profile["numeric_columns"]:
        return jsonify({"error": "unknown column"}), 400

    try:
        result = train_and_predict(df, column, profile["date_column"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    result["column"] = column
    return jsonify(result)


@app.route("/api/custom/export")
def api_custom_export():
    dataset_id = request.args.get("dataset_id")
    entry = _get_dataset(dataset_id)
    buf = io.BytesIO()
    entry["df"].to_csv(buf, index=False)
    buf.seek(0)
    name = os.path.splitext(entry["filename"])[0]
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name=f"{name}_cleaned.csv")


@app.route("/api/custom/report/pdf")
def api_custom_report_pdf():
    dataset_id = request.args.get("dataset_id")
    entry = _get_dataset(dataset_id)
    df, profile, filename = entry["df"], entry["profile"], entry["filename"]

    growth_rows = json.loads(api_custom_growth().get_data())

    findings = [{
        "title": "Dataset overview",
        "text": f"{profile['rows']} rows and {len(profile['numeric_columns'])} numeric columns were analyzed. "
                f"{len(profile['converted_from_text'])} column(s) were auto-converted from text to numbers, and "
                f"{len(profile['filled_columns'])} column(s) had minor gaps filled with the column median."
    }]
    if growth_rows:
        top, bottom = growth_rows[0], growth_rows[-1]
        findings.append({
            "title": "Range of movement",
            "text": f"'{top['label']}' showed the strongest change over the dataset ({top['growth_pct']}%), "
                    f"while '{bottom['label']}' showed the weakest ({bottom['growth_pct']}%)."
        })

    recommendations = [
        "Validate auto-filled columns before relying on them for high-stakes decisions -- median-fill is a reasonable default, not ground truth.",
        "If a date column wasn't detected, confirm your data is genuinely ordered -- lag-based features assume row order reflects time.",
        "Re-run analysis after adding more recent data; the quick model here trains on whatever was uploaded, with no automatic refresh.",
    ]

    meta = {
        "title": f"Insights Report -- {filename}",
        "subtitle": "Generated from an uploaded dataset via MarketPulse",
        "rows": profile["rows"], "columns": profile["columns"],
        "date_start": profile.get("date_start") or "-",
        "date_end": profile.get("date_end") or "-",
    }

    pdf_bytes = build_report_pdf(meta, findings, recommendations, growth_rows, [], [])
    return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True,
                      download_name="Custom_Dataset_Insights_Report.pdf")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)