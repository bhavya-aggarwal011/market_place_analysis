"""
Predictive Model — Stage 4 of the pipeline
===========================================
Trains one next-day price regressor per tracked asset, evaluates it
with a chronological (not random) train/test split — because this is
a time series, shuffling would leak the future into training — and
saves the winning model + its metrics for the web app to serve.

Run directly:  python ml/train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HERE = os.path.dirname(__file__)
FEATURED_PATH = os.path.join(HERE, "..", "data", "processed", "featured_stock_data.csv")
MODELS_DIR = os.path.join(HERE, "models")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

TARGETS = ["S&P_500", "Bitcoin", "Gold", "Apple", "Tesla", "Nvidia"]

FEATURE_SUFFIXES = ["_lag1", "_lag2", "_lag3", "_ma5", "_ma10", "_ma20", "_volatility5", "_return1"]
EXTRA_FEATURES = ["DayOfWeek", "Month"]

CANDIDATES = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    "gradient_boosting": GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, random_state=42),
}


def build_feature_matrix(df: pd.DataFrame, asset: str):
    feature_cols = [f"{asset}{suffix}" for suffix in FEATURE_SUFFIXES] + EXTRA_FEATURES
    target_col = f"{asset}_target_next"
    data = df[feature_cols + [target_col]].dropna()
    X = data[feature_cols]
    y = data[target_col]
    return X, y, feature_cols


def chronological_split(X, y, test_frac=0.15):
    n = len(X)
    split = int(n * (1 - test_frac))
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def train_asset(df: pd.DataFrame, asset: str):
    X, y, feature_cols = build_feature_matrix(df, asset)
    X_train, X_test, y_train, y_test = chronological_split(X, y)

    best_name, best_model, best_rmse, best_metrics = None, None, np.inf, None

    for name, model in CANDIDATES.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        mape = float(np.mean(np.abs((y_test - preds) / y_test)) * 100)

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
            best_metrics = {
                "model": name,
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
                "mape_pct": round(mape, 3),
                "test_size": int(len(y_test)),
                "train_size": int(len(y_train)),
            }

    # Residual std on the held-out set -> used to show a confidence band on Predict page
    final_preds = best_model.predict(X_test)
    residual_std = float(np.std(y_test.values - final_preds))
    best_metrics["residual_std"] = round(residual_std, 4)
    best_metrics["feature_cols"] = feature_cols

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, f"{asset}_model.pkl"))

    print(f"  {asset:12s} -> best: {best_name:18s} RMSE={best_metrics['rmse']:.3f}  R2={best_metrics['r2']:.4f}")
    return best_metrics


def run_training():
    print("Loading engineered feature set ...")
    df = pd.read_csv(FEATURED_PATH, parse_dates=["Date"])

    print("Training + evaluating candidate models per asset (chronological split) ...")
    all_metrics = {}
    for asset in TARGETS:
        all_metrics[asset] = train_asset(df, asset)

    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nSaved models to {MODELS_DIR}/ and metrics to {METRICS_PATH}")
    return all_metrics


if __name__ == "__main__":
    run_training()