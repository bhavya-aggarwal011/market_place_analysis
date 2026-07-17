"""
Generic predictive model — trains a quick next-row regressor for any
numeric column in an uploaded dataset, on the fly (no pre-training step).
Mirrors the logic in ml/train_model.py but works for arbitrary column names.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

CANDIDATES = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=150, max_depth=7, random_state=42, n_jobs=-1),
}


def build_features(df: pd.DataFrame, target: str, date_col=None):
    work = df.copy()
    work["_lag1"] = work[target].shift(1)
    work["_lag2"] = work[target].shift(2)
    work["_lag3"] = work[target].shift(3)
    work["_ma3"] = work[target].rolling(3).mean()
    work["_ma7"] = work[target].rolling(7).mean()
    work["_volatility3"] = work[target].rolling(3).std()
    work["_target_next"] = work[target].shift(-1)

    feature_cols = ["_lag1", "_lag2", "_lag3", "_ma3", "_ma7", "_volatility3"]
    data = work[feature_cols + ["_target_next"]].dropna()
    return data[feature_cols], data["_target_next"], feature_cols, work


def train_and_predict(df: pd.DataFrame, target: str, date_col=None):
    """Train candidate models on a chronological split, pick the best by
    RMSE, and return metrics + a next-value prediction from the latest row."""
    X, y, feature_cols, work = build_features(df, target, date_col)

    if len(X) < 20:
        raise ValueError("Not enough rows for this column to train a reliable model (need at least ~20).")

    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    best = None
    for name, model in CANDIDATES.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        if best is None or rmse < best["rmse"]:
            best = {"name": name, "model": model, "rmse": rmse, "r2": r2, "mae": mae}

    residuals = y_test.values - best["model"].predict(X_test)
    residual_std = float(np.std(residuals))

    latest_features = work[feature_cols].dropna().iloc[[-1]]
    next_pred = float(best["model"].predict(latest_features)[0])
    current_value = float(df[target].iloc[-1])

    return {
        "model_used": best["name"],
        "rmse": round(best["rmse"], 4),
        "mae": round(best["mae"], 4),
        "r2": round(best["r2"], 4),
        "current_value": round(current_value, 4),
        "predicted_next_value": round(next_pred, 4),
        "confidence_low": round(next_pred - 1.96 * residual_std, 4),
        "confidence_high": round(next_pred + 1.96 * residual_std, 4),
        "delta_pct": round((next_pred - current_value) / current_value * 100, 2) if current_value else 0,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }