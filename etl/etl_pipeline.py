"""
ETL Pipeline — Stock Market Dataset
===================================
Stage 2 of the pipeline: Extract, Transform, Load.

EXTRACT : read the raw CSV exactly as exported (mixed dtypes, comma
          formatted numbers, descending dates).
TRANSFORM: parse dates, strip thousands-separators, coerce to numeric,
          sort chronologically, fill volume gaps, engineer lag/rolling
          features used later by the ML stage.
LOAD    : write a clean, analysis-ready CSV to data/processed/.

Run directly:  python etl/etl_pipeline.py
"""

import os
import pandas as pd
import numpy as np

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Stock_Market_Dataset.csv")
CLEAN_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "cleaned_stock_data.csv")
FEATURED_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "featured_stock_data.csv")

# Columns exported as text because the source sheet used thousands separators
COMMA_NUMERIC_COLS = [
    "Bitcoin_Price", "Platinum_Price", "Ethereum_Price",
    "S&P_500_Price", "Nasdaq_100_Price", "Berkshire_Price", "Gold_Price",
]

# Every tradable asset we track — used to build the ticker + per-asset features
ASSETS = [
    "Natural_Gas", "Crude_oil", "Copper", "Bitcoin", "Platinum", "Ethereum",
    "Apple", "Tesla", "Microsoft", "Silver", "Google", "Nvidia",
    "Berkshire", "Netflix", "Amazon", "Meta", "Gold",
]
INDEXES = ["S&P_500", "Nasdaq_100"]


def extract(path=RAW_PATH) -> pd.DataFrame:
    """Read the raw export as-is."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df


def _clean_numeric(series: pd.Series) -> pd.Series:
    """Turn '43,194.70' style strings into floats."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Dates in this export are DD-MM-YYYY, newest row first
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    for col in COMMA_NUMERIC_COLS:
        df[col] = _clean_numeric(df[col])

    # Every other *_Price / *_Vol. column is already numeric-typed by pandas,
    # but re-coerce defensively in case of stray formatting.
    for col in df.columns:
        if col.endswith("_Price") or col.endswith("_Vol."):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Chronological order (oldest -> newest) — required for lag/rolling features
    df = df.sort_values("Date").reset_index(drop=True)

    # Volume gaps: forward-fill then back-fill (illiquid days / exchange closures),
    # remaining gaps -> 0 (asset simply had no reported volume that day)
    vol_cols = [c for c in df.columns if c.endswith("_Vol.")]
    df[vol_cols] = df[vol_cols].ffill().bfill().fillna(0)

    # Drop rows where Date failed to parse (defensive — none expected)
    df = df.dropna(subset=["Date"])

    # Calendar helpers used by both dashboard and model
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek  # 0 = Monday

    return df


def engineer_features(df: pd.DataFrame, targets=("S&P_500", "Bitcoin", "Gold", "Apple", "Tesla", "Nvidia")) -> pd.DataFrame:
    """Add lag / rolling-window / return features for each prediction target."""
    df = df.copy()
    for asset in targets:
        price_col = f"{asset}_Price"
        if price_col not in df.columns:
            continue
        df[f"{asset}_lag1"] = df[price_col].shift(1)
        df[f"{asset}_lag2"] = df[price_col].shift(2)
        df[f"{asset}_lag3"] = df[price_col].shift(3)
        df[f"{asset}_ma5"] = df[price_col].rolling(5).mean()
        df[f"{asset}_ma10"] = df[price_col].rolling(10).mean()
        df[f"{asset}_ma20"] = df[price_col].rolling(20).mean()
        df[f"{asset}_volatility5"] = df[price_col].rolling(5).std()
        df[f"{asset}_return1"] = df[price_col].pct_change(1)
        # Prediction target: NEXT trading day's price
        df[f"{asset}_target_next"] = df[price_col].shift(-1)
    return df


def load(df: pd.DataFrame, path=CLEAN_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def run_pipeline():
    print("EXTRACT   : reading raw CSV ...")
    raw = extract()
    print(f"            {raw.shape[0]} rows x {raw.shape[1]} cols")

    print("TRANSFORM : parsing dates, cleaning numerics, filling gaps ...")
    clean = transform(raw)

    print("LOAD      : writing cleaned_stock_data.csv ...")
    load(clean, CLEAN_PATH)

    print("FEATURES  : engineering lag / rolling / return features ...")
    featured = engineer_features(clean)
    load(featured, FEATURED_PATH)

    print(f"Done. Clean rows: {len(clean)} | Date range: {clean['Date'].min().date()} -> {clean['Date'].max().date()}")
    return clean, featured


if __name__ == "__main__":
    run_pipeline()