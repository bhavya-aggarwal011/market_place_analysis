"""
Generic ETL — works on ANY uploaded CSV, not just the bundled stock dataset.
Powers the "Upload your own dataset" feature: detects a date column (if any),
cleans comma/currency-formatted numeric columns, and reports what it found
so the frontend can build a dashboard around whatever the file contains.
"""

import pandas as pd
import numpy as np
import re

CURRENCY_STRIP = re.compile(r"[^0-9.\-]")


def _looks_numeric_text(series: pd.Series, sample_size=30) -> bool:
    """Heuristic: is this an object column that's actually numbers-as-text
    (e.g. '43,194.70' or '$1,234')?"""
    sample = series.dropna().astype(str).head(sample_size)
    if sample.empty:
        return False
    cleaned = sample.str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.strip()
    numeric_like = cleaned.str.match(r"^-?\d+(\.\d+)?%?$")
    return numeric_like.mean() > 0.8


def _clean_numeric_text(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.replace(",", "", regex=False)
    s = s.str.replace("$", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def detect_date_column(df: pd.DataFrame):
    """Return the name of the best-guess date column, or None."""
    candidates = [c for c in df.columns if re.search(r"date|time|year|month|day", c, re.I)]
    for c in candidates + list(df.columns):
        try:
            parsed = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            if parsed.notna().mean() > 0.85:
                return c
        except Exception:
            continue
    return None


def profile_and_clean(df: pd.DataFrame):
    """
    Clean an arbitrary dataframe:
      - drop unnamed index columns
      - detect + parse a date column, sort chronologically if found
      - coerce comma/currency-formatted text columns to numeric
      - fill small numeric gaps (median), keep a record of what was touched
    Returns (cleaned_df, profile_dict)
    """
    df = df.copy()
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])

    date_col = detect_date_column(df)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
        df = df.sort_values(date_col).reset_index(drop=True)

    converted_cols = []
    for col in df.columns:
        if col == date_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]) and _looks_numeric_text(df[col]):
            df[col] = _clean_numeric_text(df[col])
            converted_cols.append(col)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != date_col]

    # Fill modest numeric gaps with the column median; leave heavily-missing
    # columns alone (report them instead of silently fabricating data)
    filled_cols, dropped_cols = [], []
    for col in numeric_cols:
        missing_frac = df[col].isna().mean()
        if 0 < missing_frac <= 0.4:
            df[col] = df[col].fillna(df[col].median())
            filled_cols.append(col)
        elif missing_frac > 0.4:
            dropped_cols.append(col)

    profile = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "date_column": date_col,
        "date_start": df[date_col].min().strftime("%d %b %Y") if date_col and df[date_col].notna().any() else None,
        "date_end": df[date_col].max().strftime("%d %b %Y") if date_col and df[date_col].notna().any() else None,
        "numeric_columns": numeric_cols,
        "converted_from_text": converted_cols,
        "filled_columns": filled_cols,
        "high_missing_columns": dropped_cols,
    }
    return df, profile