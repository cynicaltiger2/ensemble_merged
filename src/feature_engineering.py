"""
M5 Supreme — Feature Engineering
==================================

Creates tabular features (lags, rolling windows, calendar features)
for the boosting experts and chaos experiment pipeline.

Used by: experiment_runner.py (chaos experiments after training)
NOT used by: main.py (which uses pre-built GNN tensors)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger("M5_FeatureEngineering")

# Cache for feature columns
_CACHED_FEATURE_COLS = None
_CACHED_DF = None


def engineer_features(
    df: pd.DataFrame,
    lags: list = None,
    rolling_windows: list = None,
    cache: bool = False,
) -> tuple:
    """
    Engineer tabular features from the melted M5 DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Melted DataFrame with columns: id, sales, day_num, wday, month, etc.
    lags : list of int
        Lag periods to create. Default: [1, 7, 14, 28]
    rolling_windows : list of int
        Rolling window sizes. Default: [7, 14, 28, 60]
    cache : bool
        Whether to cache the result.

    Returns
    -------
    (df, feature_cols) : tuple
        df with new feature columns, and list of feature column names.
    """
    global _CACHED_FEATURE_COLS, _CACHED_DF

    if cache and _CACHED_FEATURE_COLS is not None:
        logger.info("Using cached features.")
        return _CACHED_DF, _CACHED_FEATURE_COLS

    lags = lags or [1, 7, 14, 28]
    rolling_windows = rolling_windows or [7, 14, 28, 60]

    logger.info(f"Engineering features: lags={lags}, windows={rolling_windows}")

    feature_cols = []

    # ── Lag Features ──────────────────────────────────────────────────────
    for lag in lags:
        col_name = f'lag_{lag}'
        df[col_name] = df.groupby('id')['sales'].transform(lambda x: x.shift(lag))
        feature_cols.append(col_name)

    # ── Rolling Mean Features ─────────────────────────────────────────────
    for window in rolling_windows:
        col_name = f'rmean_{window}'
        df[col_name] = df.groupby('id')['sales'].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        feature_cols.append(col_name)

    # ── Rolling Std Features ──────────────────────────────────────────────
    for window in rolling_windows:
        col_name = f'rstd_{window}'
        df[col_name] = df.groupby('id')['sales'].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )
        feature_cols.append(col_name)

    # ── Calendar Features ─────────────────────────────────────────────────
    calendar_features = ['wday', 'month', 'year', 'snap_CA', 'snap_TX', 'snap_WI']
    for col in calendar_features:
        if col in df.columns:
            feature_cols.append(col)

    # ── Encoded Categoricals ──────────────────────────────────────────────
    enc_cols = [c for c in df.columns if c.endswith('_enc')]
    feature_cols.extend(enc_cols)

    # ── Price Features ────────────────────────────────────────────────────
    if 'sell_price' in df.columns:
        feature_cols.append('sell_price')

        # Price momentum
        df['price_momentum'] = df.groupby('id')['sell_price'].transform(
            lambda x: x.pct_change().fillna(0)
        )
        feature_cols.append('price_momentum')

    # Fill NaN in features (from lags/rolling at start of series)
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Ensure float32 for memory efficiency
    for col in feature_cols:
        if col in df.columns and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)

    logger.info(f"Feature engineering complete: {len(feature_cols)} features")

    if cache:
        _CACHED_FEATURE_COLS = feature_cols
        _CACHED_DF = df

    return df, feature_cols


def get_feature_columns() -> list:
    """Return the cached feature columns (call engineer_features first)."""
    global _CACHED_FEATURE_COLS
    if _CACHED_FEATURE_COLS is None:
        raise RuntimeError("Feature columns not cached. Call engineer_features(cache=True) first.")
    return _CACHED_FEATURE_COLS
