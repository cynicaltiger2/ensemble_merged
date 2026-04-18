"""
M5 Supreme — Data Loader
=========================

Loads and preprocesses M5 competition data into long format
for the tabular boosting experts and chaos experiment pipeline.

Used by: experiment_runner.py (chaos experiments after training)
NOT used by: main.py (which loads pre-built tensors directly)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

from src.chaos.chaos_config import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR,
    SALES_TRAIN_VAL_PATH, CALENDAR_PATH, SELL_PRICES_PATH,
    END_TRAIN_DAY, TOTAL_DAYS
)

logger = logging.getLogger("M5_DataLoader")


def load_and_preprocess(sample_n: int = None) -> dict:
    """
    Load and preprocess M5 data into long (melt) format.

    Parameters
    ----------
    sample_n : int, optional
        Number of items to sample (None = full dataset).

    Returns
    -------
    dict with key 'df' containing the melted DataFrame.
    """
    logger.info("Loading M5 raw data...")

    # Load CSVs
    sales = pd.read_csv(str(SALES_TRAIN_VAL_PATH))
    calendar = pd.read_csv(str(CALENDAR_PATH))
    prices = pd.read_csv(str(SELL_PRICES_PATH))

    # Sample items if requested
    if sample_n is not None and sample_n < len(sales):
        logger.info(f"Sampling {sample_n} items from {len(sales)} total.")
        rng = np.random.RandomState(42)
        sample_ids = rng.choice(sales['id'].unique(), size=sample_n, replace=False)
        sales = sales[sales['id'].isin(sample_ids)].reset_index(drop=True)

    logger.info(f"Sales shape: {sales.shape}")

    # Melt to long format
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    day_cols = [c for c in sales.columns if c.startswith('d_')]

    df = pd.melt(
        sales,
        id_vars=id_cols,
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )

    # Extract day number
    df['day_num'] = df['d'].str.replace('d_', '').astype(int)

    # Merge calendar
    df = df.merge(calendar[['d', 'wm_yr_wk', 'wday', 'month', 'year',
                             'snap_CA', 'snap_TX', 'snap_WI']],
                  on='d', how='left')

    # Merge prices
    df = df.merge(prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')

    # Fill missing prices with 0
    if 'sell_price' in df.columns:
        df['sell_price'] = df['sell_price'].fillna(0)

    # Label encode categoricals
    cat_cols = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Sort by id and day for proper lag computation
    df = df.sort_values(['id', 'day_num']).reset_index(drop=True)

    # Reduce memory
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=['int64']).columns:
        if df[col].max() < 2**31:
            df[col] = df[col].astype(np.int32)

    logger.info(f"Preprocessed DataFrame: {df.shape} "
                f"({df['id'].nunique()} items, "
                f"day range {df['day_num'].min()}-{df['day_num'].max()})")

    return {'df': df, 'encoders': encoders}


def get_train_test_split(df: pd.DataFrame):
    """
    Split into train/test by END_TRAIN_DAY.

    Returns
    -------
    (df_train, df_test) tuple of DataFrames
    """
    df_train = df[df['day_num'] <= END_TRAIN_DAY].copy()
    df_test = df[df['day_num'] > END_TRAIN_DAY].copy()

    logger.info(f"Train: {len(df_train):,} rows (days <= {END_TRAIN_DAY}), "
                f"Test: {len(df_test):,} rows (days > {END_TRAIN_DAY})")

    return df_train, df_test
