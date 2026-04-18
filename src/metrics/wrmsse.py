"""
M5 Supreme — WRMSSE & Basic Metrics (Tabular)
================================================

Provides rmse, mae, and SimplifiedWRMSSE for the chaos experiment pipeline.

Used by: experiment_runner.py, results_store.py
For the GNN pipeline, see src/utils/metrics.py (WRMSSEMetric — tensor-based).
"""

import numpy as np
import logging

logger = logging.getLogger("M5_WRMSSE")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    n = min(len(y_true), len(y_pred))
    return float(np.sqrt(np.mean((y_true[:n] - y_pred[:n]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    n = min(len(y_true), len(y_pred))
    return float(np.mean(np.abs(y_true[:n] - y_pred[:n])))


class SimplifiedWRMSSE:
    """
    Simplified WRMSSE evaluator for the chaos experiment pipeline.

    This is a numpy-based approximation for tabular evaluation.
    For the full GPU-accelerated version, see src/utils/metrics.WRMSSEMetric.

    Parameters
    ----------
    train_sales : np.ndarray [N_series, T_train]
        Historical training sales for scale computation.
    dollar_sales : np.ndarray [N_series]
        Dollar-weighted importance per series.
    """

    def __init__(self, train_sales: np.ndarray, dollar_sales: np.ndarray):
        self.train_sales = np.asarray(train_sales, dtype=np.float64)
        self.dollar_sales = np.asarray(dollar_sales, dtype=np.float64)

        # Compute scales: mean absolute consecutive difference
        if self.train_sales.ndim == 2 and self.train_sales.shape[1] > 1:
            diffs = np.abs(np.diff(self.train_sales, axis=1))
            self.scales = np.mean(diffs, axis=1)
        else:
            self.scales = np.ones(len(self.train_sales))

        # Guard zero scales
        self.scales = np.where(self.scales < 1e-8, 1.0, self.scales)

        # Compute weights (normalised dollar importance)
        total = self.dollar_sales.sum()
        if total > 1e-8:
            self.weights = self.dollar_sales / total
        else:
            self.weights = np.ones(len(self.dollar_sales)) / len(self.dollar_sales)

        logger.info(
            f"SimplifiedWRMSSE initialised: {len(self.scales)} series, "
            f"scale range [{self.scales.min():.4f}, {self.scales.max():.4f}]"
        )

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute simplified WRMSSE.

        Parameters
        ----------
        y_true : np.ndarray [N_series, horizon]
        y_pred : np.ndarray [N_series, horizon]

        Returns
        -------
        float : WRMSSE score
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)

        # Mean Squared Error per series
        mse = np.mean((y_true - y_pred) ** 2, axis=1)  # [N_series]

        # RMSSE per series
        rmsse = np.sqrt(mse / (self.scales + 1e-10))  # [N_series]

        # Weighted sum
        n = min(len(self.weights), len(rmsse))
        wrmsse = float(np.sum(self.weights[:n] * rmsse[:n]))

        return wrmsse
