"""
evaluate_ames.py — Model evaluation metrics for the Ames Housing dataset.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class AmesEvaluator:
    """Compute and report regression evaluation metrics for Ames Housing predictions."""

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Error (MAE) in USD."""
        return float(mean_absolute_error(y_true, y_pred))

    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error (MSE)."""
        return float(mean_squared_error(y_true, y_pred))

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Squared Error (RMSE) in USD."""
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    @staticmethod
    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """R-squared (R²) score."""
        return float(r2_score(y_true, y_pred))

    @staticmethod
    def residual_std(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Residual Standard Deviation."""
        residuals = y_true - y_pred
        return float(np.std(residuals, ddof=1))

    @staticmethod
    def report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Generate evaluation metrics dictionary."""
        metrics = {
            "mae": AmesEvaluator.mae(y_true, y_pred),
            "mse": AmesEvaluator.mse(y_true, y_pred),
            "rmse": AmesEvaluator.rmse(y_true, y_pred),
            "r2": AmesEvaluator.r2(y_true, y_pred),
            "residual_std": AmesEvaluator.residual_std(y_true, y_pred),
        }
        logger.info(
            "Ames Evaluation — MAE: $%.2f  RMSE: $%.2f  R²: %.4f  Residual Std: $%.2f",
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
            metrics["residual_std"],
        )
        return metrics

    @staticmethod
    def compare_models(results: Dict[str, Dict[str, float]]) -> str:
        """Generate comparison table formatting metrics for multiple models."""
        lines = []
        lines.append(f"{'Model':<20} {'MAE ($)':>12} {'RMSE ($)':>12} {'R²':>8} {'Res Std ($)':>12}")
        lines.append("-" * 70)
        for name, m in results.items():
            lines.append(
                f"{name:<20} {m.get('mae', 0):>12.2f} {m.get('rmse', 0):>12.2f} "
                f"{m.get('r2', 0):>8.4f} {m.get('residual_std', 0):>12.2f}"
            )
        return "\n".join(lines)
