"""
train_ames.py — Ames Housing model training and evaluation pipeline.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score

from preprocess_ames import AmesData, AmesPreprocessor
from evaluate_ames import AmesEvaluator

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

SEED = 42

# Define available algorithms
ALGORITHMS = {
    "linear_regression": {
        "display_name": "Linear Regression",
        "model": LinearRegression(),
    },
    "ridge_regression": {
        "display_name": "Ridge Regression (L2 Regularized)",
        "model": Ridge(alpha=10.0, random_state=SEED),
    },
    "random_forest": {
        "display_name": "Random Forest",
        "model": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1),
    },
}


def run_model_pipeline(algorithm_key: str, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Train, cross-validate, and evaluate a single model."""
    algo_name = ALGORITHMS[algorithm_key]["display_name"]
    model = ALGORITHMS[algorithm_key]["model"]
    
    logger.info("=" * 60)
    logger.info("Training %s", algo_name)
    logger.info("=" * 60)
    
    # 1. Fit model
    logger.info("Fitting model on %d samples...", len(X_train))
    model.fit(X_train, y_train)
    
    # 2. 5-Fold Cross-Validation
    logger.info("Running 5-fold cross-validation...")
    cv_model = clone(model)
    cv_scores = cross_val_score(cv_model, X_train, y_train, cv=5, scoring="r2")
    mean_r2 = float(cv_scores.mean())
    std_r2 = float(cv_scores.std())
    logger.info("CV R²: mean=%.4f  std=%.4f", mean_r2, std_r2)
    
    # 3. Evaluate on test set
    logger.info("Evaluating on test set...")
    y_pred = model.predict(X_test)
    metrics = AmesEvaluator.report(y_test.values, y_pred)
    
    metrics["cv_mean_r2"] = mean_r2
    metrics["cv_std_r2"] = std_r2
    metrics["algorithm"] = algo_name
    
    return metrics


def main() -> None:
    logger.info("Starting Ames Housing ML Pipeline")
    
    # 1. Load data
    logger.info("STEP 1: Loading Ames Housing dataset")
    data_loader = AmesData()
    try:
        df = data_loader.load()
    except FileNotFoundError as e:
        logger.error(e)
        sys.exit(1)
        
    # 2. Clean data
    logger.info("STEP 2: Cleaning dataset")
    X, y = AmesPreprocessor.clean(df)
    
    # 3. Split into Train & Test (80/20)
    logger.info("STEP 3: Splitting into train/test sets")
    X_train, X_test, y_train, y_test = AmesPreprocessor.split(X, y, seed=SEED)
    
    # 4. Preprocess: Fit on training set, transform both
    logger.info("STEP 4: Preprocessing (Imputing, Scaling, One-Hot Encoding)")
    preprocessor = AmesPreprocessor()
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    
    # Show dimensionalities
    logger.info("Encoded shape - Train: %s, Test: %s", X_train_enc.shape, X_test_enc.shape)
    
    # 5. Train & Evaluate all models
    results = {}
    for algo_key in ALGORITHMS:
        metrics = run_model_pipeline(algo_key, X_train_enc, y_train, X_test_enc, y_test)
        results[ALGORITHMS[algo_key]["display_name"]] = metrics
        
    # 6. Compare and print final summary
    print("\n" + "=" * 80)
    print("AMES HOUSING MODEL COMPARISON SUMMARY")
    print("=" * 80)
    print(AmesEvaluator.compare_models(results))
    print("=" * 80)
    
    # Print best model based on Test R2
    best_model_name = max(results, key=lambda k: results[k]["r2"])
    best_metrics = results[best_model_name]
    print(f"\n🏆 Best Performing Model on Test Set: {best_model_name}")
    print(f"   Test R²:         {best_metrics['r2']:.4f}")
    print(f"   CV Mean R²:      {best_metrics['cv_mean_r2']:.4f} ± {best_metrics['cv_std_r2']:.4f}")
    print(f"   Test MAE:        ${best_metrics['mae']:.2f}")
    print(f"   Test RMSE:       ${best_metrics['rmse']:.2f}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
