"""
preprocess_ames.py — Data loading, cleaning, and preprocessing for the merged Ames Housing dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

# Base path resolution
BASE_DIR = Path(__file__).resolve().parent
# Load the merged and deduplicated dataset
DATA_PATH = BASE_DIR / "merged_ames_housing.csv"

# Columns to drop because they are metadata/IDs and not predictive features
DROP_COLS = ["Order", "PID", "Id"]
TARGET_COL = "SalePrice"

# Categorical columns where NaN has a specific meaning (e.g. "No Basement", "No Garage")
# updated to match the normalized (space-removed) column names in the merged dataset.
NA_MEANS_NONE_COLS = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"
]


class AmesData:
    """Load and inspect the Ames Housing dataset."""

    def __init__(self, path: Path = DATA_PATH) -> None:
        self.path = path
        self.df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """Load the Ames Housing CSV dataset."""
        if not self.path.exists():
            raise FileNotFoundError(f"Ames Housing dataset not found at {self.path}")
        
        self.df = pd.read_csv(self.path)
        logger.info("Loaded Ames Housing: %d rows × %d columns", *self.df.shape)
        return self.df


class AmesPreprocessor:
    """Preprocess, split, scale, and encode the Ames Housing dataset."""

    def __init__(self) -> None:
        self.column_transformer: ColumnTransformer | None = None
        self._fitted: bool = False
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        """Fit the transformer on X_train and return transformed features."""
        # Dynamically separate numeric and categorical columns
        self.numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        logger.info(
            "Partitioned features: %d numerical, %d categorical",
            len(self.numeric_cols),
            len(self.categorical_cols),
        )

        self._build_transformer()
        X_encoded = self.column_transformer.fit_transform(X_train)
        self._fitted = True
        logger.info("Ames ColumnTransformer fitted on %d samples", len(X_train))
        return X_encoded

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform X using the fitted transformer."""
        if not self._fitted:
            raise RuntimeError("AmesPreprocessor is not fitted. Call fit_transform first.")
        return self.column_transformer.transform(X)

    @staticmethod
    def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Clean dataset: remove targets with missing values, handle special NaN category values."""
        cleaned = df.copy()

        # Remove rows where the target SalePrice is missing
        n_before = len(cleaned)
        cleaned = cleaned.dropna(subset=[TARGET_COL])
        n_dropped = n_before - len(cleaned)
        if n_dropped:
            logger.info("Dropped %d rows with missing '%s'", n_dropped, TARGET_COL)

        # Separate features and target
        y = cleaned[TARGET_COL]
        X = cleaned.drop(columns=[TARGET_COL] + [col for col in DROP_COLS if col in cleaned.columns], errors="ignore")

        # Fill special categorical columns where NaN means "None"
        for col in NA_MEANS_NONE_COLS:
            if col in X.columns:
                X[col] = X[col].fillna("None")

        return X, y

    @staticmethod
    def split(
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train/test sets."""
        return train_test_split(X, y, test_size=test_size, random_state=seed)

    def _build_transformer(self) -> None:
        """Build the sklearn pipeline/transformer for numeric and categorical columns."""
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        self.column_transformer = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.numeric_cols),
                ("cat", categorical_pipeline, self.categorical_cols),
            ],
            remainder="drop",
        )
