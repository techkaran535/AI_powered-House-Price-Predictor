"""
merge_data.py — Script to merge AmesHousing.csv and train.csv, resolve column naming discrepancies, and deduplicate the combined dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent

AMES_HOUSING_PATH = BASE_DIR / "AmesHousing.csv"
TRAIN_CSV_PATH = REPO_DIR / "test_dataset02" / "train.csv"
OUTPUT_PATH = BASE_DIR / "merged_ames_housing.csv"


def clean_col_name(name: str) -> str:
    """Normalize column names by removing spaces and slashes."""
    return name.replace(" ", "").replace("/", "")


def main() -> None:
    logger.info("Starting merge process for Ames datasets...")

    if not AMES_HOUSING_PATH.exists():
        logger.error("Could not find AmesHousing.csv at %s", AMES_HOUSING_PATH)
        return
    if not TRAIN_CSV_PATH.exists():
        logger.error("Could not find train.csv at %s", TRAIN_CSV_PATH)
        return

    # Load datasets
    df_ames = pd.read_csv(AMES_HOUSING_PATH)
    df_train = pd.read_csv(TRAIN_CSV_PATH)

    logger.info("Loaded AmesHousing.csv: %d rows, %d columns", *df_ames.shape)
    logger.info("Loaded train.csv: %d rows, %d columns", *df_train.shape)

    # Align column names for AmesHousing (replace spaces and slashes)
    df_ames_aligned = df_ames.copy()
    df_ames_aligned.columns = [clean_col_name(col) for col in df_ames_aligned.columns]

    # Drop ID/Metadata columns which are different between the two files
    # AmesHousing has Order and PID; train.csv has Id.
    for col in ["Order", "PID"]:
        if col in df_ames_aligned.columns:
            df_ames_aligned = df_ames_aligned.drop(columns=[col])
    if "Id" in df_train.columns:
        df_train_aligned = df_train.drop(columns=["Id"])
    else:
        df_train_aligned = df_train.copy()

    # Verify column intersection
    ames_cols = set(df_ames_aligned.columns)
    train_cols = set(df_train_aligned.columns)
    
    common_cols = list(ames_cols.intersection(train_cols))
    logger.info("Number of overlapping features: %d", len(common_cols))

    # Keep only the common columns in both dataframes to ensure safe concatenation
    df_ames_aligned = df_ames_aligned[common_cols]
    df_train_aligned = df_train_aligned[common_cols]

    # Concatenate both dataframes
    df_merged = pd.concat([df_ames_aligned, df_train_aligned], ignore_index=True)
    logger.info("Combined row count before deduplication: %d", len(df_merged))

    # Deduplicate based on features (everything except target SalePrice if they are identical)
    # Since train.csv is a subset of the full AmesHousing.csv, almost all train.csv rows are duplicates.
    features_only = [col for col in common_cols if col != "SalePrice"]
    
    # We drop duplicates keeping the first occurrence
    df_merged_dedup = df_merged.drop_duplicates(subset=features_only, keep="first")
    logger.info("Final row count after deduplication: %d", len(df_merged_dedup))

    # Save to a new file
    df_merged_dedup.to_csv(OUTPUT_PATH, index=False)
    logger.info("Successfully saved merged and deduplicated dataset to %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
