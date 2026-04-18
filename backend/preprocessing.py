# File: backend/preprocessing.py
"""
Data Preprocessing Pipeline for SynData Guard.
Applies MinMaxScaler to numeric columns before training custom models (Diffusion, GReaT).
Stores scaler state for inverse transform after generation.
SDV models handle their own preprocessing internally — this is for custom models only.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    MinMaxScaler-based preprocessor for tabular data.
    Scales numeric columns to [0, 1] range for stable GAN/Diffusion training.
    Preserves categorical columns untouched.
    """

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.numeric_cols = []
        self.categorical_cols = []
        self.original_dtypes = {}
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the scaler on the dataset and transform numeric columns.
        Returns a new DataFrame with scaled numerics and untouched categoricals.
        """
        df_out = df.copy()

        for col in df.columns:
            self.original_dtypes[col] = df[col].dtype
            if pd.api.types.is_numeric_dtype(df[col]):
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)

        if self.numeric_cols:
            df_out[self.numeric_cols] = df_out[self.numeric_cols].fillna(0)
            scaled = self.scaler.fit_transform(df_out[self.numeric_cols].values)
            df_out[self.numeric_cols] = scaled

        self.is_fitted = True
        logger.info(f"Preprocessor: Scaled {len(self.numeric_cols)} numeric columns to [0,1]")
        return df_out

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reverse the scaling on numeric columns.
        Restores original value ranges and integer dtypes.
        """
        if not self.is_fitted:
            logger.warning("Preprocessor not fitted — returning data as-is")
            return df

        df_out = df.copy()

        # Only inverse-transform columns that exist and were scaled
        cols_to_inverse = [c for c in self.numeric_cols if c in df_out.columns]

        if cols_to_inverse:
            # Build a full-width array matching the scaler's expected shape
            placeholder = np.zeros((len(df_out), len(self.numeric_cols)))
            for i, col in enumerate(self.numeric_cols):
                if col in df_out.columns:
                    placeholder[:, i] = df_out[col].values

            inversed = self.scaler.inverse_transform(placeholder)

            for i, col in enumerate(self.numeric_cols):
                if col in df_out.columns:
                    df_out[col] = inversed[:, i]
                    # Restore integer types
                    if self.original_dtypes.get(col) in [np.int64, np.int32, np.int16]:
                        df_out[col] = df_out[col].round().astype(self.original_dtypes[col])

        logger.info(f"Preprocessor: Inverse-transformed {len(cols_to_inverse)} columns")
        return df_out


def validate_data_quality(df: pd.DataFrame) -> None:
    """
    Check data quality before training.
    Raises ValueError if dataset is too sparse (>30% nulls overall).
    """
    null_ratio = df.isnull().mean().mean()
    if null_ratio > 0.3:
        raise ValueError(
            f"Dataset is too sparse for reliable synthesis: "
            f"{null_ratio:.1%} null values. Clean the data or impute missing values first."
        )
    if len(df) < 10:
        raise ValueError(
            f"Dataset too small ({len(df)} rows). Need at least 10 rows for synthesis."
        )
    logger.info(f"Data quality OK: {len(df)} rows, {null_ratio:.1%} null ratio")
