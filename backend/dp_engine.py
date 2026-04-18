# File: backend/dp_engine.py
"""
Differential Privacy Engine for SynData Guard.
Applies calibrated Laplace noise to numeric columns based on epsilon parameter.
Lower epsilon = more privacy (more noise), higher epsilon = less noise (more utility).

REFACTORED: Percentile-clipped sensitivity, safe DP separation, frozen column awareness.
"""
import pandas as pd
import numpy as np
import logging
from config import DP_CONFIG

logger = logging.getLogger(__name__)


def laplace_noise(scale, size):
    """Generate Laplace-distributed noise."""
    return np.random.laplace(loc=0, scale=scale, size=size)


def compute_sensitivity(series):
    """
    Compute the sensitivity of a numeric column using percentile clipping.
    Clips at 5th and 95th percentiles to avoid outlier-inflated sensitivity.
    Sensitivity = P95 - P5.
    """
    low_pct = DP_CONFIG["sensitivity_percentile_low"]
    high_pct = DP_CONFIG["sensitivity_percentile_high"]

    lower = np.percentile(series.dropna(), low_pct)
    upper = np.percentile(series.dropna(), high_pct)
    sensitivity = upper - lower

    if sensitivity == 0:
        sensitivity = 1.0  # Avoid division by zero
    return float(sensitivity)


def apply_dp(df: pd.DataFrame, epsilon: float = 1.0) -> tuple:
    """
    Apply differential privacy noise to all numeric columns in the DataFrame.
    Uses percentile-clipped sensitivity for stability.

    Parameters:
        df: The synthetic DataFrame to protect
        epsilon: Privacy budget (0.1 = very private, 10.0 = minimal noise)

    Returns:
        (DataFrame with noise, noise_report dict)
    """
    if epsilon <= 0:
        raise ValueError("Epsilon must be positive")

    dp_df = df.copy()
    numeric_cols = dp_df.select_dtypes(include=[np.number]).columns.tolist()

    noise_report = {}

    for col in numeric_cols:
        sensitivity = compute_sensitivity(dp_df[col])
        scale = sensitivity / epsilon

        noise = laplace_noise(scale=scale, size=len(dp_df))
        dp_df[col] = dp_df[col] + noise

        # Preserve integer types if original was integer
        if df[col].dtype in [np.int64, np.int32, np.int16]:
            dp_df[col] = dp_df[col].round().astype(df[col].dtype)

        noise_report[col] = {
            "sensitivity": round(sensitivity, 4),
            "noise_scale": round(scale, 4),
            "mean_noise_added": round(float(np.mean(np.abs(noise))), 4)
        }
        logger.info(f"DP applied to '{col}': sensitivity={sensitivity:.4f}, scale={scale:.4f}")

    return dp_df, noise_report


def apply_dp_safe(df: pd.DataFrame, epsilon: float, frozen_cols: list = None) -> tuple:
    """
    Safe DP application that skips frozen columns.
    Frozen columns should not receive noise — they were intentionally preserved.

    Parameters:
        df: The synthetic DataFrame to protect
        epsilon: Privacy budget
        frozen_cols: List of column names to skip (default: None)

    Returns:
        (DataFrame with noise, noise_report dict)
    """
    if epsilon <= 0:
        raise ValueError("Epsilon must be positive")

    frozen_cols = frozen_cols or []

    dp_df = df.copy()
    numeric_cols = dp_df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude frozen columns from noise injection
    cols_to_noise = [c for c in numeric_cols if c not in frozen_cols]

    noise_report = {}

    for col in cols_to_noise:
        sensitivity = compute_sensitivity(dp_df[col])
        scale = sensitivity / epsilon

        noise = laplace_noise(scale=scale, size=len(dp_df))
        dp_df[col] = dp_df[col] + noise

        # Preserve integer types
        if df[col].dtype in [np.int64, np.int32, np.int16]:
            dp_df[col] = dp_df[col].round().astype(df[col].dtype)

        noise_report[col] = {
            "sensitivity": round(sensitivity, 4),
            "noise_scale": round(scale, 4),
            "mean_noise_added": round(float(np.mean(np.abs(noise))), 4)
        }
        logger.info(f"DP applied to '{col}': sensitivity={sensitivity:.4f}, scale={scale:.4f}")

    if frozen_cols:
        skipped = [c for c in frozen_cols if c in numeric_cols]
        if skipped:
            logger.info(f"DP skipped frozen columns: {skipped}")

    return dp_df, noise_report


def get_dp_summary(epsilon: float, noise_report: dict) -> dict:
    """
    Generate a human-readable summary of the DP application.
    """
    if epsilon <= 0.5:
        privacy_level = "Maximum Privacy"
        description = "Heavy noise injection. Data utility is reduced but re-identification is virtually impossible."
    elif epsilon <= 1.0:
        privacy_level = "Strong Privacy"
        description = "Balanced noise. Good privacy protection with reasonable data utility."
    elif epsilon <= 5.0:
        privacy_level = "Moderate Privacy"
        description = "Light noise injection. Data remains highly useful with basic privacy guarantees."
    else:
        privacy_level = "Minimal Privacy"
        description = "Very light noise. Data utility is preserved but privacy protection is limited."

    return {
        "epsilon": epsilon,
        "privacy_level": privacy_level,
        "description": description,
        "columns_affected": len(noise_report),
        "noise_details": noise_report
    }
