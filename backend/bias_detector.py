# File: backend/bias_detector.py
"""
Bias Detection Module for SynData Guard.
Detects statistical disparity between real and synthetic data distributions.
Uses chi-squared tests for categorical and KS tests for numerical columns.
"""
import pandas as pd
import numpy as np
from scipy import stats
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def detect_categorical_bias(real_series: pd.Series, synth_series: pd.Series, col_name: str) -> dict:
    """
    Compare categorical distributions using chi-squared test.
    Returns bias report for a single categorical column.
    """
    try:
        real_counts = real_series.value_counts(normalize=True)
        synth_counts = synth_series.value_counts(normalize=True)
        
        # Align categories
        all_categories = list(set(real_counts.index) | set(synth_counts.index))
        real_freq = [real_counts.get(cat, 0) for cat in all_categories]
        synth_freq = [synth_counts.get(cat, 0) for cat in all_categories]
        
        # Chi-squared test (need raw counts, not proportions)
        real_raw = [int(f * len(real_series)) for f in real_freq]
        synth_raw = [int(f * len(synth_series)) for f in synth_freq]
        
        # Avoid zero-count issues
        real_raw = [max(r, 1) for r in real_raw]
        synth_raw = [max(s, 1) for s in synth_raw]
        
        chi2, p_value = stats.chisquare(synth_raw, f_exp=real_raw)
        
        # KL Divergence
        real_prob = np.array(real_freq) + 1e-10
        synth_prob = np.array(synth_freq) + 1e-10
        real_prob = real_prob / real_prob.sum()
        synth_prob = synth_prob / synth_prob.sum()
        kl_div = float(stats.entropy(synth_prob, real_prob))
        
        # Determine bias level
        if p_value > 0.05 and kl_div < 0.1:
            bias_level = "Low"
            status = "PASS"
        elif p_value > 0.01 or kl_div < 0.3:
            bias_level = "Medium"
            status = "WARNING"
        else:
            bias_level = "High"
            status = "FAIL"
        
        return {
            "column": col_name,
            "type": "categorical",
            "chi_squared": round(float(chi2), 4),
            "p_value": round(float(p_value), 6),
            "kl_divergence": round(kl_div, 4),
            "bias_level": bias_level,
            "status": status,
            "top_categories": {
                "real": {str(k): round(float(v), 4) for k, v in real_counts.head(5).items()},
                "synthetic": {str(k): round(float(v), 4) for k, v in synth_counts.head(5).items()}
            }
        }
    except Exception as e:
        logger.error(f"Categorical bias detection failed for '{col_name}': {e}")
        return {"column": col_name, "type": "categorical", "bias_level": "Unknown", "status": "ERROR", "detail": str(e)}


def detect_numerical_bias(real_series: pd.Series, synth_series: pd.Series, col_name: str) -> dict:
    """
    Compare numerical distributions using Kolmogorov-Smirnov test.
    Returns bias report for a single numerical column.
    """
    try:
        real_clean = real_series.dropna().astype(float)
        synth_clean = synth_series.dropna().astype(float)
        
        if len(real_clean) < 5 or len(synth_clean) < 5:
            return {"column": col_name, "type": "numerical", "bias_level": "Unknown", "status": "SKIP", "detail": "Not enough data"}
        
        # KS Test
        ks_stat, ks_p_value = stats.ks_2samp(real_clean, synth_clean)
        
        # Mean and std comparison
        real_mean = float(real_clean.mean())
        synth_mean = float(synth_clean.mean())
        real_std = float(real_clean.std())
        synth_std = float(synth_clean.std())
        
        mean_diff_pct = abs(real_mean - synth_mean) / (abs(real_mean) + 1e-10) * 100
        
        # Determine bias level
        if ks_p_value > 0.05 and mean_diff_pct < 10:
            bias_level = "Low"
            status = "PASS"
        elif ks_p_value > 0.01 or mean_diff_pct < 25:
            bias_level = "Medium"
            status = "WARNING"
        else:
            bias_level = "High"
            status = "FAIL"
        
        return {
            "column": col_name,
            "type": "numerical",
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_p_value), 6),
            "mean_diff_percent": round(mean_diff_pct, 2),
            "real_stats": {"mean": round(real_mean, 4), "std": round(real_std, 4)},
            "synthetic_stats": {"mean": round(synth_mean, 4), "std": round(synth_std, 4)},
            "bias_level": bias_level,
            "status": status
        }
    except Exception as e:
        logger.error(f"Numerical bias detection failed for '{col_name}': {e}")
        return {"column": col_name, "type": "numerical", "bias_level": "Unknown", "status": "ERROR", "detail": str(e)}


def detect_bias(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict:
    """
    Run bias detection across all common columns between real and synthetic datasets.
    Returns a consolidated bias report.
    """
    logger.info("Running bias detection...")
    
    common_cols = list(set(real_df.columns) & set(synthetic_df.columns))
    if not common_cols:
        return {"overall_bias": "Unknown", "columns": [], "detail": "No common columns found"}
    
    column_reports = []
    
    for col in common_cols:
        is_numeric = pd.api.types.is_numeric_dtype(real_df[col])
        
        if is_numeric and real_df[col].nunique() > 10:
            report = detect_numerical_bias(real_df[col], synthetic_df[col], col)
        else:
            report = detect_categorical_bias(
                real_df[col].astype(str), 
                synthetic_df[col].astype(str), 
                col
            )
        column_reports.append(report)
    
    # Overall assessment
    bias_levels = [r.get("bias_level", "Unknown") for r in column_reports]
    high_count = bias_levels.count("High")
    medium_count = bias_levels.count("Medium")
    
    if high_count > 0:
        overall = "High"
        overall_status = "FAIL"
        summary = f"{high_count} column(s) show significant distribution bias."
    elif medium_count > 0:
        overall = "Medium"
        overall_status = "WARNING"
        summary = f"{medium_count} column(s) have moderate distribution differences."
    else:
        overall = "Low"
        overall_status = "PASS"
        summary = "Synthetic data distributions closely match real data."
    
    return {
        "overall_bias": overall,
        "overall_status": overall_status,
        "summary": summary,
        "total_columns_tested": len(column_reports),
        "high_bias_count": high_count,
        "medium_bias_count": medium_count,
        "columns": column_reports
    }
