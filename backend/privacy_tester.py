# File: backend/privacy_tester.py
"""
Privacy & Adversarial Testing Module for SynData Guard.
Implements three attack simulations to measure re-identification risk:
1. Membership Inference Attack
2. Linkage Attack  
3. Attribute Inference Attack
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def _prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all columns to numeric for ML classifiers."""
    df_encoded = df.copy()
    label_encoders = {}
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object' or df_encoded[col].dtype.name == 'category':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            label_encoders[col] = le
    df_encoded = df_encoded.fillna(0)
    return df_encoded


def membership_inference_attack(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict:
    """
    Membership Inference Attack:
    Train a classifier to distinguish real vs synthetic records.
    If accuracy is ~50%, synthetic data is indistinguishable from real (GOOD).
    If accuracy is much higher, synthetic data leaks patterns from training data (BAD).
    """
    try:
        # Find common columns
        common_cols = list(set(real_df.columns) & set(synthetic_df.columns))
        if len(common_cols) < 2:
            return {"score": 0.5, "risk": "Low", "status": "PASS", "detail": "Not enough common columns to test"}
        
        real_sample = real_df[common_cols].head(min(500, len(real_df))).copy()
        synth_sample = synthetic_df[common_cols].head(min(500, len(synthetic_df))).copy()
        
        real_encoded = _prepare_numeric(real_sample)
        synth_encoded = _prepare_numeric(synth_sample)
        
        # Align columns after encoding
        all_cols = list(set(real_encoded.columns) & set(synth_encoded.columns))
        real_encoded = real_encoded[all_cols]
        synth_encoded = synth_encoded[all_cols]
        
        # Label: 1 = real, 0 = synthetic
        real_encoded['_label'] = 1
        synth_encoded['_label'] = 0
        
        combined = pd.concat([real_encoded, synth_encoded], ignore_index=True)
        X = combined.drop('_label', axis=1)
        y = combined['_label']
        
        clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        scores = cross_val_score(clf, X, y, cv=3, scoring='accuracy')
        avg_accuracy = float(np.mean(scores))
        
        # Interpretation
        if avg_accuracy <= 0.55:
            risk = "Low"
            status = "PASS"
            detail = "Synthetic data is nearly indistinguishable from real data."
        elif avg_accuracy <= 0.70:
            risk = "Medium"
            status = "WARNING"
            detail = "Some patterns from real data are detectable in synthetic data."
        else:
            risk = "High"
            status = "FAIL"
            detail = "Synthetic data retains significant patterns from real data — privacy risk."
        
        return {
            "score": round(avg_accuracy * 100, 2),
            "risk": risk,
            "status": status,
            "detail": detail
        }
    except Exception as e:
        logger.error(f"Membership inference attack failed: {e}")
        return {"score": 50.0, "risk": "Unknown", "status": "ERROR", "detail": str(e)}


def linkage_attack(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict:
    """
    Linkage Attack:
    Attempt to match synthetic records back to real records using quasi-identifiers.
    Measures the % of synthetic records that have a near-exact match in the real dataset.
    """
    try:
        common_cols = list(set(real_df.columns) & set(synthetic_df.columns))
        if len(common_cols) < 2:
            return {"score": 0.0, "risk": "Low", "status": "PASS", "detail": "Not enough columns for linkage"}
        
        # Use up to 5 quasi-identifier columns
        quasi_ids = common_cols[:5]
        
        real_sample = real_df[quasi_ids].head(200).copy()
        synth_sample = synthetic_df[quasi_ids].head(200).copy()
        
        # Convert to strings for comparison
        real_keys = set(real_sample.astype(str).apply(lambda row: '||'.join(row), axis=1))
        synth_keys = synth_sample.astype(str).apply(lambda row: '||'.join(row), axis=1)
        
        matches = sum(1 for key in synth_keys if key in real_keys)
        match_rate = (matches / len(synth_keys)) * 100 if len(synth_keys) > 0 else 0
        
        if match_rate <= 5:
            risk = "Low"
            status = "PASS"
            detail = f"Only {match_rate:.1f}% of synthetic records match real records."
        elif match_rate <= 20:
            risk = "Medium"
            status = "WARNING"
            detail = f"{match_rate:.1f}% match rate — some records could be linked back."
        else:
            risk = "High"
            status = "FAIL"
            detail = f"{match_rate:.1f}% match rate — high re-identification risk."
        
        return {
            "score": round(match_rate, 2),
            "risk": risk,
            "status": status,
            "detail": detail
        }
    except Exception as e:
        logger.error(f"Linkage attack failed: {e}")
        return {"score": 0.0, "risk": "Unknown", "status": "ERROR", "detail": str(e)}


def attribute_inference_attack(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict:
    """
    Attribute Inference Attack:
    Train a model on synthetic data to predict a sensitive attribute,
    then test on real data. High accuracy means the synthetic data
    leaks information about sensitive attributes.
    """
    try:
        common_cols = list(set(real_df.columns) & set(synthetic_df.columns))
        if len(common_cols) < 3:
            return {"score": 0.0, "risk": "Low", "status": "PASS", "detail": "Not enough columns for attribute inference"}
        
        # Pick the last column as the "sensitive" target
        target_col = common_cols[-1]
        feature_cols = [c for c in common_cols if c != target_col]
        
        synth_encoded = _prepare_numeric(synthetic_df[common_cols].head(500))
        real_encoded = _prepare_numeric(real_df[common_cols].head(500))
        
        # Align columns
        all_feat_cols = list(set(synth_encoded.columns) & set(real_encoded.columns) - {target_col})
        if not all_feat_cols or target_col not in synth_encoded.columns:
            return {"score": 0.0, "risk": "Low", "status": "PASS", "detail": "Columns could not be aligned for testing"}
        
        X_train = synth_encoded[all_feat_cols]
        y_train = synth_encoded[target_col]
        X_test = real_encoded[all_feat_cols]
        y_test = real_encoded[target_col]
        
        clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
        clf.fit(X_train, y_train)
        accuracy = float(clf.score(X_test, y_test)) * 100
        
        # Baseline: majority class accuracy
        baseline = float(y_test.value_counts().max() / len(y_test)) * 100
        improvement = accuracy - baseline
        
        if improvement <= 5:
            risk = "Low"
            status = "PASS"
            detail = f"Inference accuracy ({accuracy:.1f}%) is near baseline ({baseline:.1f}%)."
        elif improvement <= 15:
            risk = "Medium"
            status = "WARNING"
            detail = f"Inference accuracy ({accuracy:.1f}%) exceeds baseline ({baseline:.1f}%) by {improvement:.1f}%."
        else:
            risk = "High"
            status = "FAIL"
            detail = f"Inference accuracy ({accuracy:.1f}%) greatly exceeds baseline ({baseline:.1f}%) — attribute leakage."
        
        return {
            "score": round(accuracy, 2),
            "risk": risk,
            "status": status,
            "detail": detail,
            "target_column": target_col,
            "baseline_accuracy": round(baseline, 2)
        }
    except Exception as e:
        logger.error(f"Attribute inference attack failed: {e}")
        return {"score": 0.0, "risk": "Unknown", "status": "ERROR", "detail": str(e)}


def run_privacy_tests(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict:
    """
    Run all three privacy attack simulations and return a consolidated report.
    """
    logger.info("Running privacy tests...")
    
    membership = membership_inference_attack(real_df, synthetic_df)
    linkage = linkage_attack(real_df, synthetic_df)
    attribute = attribute_inference_attack(real_df, synthetic_df)
    
    # Overall risk assessment
    risks = [membership["risk"], linkage["risk"], attribute["risk"]]
    if "High" in risks:
        overall_risk = "High"
        overall_status = "FAIL"
    elif "Medium" in risks:
        overall_risk = "Medium"
        overall_status = "WARNING"
    else:
        overall_risk = "Low"
        overall_status = "PASS"
    
    return {
        "overall_risk": overall_risk,
        "overall_status": overall_status,
        "membership_inference": membership,
        "linkage_attack": linkage,
        "attribute_inference": attribute
    }
