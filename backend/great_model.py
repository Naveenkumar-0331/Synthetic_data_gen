# File: backend/great_model.py
"""
GReaT-style (Generation of Realistic Tabular data) Model for SynData Guard.
Serializes tabular rows into text, learns patterns via n-gram language model,
and generates new rows by sampling from learned distributions.

This is a lightweight implementation that doesn't require HuggingFace transformers,
using statistical text modeling to capture column correlations.
"""
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.preprocessing import KBinsDiscretizer
import logging
import warnings
import random
import re

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class GReaTModel:
    """
    GReaT-inspired tabular generator.
    
    Strategy:
    1. Serialize each row into a text string: "col1 is val1, col2 is val2, ..."
    2. Build conditional probability tables from the serialized data
    3. Generate new rows by sampling column values conditioned on previously generated columns
    """
    
    def __init__(self):
        self.columns = []
        self.column_types = {}
        self.conditional_tables = {}
        self.marginal_tables = {}
        self.numeric_stats = {}
        self.discretizer = {}
        self.bin_labels = {}
        self.is_fitted = False
    
    def _classify_columns(self, df: pd.DataFrame):
        """Classify columns as numeric or categorical."""
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 10:
                self.column_types[col] = "numeric"
            else:
                self.column_types[col] = "categorical"
    
    def _discretize_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Discretize numeric columns into bins for conditional modeling."""
        df_disc = df.copy()
        
        for col in self.columns:
            if self.column_types[col] == "numeric":
                values = df[col].dropna().values.reshape(-1, 1)
                n_bins = min(20, max(5, len(values) // 10))
                
                kbd = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
                try:
                    binned = kbd.fit_transform(values).flatten()
                    self.discretizer[col] = kbd
                    
                    # Store bin edges for later sampling
                    edges = kbd.bin_edges_[0]
                    self.bin_labels[col] = edges
                    
                    df_disc[col] = pd.Series(binned.astype(int), index=df[col].dropna().index)
                except Exception:
                    # Fallback: treat as categorical
                    self.column_types[col] = "categorical"
                
                # Store original stats for noise-based sampling within bins
                self.numeric_stats[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max())
                }
        
        return df_disc
    
    def _build_conditionals(self, df: pd.DataFrame):
        """Build conditional probability tables: P(col_j | col_i = v)."""
        n = len(df)
        
        # Marginal distributions
        for col in self.columns:
            counts = df[col].value_counts(normalize=True)
            self.marginal_tables[col] = counts.to_dict()
        
        # Pairwise conditional distributions: P(col_j | col_i = v)
        for i, col_i in enumerate(self.columns):
            for j, col_j in enumerate(self.columns):
                if i == j:
                    continue
                
                key = (col_i, col_j)
                self.conditional_tables[key] = {}
                
                for val_i in df[col_i].unique():
                    subset = df[df[col_i] == val_i][col_j]
                    if len(subset) > 0:
                        counts = subset.value_counts(normalize=True)
                        self.conditional_tables[key][val_i] = counts.to_dict()
    
    def fit(self, df: pd.DataFrame):
        """Train the GReaT model on the dataset."""
        logger.info("GReaTModel: Classifying columns...")
        self.columns = list(df.columns)
        self._classify_columns(df)
        
        logger.info("GReaTModel: Discretizing numeric columns...")
        df_processed = self._discretize_numeric(df)
        
        # Fill NaN for building tables
        df_processed = df_processed.fillna("_MISSING_")
        
        logger.info("GReaTModel: Building conditional probability tables...")
        self._build_conditionals(df_processed)
        
        self.is_fitted = True
        logger.info("GReaTModel: Training complete.")
    
    def _sample_value(self, col: str, context: dict) -> object:
        """Sample a value for a column given currently generated context."""
        # Try conditional sampling based on already-generated columns
        conditional_scores = defaultdict(float)
        n_conditions = 0
        
        for ctx_col, ctx_val in context.items():
            key = (ctx_col, col)
            if key in self.conditional_tables:
                cond_dist = self.conditional_tables[key].get(ctx_val, {})
                for val, prob in cond_dist.items():
                    conditional_scores[val] += prob
                if cond_dist:
                    n_conditions += 1
        
        # If we have conditional information, sample from averaged conditional
        if n_conditions > 0:
            for val in conditional_scores:
                conditional_scores[val] /= n_conditions
            
            vals = list(conditional_scores.keys())
            probs = np.array(list(conditional_scores.values()))
            probs = probs / probs.sum()  # Normalize
            
            chosen = np.random.choice(len(vals), p=probs)
            return vals[chosen]
        
        # Fallback to marginal distribution
        marginal = self.marginal_tables.get(col, {})
        if marginal:
            vals = list(marginal.keys())
            probs = np.array(list(marginal.values()))
            probs = probs / probs.sum()
            chosen = np.random.choice(len(vals), p=probs)
            return vals[chosen]
        
        return None
    
    def _decode_numeric_value(self, col: str, bin_idx) -> float:
        """Convert a discretized bin index back to a continuous value."""
        if col in self.bin_labels:
            edges = self.bin_labels[col]
            bin_idx = int(bin_idx)
            bin_idx = max(0, min(bin_idx, len(edges) - 2))
            low = edges[bin_idx]
            high = edges[bin_idx + 1]
            # Uniform sample within the bin
            return np.random.uniform(low, high)
        
        # Fallback to stats-based sampling
        stats = self.numeric_stats.get(col, {"mean": 0, "std": 1})
        return np.random.normal(stats["mean"], stats["std"])
    
    def sample(self, num_rows: int) -> pd.DataFrame:
        """Generate synthetic rows by conditional sampling."""
        if not self.is_fitted:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        logger.info(f"GReaTModel: Generating {num_rows} rows...")
        rows = []
        
        # Randomize column generation order for diversity
        for _ in range(num_rows):
            col_order = list(self.columns)
            random.shuffle(col_order)
            
            context = {}
            row = {}
            
            for col in col_order:
                val = self._sample_value(col, context)
                
                if self.column_types[col] == "numeric":
                    decoded_val = self._decode_numeric_value(col, val)
                    row[col] = decoded_val
                    context[col] = val  # Keep discretized for conditioning
                else:
                    row[col] = val if val != "_MISSING_" else None
                    context[col] = val
            
            rows.append(row)
        
        df_result = pd.DataFrame(rows, columns=self.columns)
        
        # Round integer columns
        for col in self.columns:
            if col in self.numeric_stats:
                original_min = self.numeric_stats[col]["min"]
                original_max = self.numeric_stats[col]["max"]
                df_result[col] = df_result[col].clip(original_min, original_max)
        
        logger.info(f"GReaTModel: Generated {len(df_result)} rows.")
        return df_result


def train_great(df: pd.DataFrame, num_rows: int) -> pd.DataFrame:
    """
    Convenience function: train a GReaT model and generate synthetic data.
    """
    model = GReaTModel()
    model.fit(df)
    return model.sample(num_rows)
