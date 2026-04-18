# File: backend/config.py
"""
Centralized Training Configuration for SynData Guard.
All hyperparameters, paths, and model selection rules in one place.
"""
import os

# ==========================================
# DIRECTORY PATHS
# ==========================================
MODEL_DIR = "storage/models"
OUTPUT_DIR = "storage/outputs"
UPLOAD_DIR = "storage/uploads"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ==========================================
# SDV MODEL TRAINING CONFIGURATION
# ==========================================
CTGAN_CONFIG = {
    "epochs": 1000,
    "verbose": True,
}

TVAE_CONFIG = {
    "epochs": 1000,
}

COPULAGAN_CONFIG = {
    "epochs": 1000,
    "verbose": True,
}

GAUSSIAN_CONFIG = {
    # GaussianCopula is statistical — no epochs needed
}

# ==========================================
# CUSTOM MODEL CONFIGURATION
# ==========================================
DIFFUSION_CONFIG = {
    "n_steps": 100,
    "hidden_dim": 256,
    "learning_rate": 0.005,
    "n_epochs": 200,
}

TABDDPM_CONFIG = {
    "n_steps": 100,
    "hidden_dim": 256,
    "learning_rate": 0.005,
    "n_epochs": 400,
}

GREAT_CONFIG = {
    # GReaT uses statistical tables — no epochs
}

# ==========================================
# HYBRID MODEL CONFIGURATION
# ==========================================
# Hybrid now trains a single CTGAN on the full dataset
# with explicit metadata typing per column.
HYBRID_CONFIG = {
    "epochs": 1000,
    "verbose": True,
}

# ==========================================
# DIFFERENTIAL PRIVACY
# ==========================================
DP_CONFIG = {
    "default_epsilon": 1.0,
    "min_epsilon": 0.1,
    "max_epsilon": 10.0,
    "sensitivity_percentile_low": 5,
    "sensitivity_percentile_high": 95,
}

# ==========================================
# DATA QUALITY THRESHOLDS
# ==========================================
MAX_NULL_RATIO = 0.3  # Reject datasets with >30% overall nulls
SMALL_DATASET_WARNING_THRESHOLD = 500  # Warn if dataset has fewer rows

# ==========================================
# ADAPTIVE BATCH SIZE
# ==========================================
def get_adaptive_batch_size(data_size: int) -> int:
    """Return adaptive batch size: min(500, data_size)."""
    return min(500, max(10, data_size))
