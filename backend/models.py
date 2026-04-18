# File: backend/models.py
"""
Model Registry & Training Pipeline for SynData Guard.
Supports: CTGAN, TVAE, CopulaGAN, GaussianCopula, Diffusion, GReaT, TabDDPM, Hybrid

REFACTORED: Proper epochs, redesigned hybrid, NN-based freezing, model persistence.
"""
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, GaussianCopulaSynthesizer, CopulaGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import os
import pickle
import hashlib
import warnings
import logging

from config import (
    CTGAN_CONFIG, TVAE_CONFIG, COPULAGAN_CONFIG, GAUSSIAN_CONFIG,
    HYBRID_CONFIG, DIFFUSION_CONFIG, TABDDPM_CONFIG,
    MODEL_DIR, OUTPUT_DIR, get_adaptive_batch_size,
)
from preprocessing import DataPreprocessor, validate_data_quality
from diffusion_model import train_diffusion
from great_model import train_great
from dp_engine import apply_dp_safe, get_dp_summary

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Registry of SDV-based models
SDV_MODELS = {
    "tvae": TVAESynthesizer,
    "ctgan": CTGANSynthesizer,
    "gaussian": GaussianCopulaSynthesizer,
    "copulagan": CopulaGANSynthesizer,
}

# All model types the system supports
ALL_MODEL_TYPES = ["tvae", "ctgan", "gaussian", "copulagan", "diffusion", "great", "tabddpm", "hybrid"]


# ==========================================
# MODEL INFO (for frontend)
# ==========================================
def get_model_info():
    """Return metadata about all available models for the frontend."""
    return [
        {"id": "hybrid", "name": "Hybrid (Auto-Select)", "description": "Single CTGAN with explicit numeric/categorical metadata typing. Best overall balance.", "speed": "Medium", "quality": "High"},
        {"id": "tvae", "name": "TVAE", "description": "Tabular Variational Autoencoder. 1000 epochs, adaptive batch size.", "speed": "Fast", "quality": "Good"},
        {"id": "ctgan", "name": "CTGAN", "description": "Conditional Tabular GAN. 1000 epochs, excels at complex distributions.", "speed": "Medium", "quality": "High"},
        {"id": "copulagan", "name": "CopulaGAN", "description": "Copula-based GAN. 1000 epochs, preserves multi-column correlations.", "speed": "Medium", "quality": "High"},
        {"id": "gaussian", "name": "GaussianCopula", "description": "Statistical copula model. Very fast, good for simple datasets.", "speed": "Very Fast", "quality": "Good"},
        {"id": "diffusion", "name": "Diffusion (TabDDPM)", "description": "Denoising diffusion model with cosine schedule. 200 epochs.", "speed": "Slow", "quality": "Experimental"},
        {"id": "great", "name": "GReaT", "description": "Text-serialization approach. Captures complex column dependencies.", "speed": "Medium", "quality": "Experimental"},
        {"id": "tabddpm", "name": "TabDDPM", "description": "Extended diffusion model. 400 epochs for higher quality.", "speed": "Slow", "quality": "Experimental"},
    ]


# ==========================================
# MODEL PERSISTENCE
# ==========================================
def save_model(model, model_name: str) -> tuple:
    """
    Save a trained SDV model to disk as .pkl.
    Returns (file_path, sha256_hash).
    """
    file_path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    with open(file_path, "wb") as f:
        pickle.dump(model, f)

    # Compute integrity hash
    file_hash = hash_model(file_path)
    # Save hash alongside
    hash_path = os.path.join(MODEL_DIR, f"{model_name}.sha256")
    with open(hash_path, "w") as f:
        f.write(file_hash)

    logger.info(f"Model saved: {file_path} (SHA256: {file_hash[:16]}...)")
    return file_path, file_hash


def load_model(model_name: str):
    """
    Load a previously saved SDV model from disk.
    Verifies SHA256 hash integrity before loading.
    """
    file_path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
    hash_path = os.path.join(MODEL_DIR, f"{model_name}.sha256")

    if not os.path.exists(file_path):
        logger.warning(f"No saved model found at {file_path}")
        return None

    # Verify integrity
    if os.path.exists(hash_path):
        with open(hash_path, "r") as f:
            expected_hash = f.read().strip()
        actual_hash = hash_model(file_path)
        if actual_hash != expected_hash:
            logger.error(f"Model integrity check FAILED for {file_path}")
            return None
        logger.info(f"Model integrity verified for {file_path}")

    with open(file_path, "rb") as f:
        model = pickle.load(f)

    logger.info(f"Model loaded from {file_path}")
    return model


def hash_model(file_path: str) -> str:
    """Compute SHA256 hash of a model file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def list_saved_models() -> list:
    """
    Scan MODEL_DIR for saved .pkl models and return metadata for each.
    Returns a list of dicts: {name, file_size_mb, sha256, modified_date}.
    """
    from datetime import datetime
    saved = []
    if not os.path.exists(MODEL_DIR):
        return saved

    for fname in os.listdir(MODEL_DIR):
        if not fname.endswith(".pkl"):
            continue

        model_name = fname.replace(".pkl", "")
        file_path = os.path.join(MODEL_DIR, fname)
        hash_path = os.path.join(MODEL_DIR, f"{model_name}.sha256")

        file_size = os.path.getsize(file_path)
        modified = datetime.fromtimestamp(os.path.getmtime(file_path)).strftime("%Y-%m-%d %H:%M")

        sha = ""
        if os.path.exists(hash_path):
            with open(hash_path, "r") as f:
                sha = f.read().strip()

        saved.append({
            "name": model_name,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "sha256": sha[:16] + "..." if sha else "N/A",
            "modified_date": modified,
        })

    return saved


def generate_from_saved(model_name: str, rows_to_generate: int) -> tuple:
    """
    Load a previously saved model and generate synthetic data without retraining.
    Returns (csv_path, synthetic_df).
    Raises ValueError if model cannot be loaded.
    """
    model = load_model(model_name)
    if model is None:
        raise ValueError(f"Could not load model '{model_name}'. File missing or integrity check failed.")

    logger.info(f"Generating {rows_to_generate} rows from saved model '{model_name}'...")
    synthetic_data = model.sample(num_rows=rows_to_generate)

    output_path = os.path.join(OUTPUT_DIR, f"saved_{model_name}_{rows_to_generate}rows.csv")
    synthetic_data.to_csv(output_path, index=False)
    logger.info(f"Saved generated data to {output_path}")

    return output_path, synthetic_data


# ==========================================
# SDV MODEL FACTORY
# ==========================================
def get_sdv_model(model_type: str, metadata: SingleTableMetadata, data_size: int):
    """
    Create a properly configured SDV model with explicit epochs and adaptive batch size.
    """
    batch_size = get_adaptive_batch_size(data_size)

    if model_type == "ctgan":
        return CTGANSynthesizer(
            metadata,
            epochs=CTGAN_CONFIG["epochs"],
            batch_size=batch_size,
            verbose=CTGAN_CONFIG["verbose"],
        )
    elif model_type == "tvae":
        return TVAESynthesizer(
            metadata,
            epochs=TVAE_CONFIG["epochs"],
            batch_size=batch_size,
        )
    elif model_type == "copulagan":
        return CopulaGANSynthesizer(
            metadata,
            epochs=COPULAGAN_CONFIG["epochs"],
            batch_size=batch_size,
            verbose=COPULAGAN_CONFIG["verbose"],
        )
    elif model_type == "gaussian":
        return GaussianCopulaSynthesizer(metadata)
    else:
        raise ValueError(f"Unknown SDV model type: {model_type}")


# ==========================================
# SDV MODEL TRAINING
# ==========================================
def _train_sdv_model(data: pd.DataFrame, model_type: str, rows_to_generate: int) -> tuple:
    """
    Train an SDV-based synthesizer with proper configuration and generate data.
    Returns (synthetic_df, trained_model).
    """
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data)

    model = get_sdv_model(model_type, metadata, len(data))

    logger.info(f"Training {model_type.upper()} model ({len(data)} rows)...")
    model.fit(data)

    logger.info(f"Generating {rows_to_generate} rows with {model_type.upper()}...")
    synthetic_data = model.sample(num_rows=rows_to_generate)

    return synthetic_data, model


# ==========================================
# REDESIGNED HYBRID MODEL
# ==========================================
def _train_hybrid(data: pd.DataFrame, rows_to_generate: int) -> tuple:
    """
    Redesigned Hybrid Model:
    Trains a SINGLE CTGAN on the full dataset with explicit metadata typing.
    Each column is explicitly marked as 'numerical' or 'categorical',
    preserving cross-column correlations (unlike the old split-concat approach).
    """
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data)

    # Explicitly type each column for optimal CTGAN handling
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]) and data[col].nunique() > 10:
            metadata.update_column(column_name=col, sdtype="numerical")
            logger.info(f"Hybrid: Column '{col}' -> numerical")
        elif pd.api.types.is_numeric_dtype(data[col]) and data[col].nunique() <= 10:
            metadata.update_column(column_name=col, sdtype="categorical")
            logger.info(f"Hybrid: Column '{col}' -> categorical (low cardinality numeric)")
        else:
            metadata.update_column(column_name=col, sdtype="categorical")
            logger.info(f"Hybrid: Column '{col}' -> categorical")

    batch_size = get_adaptive_batch_size(len(data))

    model = CTGANSynthesizer(
        metadata,
        epochs=HYBRID_CONFIG["epochs"],
        batch_size=batch_size,
        verbose=HYBRID_CONFIG["verbose"],
    )

    logger.info(f"Hybrid: Training single CTGAN on entire dataset ({len(data)} rows, {len(data.columns)} cols)...")
    model.fit(data)

    logger.info(f"Hybrid: Generating {rows_to_generate} rows...")
    synthetic_data = model.sample(num_rows=rows_to_generate)

    return synthetic_data, model


# ==========================================
# NN-BASED COLUMN FREEZING
# ==========================================
def apply_column_freezing(real_df: pd.DataFrame, synth_df: pd.DataFrame, frozen_cols: list) -> pd.DataFrame:
    """
    Distribution-aware column freezing using Nearest Neighbors.
    For each synthetic row, finds the closest real row by non-frozen columns,
    then copies frozen column values from that real row.

    This preserves P(frozen | other_columns) ≈ original conditional distribution.
    """
    if not frozen_cols:
        return synth_df

    non_frozen = [c for c in real_df.columns if c not in frozen_cols and c in synth_df.columns]

    if not non_frozen:
        logger.warning("No non-frozen columns available for NN matching — falling back to random sampling")
        for col in frozen_cols:
            if col in real_df.columns and col in synth_df.columns:
                synth_df[col] = np.random.choice(real_df[col].values, size=len(synth_df), replace=True)
        return synth_df

    # Encode all columns to numeric for NN distance computation
    real_encoded = _encode_for_nn(real_df[non_frozen])
    synth_encoded = _encode_for_nn(synth_df[non_frozen])

    nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nn.fit(real_encoded)

    distances, indices = nn.kneighbors(synth_encoded)

    for col in frozen_cols:
        if col in real_df.columns and col in synth_df.columns:
            synth_df[col] = real_df.iloc[indices.flatten()][col].values

    logger.info(f"Column freezing applied via NN matching: {frozen_cols}")
    return synth_df


def _encode_for_nn(df: pd.DataFrame) -> np.ndarray:
    """Encode a DataFrame to numeric for NearestNeighbors."""
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object' or df_encoded[col].dtype.name == 'category':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    df_encoded = df_encoded.fillna(0)
    return df_encoded.values.astype(np.float64)


# ==========================================
# MASTER TRAINING FUNCTION
# ==========================================
def train_and_generate(file_path, model_type, rows_to_generate, frozen_cols=[], removed_cols=[], epsilon=0.0):
    """
    Master training function.
    1. Loads data & validates quality
    2. Removes unwanted columns
    3. Trains selected model (with proper config)
    4. Generates data
    5. Applies NN-based column freezing
    6. Saves model with integrity hash
    7. Applies differential privacy ONLY if epsilon > 0 (after fidelity eval in main.py)
    8. Saves output CSV

    Returns: (csv_path, synthetic_df, dp_report)
    """
    # 1. Load Data
    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV: {e}")

    # 1b. Validate data quality
    validate_data_quality(data)

    # 2. Remove Columns (if any)
    valid_removed = [c for c in removed_cols if c not in frozen_cols and c in data.columns]
    if valid_removed:
        data = data.drop(columns=valid_removed, errors='ignore')
        logger.info(f"Removed columns: {valid_removed}")

    # 3. Train & Generate based on model type
    trained_model = None

    if model_type in SDV_MODELS:
        synthetic_data, trained_model = _train_sdv_model(data, model_type, rows_to_generate)
    elif model_type == "hybrid":
        synthetic_data, trained_model = _train_hybrid(data, rows_to_generate)
    elif model_type in ("diffusion", "tabddpm"):
        config = TABDDPM_CONFIG if model_type == "tabddpm" else DIFFUSION_CONFIG
        synthetic_data = train_diffusion(
            data, rows_to_generate,
            n_epochs=config["n_epochs"],
            n_steps=config["n_steps"],
            hidden_dim=config["hidden_dim"],
            learning_rate=config["learning_rate"],
        )
    elif model_type == "great":
        synthetic_data = train_great(data, rows_to_generate)
    else:
        # Default to TVAE
        logger.warning(f"Unknown model type '{model_type}', falling back to TVAE")
        synthetic_data, trained_model = _train_sdv_model(data, "tvae", rows_to_generate)

    # 4. Apply NN-based Column Freezing
    if frozen_cols:
        logger.info(f"Applying NN-based column freezing: {frozen_cols}")
        synthetic_data = apply_column_freezing(data, synthetic_data, frozen_cols)

    # 5. Save Model (if SDV-based)
    if trained_model is not None:
        model_name = f"{os.path.splitext(os.path.basename(file_path))[0]}_{model_type}"
        try:
            save_model(trained_model, model_name)
        except Exception as e:
            logger.warning(f"Could not save model: {e}")

    # 6. Apply Differential Privacy (if epsilon > 0)
    dp_report = None
    if epsilon > 0:
        logger.info(f"Applying differential privacy with epsilon={epsilon}")
        synthetic_data, noise_report = apply_dp_safe(synthetic_data, epsilon, frozen_cols)
        dp_report = get_dp_summary(epsilon, noise_report)

    # 7. Save Output
    filename = os.path.basename(file_path)
    output_path = os.path.join(OUTPUT_DIR, f"synthetic_{filename}")
    synthetic_data.to_csv(output_path, index=False)

    return output_path, synthetic_data, dp_report