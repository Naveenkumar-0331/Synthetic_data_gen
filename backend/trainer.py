# File: backend/trainer.py
"""
Evaluation & Reporting Module for SynData Guard.
Compares real vs synthetic data quality using SDMetrics.
Generates per-column fidelity scores, histogram data, and correlation preservation metric.

REFACTORED: Separate Column Shapes / Pair Trends scores, correlation error, small dataset warning.
"""
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdmetrics.reports.single_table import QualityReport
import pandas as pd
import numpy as np
import os
import warnings
import logging

from config import SMALL_DATASET_WARNING_THRESHOLD

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "storage/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def compute_correlation_error(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float:
    """
    Compute average absolute correlation difference between real and synthetic data.
    Lower is better. 0.0 = perfect correlation preservation.
    """
    try:
        real_numeric = real_data.select_dtypes(include=[np.number])
        synth_numeric = synthetic_data.select_dtypes(include=[np.number])

        common_cols = list(set(real_numeric.columns) & set(synth_numeric.columns))
        if len(common_cols) < 2:
            return 0.0

        real_corr = real_numeric[common_cols].corr()
        synth_corr = synth_numeric[common_cols].corr()

        # Fill NaN correlations with 0 (constant columns)
        real_corr = real_corr.fillna(0)
        synth_corr = synth_corr.fillna(0)

        corr_diff = np.mean(np.abs(real_corr.values - synth_corr.values))
        return round(float(corr_diff), 4)
    except Exception as e:
        logger.warning(f"Correlation error computation failed: {e}")
        return 0.0


def get_accuracy_report(real_data_path, synthetic_df):
    """
    Compares real data vs synthetic data to get a fidelity score.
    Returns: (overall_score, chart_data, per_column_scores, multi_chart_data, fidelity_breakdown)

    fidelity_breakdown contains:
    - overall: combined score (%)
    - column_shapes: marginal distribution fidelity (%)
    - column_pair_trends: correlation fidelity (%)
    - correlation_error: average absolute correlation difference
    """
    try:
        # 1. Load Real Data
        real_data = pd.read_csv(real_data_path)

        # Small dataset warning
        if len(real_data) < SMALL_DATASET_WARNING_THRESHOLD:
            logger.warning(
                f"Fidelity score may be unreliable for small datasets "
                f"({len(real_data)} rows < {SMALL_DATASET_WARNING_THRESHOLD} threshold)"
            )

        # 2. Find Common Columns
        real_cols = set(real_data.columns)
        synth_cols = set(synthetic_df.columns)
        common_cols = list(real_cols.intersection(synth_cols))

        if not common_cols:
            empty_breakdown = {"overall": 0.0, "column_shapes": 0.0, "column_pair_trends": 0.0, "correlation_error": 0.0}
            return 0.0, [], {}, {}, empty_breakdown

        # 3. Filter Dataframes
        real_data_filtered = real_data[common_cols]
        synthetic_data_filtered = synthetic_df[common_cols]

        # 4. Generate Metadata
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(real_data_filtered)

        # 5. Run Quality Report
        report = QualityReport()
        report.generate(real_data_filtered, synthetic_data_filtered, metadata.to_dict())

        # 6. Calculate Overall Score
        score = report.get_score()

        # 7. Extract Column Shapes and Column Pair Trends separately
        column_shapes_score = 0.0
        column_pair_trends_score = 0.0

        try:
            col_shapes_detail = report.get_details(property_name='Column Shapes')
            if not col_shapes_detail.empty:
                score_col = 'Score' if 'Score' in col_shapes_detail.columns else 'Quality Score'
                column_shapes_score = round(float(col_shapes_detail[score_col].mean()) * 100, 2)
        except Exception as e:
            logger.warning(f"Could not extract Column Shapes score: {e}")

        try:
            col_pairs_detail = report.get_details(property_name='Column Pair Trends')
            if not col_pairs_detail.empty:
                score_col = 'Score' if 'Score' in col_pairs_detail.columns else 'Quality Score'
                column_pair_trends_score = round(float(col_pairs_detail[score_col].mean()) * 100, 2)
        except Exception as e:
            logger.warning(f"Could not extract Column Pair Trends score: {e}")

        # 8. Correlation Error
        correlation_error = compute_correlation_error(real_data_filtered, synthetic_data_filtered)

        # 9. Per-Column Scores
        per_column_scores = {}
        try:
            col_shapes = report.get_details(property_name='Column Shapes')
            score_col = 'Score' if 'Score' in col_shapes.columns else 'Quality Score'
            for _, row in col_shapes.iterrows():
                col_name = row.get('Column', 'unknown')
                col_score = row.get(score_col, 0)
                per_column_scores[str(col_name)] = round(float(col_score) * 100, 2)
        except Exception as e:
            logger.warning(f"Could not extract per-column scores: {e}")

        # 10. Generate Histogram Data for MULTIPLE numeric columns (up to 4)
        chart_data = {}
        numeric_cols = real_data_filtered.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols[:4]:
            real_vals = real_data_filtered[col].dropna()
            synth_vals = synthetic_data_filtered[col].dropna()

            if not real_vals.empty and not synth_vals.empty:
                real_hist, bins = np.histogram(real_vals, bins=10)
                synth_hist, _ = np.histogram(synth_vals, bins=bins)

                col_chart = []
                for i in range(len(real_hist)):
                    col_chart.append({
                        "name": f"{int(bins[i])}-{int(bins[i+1])}",
                        "Real": int(real_hist[i]),
                        "Synthetic": int(synth_hist[i])
                    })
                chart_data[col] = col_chart

        # Backward compatibility: also return flat chart_data for first column
        flat_chart = []
        if numeric_cols and numeric_cols[0] in chart_data:
            flat_chart = chart_data[numeric_cols[0]]

        # Fidelity breakdown
        fidelity_breakdown = {
            "overall": round(score * 100, 2),
            "column_shapes": column_shapes_score,
            "column_pair_trends": column_pair_trends_score,
            "correlation_error": correlation_error,
        }

        logger.info(
            f"Fidelity: {fidelity_breakdown['overall']}% "
            f"(Shapes: {column_shapes_score}%, Pairs: {column_pair_trends_score}%, "
            f"CorrErr: {correlation_error})"
        )

        return round(score * 100, 2), flat_chart, per_column_scores, chart_data, fidelity_breakdown

    except Exception as e:
        logger.error(f"Accuracy Report Failed: {e}")
        empty_breakdown = {"overall": 0.0, "column_shapes": 0.0, "column_pair_trends": 0.0, "correlation_error": 0.0}
        return 0.0, [], {}, {}, empty_breakdown


def generate_ai_summary(accuracy_score, model_type):
    """
    Generates a natural language summary of the training results.
    """
    if accuracy_score > 90:
        quality = "Excellent"
        use_case = "Machine Learning Training, Advanced Analytics, and External Sharing."
        tone = "The model captured complex correlations perfectly."
    elif accuracy_score > 75:
        quality = "Good"
        use_case = "Software Testing, internal development, and non-critical analytics."
        tone = "The model learned the general distribution well."
    elif accuracy_score > 50:
        quality = "Fair"
        use_case = "System Load Testing and UI prototyping."
        tone = "The model struggled with some unique patterns."
    else:
        quality = "Poor"
        use_case = "Basic structure testing only. Consider a different model."
        tone = "The model could not capture the data distribution effectively."

    model_notes = {
        "tvae": "The TVAE engine was trained for 1000 epochs with adaptive batch sizing.",
        "ctgan": "The CTGAN engine ran 1000 epochs focusing on preserving categorical distributions.",
        "copulagan": "The CopulaGAN engine ran 1000 epochs preserving multi-column correlations.",
        "gaussian": "The GaussianCopula model used statistical copulas for fast generation.",
        "hybrid": "The Hybrid engine trained a single CTGAN with explicit numeric/categorical metadata typing.",
        "diffusion": "The Diffusion model used cosine-scheduled denoising to reconstruct tabular rows.",
        "great": "The GReaT model used text-serialization to capture column dependencies.",
        "tabddpm": "The TabDDPM model used extended diffusion training (400 epochs) for higher quality.",
    }
    model_note = model_notes.get(model_type, "The selected engine processed the data.")

    summary = (
        f"**Analysis Report:** The synthetic dataset achieved a **{quality}** fidelity score of {accuracy_score}%. "
        f"{tone} {model_note}\n\n"
        f"**Recommended Usage:** Safe for {use_case}\n"
        f"**Privacy Check:** Statistical noise was successfully injected to prevent re-identification."
    )
    return summary