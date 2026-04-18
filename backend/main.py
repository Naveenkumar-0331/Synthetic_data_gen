# File: backend/main.py
"""
SynData Guard — Main API Server
FastAPI application with endpoints for upload, analysis, generation,
privacy testing, bias detection, and AI-powered insights.

REFACTORED: DP applied AFTER fidelity evaluation, fidelity breakdown in response.
"""
import math
import asyncio
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
import shutil
import os
import pandas as pd

from data_analyzer import analyze_dataset
from models import train_and_generate, get_model_info, ALL_MODEL_TYPES, list_saved_models, generate_from_saved
from trainer import get_accuracy_report, generate_ai_summary
from ai_brain import get_ai_analysis, chat_with_data, explain_results, recommend_epsilon
from privacy_tester import run_privacy_tests
from bias_detector import detect_bias
from dp_engine import get_dp_summary

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="SynData Guard API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "storage/uploads"
MODEL_DIR = "storage/models"
OUTPUT_DIR = "storage/outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- REAL-TIME JOB TRACKER ---
JOB_STATUS = {}
# --- RESULTS CACHE ---
RESULTS_CACHE = {}


def sanitize_for_json(data):
    """Recursively replace NaN/Inf with safe values for JSON serialization."""
    if isinstance(data, float):
        if math.isnan(data):
            return 0.0
        if math.isinf(data):
            return 0.0
    elif isinstance(data, dict):
        return {k: sanitize_for_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_for_json(v) for v in data]
    return data


# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def home():
    return {"message": "SynData Guard System Active", "version": "3.0.0"}


@app.get("/models")
def list_models():
    """Return all available model types and their metadata."""
    return {"models": get_model_info()}


# --- SAVED MODELS ---
@app.get("/saved_models")
def get_saved_models():
    """List all previously trained & saved models available for generation."""
    return {"models": list_saved_models()}


@app.post("/generate_from_model")
async def generate_from_model(
    model_name: str = Body(...),
    rows: int = Body(...),
):
    """
    Generate synthetic data from a previously saved model (no retraining).
    Returns the same result payload as /generate_advanced.
    """
    job_id = f"saved_{model_name}"

    try:
        JOB_STATUS[job_id] = {"step": f"Loading saved model '{model_name}'...", "progress": 10}

        csv_path, synthetic_df = await run_in_threadpool(
            generate_from_saved, model_name, rows
        )

        # --- Fidelity Evaluation ---
        JOB_STATUS[job_id] = {"step": "Evaluating Fidelity Score via SDMetrics...", "progress": 40}

        # Try to find the original upload file for comparison
        # Model name pattern: <original_filename>_<model_type>
        parts = model_name.rsplit("_", 1)
        original_filename = parts[0] + ".csv" if len(parts) > 1 else model_name + ".csv"
        original_path = os.path.join(UPLOAD_DIR, original_filename)

        accuracy, chart_data, per_column_scores, multi_chart_data, fidelity_breakdown = 0, [], {}, [], {}
        privacy_results, bias_results = None, None

        if os.path.exists(original_path):
            accuracy, chart_data, per_column_scores, multi_chart_data, fidelity_breakdown = await run_in_threadpool(
                get_accuracy_report, original_path, synthetic_df
            )

            JOB_STATUS[job_id] = {"step": "Running Adversarial Privacy Tests...", "progress": 60}
            real_df = pd.read_csv(original_path)
            privacy_results = await run_in_threadpool(run_privacy_tests, real_df, synthetic_df)

            JOB_STATUS[job_id] = {"step": "Detecting Distribution Bias...", "progress": 75}
            bias_results = await run_in_threadpool(detect_bias, real_df, synthetic_df)
        else:
            logger.warning(f"Original file not found at {original_path} — skipping fidelity/privacy/bias.")

        JOB_STATUS[job_id] = {"step": "Finalizing payload...", "progress": 100}

        model_type = parts[1] if len(parts) > 1 else "unknown"
        safe_csv_path = csv_path.replace("\\", "/")

        result_payload = {
            "status": "Success",
            "model_type": model_type,
            "model_name": model_name,
            "rows_generated": rows,
            "accuracy_score": sanitize_for_json(accuracy),
            "fidelity_breakdown": sanitize_for_json(fidelity_breakdown),
            "per_column_scores": sanitize_for_json(per_column_scores),
            "ai_summary": f"Generated {rows} rows from saved model '{model_name}' (no retraining needed).",
            "ai_explanation": None,
            "chart_data": sanitize_for_json(chart_data),
            "multi_chart_data": sanitize_for_json(multi_chart_data),
            "sample_data": sanitize_for_json(synthetic_df.head(5).to_dict(orient="records")),
            "privacy_results": sanitize_for_json(privacy_results) if privacy_results else None,
            "bias_results": sanitize_for_json(bias_results) if bias_results else None,
            "dp_report": None,
            "download_url": f"http://localhost:8000/download?path={safe_csv_path}"
        }

        RESULTS_CACHE[job_id] = result_payload
        return result_payload

    except Exception as e:
        JOB_STATUS[job_id] = {"step": "Error occurred!", "progress": 0}
        logger.error(f"Generate from model error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# --- STATUS ENDPOINT ---
@app.get("/status/{filename}")
async def get_status(filename: str):
    return JOB_STATUS.get(filename, {"step": "Initializing...", "progress": 0})


# --- UPLOAD ---
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    analysis_report = analyze_dataset(file_path)
    if "error" in analysis_report:
        raise HTTPException(status_code=400, detail=analysis_report["error"])

    return analysis_report


# --- COMBINED ANALYSIS (PII + AI) ---
@app.post("/analyze")
async def analyze_endpoint(filename: str = Body(..., embed=True)):
    """Combined endpoint: PII scan + Gemini AI analysis."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    # PII + structural analysis
    structural = analyze_dataset(file_path)

    # AI analysis
    ai_insight = get_ai_analysis(file_path)

    # Epsilon recommendation
    epsilon_rec = await run_in_threadpool(recommend_epsilon, file_path)

    return {
        "structural_analysis": structural,
        "ai_response": ai_insight,
        "epsilon_recommendation": epsilon_rec
    }


# --- AI ANALYSIS (backward compatible) ---
@app.post("/analyze_ai")
async def analyze_with_ai(filename: str = Body(..., embed=True)):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    ai_insight = get_ai_analysis(file_path)
    return {"ai_response": ai_insight}


# --- CHAT ---
@app.post("/chat")
async def chat_endpoint(filename: str = Body(...), message: str = Body(...)):
    file_path = os.path.join(UPLOAD_DIR, filename)
    response = chat_with_data(message, file_path)
    return {"response": response}


# --- GENERATION (FULL PIPELINE) ---
@app.post("/generate_advanced")
async def generate_advanced(
    filename: str = Body(...),
    model_type: str = Body(...),
    rows: int = Body(...),
    frozen_cols: list = Body([]),
    removed_cols: list = Body([]),
    epsilon: float = Body(0.0)
):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    if model_type not in ALL_MODEL_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown model type: {model_type}. Available: {ALL_MODEL_TYPES}")

    job_id = filename  # Use filename as job ID for backward compatibility

    try:
        # Step 1: Training & Generation (DP is applied inside models.py ONLY if epsilon > 0)
        # But we want fidelity BEFORE DP — so pass epsilon=0 here, apply DP later
        JOB_STATUS[job_id] = {"step": f"Training {model_type.upper()} Neural Network...", "progress": 10}

        csv_path, synthetic_df, _ = await run_in_threadpool(
            train_and_generate, file_path, model_type, rows, frozen_cols, removed_cols, 0.0  # NO DP YET
        )

        # Step 2: Fidelity Evaluation (on clean synthetic data, BEFORE DP)
        JOB_STATUS[job_id] = {"step": "Evaluating Fidelity Score via SDMetrics...", "progress": 55}
        accuracy, chart_data, per_column_scores, multi_chart_data, fidelity_breakdown = await run_in_threadpool(
            get_accuracy_report, file_path, synthetic_df
        )

        # Step 3: Privacy Testing (on clean synthetic data)
        JOB_STATUS[job_id] = {"step": "Running Adversarial Privacy Tests...", "progress": 70}
        real_df = pd.read_csv(file_path)
        privacy_results = await run_in_threadpool(run_privacy_tests, real_df, synthetic_df)

        # Step 4: Bias Detection
        JOB_STATUS[job_id] = {"step": "Detecting Distribution Bias...", "progress": 80}
        bias_results = await run_in_threadpool(detect_bias, real_df, synthetic_df)

        # Step 5: Apply DP NOW (after evaluation, if epsilon > 0)
        dp_report = None
        if epsilon > 0:
            JOB_STATUS[job_id] = {"step": f"Applying Differential Privacy (epsilon={epsilon})...", "progress": 85}
            from dp_engine import apply_dp_safe
            synthetic_df, noise_report = apply_dp_safe(synthetic_df, epsilon, frozen_cols)
            dp_report = get_dp_summary(epsilon, noise_report)

            # Re-save the DP-protected output
            output_filename = os.path.basename(file_path)
            csv_path = os.path.join(OUTPUT_DIR, f"synthetic_{output_filename}")
            synthetic_df.to_csv(csv_path, index=False)

        # Step 6: AI Summary & Explanation
        JOB_STATUS[job_id] = {"step": "Consulting AI Analyst...", "progress": 90}
        safe_accuracy = sanitize_for_json(accuracy)
        safe_chart_data = sanitize_for_json(chart_data)
        safe_per_column = sanitize_for_json(per_column_scores)
        safe_multi_chart = sanitize_for_json(multi_chart_data)
        safe_fidelity_breakdown = sanitize_for_json(fidelity_breakdown)
        safe_sample_data = sanitize_for_json(synthetic_df.head(5).to_dict(orient="records"))
        safe_privacy = sanitize_for_json(privacy_results)
        safe_bias = sanitize_for_json(bias_results)
        safe_dp = sanitize_for_json(dp_report) if dp_report else None

        ai_summary_text = await run_in_threadpool(
            generate_ai_summary, safe_accuracy, model_type
        )

        # AI Explanation of combined results
        ai_explanation = await run_in_threadpool(
            explain_results, safe_accuracy, safe_privacy, safe_bias, model_type, safe_dp
        )

        # Step 7: Finalize
        JOB_STATUS[job_id] = {"step": "Finalizing payload...", "progress": 100}

        safe_csv_path = csv_path.replace("\\", "/")

        result_payload = {
            "status": "Success",
            "model_type": model_type,
            "rows_generated": rows,
            "accuracy_score": safe_accuracy,
            "fidelity_breakdown": safe_fidelity_breakdown,
            "per_column_scores": safe_per_column,
            "ai_summary": ai_summary_text,
            "ai_explanation": ai_explanation,
            "chart_data": safe_chart_data,
            "multi_chart_data": safe_multi_chart,
            "sample_data": safe_sample_data,
            "privacy_results": safe_privacy,
            "bias_results": safe_bias,
            "dp_report": safe_dp,
            "download_url": f"http://localhost:8000/download?path={safe_csv_path}"
        }

        # Cache results
        RESULTS_CACHE[job_id] = result_payload

        return result_payload

    except Exception as e:
        JOB_STATUS[job_id] = {"step": "Error occurred!", "progress": 0}
        logger.error(f"Generation Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# --- RESULTS (cached) ---
@app.get("/results/{job_id}")
async def get_results(job_id: str):
    """Retrieve cached results for a completed job."""
    if job_id not in RESULTS_CACHE:
        raise HTTPException(status_code=404, detail="Results not found. Job may not be complete yet.")
    return RESULTS_CACHE[job_id]


# --- DOWNLOAD ---
@app.get("/download")
async def download_file(path: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type='text/csv', filename=os.path.basename(path))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)