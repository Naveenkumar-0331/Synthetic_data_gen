# File: backend/ai_brain.py
"""
AI Brain Module for SynData Guard.
Integrates Google Gemini AI for:
- Dataset analysis and model recommendation
- Chat with data
- Result explanation
- Epsilon recommendation
"""
import google.generativeai as genai
import pandas as pd
import os
import json
import logging

logger = logging.getLogger(__name__)

API_KEY = os.getenv("gemini_api_key")

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel('gemini-flash-lite-latest')


def get_ai_analysis(file_path):
    """Analyze dataset and return recommendations as JSON."""
    try:
        df = pd.read_csv(file_path)
        columns = list(df.columns)
        sample = df.head(3).to_string()

        prompt = f"""
        Act as a Senior Data Scientist.
        Dataset Columns: {columns}
        Sample Data:
        {sample}

        Analyze this and return a VALID JSON string (NO MARKDOWN, NO ```json tags) with these exact keys:
        1. "dataset_topic": Short description of what this data is.
        2. "model_recommendation": Which model (TVAE, CTGAN, CopulaGAN, GaussianCopula, Hybrid, Diffusion, or GReaT) is best and why?
        3. "privacy_constraints": List of sensitive columns to watch out for.
        4. "recommended_epsilon": A number between 0.1 and 10.0 for differential privacy. Lower for sensitive data, higher for non-sensitive.
        5. "column_classifications": A JSON object mapping each column name to one of: "identifier", "quasi_identifier", "sensitive", "non_sensitive"
        """
        response = model.generate_content(prompt)

        # Clean up any markdown formatting the AI might add
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        return clean_text

    except Exception as e:
        logger.error(f"AI Analysis Error: {e}")
        return json.dumps({
            "dataset_topic": "Error during analysis",
            "model_recommendation": "Manual Check Required",
            "privacy_constraints": f"AI Error: {str(e)}",
            "recommended_epsilon": 1.0,
            "column_classifications": {}
        })


def chat_with_data(user_message, file_path):
    """Chat with AI about the dataset."""
    try:
        df = pd.read_csv(file_path)
        columns = list(df.columns)
        dtypes = df.dtypes.to_string()
        stats = df.describe().to_string()

        prompt = f"""
        Context: Dataset with columns {columns}.
        Column types: {dtypes}
        Basic statistics: {stats}
        User Question: "{user_message}"
        Answer simply and helpfully as a Data Privacy & Analytics Assistant.
        If the user asks about privacy, reference PII detection and differential privacy.
        If the user asks about models, explain CTGAN vs TVAE vs CopulaGAN vs Diffusion.
        """
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Chat Error: {e}")
        return f"I'm having trouble thinking right now. Error: {str(e)}"


def explain_results(accuracy_score, privacy_results, bias_results, model_type, dp_report=None):
    """
    Generate an AI-powered explanation of generation results.
    Combines fidelity, privacy, and bias analysis into one narrative.
    """
    try:
        prompt = f"""
        Act as an AI Data Privacy Expert. Analyze these synthetic data generation results and give a concise, 
        professional summary in 3-4 sentences. NO MARKDOWN.

        Model Used: {model_type}
        Fidelity Score: {accuracy_score}%
        Privacy Test Results: {json.dumps(privacy_results) if privacy_results else 'Not run'}
        Bias Detection Results: {json.dumps(bias_results) if bias_results else 'Not run'}
        Differential Privacy: {json.dumps(dp_report) if dp_report else 'Not applied'}

        Cover: data quality, privacy safety, any bias concerns, and recommended next steps.
        """
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        logger.error(f"Explain Results Error: {e}")
        return f"Synthetic data generated with {accuracy_score}% fidelity using {model_type}."


def recommend_epsilon(file_path):
    """
    Use AI to recommend an appropriate epsilon value based on data sensitivity.
    """
    try:
        df = pd.read_csv(file_path)
        columns = list(df.columns)
        sample = df.head(3).to_string()

        prompt = f"""
        Act as a Differential Privacy Expert.
        Dataset Columns: {columns}
        Sample Data:
        {sample}

        Based on the sensitivity of this data, recommend an epsilon value (float between 0.1 and 10.0).
        Return ONLY a JSON object (NO MARKDOWN) with keys:
        - "epsilon": the recommended value
        - "reasoning": one sentence explaining why
        """
        response = model.generate_content(prompt)
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_text)
    except Exception as e:
        logger.error(f"Epsilon Recommendation Error: {e}")
        return {"epsilon": 1.0, "reasoning": "Default value — could not analyze data sensitivity."}