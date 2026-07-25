"""
Student Performance Predictor - Flask Application
=================================================
Production-ready Flask app with automatic model loading,
detailed logging, validation, and error handling.

Compatible with: Gunicorn, Railway, Render, PythonAnywhere, Flask Dev Server.
"""

import os
import sys
import math
import traceback
import joblib
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple, List
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "student-performance-predictor-secret-key")

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH: str = os.path.join(BASE_DIR, "model.pkl")

MODEL_ARTIFACT: Optional[Dict[str, Any]] = None

FEATURE_NAMES: List[str] = ["IQ", "SSC_Marks", "FSC_Marks", "CGPA", "Communication_Skills"]

VALIDATION_RULES: Dict[str, Dict[str, Any]] = {
    "IQ": {"min": 70, "max": 150, "label": "IQ"},
    "SSC_Marks": {"min": 40, "max": 100, "label": "SSC Marks"},
    "FSC_Marks": {"min": 40, "max": 100, "label": "FSC Marks"},
    "CGPA": {"min": 0.0, "max": 4.0, "label": "CGPA"},
    "Communication_Skills": {"min": 1, "max": 10, "label": "Communication Skills"},
}

REQUIRED_ARTIFACT_KEYS: List[str] = ["model", "scaler", "label_encoder", "feature_names", "model_name"]


def log_startup_banner() -> None:
    """Print detailed startup diagnostics."""
    print("=" * 50)
    print("Loading ML Model...")
    print(f"BASE_DIR:\n  {BASE_DIR}")
    print(f"MODEL_PATH:\n  {MODEL_PATH}")
    print(f"Model file exists: {os.path.exists(MODEL_PATH)}")

    print("\nFiles in BASE_DIR:")
    try:
        for entry in os.listdir(BASE_DIR):
            print(f"  - {entry}")
    except OSError as e:
        print(f"  Could not list directory: {e}")

    print(f"\nCurrent working directory:\n  {os.getcwd()}")
    print("=" * 50)


def validate_model_artifact(artifact: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Validate that the loaded model artifact contains all required components.

    Returns:
        Tuple of (is_valid, error_message).
    """
    if artifact is None:
        return False, "Model artifact is None."

    for key in REQUIRED_ARTIFACT_KEYS:
        if key not in artifact:
            return False, f"Missing required key in model artifact: '{key}'"

    if artifact["model"] is None:
        return False, "Model component is None."
    if artifact["scaler"] is None:
        return False, "Scaler component is None."
    if artifact["label_encoder"] is None:
        return False, "Label encoder component is None."

    return True, ""


def load_model() -> None:
    """
    Load the ML model from disk and validate it.
    Logs detailed diagnostics on success or failure.
    """
    global MODEL_ARTIFACT

    log_startup_banner()

    try:
        if not os.path.exists(MODEL_PATH):
            print(f"\n[WARN] Model file not found at: {MODEL_PATH}")
            print("       Run train_model.py first to generate the model.")
            print("       The app will start but predictions will not work.")
            return

        MODEL_ARTIFACT = joblib.load(MODEL_PATH)

        is_valid, error_msg = validate_model_artifact(MODEL_ARTIFACT)
        if not is_valid:
            print(f"\n[ERROR] Model validation failed: {error_msg}")
            print("       Re-run train_model.py to regenerate a valid model.pkl.")
            MODEL_ARTIFACT = None
            return

        print(f"\n[OK] Model loaded successfully")
        print(f"     Model: {MODEL_ARTIFACT['model_name']}")
        print(f"     Keys: {', '.join(MODEL_ARTIFACT.keys())}")
        print("=" * 50)

    except Exception:
        print("\n[ERROR] Failed to load model:")
        traceback.print_exc()
        MODEL_ARTIFACT = None


def validate_input(data: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
    """
    Validate incoming prediction request data against defined rules.

    Returns:
        Tuple of (validated_values_dict, list_of_error_messages).
    """
    errors: List[str] = []
    validated: Dict[str, float] = {}

    for feature, rules in VALIDATION_RULES.items():
        value = data.get(feature)

        if value is None or str(value).strip() == "":
            errors.append(f"{rules['label']} is required.")
            continue

        try:
            num_value = float(value)
        except (ValueError, TypeError):
            errors.append(f"{rules['label']} must be a valid number.")
            continue

        if math.isnan(num_value) or math.isinf(num_value):
            errors.append(f"{rules['label']} cannot be NaN or Infinity.")
            continue

        if num_value < 0:
            errors.append(f"{rules['label']} cannot be negative.")
            continue

        if num_value > 1e6:
            errors.append(f"{rules['label']} value is too large.")
            continue

        if num_value < rules["min"] or num_value > rules["max"]:
            errors.append(f"{rules['label']} must be between {rules['min']} and {rules['max']}.")
            continue

        validated[feature] = num_value

    return validated, errors


def get_model_components() -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[str]]:
    """
    Safely extract model components from the loaded artifact.

    Returns:
        Tuple of (model, scaler, label_encoder, error_message).
    """
    if MODEL_ARTIFACT is None:
        return None, None, None, "Model not loaded. Please train the model first."

    model = MODEL_ARTIFACT.get("model")
    scaler = MODEL_ARTIFACT.get("scaler")
    label_encoder = MODEL_ARTIFACT.get("label_encoder")

    missing = []
    if model is None:
        missing.append("model")
    if scaler is None:
        missing.append("scaler")
    if label_encoder is None:
        missing.append("label_encoder")

    if missing:
        return None, None, None, f"Model artifact is incomplete. Missing: {', '.join(missing)}"

    return model, scaler, label_encoder, None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if MODEL_ARTIFACT is None:
            return jsonify({
                "success": False,
                "error": "Model not loaded. Please train the model first.",
            }), 500

        if not request.is_json:
            return jsonify({
                "success": False,
                "error": "Request must be JSON.",
            }), 400

        data = request.get_json()

        validated, errors = validate_input(data)
        if errors:
            return jsonify({
                "success": False,
                "error": "; ".join(errors),
            }), 400

        model, scaler, label_encoder, error = get_model_components()
        if error:
            print(f"[ERROR] Prediction failed - {error}")
            traceback.print_exc()
            return jsonify({
                "success": False,
                "error": error,
            }), 500

        input_values = [validated[f] for f in FEATURE_NAMES]
        input_df = pd.DataFrame([input_values], columns=FEATURE_NAMES)

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]

        predicted_label = label_encoder.inverse_transform([prediction])[0]
        confidence = float(max(probabilities)) * 100

        class_probabilities = {}
        for idx, class_label in enumerate(label_encoder.classes_):
            class_probabilities[class_label] = float(probabilities[idx]) * 100

        return jsonify({
            "success": True,
            "prediction": predicted_label,
            "confidence": round(confidence, 1),
            "probabilities": {k: round(v, 1) for k, v in class_probabilities.items()},
        })

    except Exception:
        print("[ERROR] Unexpected error during prediction:")
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": "An unexpected error occurred. Check server logs for details.",
        }), 500


@app.errorhandler(404)
def not_found(error):
    return render_template("index.html"), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({"success": False, "error": "Internal server error."}), 500


load_model()

if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug)
