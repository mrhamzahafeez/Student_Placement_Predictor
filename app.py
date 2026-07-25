"""
Student Performance Predictor - Flask Application
=================================================
Production-ready Flask app with .env support, validation, and error handling.
"""

import os
import math
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "student-performance-predictor-secret-key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

MODEL_ARTIFACT = None

FEATURE_NAMES = ["IQ", "SSC_Marks", "FSC_Marks", "CGPA", "Communication_Skills"]

VALIDATION_RULES = {
    "IQ": {"min": 70, "max": 150, "label": "IQ"},
    "SSC_Marks": {"min": 40, "max": 100, "label": "SSC Marks"},
    "FSC_Marks": {"min": 40, "max": 100, "label": "FSC Marks"},
    "CGPA": {"min": 0.0, "max": 4.0, "label": "CGPA"},
    "Communication_Skills": {"min": 1, "max": 10, "label": "Communication Skills"},
}


def load_model():
    global MODEL_ARTIFACT
    try:
        if os.path.exists(MODEL_PATH):
            MODEL_ARTIFACT = joblib.load(MODEL_PATH)
            print(f"[OK] Model loaded from {MODEL_PATH}")
            print(f"     Model type: {MODEL_ARTIFACT['model_name']}")
        else:
            print(f"[WARN] Model file not found at {MODEL_PATH}")
            print("       Run train_model.py first to generate the model.")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")


def validate_input(data):
    errors = []
    validated = {}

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

        input_values = [validated[f] for f in FEATURE_NAMES]
        input_df = pd.DataFrame([input_values], columns=FEATURE_NAMES)

        model = MODEL_ARTIFACT["model"]
        scaler = MODEL_ARTIFACT["scaler"]
        label_encoder = MODEL_ARTIFACT["label_encoder"]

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

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"An unexpected error occurred: {str(e)}",
        }), 500


@app.errorhandler(404)
def not_found(error):
    return render_template("index.html"), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({"success": False, "error": "Internal server error."}), 500


if __name__ == "__main__":
    load_model()
    debug = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug)
