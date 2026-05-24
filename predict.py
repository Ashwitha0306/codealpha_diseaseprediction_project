"""
predict.py
==========
Loads saved model bundles and provides a clean predict() function
that returns probability and risk level.  Used by app.py.
"""

import os
import pickle
import numpy as np

MODEL_DIR = "models"

_cache: dict = {}   # simple in-memory cache so we don't reload every call


def _load_bundle(disease_key: str) -> dict:
    if disease_key not in _cache:
        path = os.path.join(MODEL_DIR, f"{disease_key}_bundle.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found: {path}\n"
                "Please run:  python train_model.py"
            )
        with open(path, "rb") as f:
            _cache[disease_key] = pickle.load(f)
    return _cache[disease_key]


def predict_disease(disease_key: str, input_dict: dict) -> dict:
    """
    Parameters
    ----------
    disease_key : "heart" | "diabetes" | "cancer"
    input_dict  : {feature_name: value, ...}

    Returns
    -------
    {
      "prediction": 0 or 1,
      "probability": float (0–100),
      "risk_level": "Low" | "Moderate" | "High",
      "model_name": str,
      "model_accuracy": float,
    }
    """
    bundle = _load_bundle(disease_key)
    model   = bundle["model"]
    scaler  = bundle["scaler"]
    features = bundle["features"]

    # Build input array in the correct feature order
    row = np.array([input_dict.get(f, 0) for f in features], dtype=float).reshape(1, -1)
    row_scaled = scaler.transform(row)

    pred = int(model.predict(row_scaled)[0])
    prob = float(model.predict_proba(row_scaled)[0][1]) * 100   # probability of positive class

    if prob < 35:
        risk = "Low"
    elif prob < 65:
        risk = "Moderate"
    else:
        risk = "High"

    return {
        "prediction":     pred,
        "probability":    round(prob, 1),
        "risk_level":     risk,
        "model_name":     bundle["name"],
        "model_accuracy": bundle["accuracy"],
    }


def get_model_results(disease_key: str) -> dict:
    """Return stored evaluation results for all models."""
    bundle = _load_bundle(disease_key)
    return bundle.get("results", {})


def get_best_model_info(disease_key: str) -> tuple:
    bundle = _load_bundle(disease_key)
    return bundle["name"], bundle["accuracy"]


if __name__ == "__main__":
    # Quick sanity check
    sample_heart = {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 140,
        "chol": 250, "fbs": 0, "restecg": 1, "thalach": 145,
        "exang": 1, "oldpeak": 2.5, "slope": 1, "ca": 1, "thal": 3.0,
        "chol_risk": 1,
    }
    try:
        res = predict_disease("heart", sample_heart)
        print("Heart prediction:", res)
    except FileNotFoundError as e:
        print(e)
