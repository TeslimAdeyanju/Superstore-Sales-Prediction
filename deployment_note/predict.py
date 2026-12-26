"""Flask inference API for SuperStore order profitability prediction."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, request

from features import DEFAULT_THRESHOLD, prepare_features, validate_order_payload

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model.bin"


def load_artifact(model_path: Path | str | None = None) -> dict[str, Any]:
    """Load the serialized training artifact containing the sklearn pipeline and threshold."""
    path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    with open(path, "rb") as f_in:
        artifact = pickle.load(f_in)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"Invalid model artifact format in {path}")
    return artifact


def create_app(model_path: Path | str | None = None) -> Flask:
    """Application factory creating the Flask app with loaded model artifact."""
    artifact = load_artifact(model_path)
    pipeline = artifact["pipeline"]
    threshold = float(artifact.get("threshold", DEFAULT_THRESHOLD))

    app = Flask("profit-predictor")

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "threshold": threshold})

    @app.route("/predict", methods=["POST"])
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid or missing JSON request body."}), 400

        try:
            validated = validate_order_payload(payload)
            features_df = prepare_features(pd.DataFrame([validated]))
            probability = float(pipeline.predict_proba(features_df)[0, 1])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(
            {
                "profit_probability": round(probability, 6),
                "profit": bool(probability >= threshold),
                "threshold": threshold,
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "9696"))
    app.run(debug=debug_mode, host="0.0.0.0", port=port)
