
from pathlib import Path

import joblib
from flask import Flask, jsonify, request


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "ticket_classifier.joblib"


def load_model():
    """Load the trained vectorizer and classifier."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python src/train_model.py' first."
        )

    model_bundle = joblib.load(MODEL_PATH)

    if not isinstance(model_bundle, dict):
        raise ValueError("Invalid model file format.")

    if "vectorizer" not in model_bundle or "classifier" not in model_bundle:
        raise ValueError("Model file is missing required components.")

    return model_bundle["vectorizer"], model_bundle["classifier"]


def create_app(model_bundle=None):
    """Create and configure the Flask application."""
    app = Flask(__name__)

    try:
        if model_bundle is None:
            vectorizer, classifier = load_model()
        else:
            vectorizer = model_bundle["vectorizer"]
            classifier = model_bundle["classifier"]

    except (FileNotFoundError, ValueError, KeyError) as error:
        raise RuntimeError(f"Unable to initialize prediction API: {error}") from error

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "healthy",
            "message": "AutoFix prediction API is running."
        }), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        if not request.is_json:
            return jsonify({
                "error": "Content-Type must be application/json."
            }), 400

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Request body must be a valid JSON object."
            }), 400

        ticket_text = data.get("ticket_text")

        if not isinstance(ticket_text, str):
            return jsonify({
                "error": "'ticket_text' is required and must be a string."
            }), 400

        ticket_text = ticket_text.strip()

        if not ticket_text:
            return jsonify({
                "error": "'ticket_text' cannot be empty."
            }), 400

        try:
            features = vectorizer.transform([ticket_text])
            prediction = classifier.predict(features)[0]

            return jsonify({
                "predicted_category": str(prediction),
                "ticket_text": ticket_text
            }), 200

        except (ValueError, TypeError) as error:
            app.logger.exception("Prediction failed.")
            return jsonify({
                "error": f"Unable to process ticket: {error}"
            }), 500

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
