import os
import logging

import mlflow
import pandas as pd
from flask import Flask, request, jsonify

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model")

model = None


def load_model():
    global model
    logger.info(f"Loading model from {MODEL_PATH}")
    model = mlflow.pyfunc.load_model(MODEL_PATH)
    logger.info("Model loaded successfully")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    body = request.get_json()
    if not body:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if "instances" in body:
            input_df = pd.DataFrame(body["instances"])
        elif "dataframe_split" in body:
            input_df = pd.DataFrame(**body["dataframe_split"])
        else:
            input_df = pd.DataFrame([body])

        predictions = model.predict(input_df)

        if isinstance(predictions, pd.DataFrame):
            result = predictions.to_dict(orient="records")
        else:
            result = predictions.tolist()

        return jsonify({"predictions": result})

    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
