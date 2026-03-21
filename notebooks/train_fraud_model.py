# Databricks notebook source

# COMMAND ----------

# MAGIC %pip install -r ../scripts/requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import numpy as np
import pandas as pd
import xgboost as xgb
import mlflow
from mlflow.models.signature import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# COMMAND ----------

# Configuration
CATALOG = "users"
SCHEMA = "manffred_calvosanchez"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.fraud_detection_xgboost"
NUM_SAMPLES = 10000
RANDOM_SEED = 42

# COMMAND ----------

# Generate synthetic fraud detection data
np.random.seed(RANDOM_SEED)

data = pd.DataFrame({
    "transaction_amount": np.random.exponential(scale=100, size=NUM_SAMPLES),
    "transaction_hour": np.random.randint(0, 24, size=NUM_SAMPLES),
    "merchant_category": np.random.randint(0, 10, size=NUM_SAMPLES),
    "distance_from_home": np.random.exponential(scale=50, size=NUM_SAMPLES),
    "time_since_last_txn": np.random.exponential(scale=30, size=NUM_SAMPLES),
    "num_txns_last_hour": np.random.poisson(lam=2, size=NUM_SAMPLES),
    "is_foreign": np.random.binomial(1, 0.1, size=NUM_SAMPLES),
    "card_age_days": np.random.randint(1, 3650, size=NUM_SAMPLES),
})

# Create a fraud label with ~5% fraud rate influenced by features
fraud_score = (
    0.3 * (data["transaction_amount"] > 300).astype(float)
    + 0.2 * (data["distance_from_home"] > 100).astype(float)
    + 0.2 * (data["transaction_hour"].isin([0, 1, 2, 3, 4])).astype(float)
    + 0.15 * data["is_foreign"]
    + 0.1 * (data["num_txns_last_hour"] > 5).astype(float)
    + np.random.normal(0, 0.1, size=NUM_SAMPLES)
)
data["is_fraud"] = (fraud_score > 0.5).astype(int)

print(f"Fraud rate: {data['is_fraud'].mean():.2%}")
print(f"Dataset shape: {data.shape}")

# COMMAND ----------

# Split data
feature_cols = [c for c in data.columns if c != "is_fraud"]
X = data[feature_cols]
y = data["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# COMMAND ----------

# Define a pyfunc wrapper for the XGBoost model
class FraudDetectionModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import xgboost as xgb
        self.model = xgb.Booster()
        self.model.load_model(context.artifacts["xgb_model"])

    def predict(self, context, model_input, params=None):
        import xgboost as xgb
        import pandas as pd

        if isinstance(model_input, pd.DataFrame):
            dmatrix = xgb.DMatrix(model_input)
        else:
            dmatrix = xgb.DMatrix(pd.DataFrame(model_input))

        probabilities = self.model.predict(dmatrix)
        return pd.DataFrame({
            "fraud_probability": probabilities,
            "is_fraud": (probabilities > 0.5).astype(int),
        })

# COMMAND ----------

# Train XGBoost model
mlflow.set_registry_uri("databricks-uc")

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_SEED,
}

booster = xgb.train(
    params,
    dtrain,
    num_boost_round=100,
    evals=[(dtrain, "train"), (dtest, "eval")],
    early_stopping_rounds=10,
    verbose_eval=10,
)

# COMMAND ----------

# Evaluate
y_pred_proba = booster.predict(dtest)
y_pred = (y_pred_proba > 0.5).astype(int)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "f1_score": f1_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
}

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# COMMAND ----------

# Save booster to a temp file and log with pyfunc
import tempfile
import os

with tempfile.TemporaryDirectory() as tmp_dir:
    model_path = os.path.join(tmp_dir, "model.json")
    booster.save_model(model_path)

    # Infer signature from sample input/output
    sample_input = X_test.head(5)
    sample_output = pd.DataFrame({
        "fraud_probability": y_pred_proba[:5],
        "is_fraud": y_pred[:5],
    })
    signature = infer_signature(sample_input, sample_output)

    with mlflow.start_run(run_name="fraud_detection_xgboost") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        model_info = mlflow.pyfunc.log_model(
            artifact_path="fraud_model",
            python_model=FraudDetectionModel(),
            artifacts={"xgb_model": model_path},
            signature=signature,
            input_example=sample_input,
            pip_requirements=["xgboost", "pandas", "numpy"],
            registered_model_name=MODEL_NAME,
        )

        print(f"Model logged to run: {run.info.run_id}")
        print(f"Model registered as: {MODEL_NAME}")

# COMMAND ----------

# Get the latest model version that was just registered
from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
latest_version = max(versions, key=lambda v: int(v.version)).version

print(f"Latest model version: {latest_version}")

# Emit model name and version as task values for downstream CI/CD consumption
dbutils.jobs.taskValues.set(key="model_name", value=MODEL_NAME)
dbutils.jobs.taskValues.set(key="model_version", value=str(latest_version))

# COMMAND ----------

# Verify the model loads and predicts correctly
loaded_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{latest_version}")
test_predictions = loaded_model.predict(X_test.head(3))
print("Test predictions:")
print(test_predictions)

# COMMAND ----------

# Exit with JSON result so `databricks bundle run --output json` captures it
import json
dbutils.notebook.exit(json.dumps({
    "model_name": MODEL_NAME,
    "model_version": str(latest_version),
}))
