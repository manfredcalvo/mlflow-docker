"""
Download a model from Databricks Unity Catalog Model Registry.

Usage:
    python scripts/download_model.py --model-name main.default.fraud_detection_xgboost --version 1 --output-dir model/

Required environment variables:
    DATABRICKS_HOST  - Databricks workspace URL (e.g. https://xxx.cloud.databricks.com)
    DATABRICKS_TOKEN - Databricks personal access token
"""

import argparse
import os
import sys

import mlflow


def main():
    parser = argparse.ArgumentParser(description="Download model from Databricks UC")
    parser.add_argument("--model-name", required=True, help="Full UC model name (catalog.schema.model)")
    parser.add_argument("--version", required=True, help="Model version to download")
    parser.add_argument("--output-dir", default="model", help="Local directory to save the model")
    args = parser.parse_args()

    host = os.environ.get("DATABRICKS_HOST")
    token = os.environ.get("DATABRICKS_TOKEN")

    if not host or not token:
        print("ERROR: DATABRICKS_HOST and DATABRICKS_TOKEN must be set")
        sys.exit(1)

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")

    model_uri = f"models:/{args.model_name}/{args.version}"
    print(f"Downloading model: {model_uri}")

    local_path = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=args.output_dir,
    )

    print(f"Model downloaded to: {local_path}")


if __name__ == "__main__":
    main()
