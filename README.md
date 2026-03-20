# Fraud Detection — MLflow + Databricks + Docker

End-to-end fraud detection pipeline that trains an XGBoost model on Databricks, registers it in Unity Catalog, and packages a Flask inference server into a Docker image via GitHub Actions.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        GitHub Actions                            │
│                                                                  │
│  ┌──────────────┐    ┌─────────────────┐    ┌────────────────┐  │
│  │  1. Train     │───▶│  2. Download     │───▶│  3. Build &     │  │
│  │               │    │                 │    │     Push        │  │
│  │ Deploy DAB    │    │ Pull model from │    │                │  │
│  │ Run job on    │    │ UC registry     │    │ Docker image   │  │
│  │ Databricks    │    │                 │    │ with model     │  │
│  │               │    │ model_name ─────│────│─▶ tag          │  │
│  │ Emits:        │    │ model_version ──│────│─▶ tag          │  │
│  │  model_name   │    │                 │    │                │  │
│  │  model_version│    │                 │    │ Push to ACR    │  │
│  └──────────────┘    └─────────────────┘    └───────┬────────┘  │
└──────────────────────────────────────────────────────┼───────────┘
                                                       │
                                                       ▼
                                          ┌────────────────────────┐
                                          │  Azure Container       │
                                          │  Registry (ACR)        │
                                          │                        │
                                          │  fraud-detection-server│
                                          │  :1  :sha  :latest     │
                                          └────────────┬───────────┘
                                                       │
                                                       ▼
                                          ┌────────────────────────┐
                                          │  Docker Container      │
                                          │                        │
                                          │  Flask server          │
                                          │  POST /predict         │
                                          │  GET  /health          │
                                          │  Port 5000             │
                                          └────────────────────────┘
```

## Project Structure

```
mlflow-docker/
├── .github/workflows/
│   └── build-and-push.yml          # CI/CD: train → download → build
├── app/
│   ├── requirements.txt            # Python dependencies for the server
│   └── server.py                   # Flask inference server
├── notebooks/
│   └── train_fraud_model.py        # Databricks notebook (XGBoost + pyfunc)
├── scripts/
│   └── download_model.py           # Downloads model from UC registry
├── databricks.yml                  # Databricks Asset Bundle configuration
├── Dockerfile                      # Container image definition
└── README.md
```

## Prerequisites

- A Databricks workspace with Unity Catalog enabled
- A catalog and schema for the model (defaults to `main.default`)
- [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html) installed for local development
- Docker (for local image builds)
- A GitHub repository with the required secrets configured

## Setup

### 1. GitHub Secrets

Add the following secrets to your GitHub repository (**Settings > Secrets and variables > Actions**):

| Secret | Description |
|---|---|
| `DATABRICKS_HOST` | Workspace URL (e.g. `https://adb-1234567890.12.azuredatabricks.net`) |
| `DATABRICKS_TOKEN` | Personal access token with permissions to run jobs and read UC models |
| `ACR_LOGIN_SERVER` | Azure Container Registry URL (e.g. `myregistry.azurecr.io`) |
| `ACR_USERNAME` | ACR admin username or service principal client ID |
| `ACR_PASSWORD` | ACR admin password or service principal secret |

### 2. Configure the Bundle

Edit `databricks.yml` to match your environment:

- `variables.catalog` / `variables.schema` — Unity Catalog location for the model (defaults to `users.manffred_calvosanchez`)

Also update `CATALOG` and `SCHEMA` in `notebooks/train_fraud_model.py` if you change from the defaults.

### 3. Azure Container Registry

The pipeline pushes Docker images to ACR automatically. Ensure the ACR secrets above are configured. Images are tagged with:

- Model version (e.g. `myregistry.azurecr.io/fraud-detection-server:1`)
- Git SHA (e.g. `myregistry.azurecr.io/fraud-detection-server:abc123`)
- `latest`

## Usage

### Run the Pipeline via GitHub Actions

Push to `main` or trigger the workflow manually from the **Actions** tab. The pipeline will:

1. **Train** — Deploy the Databricks Asset Bundle and run the training job. The notebook trains an XGBoost classifier on synthetic fraud data, wraps it in an MLflow pyfunc model, registers it in Unity Catalog, and emits the model name and version as task values.
2. **Download** — Pull the model artifacts from Unity Catalog using the name and version from the training job.
3. **Build & Push** — Package the Flask server and model into a Docker image, then push it to Azure Container Registry tagged with the model version, git SHA, and `latest`.

### Run Locally with the Databricks CLI

```bash
# Validate the bundle
databricks bundle validate

# Deploy to dev target
databricks bundle deploy --target dev

# Run the training job
databricks bundle run train_fraud_model --target dev
```

### Build and Run the Docker Image Locally

This requires model artifacts to already be downloaded into the `model/` directory:

```bash
# Download the model (requires DATABRICKS_HOST and DATABRICKS_TOKEN env vars)
python scripts/download_model.py \
  --model-name main.default.fraud_detection_xgboost \
  --version 1 \
  --output-dir model

# Build the image
docker build -t fraud-detection-server .

# Run the container
docker run -p 5000:5000 fraud-detection-server
```

### API Endpoints

#### `POST /predict`

Returns fraud probability and classification for one or more transactions.

**Request (single record):**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount": 500.0,
    "transaction_hour": 2,
    "merchant_category": 3,
    "distance_from_home": 150.0,
    "time_since_last_txn": 5.0,
    "num_txns_last_hour": 8,
    "is_foreign": 1,
    "card_age_days": 30
  }'
```

**Request (batch):**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {
        "transaction_amount": 500.0,
        "transaction_hour": 2,
        "merchant_category": 3,
        "distance_from_home": 150.0,
        "time_since_last_txn": 5.0,
        "num_txns_last_hour": 8,
        "is_foreign": 1,
        "card_age_days": 30
      },
      {
        "transaction_amount": 25.0,
        "transaction_hour": 14,
        "merchant_category": 1,
        "distance_from_home": 3.0,
        "time_since_last_txn": 120.0,
        "num_txns_last_hour": 0,
        "is_foreign": 0,
        "card_age_days": 1200
      }
    ]
  }'
```

> **Note:** Fields `transaction_amount`, `distance_from_home`, and `time_since_last_txn` must be floats (e.g. `500.0` not `500`). The model schema enforces `double` type for these columns.

**Response:**

```json
{
  "predictions": [
    {
      "fraud_probability": 0.9347,
      "is_fraud": 1
    },
    {
      "fraud_probability": 0.0008,
      "is_fraud": 0
    }
  ]
}
```

#### `GET /health`

```bash
curl http://localhost:5000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Input Features

| Feature | Type | Description |
|---|---|---|
| `transaction_amount` | float | Transaction value in dollars |
| `transaction_hour` | int | Hour of the day (0-23) |
| `merchant_category` | int | Merchant category code (0-9) |
| `distance_from_home` | float | Distance from cardholder's home (miles) |
| `time_since_last_txn` | float | Minutes since the last transaction |
| `num_txns_last_hour` | int | Number of transactions in the last hour |
| `is_foreign` | int | Whether the transaction is international (0 or 1) |
| `card_age_days` | int | Age of the card in days |

## Model Details

- **Algorithm:** XGBoost binary classifier
- **Wrapper:** MLflow pyfunc (`FraudDetectionModel`)
- **Training data:** 10,000 synthetic samples with ~5% fraud rate
- **Registry:** Databricks Unity Catalog (`main.default.fraud_detection_xgboost`)
- **Output:** `fraud_probability` (float) and `is_fraud` (0/1)
