# Real-Time Fraud Detection Framework

An **Adaptive, Explainable, and Privacy-Preserving** fraud detection system built with FastAPI, Kafka, PostgreSQL, LightGBM/XGBoost, and Apache Flink.

The API is intended to expose a practical transaction-scoring interface through `POST /api/v1/predict`. For user-facing requests, the deployed model is the **PaySim LightGBM model**, because it accepts interpretable transaction fields such as transaction type, amount, and account balances. The European Credit Card dataset models remain useful for benchmarking, but their `V1`-`V28` inputs are PCA-anonymized and cannot be reconstructed from ordinary transaction fields without the original PCA transformer.

## 🚀 Features

- **Real-time Predictions**: Sub-100ms fraud scoring via REST API
- **User-facing PaySim Scoring**: Predict fraud from transaction type, amount, and balance fields
- **Benchmark Credit Card Models**: XGBoost/LightGBM/Random Forest/Logistic Regression on the European Credit Card dataset
- **Event Streaming**: Kafka-based transaction processing
- **Advanced Stream Processing**: Apache Flink for windowed aggregations and pattern detection
- **Explainability**: SHAP-powered feature attributions
- **Adaptive Learning**: Online models using River
- **Privacy Simulation**: Federated learning experiments
- **Production Ready**: Docker Compose deployment

## 📋 Prerequisites

- Python 3.11+
- Docker & Docker Compose
- IntelliJ IDEA / PyCharm (recommended)

## 🛠️ Quick Start

### 1. Clone and Setup
```bash
cd fraud-detection-framework
cp .env.example .env
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Services
```bash
docker-compose up -d
```

### 3. Run API
```bash
uvicorn src.api.main:app --reload
```

### 4. Access
- **API Docs**: http://localhost:8000/docs
- **Kafka UI**: http://localhost:8080
- **Health Check**: http://localhost:8000/health

## 📁 Project Structure

```
fraud-detection-framework/
├── src/
│   ├── api/           # FastAPI endpoints
│   ├── core/          # Configuration
│   ├── data/          # Data processing
│   ├── models/        # ML models
│   ├── streaming/     # Kafka components
│   ├── explainability/# SHAP integration
│   └── evaluation/    # Metrics
├── tests/             # Test suite
├── notebooks/         # Jupyter notebooks
├── data/              # Datasets & models
├── docker-compose.yml
└── requirements.txt
```

## API Prediction Contract

### Recommended `/api/v1/predict` Input

Use the PaySim-style transaction schema for practical API calls:

```json
{
  "transaction_id": "txn_001",
  "step": 100,
  "type": "TRANSFER",
  "amount": 50000.0,
  "oldbalanceOrg": 100000.0,
  "newbalanceOrig": 50000.0,
  "oldbalanceDest": 20000.0,
  "newbalanceDest": 70000.0
}
```

The API should internally derive the 14 model features used by the PaySim LightGBM model:

| Feature | Source |
|---|---|
| `step` | input field |
| `type_encoded` | encoded transaction type |
| `amount` | input field |
| `oldbalanceorg` | input field |
| `newbalanceorig` | input field |
| `oldbalancedest` | input field |
| `newbalancedest` | input field |
| `balance_diff_orig` | `newbalanceOrig - oldbalanceOrg` |
| `balance_diff_dest` | `newbalanceDest - oldbalanceDest` |
| `error_balance_orig` | suspicious origin-balance inconsistency flag |
| `error_balance_dest` | suspicious destination-balance inconsistency flag |
| `hour_of_day` | `step % 24` |
| `day` | `step // 24` |
| `amount_to_balance_orig` | `amount / (oldbalanceOrg + 1)` |

### Model Recommendation

| Dataset | Best Model | Status | Notes |
|---|---|---|---|
| PaySim | LightGBM | Deployed for `/api/v1/predict` | Uses interpretable transaction fields and achieved the best PaySim F1/PR-AUC balance. |
| European Credit Card | XGBoost | Benchmark/research | Strong benchmark result, but requires `V1`-`V28` PCA-anonymized inputs. |

### Important Credit Card Limitation

The European Credit Card dataset contains `V1` to `V28`, which are PCA-transformed anonymous features. Their real-world meanings are not available. Because the project does not include the original PCA transformer, ordinary user inputs such as merchant category, location, or account age cannot be converted into these fields. For that reason, Credit Card models should be treated as benchmark models unless the caller already has data in the same `Time`, `Amount`, `V1`-`V28` format.

## 📊 Datasets

### European Credit Card Fraud Dataset

Download the ULB Credit Card Fraud dataset:
```bash
# Using Kaggle CLI
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/
```

Or manually from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### PaySim Dataset

The PaySim synthetic mobile-money dataset should be placed at:

```text
data/raw/paysim dataset.csv
```

The PaySim model training script filters to fraud-relevant transaction types, `CASH_OUT` and `TRANSFER`, then trains/evaluates Logistic Regression, Random Forest, XGBoost, and LightGBM:

```bash
python scripts/train_paysim_models.py
```

Generated artifacts:

```text
reports/model_comparison_paysim.json
reports/model_comparison_paysim.csv
data/models_paysim/paysim_lightgbm_1.0.0.joblib
```

Current best PaySim model: **LightGBM**.

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📖 Documentation

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the full 3-week implementation guide.

## 📜 License

MIT License
