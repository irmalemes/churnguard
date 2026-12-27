
# ChurnGuard — Customer Retention Intelligence

An end-to-end machine learning platform for customer churn
prediction, explainable AI, and retention analytics.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Tests](https://img.shields.io/badge/Tests-10%20Passed-brightgreen)

![ChurnGuard Dashboard](docs/screenshots/overview.png)

## Project Overview

Customer churn is a significant business challenge in the
telecommunications industry.

ChurnGuard identifies customers at risk of leaving,
explains the factors contributing to individual predictions,
and supports data-driven customer retention decisions.

The project demonstrates the complete machine learning
lifecycle, from data preparation and model development
to API integration, explainability, testing, and
containerized local deployment.

## Key Features

- Automated data loading, auditing, and cleaning
- Exploratory data analysis and customer segmentation
- Reusable preprocessing pipelines
- Comparison of four classification models
- Hyperparameter optimization
- Business-oriented classification threshold selection
- Global and local TreeSHAP explanations
- REST API with input validation
- Interactive Streamlit dashboard
- Batch CSV predictions and result export
- Automated unit and integration tests
- Docker Compose orchestration

## Model Performance

The final XGBoost model was evaluated on an independent
held-out test set containing 1,409 customers.

| Metric | Default Threshold | Optimized Threshold |
|--------|------------------:|--------------------:|
| Threshold | 0.5000 | 0.1489 |
| Accuracy | 80.98% | 68.20% |
| Precision | 67.91% | 45.00% |
| Recall | 53.74% | **89.04%** |
| F1-score | 0.6000 | 0.5978 |
| F2-score | 0.5608 | **0.7446** |
| ROC-AUC | 0.8487 | 0.8487 |
| Average Precision | 0.6668 | 0.6668 |

### Threshold Optimization

The classification threshold was selected by maximizing
the F2-score using out-of-fold predictions on the
training dataset.

Compared with the default threshold, the optimized
threshold identified 132 additional churned customers
and reduced false negatives from 173 to 41.

This improvement comes with an increase in false
positives and reflects a deliberate recall-oriented
decision strategy.

![Threshold Optimization](reports/figures/threshold_optimization.png)

![Confusion Matrices](reports/figures/confusion_matrices.png)

## Model Comparison

Initial models were evaluated using stratified
5-fold cross-validation.

| Model | ROC-AUC | Average Precision | F1-score |
|-------|--------:|------------------:|---------:|
| XGBoost | 0.8477 | 0.6671 | 0.5855 |
| Logistic Regression | 0.8461 | 0.6615 | 0.5924 |
| Random Forest | 0.8444 | 0.6563 | 0.5717 |
| Dummy Classifier | 0.5000 | 0.2654 | 0.0000 |

XGBoost achieved the highest observed cross-validation
Average Precision after hyperparameter optimization:
0.6708.

## Explainable AI

ChurnGuard uses TreeSHAP to explain model predictions.

The most influential features in the analyzed
training sample were:

1. Contract type
2. Customer tenure
3. Internet service
4. Online security
5. Monthly charges

One-hot encoded feature contributions are aggregated
back to the original input features to improve
interpretability.

SHAP additivity is verified programmatically.

![Global SHAP Importance](reports/figures/shap_global_importance.png)

## Application

### Customer Risk Assessment

Predict churn risk for an individual customer and
inspect the features driving the prediction.

![Customer Prediction](docs/screenshots/prediction.png)

### Batch Analysis

Upload customer records, generate predictions,
rank customers by estimated churn probability,
and export the results.

![Batch Analysis](docs/screenshots/batch.png)

### Model Performance Dashboard

Explore model comparison, evaluation curves,
confusion matrices, threshold optimization,
and feature importance.

![Model Performance](docs/screenshots/performance.png)

## System Architecture

```mermaid
flowchart TD
    A[IBM Telco Dataset] --> B[Data Validation and Cleaning]
    B --> C[Stratified Train-Test Split]
    C --> D[Preprocessing Pipeline]
    D --> E[Model Training and Tuning]
    E --> F[Threshold Optimization]
    F --> G[Held-out Test Evaluation]
    G --> H[Model and Reports]
    H --> I[FastAPI Prediction Service]
    I --> J[SHAP Explainability]
    I --> K[Streamlit Dashboard]
```

## Technology Stack

| Category | Technologies |
|----------|-------------|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Testing | Pytest, HTTPX |
| Containerization | Docker, Docker Compose |

## Repository Structure

```text
churnguard/
├── api/                 # REST API and validation schemas
├── dashboard/           # Streamlit application
├── data/                # Raw and processed data (generated)
├── docs/                # Application screenshots
├── models/              # Trained model artifacts (generated)
├── notebooks/           # Exploratory data analysis
├── reports/             # Evaluation results and figures
├── src/                 # Core ML pipeline
├── tests/               # Automated tests
├── .streamlit/           # Dashboard configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Getting Started

### Option 1: Docker Compose

Prerequisites:

- Git
- Docker
- Docker Compose

Clone this repository and enter the project directory.

Build the application:

```bash
docker compose build
```

Download the dataset and generate model artifacts:

```bash
docker compose run --rm trainer
```

Start the application:

```bash
docker compose up
```

If model artifacts already exist, the training step
can be skipped.

Application URLs:

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Health endpoint: http://localhost:8000/health

Stop the application:

```bash
docker compose down
```

### Option 2: Local Installation

Create and activate a Python 3.11 virtual environment.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Reproduce the machine learning pipeline:

```bash
python -m src.download_data
python -m src.data_cleaning
python -m src.train
python -m src.tune
python -m src.evaluate
python -m src.explain
```

Start the backend:

```bash
python -m uvicorn api.main:app
```

In a separate terminal, start the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Service health status |
| GET | /metrics | Model evaluation metrics |
| POST | /predict | Individual prediction and explanation |
| POST | /predict/batch | Batch customer predictions |
| GET | /docs | Interactive API documentation |

## Testing

Run the automated test suite after generating
the required model artifacts:

```bash
python -m pytest -v
```

Tests cover:

- Data cleaning and validation
- Train-test separation
- Prediction service
- Single and batch predictions
- API input validation
- Invalid customer service configurations

All 10 tests passed in the local Windows environment.

Run tests inside Docker:

```bash
docker compose run --rm api python -m pytest -v
```

## Dataset

IBM Telco Customer Churn sample dataset.

- 7,043 customers
- 21 original columns
- 19 predictive features
- Binary classification target
- Approximately 26.5% churn rate

Source:

[IBM Telco Customer Churn Dataset](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d)

The raw dataset and trained model are excluded from
version control and can be regenerated using the
provided scripts.

## Limitations and Future Improvements

- The sample dataset does not support temporal validation.
- Estimated churn probabilities have not been explicitly
  calibrated.
- SHAP explanations describe model behavior, not causality.
- The selected threshold assumes recall is a priority;
  real-world deployment requires cost-benefit analysis.
- Demographic fairness has not been formally evaluated.
- Production authentication, model monitoring, and drift
  detection remain future improvements.

## Project Purpose

ChurnGuard is an educational portfolio project
demonstrating applied machine learning, data science,
explainable AI, and software engineering practices.
