import json

import joblib
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.preprocessing import FEATURE_COLUMNS
from src.explain import explain_customer


class ChurnPredictor:
    """
    Reusable inference service for customer
    churn predictions and explanations.
    """

    def __init__(self):

        self.pipeline = joblib.load(
            PROJECT_ROOT
            / "models"
            / "tuned_pipeline.joblib"
        )

        with open(
            PROJECT_ROOT
            / "reports"
            / "evaluation_metrics.json",
            encoding="utf-8",
        ) as file:

            self.metrics = json.load(file)

        self.threshold = float(
            self.metrics["selected_threshold"]
        )

        with open(
            PROJECT_ROOT
            / "reports"
            / "best_model_config.json",
            encoding="utf-8",
        ) as file:

            self.model_config = json.load(file)

    def predict(
        self,
        customers: pd.DataFrame,
    ) -> list[dict]:

        X = customers[FEATURE_COLUMNS]

        probabilities = (
            self.pipeline.predict_proba(X)[:, 1]
        )

        results = []

        for probability in probabilities:

            prediction = int(
                probability >= self.threshold
            )

            results.append({
                "churn_probability": float(probability),
                "prediction": prediction,
                "classification": (
                    "Churn"
                    if prediction == 1
                    else "Retained"
                ),
                "threshold": self.threshold,
                "model_name": (
                    self.model_config["model_name"]
                ),
            })

        return results

    def explain(
        self,
        customer: pd.DataFrame,
        top_n: int = 5,
    ) -> list[dict]:

        explanation = explain_customer(
            self.pipeline,
            customer,
            top_n=top_n,
        )

        return [
            {
                "feature": row["Feature"],
                "value": str(row["Value"]),
                "contribution": float(
                    row["SHAP_Contribution"]
                ),
                "direction": row["Direction"],
            }
            for _, row in explanation.iterrows()
        ]