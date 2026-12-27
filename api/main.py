from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, Request

from api.schemas import (
    CustomerInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)

from src.predict import ChurnPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.predictor = ChurnPredictor()

    yield

    app.state.predictor = None


app = FastAPI(
    title="ChurnGuard API",
    description=(
        "Customer churn prediction and "
        "explainable machine learning service."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["System"])
def root():

    return {
        "service": "ChurnGuard API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health", tags=["System"])
def health(request: Request):

    predictor = request.app.state.predictor

    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "model_name": (
            predictor.model_config["model_name"]
        ),
    }


@app.get("/metrics", tags=["Analytics"])
def metrics(request: Request):

    return request.app.state.predictor.metrics


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
def predict_customer(
    customer: CustomerInput,
    request: Request,
):

    predictor = request.app.state.predictor

    df = pd.DataFrame([
        customer.model_dump(
            exclude={"customerID"}
        )
    ])

    result = predictor.predict(df)[0]

    explanations = predictor.explain(
        df,
        top_n=5,
    )

    return {
        **result,
        "customerID": customer.customerID,
        "explanations": explanations,
    }


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Predictions"],
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):

    predictor = request.app.state.predictor

    df = pd.DataFrame([
        customer.model_dump(
            exclude={"customerID"}
        )
        for customer in payload.customers
    ])

    results = predictor.predict(df)

    for customer, result in zip(
        payload.customers,
        results,
    ):

        result["customerID"] = (
            customer.customerID
        )

    return {
        "total_customers": len(results),

        "predicted_churn": sum(
            result["prediction"]
            for result in results
        ),

        "predictions": results,
    }