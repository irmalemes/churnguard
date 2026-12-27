import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

from src.data_loader import PROJECT_ROOT

from src.data_split import (
    split_data,
    RANDOM_STATE,
)

from src.preprocessing import (
    prepare_features,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
)


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def calculate_shap_values(pipeline, X):
    """
    Calculate exact TreeSHAP contributions
    for the fitted XGBoost model.
    """

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    classifier = pipeline.named_steps[
        "classifier"
    ]

    transformed_data = preprocessor.transform(X)

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    booster = classifier.get_booster()

    matrix = xgb.DMatrix(transformed_data)

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
    )

    shap_values = contributions[:, :-1]
    base_values = contributions[:, -1]

    # Verify SHAP additivity.
    raw_predictions = (
        base_values + shap_values.sum(axis=1)
    )

    probabilities = (
        1 / (1 + np.exp(-raw_predictions))
    )

    model_probabilities = (
        pipeline.predict_proba(X)[:, 1]
    )

    np.testing.assert_allclose(
        probabilities,
        model_probabilities,
        rtol=1e-5,
        atol=1e-6,
    )

    return shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=transformed_data,
        feature_names=list(feature_names),
    )


def group_shap_values(pipeline, explanation):
    """
    Aggregate encoded SHAP contributions back
    to the original input features.
    """

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    grouped = {}

    index = 0

    # Numerical features
    for feature in NUMERICAL_FEATURES:

        grouped[feature] = (
            explanation.values[:, index]
        )

        index += 1

    # Categorical one-hot encoded features
    for feature, categories in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_,
    ):

        width = len(categories)

        grouped[feature] = (
            explanation.values[
                :, index:index + width
            ].sum(axis=1)
        )

        index += width

    if index != explanation.values.shape[1]:
        raise ValueError(
            "Unexpected transformed feature count."
        )

    return pd.DataFrame(grouped)


def explain_customer(
    pipeline,
    customer: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Explain a single customer prediction
    using original feature names.
    """

    if len(customer) != 1:
        raise ValueError(
            "Expected exactly one customer."
        )

    customer = customer[FEATURE_COLUMNS]

    explanation = calculate_shap_values(
        pipeline,
        customer,
    )

    grouped = group_shap_values(
        pipeline,
        explanation,
    )

    contributions = grouped.iloc[0]

    results = pd.DataFrame({
        "Feature": contributions.index,
        "Value": [
            customer.iloc[0][feature]
            for feature in contributions.index
        ],
        "SHAP_Contribution": contributions.values,
    })

    results["Absolute_Impact"] = (
        results["SHAP_Contribution"].abs()
    )

    results["Direction"] = np.select(
        [
            results["SHAP_Contribution"] > 0,
            results["SHAP_Contribution"] < 0,
        ],
        [
            "Increases churn risk",
            "Decreases churn risk",
        ],
        default="Neutral",
    )

    return (
        results
        .sort_values(
            "Absolute_Impact",
            ascending=False,
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def main() -> None:

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pipeline = joblib.load(
        MODELS_DIR / "tuned_pipeline.joblib"
    )

    df = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "telco_cleaned.csv"
    )

    train_df, _ = split_data(df)

    X_train, _ = prepare_features(train_df)

    # Use a reproducible training sample.
    X_sample = (
        X_train.sample(
            n=min(750, len(X_train)),
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    print("Calculating TreeSHAP explanations...")

    explanation = calculate_shap_values(
        pipeline,
        X_sample,
    )

    grouped = group_shap_values(
        pipeline,
        explanation,
    )

    global_importance = (
        grouped.abs()
        .mean()
        .sort_values(ascending=False)
        .rename("Mean_Absolute_SHAP")
        .rename_axis("Feature")
        .reset_index()
    )

    global_importance.to_csv(
        REPORTS_DIR / "shap_global_importance.csv",
        index=False,
    )

    # Global importance — original features
    top_features = (
        global_importance.head(10)
        .sort_values("Mean_Absolute_SHAP")
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top_features["Feature"],
        top_features["Mean_Absolute_SHAP"],
        color="#2563EB",
    )

    ax.set_title("Global SHAP Feature Importance")

    ax.set_xlabel(
        "Mean Absolute SHAP Contribution"
    )

    fig.savefig(
        FIGURES_DIR / "shap_global_importance.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Detailed beeswarm plot
    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
    )

    plt.savefig(
        FIGURES_DIR / "shap_beeswarm.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # Select an illustrative high-risk customer
    # from the training sample.
    probabilities = (
        pipeline.predict_proba(X_sample)[:, 1]
    )

    customer_index = int(
        np.argmax(probabilities)
    )

    customer = X_sample.iloc[
        [customer_index]
    ]

    customer_explanation = explain_customer(
        pipeline,
        customer,
        top_n=10,
    )

    customer_explanation.to_csv(
        REPORTS_DIR / "shap_local_example.csv",
        index=False,
    )

    # Local waterfall plot
    shap.plots.waterfall(
        explanation[customer_index],
        max_display=12,
        show=False,
    )

    plt.savefig(
        FIGURES_DIR / "shap_waterfall.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    with open(
        REPORTS_DIR / "evaluation_metrics.json",
        encoding="utf-8",
    ) as file:

        metrics = json.load(file)

    threshold = metrics["selected_threshold"]

    probability = float(
        probabilities[customer_index]
    )

    print("\n" + "=" * 60)
    print("GLOBAL FEATURE IMPORTANCE")
    print("=" * 60)

    print(
        global_importance.head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("LOCAL CUSTOMER EXPLANATION")
    print("=" * 60)

    print(f"\nChurn probability: {probability:.2%}")
    print(f"Classification threshold: {threshold:.4f}")

    print(
        "Prediction:",
        "Churn" if probability >= threshold
        else "Retained",
    )

    print("\nTop contributing features:")

    print(
        customer_explanation[
            [
                "Feature",
                "Value",
                "SHAP_Contribution",
                "Direction",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nSHAP additivity verified.")
    print("Explanation reports saved successfully.")


if __name__ == "__main__":
    main()