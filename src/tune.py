import json
import joblib
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)

from src.data_loader import PROJECT_ROOT

from src.data_split import (
    split_data,
    RANDOM_STATE,
)

from src.preprocessing import prepare_features

from src.train import (
    get_models,
    build_model_pipeline,
)


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def tune_models(
    X: pd.DataFrame,
    y: pd.Series,
):
    """
    Optimize top-performing classification models
    using stratified cross-validation.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = get_models()

    logistic_pipeline = build_model_pipeline(
        models["Logistic Regression"]
    )

    xgboost_pipeline = build_model_pipeline(
        models["XGBoost"]
    )

    logistic_params = {
        "classifier__C": [
            0.001,
            0.01,
            0.1,
            0.5,
            1.0,
            5.0,
            10.0,
            100.0,
        ],
    }

    xgboost_params = {
        "classifier__n_estimators": [
            100, 200, 300, 500
        ],

        "classifier__max_depth": [
            2, 3, 4, 5
        ],

        "classifier__learning_rate": [
            0.01, 0.03, 0.05, 0.1
        ],

        "classifier__subsample": [
            0.7, 0.85, 1.0
        ],

        "classifier__colsample_bytree": [
            0.7, 0.85, 1.0
        ],

        "classifier__min_child_weight": [
            1, 3, 5
        ],

        "classifier__reg_alpha": [
            0, 0.1, 1.0
        ],

        "classifier__reg_lambda": [
            1.0, 5.0, 10.0
        ],
    }

    searches = {
        "Logistic Regression": GridSearchCV(
            estimator=logistic_pipeline,
            param_grid=logistic_params,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise",
        ),

        "XGBoost": RandomizedSearchCV(
            estimator=xgboost_pipeline,
            param_distributions=xgboost_params,
            n_iter=20,
            scoring="average_precision",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
            verbose=1,
            error_score="raise",
        ),
    }

    results = []

    best_search = None
    best_model_name = None

    for model_name, search in searches.items():

        print("\n" + "=" * 60)
        print(f"TUNING: {model_name}")
        print("=" * 60)

        search.fit(X, y)

        best_score = search.best_score_

        score_std = search.cv_results_[
            "std_test_score"
        ][search.best_index_]

        results.append({
            "Model": model_name,
            "Average_Precision": best_score,
            "Average_Precision_STD": score_std,
            "Best_Parameters": json.dumps(
                search.best_params_
            ),
        })

        print(
            f"\nBest Average Precision: "
            f"{best_score:.4f}"
        )

        print(f"Standard deviation: {score_std:.4f}")

        print("\nBest hyperparameters:")

        for param, value in search.best_params_.items():
            print(f"{param}: {value}")

        if (
            best_search is None
            or best_score > best_search.best_score_
        ):
            best_search = search
            best_model_name = model_name

    results_df = (
        pd.DataFrame(results)
        .sort_values(
            "Average_Precision",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return (
        best_model_name,
        best_search,
        results_df,
    )


def main() -> None:

    data_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "telco_cleaned.csv"
    )

    df = pd.read_csv(data_path)

    train_df, _ = split_data(df)

    X_train, y_train = prepare_features(train_df)

    (
        best_model_name,
        best_search,
        results,
    ) = tune_models(X_train, y_train)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODELS_DIR / "tuned_pipeline.joblib"
    )

    joblib.dump(
        best_search.best_estimator_,
        model_path,
    )

    results.to_csv(
        REPORTS_DIR / "tuning_results.csv",
        index=False,
    )

    metadata = {
        "model_name": best_model_name,
        "selection_metric": "average_precision",
        "cv_score": float(best_search.best_score_),
        "best_parameters": best_search.best_params_,
        "training_samples": len(X_train),
        "random_state": RANDOM_STATE,
    }

    with open(
        REPORTS_DIR / "best_model_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 60)

    print(
        results[
            [
                "Model",
                "Average_Precision",
                "Average_Precision_STD",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nBest model: {best_model_name}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()