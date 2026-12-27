import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from src.data_loader import PROJECT_ROOT

from src.data_split import (
    split_data,
    RANDOM_STATE,
)

from src.preprocessing import (
    build_preprocessor,
    prepare_features,
)


REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_comparison.csv"
)


def get_models() -> dict:
    """
    Define candidate classification models.
    """
    return {
        "Dummy Classifier": DummyClassifier(
            strategy="prior",
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def build_model_pipeline(model) -> Pipeline:
    """
    Combine preprocessing and classification
    into a single pipeline.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", model),
        ]
    )


def compare_models(
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """
    Evaluate candidate models using stratified
    5-fold cross-validation.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0,
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0,
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0,
        ),

        "roc_auc": "roc_auc",

        "average_precision": "average_precision",
    }

    results = []

    models = get_models()

    for model_name, model in models.items():

        print(f"\nEvaluating {model_name}...")

        pipeline = build_model_pipeline(model)

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        result = {
            "Model": model_name,
        }

        for metric in scoring:

            result[metric] = scores[
                f"test_{metric}"
            ].mean()

            result[f"{metric}_std"] = scores[
                f"test_{metric}"
            ].std()

        result["fit_time_seconds"] = scores[
            "fit_time"
        ].mean()

        results.append(result)

        print(
            "Average Precision: "
            f"{result['average_precision']:.4f}"
        )

        print(
            f"ROC-AUC: {result['roc_auc']:.4f}"
        )

        print(
            f"F1-score: {result['f1']:.4f}"
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            "average_precision",
            ascending=False,
        )
        .reset_index(drop=True)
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

    print("=" * 60)
    print("CHURNGUARD — MODEL COMPARISON")
    print("=" * 60)

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Input features: {X_train.shape[1]}")

    results = compare_models(
        X_train,
        y_train,
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        REPORT_PATH,
        index=False,
    )

    summary_columns = [
        "Model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ]

    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)

    print(
        results[summary_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nBest initial model: "
        f"{results.iloc[0]['Model']}"
    )

    print(f"\nResults saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()