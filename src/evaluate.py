import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)

from src.data_loader import PROJECT_ROOT
from src.data_split import split_data, RANDOM_STATE
from src.preprocessing import prepare_features


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def optimize_threshold(
    pipeline,
    X_train,
    y_train,
) -> float:
    """
    Select a classification threshold using
    out-of-fold training predictions.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    probabilities = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    precision, recall, thresholds = (
        precision_recall_curve(
            y_train,
            probabilities,
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = 4 * precision + recall

    f2_scores = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(precision),
        where=denominator != 0,
    )

    best_index = np.argmax(f2_scores)

    best_threshold = float(
        thresholds[best_index]
    )

    threshold_results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f2_score": f2_scores,
    })

    threshold_results.to_csv(
        REPORTS_DIR / "threshold_analysis.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        thresholds,
        precision,
        label="Precision",
        color="#2563EB",
    )

    ax.plot(
        thresholds,
        recall,
        label="Recall",
        color="#F97316",
    )

    ax.plot(
        thresholds,
        f2_scores,
        label="F2-score",
        color="#16A34A",
        linewidth=2,
    )

    ax.axvline(
        best_threshold,
        color="black",
        linestyle="--",
        label=f"Selected threshold: {best_threshold:.3f}",
    )

    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Optimization — Training OOF")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.savefig(
        FIGURES_DIR / "threshold_optimization.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nTHRESHOLD OPTIMIZATION")
    print(f"\nSelected threshold: {best_threshold:.4f}")
    print(f"OOF precision: {precision[best_index]:.4f}")
    print(f"OOF recall: {recall[best_index]:.4f}")
    print(f"OOF F2-score: {f2_scores[best_index]:.4f}")

    return best_threshold


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
) -> dict:
    """
    Calculate classification and ranking metrics.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "f2_score": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def save_evaluation_figures(
    y_test,
    probabilities,
    threshold,
) -> None:

    # Confusion matrices
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
    )

    for ax, current_threshold in zip(
        axes,
        [0.5, threshold],
    ):
        predictions = (
            probabilities >= current_threshold
        ).astype(int)

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=[0, 1],
            display_labels=["Retained", "Churned"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )

        ax.set_title(
            f"Threshold: {current_threshold:.3f}"
        )

    fig.suptitle("Test Set — Confusion Matrices")

    fig.savefig(
        FIGURES_DIR / "confusion_matrices.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ROC and Precision-Recall curves
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
    )

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    axes[0].plot(
        fpr,
        tpr,
        color="#2563EB",
        linewidth=2,
        label=f"ROC-AUC = {roc_auc:.3f}",
    )

    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities,
    )

    ap = average_precision_score(
        y_test,
        probabilities,
    )

    axes[1].plot(
        recall,
        precision,
        color="#F97316",
        linewidth=2,
        label=f"Average Precision = {ap:.3f}",
    )

    axes[1].axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label="Baseline prevalence",
    )

    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()

    fig.savefig(
        FIGURES_DIR / "evaluation_curves.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "telco_cleaned.csv"
    )

    train_df, test_df = split_data(df)

    X_train, y_train = prepare_features(train_df)
    X_test, y_test = prepare_features(test_df)

    pipeline = joblib.load(
        MODELS_DIR / "tuned_pipeline.joblib"
    )

    # Select threshold without using test data.
    threshold = optimize_threshold(
        pipeline,
        X_train,
        y_train,
    )

    # Final held-out test evaluation.
    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    default_metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold=0.5,
    )

    optimized_metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold=threshold,
    )

    comparison = pd.DataFrame(
        [
            default_metrics,
            optimized_metrics,
        ],
        index=["Default", "Optimized"],
    )

    comparison.to_csv(
        REPORTS_DIR / "test_metrics.csv",
    )

    evaluation_results = {
        "selected_threshold": threshold,
        "threshold_selection_metric": "f2_score",
        "test_samples": len(X_test),
        "default_threshold": default_metrics,
        "optimized_threshold": optimized_metrics,
    }

    with open(
        REPORTS_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            evaluation_results,
            file,
            indent=4,
        )

    save_evaluation_figures(
        y_test,
        probabilities,
        threshold,
    )

    print("\n" + "=" * 60)
    print("FINAL TEST SET EVALUATION")
    print("=" * 60)

    print(f"Test samples: {len(X_test)}")

    print(
        "\n",
        comparison[
            [
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "f2_score",
                "roc_auc",
                "average_precision",
            ]
        ].T.round(4),
    )

    print("\nCONFUSION MATRIX")

    print(
        comparison[
            [
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            ]
        ].T,
    )

    print("\nEvaluation reports saved successfully.")


if __name__ == "__main__":
    main()