"""Train and evaluate a leak-free SuperStore order profitability classifier."""

from __future__ import annotations

import argparse
import inspect
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, prepare_features, prepare_target

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR.parent / "dataset.csv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "model.bin"


def build_pipeline(regularization_c: float = 10.0) -> Pipeline:
    """Create the preprocessing + LogisticRegression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    logreg_params = inspect.signature(LogisticRegression).parameters
    reg_kwargs = (
        {"alpha": 1.0 / regularization_c}
        if "alpha" in logreg_params
        else {"C": regularization_c}
    )

    classifier = LogisticRegression(max_iter=1000, random_state=42, **reg_kwargs)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def find_optimal_threshold(y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> float:
    """Select the probability threshold maximizing macro-F1 on OOF validation predictions.

    Using macro-F1 prevents the ~80% profitable class majority from pushing the threshold
    too low and letting loss-making orders slip through undetected.
    """
    thresholds = np.linspace(0.25, 0.75, 51)
    best_threshold = 0.50
    best_f1 = -1.0
    for threshold in thresholds:
        score = f1_score(y_true, y_proba >= threshold, average="macro")
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(threshold, 2))
    return best_threshold


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    regularization_c: float = 10.0,
    n_splits: int = 5,
) -> dict[str, object]:
    """Train, temporally validate, tune threshold on OOF predictions, and persist model artifact."""
    df = pd.read_csv(data_path)
    df.columns = [str(c).lstrip("\ufeff").strip().lower() for c in df.columns]
    df["order_date"] = pd.to_datetime(df["order_date"])

    X = prepare_features(df)
    y = prepare_target(df)

    # Temporal holdout split: train on earlier years, evaluate on the latest year
    max_year = int(df["order_date"].dt.year.max())
    train_mask = df["order_date"].dt.year < max_year
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_pipeline = build_pipeline(regularization_c=regularization_c)
    oof_proba = cross_val_predict(
        cv_pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    cv_auc = roc_auc_score(y_train, oof_proba)
    optimal_threshold = find_optimal_threshold(y_train, oof_proba)

    # Evaluate temporal holdout performance
    cv_pipeline.fit(X_train, y_train)
    test_proba = cv_pipeline.predict_proba(X_test)[:, 1]
    test_pred = test_proba >= optimal_threshold

    metrics = {
        "cv_roc_auc": float(cv_auc),
        "test_year": max_year,
        "test_roc_auc": float(roc_auc_score(y_test, test_proba)),
        "test_pr_auc": float(average_precision_score(y_test, test_proba)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision": float(precision_score(y_test, test_pred)),
        "test_recall": float(recall_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred)),
        "threshold": optimal_threshold,
    }

    print(f"5-Fold Stratified CV ROC-AUC (train < {max_year}): {metrics['cv_roc_auc']:.4f}")
    print(f"OOF Optimal Threshold (F1): {optimal_threshold:.2f}")
    print(
        f"Temporal Holdout ({max_year}) | "
        f"AUC={metrics['test_roc_auc']:.4f}, PR-AUC={metrics['test_pr_auc']:.4f}, "
        f"Acc={metrics['test_accuracy']:.4f}, Prec={metrics['test_precision']:.4f}, "
        f"Rec={metrics['test_recall']:.4f}, F1={metrics['test_f1']:.4f}"
    )

    # Refit final production pipeline on full dataset
    final_pipeline = build_pipeline(regularization_c=regularization_c)
    final_pipeline.fit(X, y)

    artifact = {
        "pipeline": final_pipeline,
        "threshold": optimal_threshold,
        "metrics": metrics,
        "features": list(X.columns),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f_out:
        pickle.dump(artifact, f_out)

    print(f"Model artifact saved to {output_path}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SuperStore profitability classifier.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--c", type=float, default=10.0, dest="regularization_c")
    args = parser.parse_args()

    train_and_evaluate(
        data_path=args.data_path,
        output_path=args.output_path,
        regularization_c=args.regularization_c,
    )


if __name__ == "__main__":
    main()
