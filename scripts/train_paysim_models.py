#!/usr/bin/env python3
"""Train and evaluate fraud models on the PaySim dataset."""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.paysim_loader import PaySimConfig, PaySimLoader
from src.evaluation.metrics import FraudMetricsCalculator
from src.models.batch import (
    LightGBMFraudModel,
    LogisticRegressionFraudModel,
    RandomForestFraudModel,
    XGBoostFraudModel,
)

setup_logging()
logger = get_logger(__name__)


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split PaySim data chronologically by step and row order."""
    df = df.sort_values(["step"]).reset_index(drop=True)
    train_end = int(len(df) * 0.6)
    val_end = int(len(df) * 0.8)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def undersample_training_data(
    X: pd.DataFrame,
    y: pd.Series,
    negative_to_positive_ratio: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Undersample only the training split while keeping all fraud cases."""
    rng = np.random.default_rng(random_state)
    positive_idx = np.flatnonzero(y.to_numpy() == 1)
    negative_idx = np.flatnonzero(y.to_numpy() == 0)
    n_negative = min(len(negative_idx), len(positive_idx) * negative_to_positive_ratio)
    sampled_negative_idx = rng.choice(negative_idx, size=n_negative, replace=False)
    sampled_idx = np.concatenate([positive_idx, sampled_negative_idx])
    rng.shuffle(sampled_idx)
    return X.iloc[sampled_idx].reset_index(drop=True), y.iloc[sampled_idx].reset_index(drop=True)


def measure_latency(model, X: np.ndarray, runs: int = 100) -> dict:
    """Measure single-row prediction latency in milliseconds."""
    sample_size = min(runs, len(X))
    timings = []
    for i in range(sample_size):
        row = X[i : i + 1]
        start = time.perf_counter()
        model.predict_proba(row)
        timings.append((time.perf_counter() - start) * 1000)

    values = np.asarray(timings)
    return {
        "count": int(sample_size),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def train_paysim_models(
    dataset_path: str = "data/raw/paysim dataset.csv",
    output_dir: str = "data/models_paysim",
    report_path: str = "reports/model_comparison_paysim.json",
    negative_to_positive_ratio: int = 20,
) -> dict:
    """Train PaySim models and save a model comparison report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    loader = PaySimLoader(PaySimConfig(transaction_types=["CASH_OUT", "TRANSFER"]))
    df = loader.load(dataset_path)
    train_df, val_df, test_df = chronological_split(df)

    X_train_full, y_train_full = loader.fit_transform(train_df)
    X_val, y_val = loader.transform(val_df)
    X_test, y_test = loader.transform(test_df)
    X_train, y_train = undersample_training_data(
        X_train_full,
        y_train_full,
        negative_to_positive_ratio=negative_to_positive_ratio,
    )
    loader.save(str(output / "paysim_loader.joblib"))

    feature_names = list(X_train.columns)
    logger.info(
        "Prepared PaySim splits",
        train_full_rows=len(X_train_full),
        train_sampled_rows=len(X_train),
        validation_rows=len(X_val),
        test_rows=len(X_test),
        train_fraud_cases=int(y_train.sum()),
        test_fraud_cases=int(y_test.sum()),
        features=len(feature_names),
    )

    models = [
        (
            "logistic_regression",
            LogisticRegressionFraudModel(
                name="paysim_logistic_regression",
                params={"max_iter": 500, "solver": "lbfgs", "class_weight": "balanced"},
            ),
        ),
        (
            "random_forest",
            RandomForestFraudModel(
                name="paysim_random_forest",
                params={"n_estimators": 50, "max_depth": 12, "oob_score": False},
            ),
        ),
        (
            "xgboost",
            XGBoostFraudModel(
                name="paysim_xgboost",
                params={"n_estimators": 120, "max_depth": 5, "learning_rate": 0.08},
            ),
        ),
        (
            "lightgbm",
            LightGBMFraudModel(
                name="paysim_lightgbm",
                params={"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.08},
            ),
        ),
    ]

    calculator = FraudMetricsCalculator()
    X_train_np = X_train.to_numpy()
    y_train_np = y_train.to_numpy()
    X_val_np = X_val.to_numpy()
    y_val_np = y_val.to_numpy()
    X_test_np = X_test.to_numpy()
    y_test_np = y_test.to_numpy()

    results = []
    for model_key, model in models:
        logger.info("Training PaySim model", model=model_key)
        start = time.perf_counter()
        if model_key in {"xgboost", "lightgbm"}:
            model.fit(X_train_np, y_train_np, X_val=X_val_np, y_val=y_val_np, feature_names=feature_names)
        else:
            model.fit(X_train_np, y_train_np, feature_names=feature_names)
        training_seconds = time.perf_counter() - start

        y_pred_proba = model.predict_proba(X_test_np)
        metrics = calculator.calculate_all(y_test_np, y_pred_proba)
        latency = measure_latency(model, X_test_np)
        model_path = model.save(str(output))

        result = {
            "name": model_key,
            "type": type(model.model).__name__,
            "metrics": metrics.to_dict(),
            "latency": latency,
            "training_seconds": float(training_seconds),
            "model_path": str(model_path),
        }
        results.append(result)
        logger.info(
            "PaySim model evaluated",
            model=model_key,
            roc_auc=f"{metrics.roc_auc:.4f}",
            pr_auc=f"{metrics.pr_auc:.4f}",
            f1=f"{metrics.f1:.4f}",
            latency_ms=f"{latency['mean_ms']:.4f}",
        )

    best_roc = max(results, key=lambda item: item["metrics"]["roc_auc"])
    best_pr = max(results, key=lambda item: item["metrics"]["pr_auc"])
    best_f1 = max(results, key=lambda item: item["metrics"]["f1"])
    fastest = min(results, key=lambda item: item["latency"]["mean_ms"])

    report = {
        "title": "PaySim Model Comparison Report",
        "dataset": "paysim",
        "generated_at": datetime.now().isoformat(),
        "methodology": {
            "source_file": dataset_path,
            "transaction_filter": ["CASH_OUT", "TRANSFER"],
            "split_strategy": "chronological 60/20/20 after filtering",
            "training_balance_strategy": f"undersampled legitimate transactions to {negative_to_positive_ratio}:1 negative-to-positive ratio; validation/test kept natural",
            "feature_count": len(feature_names),
            "feature_names": feature_names,
        },
        "dataset_stats": {
            "filtered_rows": int(len(df[df["type"].isin(["CASH_OUT", "TRANSFER"])])),
            "train_full_rows": int(len(X_train_full)),
            "train_sampled_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "test_fraud_cases": int(y_test.sum()),
            "test_fraud_rate": float(y_test.mean()),
        },
        "n_models": len(results),
        "models": results,
        "summary": {
            "best_roc_auc": best_roc["metrics"]["roc_auc"],
            "best_pr_auc": best_pr["metrics"]["pr_auc"],
            "best_f1": best_f1["metrics"]["f1"],
            "best_model_roc_auc": best_roc["name"],
            "best_model_pr_auc": best_pr["name"],
            "best_model_f1": best_f1["name"],
            "fastest_model": fastest["name"],
        },
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary_df = pd.DataFrame(
        [
            {
                "model": item["name"],
                "accuracy": item["metrics"]["accuracy"],
                "precision": item["metrics"]["precision"],
                "recall": item["metrics"]["recall"],
                "f1": item["metrics"]["f1"],
                "roc_auc": item["metrics"]["roc_auc"],
                "pr_auc": item["metrics"]["pr_auc"],
                "mean_latency_ms": item["latency"]["mean_ms"],
                "training_seconds": item["training_seconds"],
            }
            for item in results
        ]
    )
    csv_path = Path(report_path).with_suffix(".csv")
    summary_df.to_csv(csv_path, index=False)
    print(summary_df.to_string(index=False))
    logger.info("PaySim training completed", report=report_path, csv=str(csv_path))
    return report


if __name__ == "__main__":
    train_paysim_models()
