#!/usr/bin/env python3
"""Model training script for fraud detection models."""

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.loader import DataLoader
from src.data.preprocessor import CreditCardPreprocessor
from src.data.feature_engineer import CreditCardFeatureEngineer
from src.models.batch import (
    LogisticRegressionFraudModel,
    RandomForestFraudModel,
    XGBoostFraudModel,
    LightGBMFraudModel,
    get_model_class,
)
from src.models.registry import ModelRegistry
from src.evaluation.metrics import FraudMetricsCalculator

setup_logging()
logger = get_logger(__name__)


def train_all_models(
    data_path: str,
    output_path: str,
    dataset_name: str = "creditcard.csv",
):
    """Train all batch models on the dataset."""
    logger.info("Starting model training pipeline", data_path=data_path)
    
    # Load data
    loader = DataLoader(data_path)
    df = loader.load_creditcard_dataset(dataset_name)
    
    # Chronological split
    train_df, val_df, test_df = loader.get_chronological_split(df)
    
    # Get features and target
    X_train, y_train = loader.get_features_and_target(train_df)
    X_val, y_val = loader.get_features_and_target(val_df)
    X_test, y_test = loader.get_features_and_target(test_df)
    
    feature_names = list(X_train.columns)
    
    # Preprocess
    preprocessor = CreditCardPreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save preprocessor
    preprocessor.save(f"{output_path}/preprocessor.joblib")
    
    # Initialize model registry
    registry = ModelRegistry(output_path)
    calculator = FraudMetricsCalculator()
    
    # Models to train
    models = [
        ("logistic_regression", LogisticRegressionFraudModel),
        ("random_forest", RandomForestFraudModel),
        ("xgboost", XGBoostFraudModel),
        ("lightgbm", LightGBMFraudModel),
    ]
    
    results = []
    
    for model_name, ModelClass in models:
        logger.info(f"Training {model_name}...")
        
        # Create and train model
        model = ModelClass(name=model_name)
        
        if model_name in ["xgboost", "lightgbm"]:
            model.fit(
                X_train_processed, y_train.values,
                X_val=X_val_processed, y_val=y_val.values,
                feature_names=feature_names,
            )
        else:
            model.fit(
                X_train_processed, y_train.values,
                feature_names=feature_names,
            )
        
        # Evaluate on test set
        y_pred_proba = model.predict_proba(X_test_processed)
        metrics = calculator.calculate_all(y_test.values, y_pred_proba)
        
        logger.info(
            f"{model_name} results",
            roc_auc=f"{metrics.roc_auc:.4f}",
            pr_auc=f"{metrics.pr_auc:.4f}",
            f1=f"{metrics.f1:.4f}",
        )
        
        # Register model
        registry.register(
            model=model,
            metrics=metrics.to_dict(),
            description=f"{model_name} trained on {dataset_name}",
            set_active=(model_name == "xgboost"),  # Set XGBoost as default active
        )
        
        results.append({
            "model": model_name,
            "roc_auc": metrics.roc_auc,
            "pr_auc": metrics.pr_auc,
            "f1": metrics.f1,
            "precision": metrics.precision,
            "recall": metrics.recall,
        })
    
    # Print summary
    logger.info("=" * 60)
    logger.info("Training Summary")
    logger.info("=" * 60)
    
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(f"{output_path}/training_results.csv", index=False)
    
    logger.info("Training completed successfully!")
    return results_df


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument(
        "--data-path", type=str, default="./data",
        help="Path to data directory"
    )
    parser.add_argument(
        "--output-path", type=str, default="./data/models",
        help="Path to save models"
    )
    parser.add_argument(
        "--dataset", type=str, default="creditcard.csv",
        help="Dataset filename"
    )
    
    args = parser.parse_args()
    
    train_all_models(
        data_path=args.data_path,
        output_path=args.output_path,
        dataset_name=args.dataset,
    )


if __name__ == "__main__":
    main()
