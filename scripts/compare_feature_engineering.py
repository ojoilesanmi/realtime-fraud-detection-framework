#!/usr/bin/env python3
"""Compare models trained with and without feature engineering."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.loader import DataLoader
from src.data.preprocessor import CreditCardPreprocessor
from src.data.feature_engineer import CreditCardFeatureEngineer, FeatureEngineerConfig
from src.models.registry import ModelRegistry
from src.evaluation.metrics import FraudMetricsCalculator

setup_logging()
logger = get_logger(__name__)


def compare_feature_engineering_impact():
    """Compare model performance with and without feature engineering."""
    logger.info("=" * 80)
    logger.info("FEATURE ENGINEERING IMPACT COMPARISON")
    logger.info("=" * 80)
    
    # Load test data
    loader = DataLoader("./data")
    df = loader.load_creditcard_dataset()
    _, _, test_df = loader.get_chronological_split(df)
    X_test, y_test = loader.get_features_and_target(test_df)
    
    # Load registry
    registry = ModelRegistry("./data/models")
    calculator = FraudMetricsCalculator()
    
    # Comparison data
    results = []
    
    # Models to compare
    model_versions = [
        ("logistic_regression", "v1", "Original (30 features)"),
        ("logistic_regression", "1.0.0", "With Feature Engineering (100 features)"),
        ("random_forest", "v1", "Original (30 features)"),
        ("random_forest", "1.0.0", "With Feature Engineering (100 features)"),
        ("xgboost", "v1", "Original (30 features)"),
        ("xgboost", "1.0.0", "With Feature Engineering (100 features)"),
        ("lightgbm", "v1", "Original (30 features)"),
        ("lightgbm", "1.0.0", "With Feature Engineering (100 features)"),
    ]
    
    for model_name, version, description in model_versions:
        try:
            model = registry.get_model(model_name, version)
            
            # Check if this model uses feature engineering
            uses_fe = "feature engineering" in registry._registry.get(
                f"{model_name}:{version}", {}
            ).get("description", "").lower()
            
            if uses_fe:
                # Apply feature engineering
                fe = CreditCardFeatureEngineer.load("./data/models/feature_engineer.joblib")
                X_test_proc = fe.transform(X_test)
                
                # Preprocess
                preprocessor = CreditCardPreprocessor.load("./data/models/preprocessor.joblib")
                X_test_proc = preprocessor.transform(X_test_proc)
            else:
                # Original preprocessing only
                preprocessor = CreditCardPreprocessor.load("./data/models/preprocessor.joblib")
                X_test_proc = preprocessor.transform(X_test)
            
            # Predict
            y_pred_proba = model.predict_proba(X_test_proc)
            metrics = calculator.calculate_all(y_test.values, y_pred_proba)
            
            results.append({
                "Model": model_name.replace("_", " ").title(),
                "Version": description,
                "ROC-AUC": metrics.roc_auc,
                "PR-AUC": metrics.pr_auc,
                "F1-Score": metrics.f1,
                "Precision": metrics.precision,
                "Recall": metrics.recall,
            })
            
            logger.info(f"Evaluated {model_name} ({description}): ROC-AUC={metrics.roc_auc:.4f}")
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name} {version}: {e}")
    
    # Create comparison table
    results_df = pd.DataFrame(results)
    
    logger.info("\n" + "=" * 80)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 80)
    print(results_df.to_string(index=False))
    
    # Save comparison
    results_df.to_csv("./reports/feature_engineering_comparison.csv", index=False)
    logger.info("\nComparison saved to: ./reports/feature_engineering_comparison.csv")
    
    # Feature engineering summary
    logger.info("\n" + "=" * 80)
    logger.info("FEATURE ENGINEERING FEATURES SUMMARY")
    logger.info("=" * 80)
    
    fe = CreditCardFeatureEngineer.load("./data/models/feature_engineer.joblib")
    summary = fe.get_feature_importance_summary()
    
    for category, info in summary.items():
        if category != "total_features":
            logger.info(f"{category}: {info['count']} features")
            if 'description' in info:
                logger.info(f"  └─ {info['description']}")
    
    logger.info(f"\nTotal: {summary['total_features']} features (30 base + 70 engineered)")
    
    return results_df


if __name__ == "__main__":
    compare_feature_engineering_impact()
