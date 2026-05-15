#!/usr/bin/env python3
"""Test and demonstrate the comprehensive feature engineering."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.loader import DataLoader
from src.data.preprocessor import CreditCardPreprocessor
from src.data.feature_engineer import CreditCardFeatureEngineer, FeatureEngineerConfig

setup_logging()
logger = get_logger(__name__)


def test_feature_engineering():
    """Test comprehensive feature engineering on a sample of data."""
    logger.info("=" * 80)
    logger.info("TESTING COMPREHENSIVE FEATURE ENGINEERING")
    logger.info("=" * 80)
    
    # Load a sample of data
    logger.info("Loading dataset...")
    loader = DataLoader("./data")
    df = loader.load_creditcard_dataset()
    
    # Take train split only for fitting
    train_df, val_df, test_df = loader.get_chronological_split(df)
    X_train, y_train = loader.get_features_and_target(train_df)
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Base features: {list(X_train.columns)}")
    
    # Test with all features enabled
    logger.info("\n" + "=" * 80)
    logger.info("TEST 1: Full Feature Engineering")
    logger.info("=" * 80)
    
    config = FeatureEngineerConfig(
        create_time_features=True,
        create_cyclical_time=True,
        create_amount_features=True,
        create_amount_percentiles=True,
        create_velocity_features=True,
        create_rolling_features=True,
        create_interaction_features=True,
        create_pca_stats=True,
    )
    
    fe = CreditCardFeatureEngineer(config)
    fe.fit(X_train)
    
    # Show feature summary
    summary = fe.get_feature_importance_summary()
    logger.info("Feature categories:")
    for category, info in summary.items():
        if category != "total_features":
            logger.info(f"  {category}: {info['count']} features - {info.get('description', '')}")
    logger.info(f"\nTOTAL FEATURES: {summary['total_features']}")
    
    # Transform a small sample
    sample_size = min(1000, len(X_train))
    X_sample = X_train.head(sample_size)
    X_transformed = fe.transform(X_sample)
    
    logger.info(f"\nInput shape: {X_sample.shape}")
    logger.info(f"Output shape: {X_transformed.shape}")
    logger.info(f"New features added: {X_transformed.shape[1] - X_sample.shape[1]}")
    
    # Show all feature names
    logger.info("\nAll engineered features:")
    engineered_features = fe.get_engineered_feature_names()
    for i, feat in enumerate(engineered_features, 1):
        logger.info(f"  {i:3d}. {feat}")
    
    # Show sample data
    logger.info("\n" + "=" * 80)
    logger.info("SAMPLE TRANSFORMED DATA")
    logger.info("=" * 80)
    
    # Select interesting columns to show
    show_cols = [
        "Time", "Amount", "V1",
        "hour_of_day", "is_night",
        "amount_log", "amount_zscore", "is_high_amount",
        "velocity_5h", "time_since_last",
        "amount_rolling_mean", "amount_rolling_zscore",
        "v_features_mean", "v_features_std", "v_extreme_count"
    ]
    show_cols = [c for c in show_cols if c in X_transformed.columns]
    
    logger.info("\nFirst 5 rows of key features:")
    print(X_transformed[show_cols].head().to_string())
    
    # Statistical summary
    logger.info("\n" + "=" * 80)
    logger.info("STATISTICAL SUMMARY OF NEW FEATURES")
    logger.info("=" * 80)
    
    # Get only features that exist in the transformed data
    new_features = [f for f in fe.get_engineered_feature_names() if f in X_transformed.columns]
    stats_df = X_transformed[new_features].describe().T
    stats_df = stats_df[['mean', 'std', 'min', 'max']]
    print(stats_df.head(20).to_string())
    
    # Save the feature engineer
    logger.info("\n" + "=" * 80)
    logger.info("SAVING FEATURE ENGINEER")
    logger.info("=" * 80)
    
    save_path = "./data/models/feature_engineer.joblib"
    fe.save(save_path)
    logger.info(f"Feature engineer saved to: {save_path}")
    
    # Test loading
    logger.info("\nTesting load...")
    fe_loaded = CreditCardFeatureEngineer.load(save_path)
    X_test_loaded = fe_loaded.transform(X_sample)
    logger.info(f"Loaded feature engineer works: {X_test_loaded.shape == X_transformed.shape}")
    
    logger.info("\n" + "=" * 80)
    logger.info("FEATURE ENGINEERING TEST COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    
    return fe, X_transformed


def compare_feature_configs():
    """Compare different feature engineering configurations."""
    logger.info("\n" + "=" * 80)
    logger.info("COMPARING FEATURE CONFIGURATIONS")
    logger.info("=" * 80)
    
    loader = DataLoader("./data")
    df = loader.load_creditcard_dataset()
    train_df, _, _ = loader.get_chronological_split(df)
    X_train, _ = loader.get_features_and_target(train_df)
    
    configs = {
        "Minimal": FeatureEngineerConfig(
            create_time_features=False,
            create_amount_features=False,
            create_velocity_features=False,
            create_rolling_features=False,
            create_interaction_features=False,
            create_pca_stats=False,
        ),
        "Basic": FeatureEngineerConfig(
            create_time_features=True,
            create_amount_features=True,
            create_velocity_features=False,
            create_rolling_features=False,
            create_interaction_features=False,
            create_pca_stats=False,
        ),
        "Standard": FeatureEngineerConfig(
            create_time_features=True,
            create_amount_features=True,
            create_velocity_features=True,
            create_rolling_features=True,
            create_interaction_features=True,
            create_pca_stats=True,
        ),
        "Full": FeatureEngineerConfig(
            create_time_features=True,
            create_cyclical_time=True,
            create_amount_features=True,
            create_amount_percentiles=True,
            create_velocity_features=True,
            create_rolling_features=True,
            create_interaction_features=True,
            create_pca_stats=True,
        ),
    }
    
    results = []
    for name, config in configs.items():
        fe = CreditCardFeatureEngineer(config)
        fe.fit(X_train)
        
        X_sample = X_train.head(100)
        X_transformed = fe.transform(X_sample)
        
        results.append({
            "Configuration": name,
            "Input Features": X_sample.shape[1],
            "Output Features": X_transformed.shape[1],
            "New Features": X_transformed.shape[1] - X_sample.shape[1],
        })
        
        logger.info(f"{name}: {X_sample.shape[1]} → {X_transformed.shape[1]} features (+{X_transformed.shape[1] - X_sample.shape[1]})")
    
    results_df = pd.DataFrame(results)
    logger.info("\nComparison Summary:")
    print(results_df.to_string(index=False))
    
    return results_df


if __name__ == "__main__":
    # Run tests
    fe, X_transformed = test_feature_engineering()
    
    # Compare configurations
    compare_feature_configs()
