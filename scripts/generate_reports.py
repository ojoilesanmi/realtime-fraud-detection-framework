#!/usr/bin/env python3
"""Script to generate evaluation reports for thesis."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.loader import DataLoader
from src.data.preprocessor import CreditCardPreprocessor
from src.models.registry import ModelRegistry
from src.evaluation.metrics import FraudMetricsCalculator, ClassificationMetrics
from src.evaluation.latency import benchmark_inference
from src.evaluation.reports import EvaluationReportGenerator, ModelComparisonEntry

setup_logging()
logger = get_logger(__name__)


def generate_comparison_report(
    data_path: str,
    model_path: str,
    output_path: str,
):
    """Generate comprehensive model comparison report."""
    logger.info("Generating model comparison report")
    
    # Load test data
    loader = DataLoader(data_path)
    df = loader.load_creditcard_dataset()
    _, _, test_df = loader.get_chronological_split(df)
    X_test, y_test = loader.get_features_and_target(test_df)
    
    # Load preprocessor
    preprocessor = CreditCardPreprocessor.load(f"{model_path}/preprocessor.joblib")
    X_test_processed = preprocessor.transform(X_test)
    
    # Load model registry
    registry = ModelRegistry(model_path)
    calculator = FraudMetricsCalculator()
    report_generator = EvaluationReportGenerator(output_path)
    
    entries = []
    
    # Evaluate each registered model
    for model_meta in registry.list_models():
        try:
            model = registry.get_model(model_meta.name, model_meta.version)
            
            # Get predictions
            y_pred_proba = model.predict_proba(X_test_processed)
            
            # Calculate metrics
            metrics = calculator.calculate_all(y_test.values, y_pred_proba)
            
            # Benchmark latency
            latency_stats = benchmark_inference(
                lambda x: model.predict_proba(x),
                X_test_processed[:100],
                n_iterations=100,
            )
            
            entries.append(ModelComparisonEntry(
                model_name=model_meta.name,
                model_type=model_meta.model_type,
                metrics=metrics,
                latency=latency_stats,
                hyperparameters=model_meta.hyperparameters,
            ))
            
            logger.info(
                f"Evaluated {model_meta.name}",
                roc_auc=f"{metrics.roc_auc:.4f}",
                latency_ms=f"{latency_stats.mean_ms:.2f}",
            )
            
        except Exception as e:
            logger.error(f"Error evaluating {model_meta.name}: {e}")
    
    # Generate reports
    if entries:
        # JSON report
        comparison_report = report_generator.generate_model_comparison_report(entries)
        
        # LaTeX table
        latex_table = report_generator.generate_latex_table(entries)
        
        # Individual model summaries
        for entry in entries:
            model = registry.get_model(entry.model_name, "v1")
            y_pred_proba = model.predict_proba(X_test_processed)
            report_generator.generate_summary_statistics(
                y_test.values, y_pred_proba, entry.model_name
            )
        
        logger.info("Reports generated successfully", output_path=output_path)
    else:
        logger.warning("No models found to evaluate")


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation reports")
    parser.add_argument(
        "--data-path", type=str, default="./data",
        help="Path to data directory"
    )
    parser.add_argument(
        "--model-path", type=str, default="./data/models",
        help="Path to model directory"
    )
    parser.add_argument(
        "--output-path", type=str, default="./reports",
        help="Path to save reports"
    )
    
    args = parser.parse_args()
    
    generate_comparison_report(
        data_path=args.data_path,
        model_path=args.model_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
