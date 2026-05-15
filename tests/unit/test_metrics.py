"""Unit tests for evaluation metrics."""

import pytest
import numpy as np

from src.evaluation.metrics import (
    ClassificationMetrics,
    FraudMetricsCalculator,
)


class TestFraudMetricsCalculator:
    """Test suite for FraudMetricsCalculator."""
    
    @pytest.fixture
    def binary_predictions(self):
        """Create sample predictions for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        y_true = np.random.choice([0, 1], n_samples, p=[0.98, 0.02])
        
        # Create somewhat correlated predictions
        noise = np.random.rand(n_samples) * 0.3
        y_pred_proba = np.clip(y_true * 0.7 + noise, 0, 1)
        
        return y_true, y_pred_proba
    
    def test_calculate_all(self, binary_predictions):
        """Test comprehensive metric calculation."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        metrics = calculator.calculate_all(y_true, y_pred_proba)
        
        assert isinstance(metrics, ClassificationMetrics)
        assert 0 <= metrics.accuracy <= 1
        assert 0 <= metrics.precision <= 1
        assert 0 <= metrics.recall <= 1
        assert 0 <= metrics.f1 <= 1
        assert 0 <= metrics.roc_auc <= 1
        assert 0 <= metrics.pr_auc <= 1
    
    def test_threshold_effect(self, binary_predictions):
        """Test that threshold affects predictions."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        
        metrics_low = calculator.calculate_all(y_true, y_pred_proba, threshold=0.3)
        metrics_high = calculator.calculate_all(y_true, y_pred_proba, threshold=0.7)
        
        # Lower threshold should give higher recall
        assert metrics_low.recall >= metrics_high.recall
        # Higher threshold should give higher precision (generally)
        # Not always true, but helps catch obvious issues
    
    def test_confusion_matrix_shape(self, binary_predictions):
        """Test confusion matrix shape."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        metrics = calculator.calculate_all(y_true, y_pred_proba)
        
        assert metrics.confusion_matrix.shape == (2, 2)
    
    def test_find_optimal_threshold(self, binary_predictions):
        """Test optimal threshold finding."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        optimal_thresh, optimal_score = calculator.find_optimal_threshold(
            y_true, y_pred_proba, metric="f1"
        )
        
        assert 0 < optimal_thresh < 1
        assert 0 <= optimal_score <= 1
    
    def test_find_optimal_threshold_precision(self, binary_predictions):
        """Test threshold optimization for precision."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        optimal_thresh, _ = calculator.find_optimal_threshold(
            y_true, y_pred_proba, metric="precision"
        )
        
        # Optimal precision threshold tends to be higher
        assert 0 < optimal_thresh < 1
    
    def test_get_curve_data(self, binary_predictions):
        """Test ROC and PR curve data generation."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        curves = calculator.get_curve_data(y_true, y_pred_proba)
        
        assert "roc" in curves
        assert "pr" in curves
        
        assert "fpr" in curves["roc"]
        assert "tpr" in curves["roc"]
        
        assert "precision" in curves["pr"]
        assert "recall" in curves["pr"]
    
    def test_metrics_to_dict(self, binary_predictions):
        """Test metrics serialization."""
        y_true, y_pred_proba = binary_predictions
        
        calculator = FraudMetricsCalculator()
        metrics = calculator.calculate_all(y_true, y_pred_proba)
        
        metrics_dict = metrics.to_dict()
        
        assert isinstance(metrics_dict, dict)
        assert "accuracy" in metrics_dict
        assert "roc_auc" in metrics_dict
        assert "confusion_matrix" in metrics_dict
        assert isinstance(metrics_dict["confusion_matrix"], list)
    
    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([0, 0, 0, 1, 1])
        y_pred_proba = np.array([0.1, 0.2, 0.1, 0.9, 0.95])
        
        calculator = FraudMetricsCalculator()
        metrics = calculator.calculate_all(y_true, y_pred_proba)
        
        assert metrics.accuracy == 1.0
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0
    
    def test_all_zeros(self):
        """Test metrics when all predictions are negative."""
        y_true = np.array([0, 0, 0, 1, 1])
        y_pred_proba = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        
        calculator = FraudMetricsCalculator()
        metrics = calculator.calculate_all(y_true, y_pred_proba)
        
        # Should handle edge case gracefully
        assert metrics.recall == 0.0  # No positives predicted
    
    def test_cost_sensitive_threshold(self, binary_predictions):
        """Test cost-sensitive threshold optimization."""
        y_true, y_pred_proba = binary_predictions
        
        # High fraud cost should favor lower threshold (more recalls)
        calculator = FraudMetricsCalculator(fraud_cost=10.0, false_positive_cost=0.1)
        optimal_thresh, _ = calculator.find_optimal_threshold(
            y_true, y_pred_proba, metric="cost"
        )
        
        assert 0 < optimal_thresh < 1
