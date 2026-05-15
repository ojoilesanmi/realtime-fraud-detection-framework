"""Comprehensive metrics for fraud detection model evaluation."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from src.core.exceptions import ValidationError

from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ClassificationMetrics:
    """Container for classification metrics."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float  # Precision-Recall AUC (better for imbalanced data)
    confusion_matrix: np.ndarray
    
    # Threshold-specific metrics
    threshold: float = 0.5
    
    # Additional fraud-specific metrics
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "threshold": self.threshold,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
        }


class FraudMetricsCalculator:
    """Calculate comprehensive metrics for fraud detection models.
    
    Focuses on metrics important for imbalanced fraud detection:
    - PR-AUC (more informative than ROC-AUC for imbalanced data)
    - Cost-sensitive metrics
    - Threshold optimization
    """
    
    def __init__(
        self,
        fraud_cost: float = 1.0,
        false_positive_cost: float = 0.1,
    ):
        """Initialize calculator with cost parameters.
        
        Args:
            fraud_cost: Cost of missing a fraud (false negative)
            false_positive_cost: Cost of flagging legitimate as fraud
        """
        self.fraud_cost = fraud_cost
        self.false_positive_cost = false_positive_cost
    
    def calculate_all(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> ClassificationMetrics:
        """Calculate all classification metrics.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities for positive class
            threshold: Classification threshold
        """
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC metrics (handle edge cases)
        try:
            roc_auc = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            roc_auc = 0.5  # Default for single class
        
        try:
            pr_auc = average_precision_score(y_true, y_pred_proba)
        except ValueError:
            pr_auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Error rates
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        return ClassificationMetrics(
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            roc_auc=float(roc_auc),
            pr_auc=float(pr_auc),
            confusion_matrix=cm,
            threshold=threshold,
            false_positive_rate=float(fpr),
            false_negative_rate=float(fnr),
        )
    
    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        metric: str = "f1",
    ) -> Tuple[float, float]:
        """Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            metric: Metric to optimize ('f1', 'precision', 'recall', 'cost')
            
        Returns:
            Tuple of (optimal_threshold, metric_value)
        """
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_threshold = 0.5
        best_score = 0.0
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            
            if metric == "f1":
                score = f1_score(y_true, y_pred, zero_division=0)
            elif metric == "precision":
                score = precision_score(y_true, y_pred, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_true, y_pred, zero_division=0)
            elif metric == "cost":
                cm = confusion_matrix(y_true, y_pred)
                tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
                # Lower cost is better, so negate for comparison
                score = -(fn * self.fraud_cost + fp * self.false_positive_cost)
            else:
                raise ValidationError(
                    f"Unknown metric: {metric}",
                    details={"allowed_metrics": ["f1", "precision", "recall", "cost"]},
                )
            
            if score > best_score:
                best_score = score
                best_threshold = thresh
        
        return best_threshold, best_score if metric != "cost" else -best_score
    
    def get_curve_data(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, Any]:
        """Get data for ROC and PR curves."""
        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
        
        # PR curve
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        return {
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": roc_thresholds.tolist()},
            "pr": {"precision": precision.tolist(), "recall": recall.tolist(), "thresholds": pr_thresholds.tolist()},
        }
