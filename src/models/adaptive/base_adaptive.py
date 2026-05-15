"""Base class for adaptive/online learning models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import numpy as np
from pathlib import Path
import pickle
from datetime import datetime

from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AdaptiveModelMetrics:
    """Metrics tracked during online learning."""
    samples_seen: int = 0
    correct_predictions: int = 0
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    cumulative_loss: float = 0.0
    
    @property
    def accuracy(self) -> float:
        if self.samples_seen == 0:
            return 0.0
        return self.correct_predictions / self.samples_seen
    
    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0
    
    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0
    
    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "samples_seen": self.samples_seen,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "cumulative_loss": self.cumulative_loss,
        }


class BaseAdaptiveModel(ABC):
    """Abstract base class for adaptive/online learning fraud models.
    
    These models learn incrementally from a stream of data, one sample at a time.
    Follows the River library conventions for online learning.
    """
    
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.model = None
        self.feature_names: Optional[List[str]] = None
        self.metrics = AdaptiveModelMetrics()
        self.created_at = datetime.utcnow()
        self._drift_detector = None
    
    @abstractmethod
    def learn_one(self, x: Dict[str, float], y: int) -> "BaseAdaptiveModel":
        """Learn from a single sample.
        
        Args:
            x: Feature dictionary {feature_name: value}
            y: Label (0 or 1)
        """
        pass
    
    @abstractmethod
    def predict_one(self, x: Dict[str, float]) -> int:
        """Predict class for a single sample."""
        pass
    
    @abstractmethod
    def predict_proba_one(self, x: Dict[str, float]) -> Dict[int, float]:
        """Predict class probabilities for a single sample.
        
        Returns:
            Dict mapping class (0 or 1) to probability
        """
        pass
    
    def learn_many(self, X: List[Dict[str, float]], y: List[int]) -> "BaseAdaptiveModel":
        """Learn from multiple samples sequentially."""
        for xi, yi in zip(X, y):
            self.learn_one(xi, yi)
        return self
    
    def predict_many(self, X: List[Dict[str, float]]) -> List[int]:
        """Predict classes for multiple samples."""
        return [self.predict_one(x) for x in X]
    
    def update_metrics(self, y_true: int, y_pred: int, y_prob: float) -> None:
        """Update running metrics after prediction."""
        self.metrics.samples_seen += 1
        
        if y_pred == y_true:
            self.metrics.correct_predictions += 1
        
        if y_true == 1 and y_pred == 1:
            self.metrics.true_positives += 1
        elif y_true == 0 and y_pred == 1:
            self.metrics.false_positives += 1
        elif y_true == 0 and y_pred == 0:
            self.metrics.true_negatives += 1
        else:
            self.metrics.false_negatives += 1
        
        # Log loss
        eps = 1e-15
        y_prob = np.clip(y_prob, eps, 1 - eps)
        loss = -y_true * np.log(y_prob) - (1 - y_true) * np.log(1 - y_prob)
        self.metrics.cumulative_loss += loss
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics."""
        return self.metrics.to_dict()
    
    def save(self, path: str) -> Path:
        """Save model to disk."""
        filepath = Path(path) / f"{self.name}_{self.version}_adaptive.pkl"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        
        logger.info("Adaptive model saved", path=str(filepath))
        return filepath
    
    @classmethod
    def load(cls, path: str) -> "BaseAdaptiveModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info("Adaptive model loaded", path=path)
        return model
    
    def reset_metrics(self) -> None:
        """Reset running metrics."""
        self.metrics = AdaptiveModelMetrics()
