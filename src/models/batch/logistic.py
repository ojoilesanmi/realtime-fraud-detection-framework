"""Logistic Regression model for fraud detection - baseline model."""

import numpy as np
from typing import Dict, Any, Optional
from sklearn.linear_model import LogisticRegression

from src.models.base import BaseFraudModel
from src.core.logging import get_logger
from src.core.exceptions import PredictionError

logger = get_logger(__name__)


class LogisticRegressionFraudModel(BaseFraudModel):
    """Logistic Regression classifier for fraud detection.
    
    Serves as a baseline linear model for comparison with more complex models.
    Uses class weighting to handle imbalanced data.
    """
    
    DEFAULT_PARAMS = {
        "penalty": "l2",
        "C": 1.0,
        "class_weight": "balanced",  # Auto-adjust for class imbalance
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
        "n_jobs": -1,
    }
    
    def __init__(
        self,
        name: str = "logistic_regression",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = LogisticRegression(**self.params)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[list] = None,
        **kwargs
    ) -> "LogisticRegressionFraudModel":
        """Train Logistic Regression model."""
        self.feature_names = feature_names
        
        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        
        logger.info(
            "Training Logistic Regression",
            samples=len(X),
            features=X.shape[1],
            positive_rate=f"{pos_count/len(y)*100:.3f}%"
        )
        
        self.model.fit(X, y)
        
        self.is_fitted = True
        self.metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "class_balance": pos_count / neg_count if neg_count > 0 else 0,
            "params": self.params,
            "coefficients_mean": float(np.mean(np.abs(self.model.coef_))),
        }
        
        logger.info("Logistic Regression training completed")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make binary predictions."""
        if not self.is_fitted:
            raise PredictionError("Model has not been fitted yet")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict fraud probability."""
        if not self.is_fitted:
            raise PredictionError("Model has not been fitted yet")
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature coefficients as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None
        
        # Use absolute coefficients as importance measure
        coefficients = np.abs(self.model.coef_[0])
        return dict(zip(self.feature_names, coefficients))
