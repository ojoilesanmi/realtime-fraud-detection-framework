"""XGBoost model for fraud detection."""

import numpy as np
import xgboost as xgb
from typing import Dict, Any, Optional

from src.models.base import BaseFraudModel
from src.core.logging import get_logger
from src.core.exceptions import PredictionError

logger = get_logger(__name__)


class XGBoostFraudModel(BaseFraudModel):
    """XGBoost classifier for fraud detection."""
    
    DEFAULT_PARAMS = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 1,  # Will be adjusted for class imbalance
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "auc",
    }
    
    def __init__(
        self,
        name: str = "xgboost",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = xgb.XGBClassifier(**self.params)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[list] = None,
        **kwargs
    ) -> "XGBoostFraudModel":
        """
        Train XGBoost model.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            feature_names: List of feature names
        """
        self.feature_names = feature_names
        
        # Adjust for class imbalance
        neg_count = np.sum(y == 0)
        pos_count = np.sum(y == 1)
        self.model.set_params(scale_pos_weight=neg_count / pos_count)
        
        logger.info(
            "Training XGBoost model",
            samples=len(X),
            positive_rate=f"{pos_count/len(y)*100:.3f}%"
        )
        
        eval_set = [(X, y)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=False,
            **kwargs
        )
        
        self.is_fitted = True
        self.metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "class_balance": pos_count / neg_count,
            "params": self.params,
        }
        
        best_iter = getattr(self.model, "best_iteration", None)
        logger.info("XGBoost training completed", best_iteration=best_iter)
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
