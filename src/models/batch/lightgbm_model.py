"""LightGBM model for fraud detection."""

import numpy as np
import lightgbm as lgb
from typing import Dict, Any, Optional, List

from src.models.base import BaseFraudModel
from src.core.logging import get_logger
from src.core.exceptions import PredictionError

logger = get_logger(__name__)


class LightGBMFraudModel(BaseFraudModel):
    """LightGBM classifier for fraud detection.
    
    Gradient boosting framework using tree-based learning algorithms.
    Known for speed and efficiency with large datasets.
    Uses histogram-based algorithm for faster training.
    """
    
    DEFAULT_PARAMS = {
        "n_estimators": 100,
        "max_depth": -1,  # No limit
        "num_leaves": 31,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "reg_alpha": 0.1,  # L1 regularization
        "reg_lambda": 0.1,  # L2 regularization
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "importance_type": "gain",
        "verbosity": -1,  # Suppress warnings
    }
    
    def __init__(
        self,
        name: str = "lightgbm",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = lgb.LGBMClassifier(**self.params)
        self._early_stopping_rounds: Optional[int] = None
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        early_stopping_rounds: int = 50,
        **kwargs
    ) -> "LightGBMFraudModel":
        """Train LightGBM model with optional early stopping."""
        self.feature_names = feature_names
        self._early_stopping_rounds = early_stopping_rounds
        
        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        
        logger.info(
            "Training LightGBM",
            samples=len(X),
            features=X.shape[1],
            positive_rate=f"{pos_count/len(y)*100:.3f}%"
        )
        
        fit_params = {
            "feature_name": feature_names if feature_names else "auto",
        }
        
        # Add early stopping if validation data provided
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["eval_names"] = ["validation"]
            fit_params["callbacks"] = [
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),  # Suppress iteration logs
            ]
        
        self.model.fit(X, y, **fit_params)
        
        self.is_fitted = True
        self.metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "class_balance": pos_count / neg_count if neg_count > 0 else 0,
            "params": self.params,
            "best_iteration": self.model.best_iteration_ if hasattr(self.model, "best_iteration_") else None,
            "n_trees": self.model.n_estimators_,
        }
        
        logger.info(
            "LightGBM training completed",
            best_iteration=self.metadata.get("best_iteration"),
            n_trees=self.metadata["n_trees"]
        )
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
    
    def get_feature_importance(self, importance_type: str = "gain") -> Optional[Dict[str, float]]:
        """Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('split' or 'gain')
        """
        if not self.is_fitted or self.feature_names is None:
            return None
        
        importances = self.model.booster_.feature_importance(importance_type=importance_type)
        return dict(zip(self.feature_names, importances))
