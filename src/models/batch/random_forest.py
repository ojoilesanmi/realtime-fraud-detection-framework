"""Random Forest model for fraud detection."""

import numpy as np
from typing import Dict, Any, Optional
from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseFraudModel
from src.core.logging import get_logger
from src.core.exceptions import PredictionError

logger = get_logger(__name__)


class RandomForestFraudModel(BaseFraudModel):
    """Random Forest classifier for fraud detection.
    
    Ensemble model that combines multiple decision trees.
    Handles class imbalance through class weighting and supports
    out-of-bag error estimation.
    """
    
    DEFAULT_PARAMS = {
        "n_estimators": 100,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",  # Handle imbalance at tree level
        "bootstrap": True,
        "oob_score": True,  # Out-of-bag score estimation
        "random_state": 42,
        "n_jobs": -1,
    }
    
    def __init__(
        self,
        name: str = "random_forest",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = RandomForestClassifier(**self.params)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[list] = None,
        **kwargs
    ) -> "RandomForestFraudModel":
        """Train Random Forest model."""
        self.feature_names = feature_names
        
        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        
        logger.info(
            "Training Random Forest",
            samples=len(X),
            features=X.shape[1],
            n_estimators=self.params["n_estimators"],
            positive_rate=f"{pos_count/len(y)*100:.3f}%"
        )
        
        self.model.fit(X, y)
        
        self.is_fitted = True
        self.metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "class_balance": pos_count / neg_count if neg_count > 0 else 0,
            "params": self.params,
            "oob_score": self.model.oob_score_ if self.params.get("oob_score") else None,
            "n_trees": len(self.model.estimators_),
        }
        
        logger.info(
            "Random Forest training completed",
            oob_score=self.metadata.get("oob_score"),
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
    
    def get_tree_depths(self) -> Dict[str, float]:
        """Get statistics about tree depths in the forest."""
        if not self.is_fitted:
            return {}
        
        depths = [tree.get_depth() for tree in self.model.estimators_]
        return {
            "mean_depth": float(np.mean(depths)),
            "max_depth": int(max(depths)),
            "min_depth": int(min(depths)),
        }
