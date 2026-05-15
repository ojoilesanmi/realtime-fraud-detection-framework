"""Adaptive Random Forest for online fraud detection using River."""

from typing import Dict, Any, Optional, List
from river import ensemble
from river.drift import ADWIN

from src.models.adaptive.base_adaptive import BaseAdaptiveModel
from src.core.logging import get_logger

logger = get_logger(__name__)


class AdaptiveRandomForestFraudModel(BaseAdaptiveModel):
    """Adaptive Random Forest (ARF) classifier for online fraud detection.
    
    ARF is an ensemble of Hoeffding Trees that adapts to concept drift.
    Each tree has its own drift detector, and trees are reset/replaced
    when drift is detected. Uses online bagging for diversity.
    
    Features:
    - Ensemble of adaptive Hoeffding Trees
    - Built-in concept drift detection per tree
    - Online bagging with Poisson distribution
    - Background learners for smooth transitions
    - Handles both gradual and sudden drift
    """
    
    DEFAULT_PARAMS = {
        "n_models": 10,                    # Number of trees in forest
        "max_features": "sqrt",            # Features per split
        "lambda_value": 6,                 # Poisson lambda for bagging
        "grace_period": 50,                # Samples before split
        "delta": 0.01,                     # Hoeffding bound confidence
        "tau": 0.05,                       # Tie-breaking threshold
        "leaf_prediction": "nba",          # Naive Bayes Adaptive
        "nb_threshold": 0,                 # Samples before NB
        "seed": 42,                        # Random seed
        "drift_detector": None,            # Custom drift detector
        "warning_detector": None,          # Custom warning detector
    }
    
    def __init__(
        self,
        name: str = "adaptive_random_forest",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        
        # Initialize ARF classifier
        self.model = ensemble.AdaptiveRandomForestClassifier(
            n_models=self.params["n_models"],
            max_features=self.params["max_features"],
            lambda_value=self.params["lambda_value"],
            grace_period=self.params["grace_period"],
            delta=self.params["delta"],
            tau=self.params["tau"],
            leaf_prediction=self.params["leaf_prediction"],
            nb_threshold=self.params["nb_threshold"],
            seed=self.params["seed"],
        )
        
        self._trees_replaced = 0
    
    def learn_one(self, x: Dict[str, float], y: int) -> "AdaptiveRandomForestFraudModel":
        """Learn from a single sample."""
        # Make prediction before learning (for metrics)
        proba = self.predict_proba_one(x)
        y_pred = 1 if proba.get(1, 0) >= 0.5 else 0
        
        # Update metrics
        self.update_metrics(y, y_pred, proba.get(1, 0.5))
        
        # Learn from sample
        self.model.learn_one(x, y)
        return self
    
    def predict_one(self, x: Dict[str, float]) -> int:
        """Predict class for a single sample."""
        proba = self.predict_proba_one(x)
        return 1 if proba.get(1, 0) >= 0.5 else 0
    
    def predict_proba_one(self, x: Dict[str, float]) -> Dict[int, float]:
        """Predict class probabilities for a single sample.
        
        Uses soft voting from all trees in the forest.
        """
        proba = self.model.predict_proba_one(x)
        if proba is None:
            return {0: 0.5, 1: 0.5}
        return {0: proba.get(0, 0.5), 1: proba.get(1, 0.5)}
    
    def get_ensemble_info(self) -> Dict[str, Any]:
        """Get information about the ensemble."""
        return {
            "n_models": self.params["n_models"],
            "active_models": len(self.model) if hasattr(self.model, "__len__") else self.params["n_models"],
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics including ensemble info."""
        metrics = super().get_metrics()
        metrics.update(self.get_ensemble_info())
        return metrics
    
    def partial_fit_batch(
        self,
        X: List[Dict[str, float]],
        y: List[int],
        log_interval: int = 1000
    ) -> "AdaptiveRandomForestFraudModel":
        """Fit model on batch of samples sequentially (for evaluation)."""
        for i, (xi, yi) in enumerate(zip(X, y)):
            self.learn_one(xi, yi)
            
            if (i + 1) % log_interval == 0:
                metrics = self.get_metrics()
                logger.info(
                    "ARF training progress",
                    samples=i + 1,
                    accuracy=f"{metrics['accuracy']:.4f}",
                    f1=f"{metrics['f1_score']:.4f}"
                )
        
        return self
