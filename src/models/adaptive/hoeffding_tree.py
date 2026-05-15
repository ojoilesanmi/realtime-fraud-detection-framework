"""Hoeffding Tree for online fraud detection using River."""

from typing import Dict, Any, Optional, List
from river import tree
from river.drift import ADWIN

from src.models.adaptive.base_adaptive import BaseAdaptiveModel
from src.core.logging import get_logger

logger = get_logger(__name__)


class HoeffdingTreeFraudModel(BaseAdaptiveModel):
    """Hoeffding Tree (VFDT) classifier for online fraud detection.
    
    The Hoeffding Tree is an incremental decision tree learner that uses
    the Hoeffding bound to guarantee that the tree learned from streaming
    data converges to the same tree learned in batch mode.
    
    Features:
    - Incremental learning from data streams
    - Memory efficient (only stores statistics at leaves)
    - Optional concept drift detection with ADWIN
    - Supports both binary classification and probability estimation
    """
    
    DEFAULT_PARAMS = {
        "grace_period": 200,           # Samples before considering split
        "max_depth": 20,               # Maximum tree depth
        "split_criterion": "gini",     # gini or info_gain
        "delta": 1e-7,                 # Hoeffding bound confidence
        "tau": 0.05,                   # Tie-breaking threshold
        "leaf_prediction": "nba",      # Naive Bayes Adaptive
        "nb_threshold": 0,             # Samples before NB
        "nominal_attributes": None,    # Categorical feature indices
        "splitter": None,              # Custom splitter
        "binary_split": False,         # Force binary splits
        "min_branch_fraction": 0.01,   # Min fraction for branch
        "max_share_to_split": 0.99,    # Max share to split
        "max_size": 100,               # Max tree size in MB
        "memory_estimate_period": 1000000,  # Memory check period
        "stop_mem_management": False,  # Disable memory management
        "remove_poor_attrs": False,    # Remove underperforming attrs
        "merit_preprune": True,        # Pre-pruning based on merit
    }
    
    def __init__(
        self,
        name: str = "hoeffding_tree",
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None,
        use_drift_detection: bool = True,
    ):
        super().__init__(name, version)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = tree.HoeffdingTreeClassifier(**self.params)
        self.use_drift_detection = use_drift_detection
        
        # Initialize drift detector
        if use_drift_detection:
            self._drift_detector = ADWIN()
        
        self._drift_detected_count = 0
    
    def learn_one(self, x: Dict[str, float], y: int) -> "HoeffdingTreeFraudModel":
        """Learn from a single sample."""
        # Make prediction before learning (for metrics)
        proba = self.predict_proba_one(x)
        y_pred = 1 if proba.get(1, 0) >= 0.5 else 0
        
        # Update metrics
        self.update_metrics(y, y_pred, proba.get(1, 0.5))
        
        # Detect concept drift if enabled
        if self.use_drift_detection:
            error = 0 if y_pred == y else 1
            self._drift_detector.update(error)
            if self._drift_detector.drift_detected:
                self._drift_detected_count += 1
                logger.warning(
                    "Concept drift detected",
                    model=self.name,
                    samples_seen=self.metrics.samples_seen,
                    drift_count=self._drift_detected_count
                )
        
        # Learn from sample
        self.model.learn_one(x, y)
        return self
    
    def predict_one(self, x: Dict[str, float]) -> int:
        """Predict class for a single sample."""
        proba = self.predict_proba_one(x)
        return 1 if proba.get(1, 0) >= 0.5 else 0
    
    def predict_proba_one(self, x: Dict[str, float]) -> Dict[int, float]:
        """Predict class probabilities for a single sample."""
        proba = self.model.predict_proba_one(x)
        # Ensure both classes are present
        if proba is None:
            return {0: 0.5, 1: 0.5}
        return {0: proba.get(0, 0.5), 1: proba.get(1, 0.5)}
    
    def get_tree_info(self) -> Dict[str, Any]:
        """Get information about the current tree structure."""
        return {
            "n_nodes": self.model.n_nodes if hasattr(self.model, "n_nodes") else 0,
            "n_leaves": self.model.n_leaves if hasattr(self.model, "n_leaves") else 0,
            "height": self.model.height if hasattr(self.model, "height") else 0,
            "drift_detected_count": self._drift_detected_count,
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics including tree info."""
        metrics = super().get_metrics()
        metrics.update(self.get_tree_info())
        return metrics
