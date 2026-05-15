"""SHAP-based model explainability."""

import shap
import numpy as np
from typing import Dict, List, Any, Optional, Union
import time

from src.core.logging import get_logger
from src.core.config import settings
from src.core.exceptions import ExplanationError

logger = get_logger(__name__)


class FraudExplainer:
    """SHAP-based explainer for fraud detection models."""
    
    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        background_data: Optional[np.ndarray] = None,
    ):
        """
        Initialize the SHAP explainer.
        
        Args:
            model: Trained model (must be tree-based for TreeExplainer)
            feature_names: List of feature names
            background_data: Sample data for KernelExplainer (optional)
        """
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data
        
        # Initialize appropriate explainer
        try:
            self.explainer = shap.TreeExplainer(model)
            self.explainer_type = "tree"
            logger.info("Using TreeExplainer for SHAP")
        except Exception:
            if background_data is not None:
                self.explainer = shap.KernelExplainer(
                    model.predict_proba,
                    shap.sample(background_data, settings.shap_sample_size)
                )
                self.explainer_type = "kernel"
                logger.info("Using KernelExplainer for SHAP")
            else:
                raise ExplanationError(
                    "Background data required for non-tree models",
                    details={"explainer_type": "kernel"},
                )
    
    def explain(
        self,
        features: np.ndarray,
        top_n: int = 5,
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single transaction.
        
        Args:
            features: Feature values for one transaction (1D or 2D array)
            top_n: Number of top features to return
            
        Returns:
            Dictionary with explanation details
        """
        start_time = time.perf_counter()
        
        # Ensure 2D shape
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(features)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            # Binary classification: get positive class (fraud)
            shap_values = shap_values[1]
        
        shap_values_flat = shap_values[0] if shap_values.ndim > 1 else shap_values
        
        # Get base value
        if hasattr(self.explainer, "expected_value"):
            base_value = self.explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1]  # Fraud class
        else:
            base_value = 0.5
        
        # Create feature contributions
        contributions = list(zip(self.feature_names, features[0], shap_values_flat))
        
        # Sort by absolute SHAP value
        sorted_contributions = sorted(
            contributions,
            key=lambda x: abs(x[2]),
            reverse=True
        )[:top_n]
        
        top_features = [
            {
                "feature": name,
                "value": float(value),
                "shap_value": float(shap_val),
                "impact": "increases_fraud" if shap_val > 0 else "decreases_fraud",
            }
            for name, value, shap_val in sorted_contributions
        ]
        
        explanation_time = (time.perf_counter() - start_time) * 1000
        
        return {
            "base_value": float(base_value),
            "shap_values": {
                name: float(val)
                for name, val in zip(self.feature_names, shap_values_flat)
            },
            "top_features": top_features,
            "explanation_time_ms": explanation_time,
        }
    
    def explain_batch(
        self,
        features: np.ndarray,
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """Generate explanations for multiple transactions."""
        return [
            self.explain(features[i:i+1], top_n=top_n)
            for i in range(len(features))
        ]
