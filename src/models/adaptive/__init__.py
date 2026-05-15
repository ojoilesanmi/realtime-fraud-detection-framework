"""Adaptive/online learning models for streaming fraud detection."""

from src.models.adaptive.base_adaptive import BaseAdaptiveModel, AdaptiveModelMetrics
from src.models.adaptive.hoeffding_tree import HoeffdingTreeFraudModel
from src.models.adaptive.adaptive_rf import AdaptiveRandomForestFraudModel
from src.core.exceptions import ModelNotFoundError

__all__ = [
    "BaseAdaptiveModel",
    "AdaptiveModelMetrics",
    "HoeffdingTreeFraudModel",
    "AdaptiveRandomForestFraudModel",
]

# Adaptive model factory
ADAPTIVE_MODEL_REGISTRY = {
    "hoeffding_tree": HoeffdingTreeFraudModel,
    "adaptive_random_forest": AdaptiveRandomForestFraudModel,
}


def get_adaptive_model_class(model_type: str):
    """Get adaptive model class by type name."""
    if model_type not in ADAPTIVE_MODEL_REGISTRY:
        raise ModelNotFoundError(
            f"Unknown adaptive model type: {model_type}",
            details={"available_models": list(ADAPTIVE_MODEL_REGISTRY.keys())},
        )
    return ADAPTIVE_MODEL_REGISTRY[model_type]
