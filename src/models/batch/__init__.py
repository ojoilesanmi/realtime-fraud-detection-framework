"""Batch machine learning models for fraud detection."""

from src.models.batch.logistic import LogisticRegressionFraudModel
from src.models.batch.random_forest import RandomForestFraudModel
from src.models.batch.xgboost_model import XGBoostFraudModel
from src.models.batch.lightgbm_model import LightGBMFraudModel
from src.core.exceptions import ModelNotFoundError

__all__ = [
    "LogisticRegressionFraudModel",
    "RandomForestFraudModel",
    "XGBoostFraudModel",
    "LightGBMFraudModel",
]

# Model factory for easy instantiation
MODEL_REGISTRY = {
    "logistic_regression": LogisticRegressionFraudModel,
    "random_forest": RandomForestFraudModel,
    "xgboost": XGBoostFraudModel,
    "lightgbm": LightGBMFraudModel,
}


def get_model_class(model_type: str):
    """Get model class by type name."""
    if model_type not in MODEL_REGISTRY:
        raise ModelNotFoundError(
            f"Unknown model type: {model_type}",
            details={"available_models": list(MODEL_REGISTRY.keys())},
        )
    return MODEL_REGISTRY[model_type]
