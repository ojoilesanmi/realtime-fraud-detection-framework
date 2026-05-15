"""API dependency injection for FastAPI."""

from typing import Optional, AsyncGenerator
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import settings
from src.core.logging import get_logger
from src.core.exceptions import ModelLoadError, PredictionError, ValidationError
from src.database.connection import get_db_session
from src.models.base import BaseFraudModel
from src.models.batch.lightgbm_model import LightGBMFraudModel
from src.explainability.shap_explainer import FraudExplainer
from src.data.paysim_loader import PaySimLoader

logger = get_logger(__name__)


class ModelService:
    """Service for model inference operations.
    
    Implements the Service Layer pattern to encapsulate
    model loading, preprocessing, and inference logic.
    """
    
    _instance: Optional["ModelService"] = None
    
    def __init__(self):
        self._model: Optional[BaseFraudModel] = None
        self._loader: Optional[PaySimLoader] = None
        self._explainer: Optional[FraudExplainer] = None
        self._feature_names: list = [
            "step", "type_encoded", "amount",
            "oldbalanceorg", "newbalanceorig", "oldbalancedest", "newbalancedest",
            "balance_diff_orig", "balance_diff_dest",
            "error_balance_orig", "error_balance_dest",
            "hour_of_day", "day", "amount_to_balance_orig",
        ]
    
    @classmethod
    def get_instance(cls) -> "ModelService":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def initialize(self) -> None:
        """Initialize model service by loading model and preprocessor."""
        model_path = Path("data/models_paysim/paysim_lightgbm_1.0.0.joblib")
        loader_path = Path("data/models_paysim/paysim_loader.joblib")

        if not model_path.exists():
            raise ModelLoadError(
                f"PaySim LightGBM model file not found: {model_path}",
                details={"path": str(model_path)},
            )
        if not loader_path.exists():
            raise ModelLoadError(
                f"PaySim loader file not found: {loader_path}",
                details={"path": str(loader_path)},
            )

        self._model = LightGBMFraudModel.load(str(model_path))
        self._loader = PaySimLoader.load_saved(str(loader_path))
        self._explainer = FraudExplainer(
            model=self._model.model,
            feature_names=self._feature_names,
        )
        logger.info(
            "Loaded PaySim LightGBM model",
            model_path=str(model_path),
            loader_path=str(loader_path),
        )
    
    def predict(self, features: dict) -> dict:
        """Make fraud prediction for a transaction.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            Prediction result dictionary
        """
        if self._model is None:
            raise PredictionError("Model service is not initialized")

        # Convert features to array
        X = self._features_to_array(features)
        
        # Get prediction
        proba = self._model.predict_proba(X)[0]
        prediction = proba >= settings.fraud_threshold
        
        # Calculate confidence
        confidence = max(proba, 1 - proba)
        
        return {
            "fraud_probability": float(proba),
            "fraud_prediction": bool(prediction),
            "confidence": float(confidence),
        }
    
    def predict_batch(self, batch_features: list) -> list:
        """Make predictions for multiple transactions."""
        return [self.predict(f) for f in batch_features]
    
    def explain(self, features: dict, top_n: int = 5) -> dict:
        """Generate SHAP explanation for a transaction."""
        X = self._features_to_array(features)
        
        if self._explainer is None:
            # Return mock explanation
            return {
                "base_value": 0.017,
                "shap_values": {f"V{i}": 0.01 for i in range(1, 6)},
                "top_features": [
                    {"feature": "V14", "value": -5.2, "shap_value": 0.32, "impact": "increases_fraud"},
                ],
                "explanation_time_ms": 10.0,
            }
        
        return self._explainer.explain(X, top_n=top_n)
    
    def _features_to_array(self, features: dict) -> np.ndarray:
        """Convert PaySim transaction fields to the trained model feature array."""
        if self._loader is None:
            raise PredictionError("PaySim loader is not initialized")

        transaction_type = str(features["type"]).upper()
        if transaction_type not in {"CASH_OUT", "TRANSFER"}:
            raise ValidationError(
                "Unsupported transaction type for the deployed PaySim model",
                details={"allowed_types": ["CASH_OUT", "TRANSFER"]},
            )

        df = pd.DataFrame([
            {
                "step": features["step"],
                "type": transaction_type,
                "amount": features["amount"],
                "oldbalanceorg": features["oldbalanceOrg"],
                "newbalanceorig": features["newbalanceOrig"],
                "oldbalancedest": features["oldbalanceDest"],
                "newbalancedest": features["newbalanceDest"],
            }
        ])

        df["type_encoded"] = self._loader._type_encoder.transform(df["type"])
        if self._loader.config.scale_amounts and self._loader._scaler:
            amount_cols = [
                "amount", "oldbalanceorg", "newbalanceorig",
                "oldbalancedest", "newbalancedest",
            ]
            df[amount_cols] = self._loader._scaler.transform(df[amount_cols])

        X = self._loader._engineer_features(df)
        return X[self._feature_names].to_numpy()
    
    @property
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None


# Dependency functions for FastAPI
async def get_model_service() -> ModelService:
    """Get model service instance."""
    service = ModelService.get_instance()
    if not service.is_model_loaded:
        service.initialize()
    return service


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Get database session."""
    async for session in get_db_session():
        yield session
