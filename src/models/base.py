"""Base model interface for fraud detection models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from src.core.logging import get_logger

logger = get_logger(__name__)


class BaseFraudModel(ABC):
    """Abstract base class for fraud detection models."""
    
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.model = None
        self.is_fitted = False
        self.feature_names: Optional[list] = None
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "BaseFraudModel":
        """Train the model on data."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make binary predictions."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict fraud probability."""
        pass
    
    def save(self, path: str) -> Path:
        """Save model to disk."""
        filepath = Path(path) / f"{self.name}_{self.version}.joblib"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            "model": self.model,
            "name": self.name,
            "version": self.version,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
        }
        
        joblib.dump(model_data, filepath)
        logger.info("Model saved", path=str(filepath))
        return filepath
    
    @classmethod
    def load(cls, path: str) -> "BaseFraudModel":
        """Load model from disk."""
        model_data = joblib.load(path)
        
        instance = cls.__new__(cls)
        instance.model = model_data["model"]
        instance.name = model_data["name"]
        instance.version = model_data["version"]
        instance.feature_names = model_data["feature_names"]
        instance.metadata = model_data["metadata"]
        instance.is_fitted = True
        
        logger.info("Model loaded", name=instance.name, version=instance.version)
        return instance
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance scores if available."""
        if not self.is_fitted or self.feature_names is None:
            return None
        
        if hasattr(self.model, "feature_importances_"):
            return dict(zip(self.feature_names, self.model.feature_importances_))
        return None
