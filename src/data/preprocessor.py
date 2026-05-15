"""Data preprocessing pipeline with scikit-learn transformers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
from pathlib import Path

from src.core.logging import get_logger
from src.core.exceptions import FeatureEngineeringError

logger = get_logger(__name__)


@dataclass
class PreprocessorConfig:
    """Configuration for data preprocessing."""
    scale_amount: bool = True
    scale_time: bool = True
    use_robust_scaler: bool = True  # Better for outliers
    handle_missing: str = "median"  # median, mean, zero
    clip_outliers: bool = False
    outlier_std_threshold: float = 5.0


class BasePreprocessor(ABC, BaseEstimator, TransformerMixin):
    """Abstract base class for preprocessors following sklearn interface."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BasePreprocessor":
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        pass
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class CreditCardPreprocessor(BasePreprocessor):
    """Preprocessor for ULB Credit Card Fraud dataset."""
    
    # V1-V28 are already PCA transformed, Amount and Time need scaling
    PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
    RAW_FEATURES = ["Amount", "Time"]
    ALL_FEATURES = PCA_FEATURES + RAW_FEATURES
    
    def __init__(self, config: Optional[PreprocessorConfig] = None):
        self.config = config or PreprocessorConfig()
        self._fitted = False
        self._scaler_amount: Optional[BaseEstimator] = None
        self._scaler_time: Optional[BaseEstimator] = None
        self._feature_stats: dict[str, dict] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CreditCardPreprocessor":
        """Fit preprocessor on training data."""
        logger.info("Fitting CreditCardPreprocessor", n_samples=len(X))
        
        # Validate columns
        missing_cols = set(self.ALL_FEATURES) - set(X.columns)
        if missing_cols:
            raise FeatureEngineeringError(
                f"Missing columns: {missing_cols}",
                details={"required": self.ALL_FEATURES, "found": list(X.columns)}
            )
        
        # Compute statistics for missing value handling
        self._feature_stats = {
            col: {
                "median": X[col].median(),
                "mean": X[col].mean(),
                "std": X[col].std(),
            }
            for col in self.ALL_FEATURES
        }
        
        # Initialize and fit scalers
        ScalerClass = RobustScaler if self.config.use_robust_scaler else StandardScaler
        
        if self.config.scale_amount:
            self._scaler_amount = ScalerClass()
            self._scaler_amount.fit(X[["Amount"]])
            
        if self.config.scale_time:
            self._scaler_time = ScalerClass()
            self._scaler_time.fit(X[["Time"]])
        
        self._fitted = True
        logger.info("CreditCardPreprocessor fitted successfully")
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform data using fitted preprocessor.
        
        Handles both base features (V1-V28, Amount, Time) and engineered features.
        Only scales Amount and Time, preserves all other features.
        """
        if not self._fitted:
            raise FeatureEngineeringError("Preprocessor not fitted")
        
        X_copy = X.copy()
        
        # Handle missing values for base features
        for col in self.ALL_FEATURES:
            if col in X_copy.columns and X_copy[col].isna().any():
                fill_value = self._feature_stats[col][self.config.handle_missing]
                X_copy[col] = X_copy[col].fillna(fill_value)
        
        # Handle missing values for other features with 0
        for col in X_copy.columns:
            if X_copy[col].isna().any():
                X_copy[col] = X_copy[col].fillna(0)
        
        # Clip outliers if configured (only for base features)
        if self.config.clip_outliers:
            for col in self.ALL_FEATURES:
                if col in X_copy.columns:
                    mean = self._feature_stats[col]["mean"]
                    std = self._feature_stats[col]["std"]
                    threshold = self.config.outlier_std_threshold * std
                    X_copy[col] = X_copy[col].clip(mean - threshold, mean + threshold)
        
        # Scale Amount if present
        if self.config.scale_amount and self._scaler_amount and "Amount" in X_copy.columns:
            X_copy["Amount"] = self._scaler_amount.transform(X_copy[["Amount"]])
        
        # Scale Time if present
        if self.config.scale_time and self._scaler_time and "Time" in X_copy.columns:
            X_copy["Time"] = self._scaler_time.transform(X_copy[["Time"]])
        
        return X_copy.values
    
    def get_feature_names(self) -> list[str]:
        """Get output feature names in order."""
        return self.ALL_FEATURES
    
    def save(self, path: str) -> Path:
        """Save preprocessor to disk."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        logger.info("Preprocessor saved", path=str(filepath))
        return filepath
    
    @classmethod
    def load(cls, path: str) -> "CreditCardPreprocessor":
        """Load preprocessor from disk."""
        preprocessor = joblib.load(path)
        logger.info("Preprocessor loaded", path=path)
        return preprocessor
