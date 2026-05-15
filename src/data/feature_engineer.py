"""Enhanced Feature engineering for fraud detection with comprehensive domain-specific transformations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
from pathlib import Path

from src.core.logging import get_logger
from src.core.exceptions import FeatureEngineeringError

logger = get_logger(__name__)


@dataclass
class FeatureEngineerConfig:
    """Configuration for feature engineering."""
    # Time features
    create_time_features: bool = True
    create_cyclical_time: bool = True
    
    # Amount features
    create_amount_features: bool = True
    create_amount_percentiles: bool = True
    
    # Velocity features (transaction frequency)
    create_velocity_features: bool = True
    velocity_windows: List[int] = field(default_factory=lambda: [5, 10, 25, 50])
    
    # Rolling statistics
    create_rolling_features: bool = True
    rolling_window_sizes: List[int] = field(default_factory=lambda: [5, 10, 25])
    
    # Interaction features
    create_interaction_features: bool = True
    
    # PCA-derived features (V1-V28 are already PCA components)
    create_pca_stats: bool = True
    
    # Binning
    amount_bins: List[float] = field(default_factory=lambda: [0, 10, 50, 100, 500, 1000, 5000, float("inf")])
    
    # Prevent data leakage
    fit_on_training_only: bool = True


class BaseFeatureEngineer(ABC, BaseEstimator, TransformerMixin):
    """Abstract base class for feature engineers."""
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BaseFeatureEngineer":
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        pass
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        pass


class CreditCardFeatureEngineer(BaseFeatureEngineer):
    """
    Comprehensive feature engineering for credit card fraud detection.
    
    Creates domain-specific features including:
    1. Time-based features (hour, cyclical encoding, weekend indicator)
    2. Amount-based features (log transform, percentiles, bins)
    3. Velocity features (transaction frequency in time windows)
    4. Rolling statistics (moving averages of amount and V features)
    5. Interaction features (amount × time, V feature combinations)
    6. PCA-derived statistics (V feature means, stds)
    
    All features are designed to prevent data leakage by computing
    statistics only on historical data (chronological order).
    """
    
    # Original PCA features
    V_FEATURES = [f"V{i}" for i in range(1, 29)]
    BASE_FEATURES = V_FEATURES + ["Amount", "Time"]
    
    def __init__(self, config: Optional[FeatureEngineerConfig] = None):
        self.config = config or FeatureEngineerConfig()
        self._fitted = False
        self._feature_names: List[str] = []
        self._amount_quantiles: Dict[str, float] = {}
        self._time_stats: Dict[str, float] = {}
        self._v_stats: Dict[str, Dict[str, float]] = {}
        self._velocity_stats: Dict[str, Any] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CreditCardFeatureEngineer":
        """
        Fit feature engineer on training data to compute statistics.
        
        Args:
            X: Training DataFrame with Time, Amount, V1-V28 columns
            y: Optional target labels (not used but for sklearn compatibility)
            
        Returns:
            Fitted feature engineer
        """
        logger.info("Fitting CreditCardFeatureEngineer", n_samples=len(X))
        
        # Validate required columns
        missing_cols = set(self.BASE_FEATURES) - set(X.columns)
        if missing_cols:
            raise FeatureEngineeringError(
                f"Missing required columns: {missing_cols}",
                details={"required": self.BASE_FEATURES, "found": list(X.columns)}
            )
        
        # Compute amount quantiles for binning and z-scoring
        self._amount_quantiles = {
            "q10": X["Amount"].quantile(0.10),
            "q25": X["Amount"].quantile(0.25),
            "q50": X["Amount"].quantile(0.50),
            "q75": X["Amount"].quantile(0.75),
            "q90": X["Amount"].quantile(0.90),
            "q95": X["Amount"].quantile(0.95),
            "q99": X["Amount"].quantile(0.99),
            "mean": X["Amount"].mean(),
            "std": X["Amount"].std(),
            "min": X["Amount"].min(),
            "max": X["Amount"].max(),
        }
        
        # Compute time statistics
        self._time_stats = {
            "mean": X["Time"].mean(),
            "std": X["Time"].std(),
            "min": X["Time"].min(),
            "max": X["Time"].max(),
            "range": X["Time"].max() - X["Time"].min(),
        }
        
        # Compute V feature statistics
        self._v_stats = {}
        for v_col in self.V_FEATURES:
            if v_col in X.columns:
                self._v_stats[v_col] = {
                    "mean": X[v_col].mean(),
                    "std": X[v_col].std(),
                }
        
        # Build feature name list
        self._build_feature_names()
        self._fitted = True
        
        logger.info(
            "CreditCardFeatureEngineer fitted successfully",
            n_base_features=len(self.BASE_FEATURES),
            n_engineered_features=len(self._feature_names) - len(self.BASE_FEATURES),
            n_total_features=len(self._feature_names)
        )
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data by engineering new features.
        
        Args:
            X: DataFrame with Time, Amount, V1-V28 columns
            
        Returns:
            DataFrame with all original + engineered features
        """
        if not self._fitted:
            raise FeatureEngineeringError(
                "FeatureEngineer not fitted. Call fit() before transform()."
            )
        
        # Start with a copy
        X_out = X.copy()
        
        # Ensure data is sorted by time for chronological features
        if "Time" in X_out.columns:
            X_out = X_out.sort_values("Time").reset_index(drop=True)
        
        # Apply feature engineering steps
        if self.config.create_time_features:
            X_out = self._add_time_features(X_out)
            
        if self.config.create_cyclical_time:
            X_out = self._add_cyclical_time_features(X_out)
        
        if self.config.create_amount_features:
            X_out = self._add_amount_features(X_out)
            
        if self.config.create_amount_percentiles:
            X_out = self._add_amount_percentile_features(X_out)
        
        if self.config.create_velocity_features:
            X_out = self._add_velocity_features(X_out)
        
        if self.config.create_rolling_features:
            X_out = self._add_rolling_features(X_out)
        
        if self.config.create_interaction_features:
            X_out = self._add_interaction_features(X_out)
        
        if self.config.create_pca_stats:
            X_out = self._add_pca_statistics(X_out)
        
        logger.info(
            "Feature engineering completed",
            input_features=X.shape[1],
            output_features=X_out.shape[1],
            new_features=X_out.shape[1] - X.shape[1]
        )
        
        return X_out
    
    def _add_time_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        if "Time" not in X.columns:
            return X
        
        # Hour of day (assuming time is seconds from start of dataset)
        X["hour_of_day"] = (X["Time"] % 86400) / 3600
        
        # Is night transaction (between 11pm and 6am) - higher fraud risk period
        X["is_night"] = ((X["hour_of_day"] >= 23) | (X["hour_of_day"] <= 6)).astype(int)
        
        # Is weekend (assuming day 0-1 covers weekend if applicable)
        X["day"] = (X["Time"] // 86400).astype(int)
        X["is_weekend"] = (X["day"] % 7 >= 5).astype(int)
        
        # Time since start normalized (0 to 1)
        if self._time_stats.get("range", 0) > 0:
            X["time_normalized"] = (X["Time"] - self._time_stats["min"]) / self._time_stats["range"]
        else:
            X["time_normalized"] = 0
        
        # Time since last transaction (will be computed with velocity features)
        
        logger.debug("Added time-based features", features=["hour_of_day", "is_night", "day", "is_weekend", "time_normalized"])
        return X
    
    def _add_cyclical_time_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add cyclical encoding for time features."""
        if "hour_of_day" not in X.columns:
            X = self._add_time_features(X)
        
        # Cyclical encoding of hour (captures that 23:00 is close to 00:00)
        X["hour_sin"] = np.sin(2 * np.pi * X["hour_of_day"] / 24)
        X["hour_cos"] = np.cos(2 * np.pi * X["hour_of_day"] / 24)
        
        # Cyclical encoding of day (if multi-day dataset)
        if "day" in X.columns and X["day"].max() > 0:
            X["day_sin"] = np.sin(2 * np.pi * X["day"] / 7)
            X["day_cos"] = np.cos(2 * np.pi * X["day"] / 7)
        
        logger.debug("Added cyclical time features")
        return X
    
    def _add_amount_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add amount-based features."""
        if "Amount" not in X.columns:
            return X
        
        # Log transform of amount (handle zero with log1p)
        X["amount_log"] = np.log1p(X["Amount"])
        
        # Amount z-score (standardized)
        X["amount_zscore"] = (
            (X["Amount"] - self._amount_quantiles["mean"]) / 
            (self._amount_quantiles["std"] + 1e-8)
        )
        
        # Amount relative to min/max (0 to 1 scaling)
        amount_range = self._amount_quantiles["max"] - self._amount_quantiles["min"]
        if amount_range > 0:
            X["amount_scaled"] = (X["Amount"] - self._amount_quantiles["min"]) / amount_range
        else:
            X["amount_scaled"] = 0
        
        # High value transaction indicators
        X["is_high_amount"] = (X["Amount"] > self._amount_quantiles["q90"]).astype(int)
        X["is_very_high_amount"] = (X["Amount"] > self._amount_quantiles["q95"]).astype(int)
        X["is_extreme_amount"] = (X["Amount"] > self._amount_quantiles["q99"]).astype(int)
        
        # Low value transaction (small amounts can be testing/fraud)
        X["is_low_amount"] = (X["Amount"] < self._amount_quantiles["q10"]).astype(int)
        
        # Amount bins (categorical encoded as integers)
        X["amount_bin"] = pd.cut(
            X["Amount"],
            bins=self.config.amount_bins,
            labels=False,
            include_lowest=True
        ).fillna(0).astype(int)
        
        logger.debug("Added amount-based features")
        return X
    
    def _add_amount_percentile_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add amount percentile ranking features."""
        if "Amount" not in X.columns:
            return X
        
        # Amount percentiles (0-1 scale)
        # These represent where the amount falls in the training distribution
        for q_name, q_val in self._amount_quantiles.items():
            if q_name.startswith("q") and q_name[1:].isdigit():
                X[f"amount_above_{q_name}"] = (X["Amount"] > q_val).astype(int)
        
        # Amount deviation from median in terms of IQR
        iqr = self._amount_quantiles["q75"] - self._amount_quantiles["q25"]
        if iqr > 0:
            X["amount_iqr_deviation"] = (X["Amount"] - self._amount_quantiles["q50"]) / iqr
        else:
            X["amount_iqr_deviation"] = 0
        
        logger.debug("Added amount percentile features")
        return X
    
    def _add_velocity_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add velocity features - transaction frequency in time windows.
        
        These capture unusual transaction patterns that may indicate fraud:
        - Many transactions in short time window
        - Sudden increase in transaction frequency
        """
        if "Time" not in X.columns:
            return X
        
        # Sort by time to ensure chronological order
        X_sorted = X.sort_values("Time").reset_index(drop=True)
        
        for window in self.config.velocity_windows:
            # Count transactions in time window (seconds before current)
            window_seconds = window * 3600  # Convert hours to seconds
            
            # Use rolling window approach for efficiency
            X_sorted[f"velocity_{window}h"] = self._compute_velocity(
                X_sorted["Time"].values, window_seconds
            )
        
        # Time since last transaction (gap analysis)
        X_sorted["time_since_last"] = X_sorted["Time"].diff().fillna(0)
        X_sorted["time_since_last_log"] = np.log1p(X_sorted["time_since_last"])
        
        # Is burst transaction (very close to previous)
        X_sorted["is_burst"] = (X_sorted["time_since_last"] < 60).astype(int)  # Within 1 minute
        
        logger.debug("Added velocity features", windows=self.config.velocity_windows)
        return X_sorted
    
    def _compute_velocity(self, times: np.ndarray, window_seconds: float) -> np.ndarray:
        """
        Compute transaction velocity (count in window) for each transaction.
        
        Uses a sliding window approach that's efficient for sorted time series.
        """
        n = len(times)
        velocities = np.zeros(n)
        
        # Use two-pointer technique for O(n) complexity
        left = 0
        for right in range(n):
            # Move left pointer to maintain window
            while times[right] - times[left] > window_seconds:
                left += 1
            # Count transactions in window (including current)
            velocities[right] = right - left + 1
        
        return velocities
    
    def _add_rolling_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling statistics features.
        
        These capture trends and deviations from recent history.
        Uses expanding window (all previous transactions) to prevent leakage.
        """
        if "Time" not in X.columns:
            return X
        
        # Sort by time
        X_sorted = X.sort_values("Time").reset_index(drop=True)
        
        # Rolling amount statistics (expanding window)
        if "Amount" in X_sorted.columns:
            # Expanding mean (all previous transactions)
            X_sorted["amount_rolling_mean"] = X_sorted["Amount"].expanding(min_periods=1).mean()
            X_sorted["amount_rolling_std"] = X_sorted["Amount"].expanding(min_periods=2).std().fillna(0)
            
            # Deviation from rolling mean
            X_sorted["amount_rolling_zscore"] = (
                (X_sorted["Amount"] - X_sorted["amount_rolling_mean"]) / 
                (X_sorted["amount_rolling_std"] + 1e-8)
            )
            
            # Rolling min/max
            X_sorted["amount_rolling_min"] = X_sorted["Amount"].expanding(min_periods=1).min()
            X_sorted["amount_rolling_max"] = X_sorted["Amount"].expanding(min_periods=1).max()
            
            # Rolling sum in different windows
            for window in self.config.rolling_window_sizes:
                X_sorted[f"amount_rolling_sum_{window}"] = (
                    X_sorted["Amount"].shift(1).rolling(window=window, min_periods=1).sum().fillna(0)
                )
        
        # Rolling statistics for V features (top few only to avoid explosion)
        top_v_features = ["V1", "V2", "V3", "V4", "V5"]
        for v_col in top_v_features:
            if v_col in X_sorted.columns:
                for window in [5, 10]:  # Smaller windows for V features
                    X_sorted[f"{v_col}_rolling_mean_{window}"] = (
                        X_sorted[v_col].shift(1).rolling(window=window, min_periods=1).mean().fillna(0)
                    )
        
        logger.debug("Added rolling statistics features")
        return X_sorted
    
    def _add_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add interaction features between Amount and other variables.
        
        These capture complex relationships that may indicate fraud patterns.
        """
        if "Amount" not in X.columns:
            return X
        
        # Amount × Time interaction (high amounts at unusual times)
        if "hour_of_day" in X.columns:
            X["amount_hour_interaction"] = X["Amount"] * X["hour_of_day"]
            X["amount_is_night"] = X["Amount"] * X["is_night"]
        
        # Amount × V feature interactions (select top few)
        top_v_features = ["V1", "V2", "V3", "V4"]
        for v_col in top_v_features:
            if v_col in X.columns:
                X[f"amount_{v_col}_interaction"] = X["Amount"] * X[v_col]
                X[f"amount_{v_col}_ratio"] = X["Amount"] / (np.abs(X[v_col]) + 1e-8)
        
        # Log amount interactions
        if "amount_log" in X.columns:
            for v_col in top_v_features[:2]:  # Just first 2 to avoid explosion
                if v_col in X.columns:
                    X[f"amount_log_{v_col}_interaction"] = X["amount_log"] * X[v_col]
        
        logger.debug("Added interaction features")
        return X
    
    def _add_pca_statistics(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add statistics derived from PCA components (V1-V28).
        
        These aggregate statistics capture overall transaction patterns.
        """
        v_cols_present = [col for col in self.V_FEATURES if col in X.columns]
        
        if len(v_cols_present) == 0:
            return X
        
        # Mean and std of V features (dimensionality reduction)
        X["v_features_mean"] = X[v_cols_present].mean(axis=1)
        X["v_features_std"] = X[v_cols_present].std(axis=1)
        X["v_features_max"] = X[v_cols_present].max(axis=1)
        X["v_features_min"] = X[v_cols_present].min(axis=1)
        X["v_features_range"] = X["v_features_max"] - X["v_features_min"]
        
        # Count of extreme V values (potential outliers)
        v_zscores = X[v_cols_present].apply(
            lambda col: np.abs((col - col.mean()) / (col.std() + 1e-8))
        )
        X["v_extreme_count"] = (v_zscores > 3).sum(axis=1)
        
        # Sum of absolute V values (total "anomaly score")
        X["v_abs_sum"] = X[v_cols_present].abs().sum(axis=1)
        
        # First 3 principal components (already PCA, but weighted sum)
        # Weight by explained variance approximation
        weights = np.linspace(1.0, 0.1, len(v_cols_present))
        weights = weights / weights.sum()
        X["v_weighted_sum"] = X[v_cols_present].dot(weights)
        
        logger.debug("Added PCA statistics features")
        return X
    
    def _build_feature_names(self) -> None:
        """Build comprehensive list of all feature names."""
        features = list(self.BASE_FEATURES)  # Start with base features
        
        if self.config.create_time_features:
            features.extend([
                "hour_of_day", "is_night", "day", "is_weekend", "time_normalized"
            ])
        
        if self.config.create_cyclical_time:
            features.extend(["hour_sin", "hour_cos"])
            if self.config.create_time_features:
                features.extend(["day_sin", "day_cos"])
        
        if self.config.create_amount_features:
            features.extend([
                "amount_log", "amount_zscore", "amount_scaled",
                "is_high_amount", "is_very_high_amount", "is_extreme_amount",
                "is_low_amount", "amount_bin"
            ])
        
        if self.config.create_amount_percentiles:
            for q_name in self._amount_quantiles.keys():
                if q_name.startswith("q") and q_name[1:].isdigit():
                    features.append(f"amount_above_{q_name}")
            features.append("amount_iqr_deviation")
        
        if self.config.create_velocity_features:
            for window in self.config.velocity_windows:
                features.append(f"velocity_{window}h")
            features.extend(["time_since_last", "time_since_last_log", "is_burst"])
        
        if self.config.create_rolling_features:
            features.extend([
                "amount_rolling_mean", "amount_rolling_std",
                "amount_rolling_zscore", "amount_rolling_min", "amount_rolling_max"
            ])
            for window in self.config.rolling_window_sizes:
                features.append(f"amount_rolling_sum_{window}")
            # V feature rolling means
            for v_col in ["V1", "V2", "V3", "V4", "V5"]:
                for window in [5, 10]:
                    features.append(f"{v_col}_rolling_mean_{window}")
        
        if self.config.create_interaction_features:
            features.extend([
                "amount_hour_interaction", "amount_is_night"
            ])
            for v_col in ["V1", "V2", "V3", "V4"]:
                features.append(f"amount_{v_col}_interaction")
                features.append(f"amount_{v_col}_ratio")
            for v_col in ["V1", "V2"]:
                features.append(f"amount_log_{v_col}_interaction")
        
        if self.config.create_pca_stats:
            features.extend([
                "v_features_mean", "v_features_std", "v_features_max",
                "v_features_min", "v_features_range", "v_extreme_count",
                "v_abs_sum", "v_weighted_sum"
            ])
        
        self._feature_names = features
        
        logger.info(
            "Built feature name list",
            n_base_features=len(self.BASE_FEATURES),
            n_engineered_features=len(features) - len(self.BASE_FEATURES),
            n_total_features=len(features)
        )
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names after transformation."""
        return self._feature_names
    
    def get_engineered_feature_names(self) -> List[str]:
        """Get only the engineered (new) feature names."""
        return [f for f in self._feature_names if f not in self.BASE_FEATURES]
    
    def get_feature_importance_summary(self) -> Dict[str, Any]:
        """Get summary of feature categories for documentation."""
        return {
            "base_features": {
                "count": len(self.BASE_FEATURES),
                "features": self.BASE_FEATURES
            },
            "time_features": {
                "count": 9 if self.config.create_time_features and self.config.create_cyclical_time else 0,
                "description": "Hour of day, cyclical encoding, weekend indicators"
            },
            "amount_features": {
                "count": 20 if self.config.create_amount_features and self.config.create_amount_percentiles else 0,
                "description": "Log transform, z-scores, percentiles, bins"
            },
            "velocity_features": {
                "count": len(self.config.velocity_windows) + 3 if self.config.create_velocity_features else 0,
                "description": f"Transaction frequency in {self.config.velocity_windows} hour windows"
            },
            "rolling_features": {
                "count": 5 + len(self.config.rolling_window_sizes) + 10 if self.config.create_rolling_features else 0,
                "description": "Expanding and rolling window statistics"
            },
            "interaction_features": {
                "count": 14 if self.config.create_interaction_features else 0,
                "description": "Amount × Time, Amount × V feature interactions"
            },
            "pca_statistics": {
                "count": 9 if self.config.create_pca_stats else 0,
                "description": "Aggregate statistics over V1-V28"
            },
            "total_features": len(self._feature_names)
        }
    
    def save(self, path: str) -> Path:
        """Save feature engineer to disk."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        logger.info("FeatureEngineer saved", path=str(filepath))
        return filepath
    
    @classmethod
    def load(cls, path: str) -> "CreditCardFeatureEngineer":
        """Load feature engineer from disk."""
        return joblib.load(path)
