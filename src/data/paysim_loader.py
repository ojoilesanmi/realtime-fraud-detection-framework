"""PaySim dataset loader and preprocessor."""

from dataclasses import dataclass
from typing import Optional, Tuple, List
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

from src.core.logging import get_logger
from src.core.exceptions import FeatureEngineeringError, ValidationError

logger = get_logger(__name__)


@dataclass
class PaySimConfig:
    """Configuration for PaySim dataset processing."""
    sample_fraud_ratio: Optional[float] = None  # If set, undersample non-fraud
    transaction_types: List[str] = None  # Filter specific types
    scale_amounts: bool = True
    
    def __post_init__(self):
        if self.transaction_types is None:
            self.transaction_types = ["CASH_OUT", "TRANSFER"]  # Most fraud-prone


class PaySimLoader:
    """Loader and preprocessor for PaySim synthetic fraud dataset.
    
    PaySim columns:
    - step: Time step (1 step = 1 hour)
    - type: Transaction type (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)
    - amount: Transaction amount
    - nameOrig: Customer initiating transaction
    - oldbalanceOrg: Initial balance of origin
    - newbalanceOrig: New balance of origin
    - nameDest: Recipient
    - oldbalanceDest: Initial balance of destination
    - newbalanceDest: New balance of destination
    - isFraud: Target variable
    - isFlaggedFraud: Naively flagged as fraud by simple rule
    """
    
    TARGET_COLUMN = "isFraud"
    
    def __init__(self, config: Optional[PaySimConfig] = None):
        self.config = config or PaySimConfig()
        self._type_encoder: Optional[LabelEncoder] = None
        self._scaler: Optional[StandardScaler] = None
        self._fitted = False
    
    def load(self, filepath: str) -> pd.DataFrame:
        """Load PaySim dataset from CSV."""
        path = Path(filepath)
        if not path.exists():
            raise ValidationError(
                f"PaySim dataset not found at {path}",
                details={"path": str(path)},
            )
        
        logger.info("Loading PaySim dataset", path=str(path))
        df = pd.read_csv(path)
        
        # Standardize column names
        df.columns = df.columns.str.lower().str.strip()
        
        logger.info(
            "PaySim dataset loaded",
            rows=len(df),
            fraud_cases=int(df[self.TARGET_COLUMN.lower()].sum()),
            fraud_rate=f"{df[self.TARGET_COLUMN.lower()].mean()*100:.4f}%"
        )
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Fit preprocessors and transform data."""
        df = self._preprocess(df)
        
        # Fit encoders and scalers
        self._type_encoder = LabelEncoder()
        df["type_encoded"] = self._type_encoder.fit_transform(df["type"])
        
        if self.config.scale_amounts:
            amount_cols = ["amount", "oldbalanceorg", "newbalanceorig", 
                          "oldbalancedest", "newbalancedest"]
            self._scaler = StandardScaler()
            df[amount_cols] = self._scaler.fit_transform(df[amount_cols])
        
        self._fitted = True
        
        # Create features
        X = self._engineer_features(df)
        y = df["isfraud"]
        
        return X, y
    
    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Transform data using fitted preprocessors."""
        if not self._fitted:
            raise FeatureEngineeringError("PaySimLoader not fitted")
        
        df = self._preprocess(df)
        df["type_encoded"] = self._type_encoder.transform(df["type"])
        
        if self.config.scale_amounts and self._scaler:
            amount_cols = ["amount", "oldbalanceorg", "newbalanceorig",
                          "oldbalancedest", "newbalancedest"]
            df[amount_cols] = self._scaler.transform(df[amount_cols])
        
        X = self._engineer_features(df)
        y = df["isfraud"]
        
        return X, y
    
    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic preprocessing."""
        df = df.copy()
        
        # Filter transaction types if specified
        if self.config.transaction_types:
            df = df[df["type"].isin(self.config.transaction_types)]
        
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features for PaySim."""
        features = df.copy()
        
        # Balance change ratios
        features["balance_diff_orig"] = features["newbalanceorig"] - features["oldbalanceorg"]
        features["balance_diff_dest"] = features["newbalancedest"] - features["oldbalancedest"]
        
        # Error indicators (suspicious patterns)
        features["error_balance_orig"] = (
            (features["oldbalanceorg"] != 0) & 
            (features["newbalanceorig"] == 0) & 
            (features["amount"] != features["oldbalanceorg"])
        ).astype(int)
        
        features["error_balance_dest"] = (
            (features["oldbalancedest"] == 0) & 
            (features["newbalancedest"] == 0) & 
            (features["amount"] > 0)
        ).astype(int)
        
        # Time features
        features["hour_of_day"] = features["step"] % 24
        features["day"] = features["step"] // 24
        
        # Amount to balance ratios (capped for numerical stability)
        features["amount_to_balance_orig"] = np.clip(
            features["amount"] / (features["oldbalanceorg"] + 1), 0, 100
        )
        
        # Select final features
        feature_cols = [
            "step", "type_encoded", "amount",
            "oldbalanceorg", "newbalanceorig", "oldbalancedest", "newbalancedest",
            "balance_diff_orig", "balance_diff_dest",
            "error_balance_orig", "error_balance_dest",
            "hour_of_day", "day", "amount_to_balance_orig"
        ]
        
        return features[feature_cols]
    
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        return [
            "step", "type_encoded", "amount",
            "oldbalanceorg", "newbalanceorig", "oldbalancedest", "newbalancedest",
            "balance_diff_orig", "balance_diff_dest",
            "error_balance_orig", "error_balance_dest",
            "hour_of_day", "day", "amount_to_balance_orig"
        ]
    
    def save(self, path: str) -> Path:
        """Save loader state."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        return filepath
    
    @classmethod
    def load_saved(cls, path: str) -> "PaySimLoader":
        """Load loader state."""
        return joblib.load(path)
