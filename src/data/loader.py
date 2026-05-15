"""Dataset loading utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from src.core.logging import get_logger
from src.core.config import settings
from src.core.exceptions import ValidationError

logger = get_logger(__name__)


class DataLoader:
    """Load and manage fraud detection datasets."""
    
    FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    TARGET_COLUMN = "Class"
    
    def __init__(self, data_path: str = "./data"):
        self.data_path = Path(data_path)
        self.raw_path = self.data_path / "raw"
        self.processed_path = self.data_path / "processed"
        
    def load_creditcard_dataset(self, filename: str = "creditcard.csv") -> pd.DataFrame:
        """
        Load the ULB Credit Card Fraud dataset.
        
        Args:
            filename: Name of the CSV file
            
        Returns:
            DataFrame with transaction data
        """
        filepath = self.raw_path / filename
        
        if not filepath.exists():
            raise ValidationError(
                f"Dataset not found at {filepath}. "
                "Please download from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
                details={"path": str(filepath), "filename": filename},
            )
        
        logger.info("Loading dataset", path=str(filepath))
        df = pd.read_csv(filepath)
        
        logger.info(
            "Dataset loaded",
            rows=len(df),
            fraud_cases=df[self.TARGET_COLUMN].sum(),
            fraud_rate=f"{df[self.TARGET_COLUMN].mean()*100:.3f}%"
        )
        
        return df
    
    def get_chronological_split(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically to prevent data leakage.
        
        Uses the 'Time' column to ensure temporal ordering.
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001
        
        # Sort by time
        df_sorted = df.sort_values("Time").reset_index(drop=True)
        n = len(df_sorted)
        
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df_sorted.iloc[:train_end]
        val_df = df_sorted.iloc[train_end:val_end]
        test_df = df_sorted.iloc[val_end:]
        
        logger.info(
            "Chronological split completed",
            train_size=len(train_df),
            val_size=len(val_df),
            test_size=len(test_df),
        )
        
        return train_df, val_df, test_df
    
    def get_features_and_target(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Extract features and target from dataframe."""
        X = df[self.FEATURE_COLUMNS]
        y = df[self.TARGET_COLUMN]
        return X, y
    
    def save_processed(self, df: pd.DataFrame, name: str) -> Path:
        """Save processed dataset."""
        self.processed_path.mkdir(parents=True, exist_ok=True)
        filepath = self.processed_path / f"{name}.parquet"
        df.to_parquet(filepath, index=False)
        logger.info("Saved processed dataset", path=str(filepath))
        return filepath
    
    def load_processed(self, name: str) -> pd.DataFrame:
        """Load processed dataset."""
        filepath = self.processed_path / f"{name}.parquet"
        return pd.read_parquet(filepath)
