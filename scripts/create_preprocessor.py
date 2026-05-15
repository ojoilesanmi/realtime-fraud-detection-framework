#!/usr/bin/env python3
"""Script to create the missing preprocessor.joblib file."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.data.loader import DataLoader
from src.data.preprocessor import CreditCardPreprocessor

setup_logging()
logger = get_logger(__name__)


def create_preprocessor():
    """Fit and save the preprocessor using training data."""
    logger.info("Creating preprocessor...")
    
    # Load data
    loader = DataLoader("./data")
    df = loader.load_creditcard_dataset()
    
    # Get train split only (to avoid data leakage)
    train_df, _, _ = loader.get_chronological_split(df)
    X_train, _ = loader.get_features_and_target(train_df)
    
    # Fit preprocessor
    preprocessor = CreditCardPreprocessor()
    preprocessor.fit(X_train)
    
    # Save preprocessor
    output_path = Path("./data/models/preprocessor.joblib")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor.save(str(output_path))
    
    logger.info(f"Preprocessor saved to {output_path}")
    return preprocessor


if __name__ == "__main__":
    create_preprocessor()
