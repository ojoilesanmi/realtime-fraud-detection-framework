#!/usr/bin/env python3
"""Script to convert existing models to proper format and rebuild registry."""

import sys
import json
from pathlib import Path
from datetime import datetime
import joblib

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.models.batch import (
    LogisticRegressionFraudModel,
    RandomForestFraudModel,
    XGBoostFraudModel,
    LightGBMFraudModel,
)

setup_logging()
logger = get_logger(__name__)


# Map model filenames to classes
MODEL_MAP = {
    "logistic_regression": LogisticRegressionFraudModel,
    "random_forest": RandomForestFraudModel,
    "xgboost": XGBoostFraudModel,
    "lightgbm": LightGBMFraudModel,
}


def convert_models():
    """Convert cc_ models to proper format with registry."""
    models_path = Path("./data/models")
    registry = {}
    
    # Find all cc_ joblib files (creditcard dataset models)
    model_files = sorted(models_path.glob("cc_*.joblib"))
    
    for model_file in model_files:
        # Parse filename: cc_xgboost.joblib -> name: xgboost
        parts = model_file.stem.split("_")
        model_name = "_".join(parts[1:])  # xgboost, logistic_regression, etc.
        
        if model_name not in MODEL_MAP:
            logger.warning(f"Unknown model: {model_name}")
            continue
        
        try:
            # Load raw model data
            raw_data = joblib.load(model_file)
            
            # Create proper model instance
            ModelClass = MODEL_MAP[model_name]
            instance = ModelClass(name=model_name, version="v1")
            
            # Handle different save formats
            if isinstance(raw_data, dict):
                instance.model = raw_data.get("model", raw_data)
                instance.feature_names = raw_data.get("feature_names")
                instance.metadata = raw_data.get("metadata", {})
            else:
                # Raw sklearn model
                instance.model = raw_data
                instance.metadata = {}
            
            instance.is_fitted = True
            
            # Save in proper format
            new_path = instance.save(str(models_path))
            logger.info(f"Converted {model_file.name} -> {new_path.name}", 
                       model_type=type(instance.model).__name__)
            
            # Create metadata
            key = f"{model_name}:v1"
            registry[key] = {
                "name": model_name,
                "version": "v1",
                "model_type": type(instance.model).__name__,
                "created_at": datetime.utcnow().isoformat(),
                "metrics": instance.metadata.get("metrics", {}),
                "hyperparameters": instance.metadata.get("params", {}),
                "is_active": (model_name == "xgboost"),
                "description": f"{model_name} trained on creditcard dataset",
            }
            
        except Exception as e:
            logger.error(f"Error converting {model_file.name}: {e}")
    
    # Save registry
    registry_path = models_path / "registry.json"
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    
    logger.info(f"Registry saved with {len(registry)} models")
    return registry


if __name__ == "__main__":
    convert_models()
