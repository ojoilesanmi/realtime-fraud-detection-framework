#!/usr/bin/env python3
"""Script to rebuild the model registry from existing model files."""

import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
import joblib

setup_logging()
logger = get_logger(__name__)


def rebuild_registry():
    """Scan model files and rebuild registry.json."""
    models_path = Path("./data/models")
    registry_path = models_path / "registry.json"
    
    registry = {}
    
    # Find all joblib files (excluding preprocessor)
    model_files = sorted(models_path.glob("*.joblib"))
    
    for model_file in model_files:
        if model_file.name == "preprocessor.joblib":
            continue
            
        # Parse filename: cc_xgboost.joblib -> name: xgboost, dataset: cc
        parts = model_file.stem.split("_")
        if len(parts) >= 2:
            dataset_prefix = parts[0]  # cc or ps
            model_name = "_".join(parts[1:])  # xgboost, logistic_regression, etc.
            
            # Try to load the model to get metadata
            try:
                model = joblib.load(model_file)
                
                # Create metadata
                key = f"{model_name}:v1"
                registry[key] = {
                    "name": model_name,
                    "version": "v1",
                    "model_type": type(model).__name__,
                    "created_at": datetime.utcnow().isoformat(),
                    "metrics": getattr(model, 'metadata', {}).get('metrics', {}),
                    "hyperparameters": getattr(model, 'metadata', {}).get('params', {}),
                    "is_active": (model_name == "xgboost" and dataset_prefix == "cc"),
                    "description": f"{model_name} trained on {dataset_prefix} dataset",
                }
                
                logger.info(f"Registered {key}", model_type=registry[key]["model_type"])
                
            except Exception as e:
                logger.error(f"Error loading {model_file.name}: {e}")
                # Create minimal metadata
                key = f"{model_name}:v1"
                registry[key] = {
                    "name": model_name,
                    "version": "v1",
                    "model_type": "Unknown",
                    "created_at": datetime.utcnow().isoformat(),
                    "metrics": {},
                    "hyperparameters": {},
                    "is_active": (model_name == "xgboost" and dataset_prefix == "cc"),
                    "description": f"{model_name} trained on {dataset_prefix} dataset",
                }
    
    # Save registry
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    
    logger.info(f"Registry saved to {registry_path}", n_models=len(registry))
    return registry


if __name__ == "__main__":
    rebuild_registry()
