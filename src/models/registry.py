"""Model registry for managing model versions and deployment."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Type, List
from pathlib import Path
from datetime import datetime
import json
import joblib

from src.models.base import BaseFraudModel
from src.models.batch import get_model_class
from src.core.logging import get_logger
from src.core.exceptions import ModelNotFoundError, ModelLoadError

logger = get_logger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    name: str
    version: str
    model_type: str
    created_at: datetime
    metrics: Dict[str, float] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    is_active: bool = False
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "model_type": self.model_type,
            "created_at": self.created_at.isoformat(),
            "metrics": self.metrics,
            "hyperparameters": self.hyperparameters,
            "is_active": self.is_active,
            "description": self.description,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        return cls(**data)


class ModelRegistry:
    """Registry for managing model versions following MLOps best practices.
    
    Supports:
    - Model registration and versioning
    - Active model selection
    - Model loading and caching
    - Model comparison via metrics
    """
    
    REGISTRY_FILE = "registry.json"
    
    def __init__(self, base_path: str = "./data/models"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, BaseFraudModel] = {}
        self._registry: Dict[str, ModelMetadata] = {}
        self._load_registry()
    
    def _load_registry(self) -> None:
        """Load registry from disk."""
        registry_path = self.base_path / self.REGISTRY_FILE
        if registry_path.exists():
            with open(registry_path, "r") as f:
                data = json.load(f)
                self._registry = {
                    k: ModelMetadata.from_dict(v) for k, v in data.items()
                }
            logger.info("Model registry loaded", n_models=len(self._registry))
    
    def _save_registry(self) -> None:
        """Save registry to disk."""
        registry_path = self.base_path / self.REGISTRY_FILE
        with open(registry_path, "w") as f:
            json.dump({k: v.to_dict() for k, v in self._registry.items()}, f, indent=2)
    
    def _model_key(self, name: str, version: str) -> str:
        """Generate unique key for a model version."""
        return f"{name}:{version}"
    
    def register(
        self,
        model: BaseFraudModel,
        metrics: Optional[Dict[str, float]] = None,
        description: str = "",
        set_active: bool = False,
    ) -> str:
        """Register a model in the registry."""
        key = self._model_key(model.name, model.version)
        model_path = self.base_path / f"{model.name}_{model.version}.joblib"
        
        # Save model artifact
        model.save(str(self.base_path))
        
        # Create metadata
        metadata = ModelMetadata(
            name=model.name,
            version=model.version,
            model_type=type(model).__name__,
            created_at=datetime.utcnow(),
            metrics=metrics or {},
            hyperparameters=model.metadata.get("params", {}),
            is_active=set_active,
            description=description,
        )
        
        # If setting as active, deactivate other versions
        if set_active:
            for k, m in self._registry.items():
                if m.name == model.name:
                    m.is_active = False
        
        self._registry[key] = metadata
        self._cache[key] = model
        self._save_registry()
        
        logger.info("Model registered", name=model.name, version=model.version, active=set_active)
        return key
    
    def get_model(self, name: str, version: Optional[str] = None) -> BaseFraudModel:
        """Get a model by name and version. If version not specified, get active."""
        if version is None:
            # Find active version
            for key, meta in self._registry.items():
                if meta.name == name and meta.is_active:
                    version = meta.version
                    break
            if version is None:
                raise ModelNotFoundError(f"No active model found for {name}")
        
        key = self._model_key(name, version)
        
        # Check cache
        if key in self._cache:
            return self._cache[key]
        
        # Load from disk
        if key not in self._registry:
            raise ModelNotFoundError(f"Model {key} not found in registry")
        
        model_path = self.base_path / f"{name}_{version}.joblib"
        if not model_path.exists():
            raise ModelLoadError(f"Model file not found: {model_path}")
        
        # Load using the correct model class
        metadata = self._registry[key]
        ModelClass = get_model_class(metadata.name)
        model = ModelClass.load(str(model_path))
        self._cache[key] = model
        return model
    
    def set_active(self, name: str, version: str) -> None:
        """Set a specific model version as active."""
        key = self._model_key(name, version)
        if key not in self._registry:
            raise ModelNotFoundError(f"Model {key} not found")
        
        for k, m in self._registry.items():
            if m.name == name:
                m.is_active = (k == key)
        
        self._save_registry()
        logger.info("Active model updated", name=name, version=version)
    
    def list_models(self, name: Optional[str] = None) -> List[ModelMetadata]:
        """List all registered models, optionally filtered by name."""
        models = list(self._registry.values())
        if name:
            models = [m for m in models if m.name == name]
        return sorted(models, key=lambda m: (m.name, m.created_at), reverse=True)
    
    def get_best_model(self, name: str, metric: str = "roc_auc") -> Optional[BaseFraudModel]:
        """Get the best performing model version based on a metric."""
        models = [m for m in self._registry.values() if m.name == name and metric in m.metrics]
        if not models:
            return None
        best = max(models, key=lambda m: m.metrics[metric])
        return self.get_model(best.name, best.version)
