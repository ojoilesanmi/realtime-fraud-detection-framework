"""Custom exceptions for the fraud detection framework."""

from typing import Any, Optional


class FraudDetectionError(Exception):
    """Base exception for fraud detection errors."""
    
    def __init__(self, message: str, details: Optional[dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ModelNotFoundError(FraudDetectionError):
    """Raised when a model cannot be found."""
    pass


class ModelLoadError(FraudDetectionError):
    """Raised when a model fails to load."""
    pass


class PredictionError(FraudDetectionError):
    """Raised when prediction fails."""
    pass


class ValidationError(FraudDetectionError):
    """Raised when input validation fails."""
    pass


class DatabaseError(FraudDetectionError):
    """Raised when database operations fail."""
    pass


class KafkaError(FraudDetectionError):
    """Raised when Kafka operations fail."""
    pass


class ExplanationError(FraudDetectionError):
    """Raised when SHAP explanation generation fails."""
    pass


class FeatureEngineeringError(FraudDetectionError):
    """Raised when feature engineering fails."""
    pass
