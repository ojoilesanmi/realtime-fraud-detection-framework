"""Message serializers and deserializers for Kafka."""

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type
from dataclasses import dataclass, asdict
from datetime import datetime

from src.core.logging import get_logger

logger = get_logger(__name__)


class BaseSerializer(ABC):
    """Abstract base class for message serializers."""
    
    @abstractmethod
    def serialize(self, data: Any) -> bytes:
        """Serialize data to bytes."""
        pass
    
    @abstractmethod
    def deserialize(self, data: bytes) -> Any:
        """Deserialize bytes to data."""
        pass


class JSONSerializer(BaseSerializer):
    """JSON serializer for Kafka messages."""
    
    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding
    
    def serialize(self, data: Any) -> bytes:
        """Serialize data to JSON bytes."""
        # Handle datetime objects
        def json_serial(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Type {type(obj)} not serializable")
        
        return json.dumps(data, default=json_serial).encode(self.encoding)
    
    def deserialize(self, data: bytes) -> Any:
        """Deserialize JSON bytes to data."""
        return json.loads(data.decode(self.encoding))


@dataclass
class TransactionMessage:
    """Data class for transaction messages."""
    transaction_id: str
    amount: float
    time: float
    features: Dict[str, float]
    timestamp: Optional[str] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransactionMessage":
        return cls(**data)
    
    def to_feature_dict(self) -> Dict[str, float]:
        """Convert to feature dictionary for model input."""
        result = {"Amount": self.amount, "Time": self.time}
        result.update(self.features)
        return result


@dataclass
class PredictionMessage:
    """Data class for prediction messages."""
    transaction_id: str
    fraud_probability: float
    fraud_prediction: bool
    confidence: float
    risk_level: str
    processing_time_ms: float
    model_version: str
    timestamp: str
    explanation: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionMessage":
        return cls(**data)


class TransactionSerializer(JSONSerializer):
    """Specialized serializer for transaction messages."""
    
    def serialize_transaction(self, transaction: TransactionMessage) -> bytes:
        """Serialize a TransactionMessage."""
        return self.serialize(transaction.to_dict())
    
    def deserialize_transaction(self, data: bytes) -> TransactionMessage:
        """Deserialize to a TransactionMessage."""
        return TransactionMessage.from_dict(self.deserialize(data))


class PredictionSerializer(JSONSerializer):
    """Specialized serializer for prediction messages."""
    
    def serialize_prediction(self, prediction: PredictionMessage) -> bytes:
        """Serialize a PredictionMessage."""
        return self.serialize(prediction.to_dict())
    
    def deserialize_prediction(self, data: bytes) -> PredictionMessage:
        """Deserialize to a PredictionMessage."""
        return PredictionMessage.from_dict(self.deserialize(data))


# Convenience functions for direct use in Kafka producers/consumers
def json_serializer(data: Any) -> bytes:
    """Serialize data to JSON bytes."""
    serializer = JSONSerializer()
    return serializer.serialize(data)


def json_deserializer(data: bytes) -> Any:
    """Deserialize JSON bytes to data."""
    serializer = JSONSerializer()
    return serializer.deserialize(data)
