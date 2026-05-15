"""Kafka streaming module for real-time fraud detection."""

from src.streaming.producer import TransactionProducer
from src.streaming.consumer import FraudScoringConsumer
from src.streaming.serializers import (
    JSONSerializer,
    TransactionMessage,
    PredictionMessage,
    TransactionSerializer,
    PredictionSerializer,
    json_serializer,
    json_deserializer,
)

__all__ = [
    "TransactionProducer",
    "FraudScoringConsumer",
    "JSONSerializer",
    "TransactionMessage",
    "PredictionMessage",
    "TransactionSerializer",
    "PredictionSerializer",
    "json_serializer",
    "json_deserializer",
]
