"""SQLAlchemy ORM models for fraud detection database."""

from datetime import datetime
from typing import Optional
import uuid

from sqlalchemy import (
    Column, String, Float, Boolean, Integer, DateTime, ForeignKey, Text, Index
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from src.database.connection import Base


class Experiment(Base):
    """Experiment tracking for ML experiments."""
    __tablename__ = "experiments"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    model_type = Column(String(100), nullable=False)
    hyperparameters = Column(JSONB)
    dataset_info = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationships
    model_versions = relationship("ModelVersion", back_populates="experiment", cascade="all, delete-orphan")


class ModelVersion(Base):
    """Trained model versions."""
    __tablename__ = "model_versions"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    experiment_id = Column(UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE"))
    version = Column(String(50), nullable=False)
    model_path = Column(String(500), nullable=False)
    metrics = Column(JSONB)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    experiment = relationship("Experiment", back_populates="model_versions")
    predictions = relationship("Prediction", back_populates="model_version")
    evaluation_metrics = relationship("EvaluationMetric", back_populates="model_version")


class Prediction(Base):
    """Stored fraud predictions."""
    __tablename__ = "predictions"
    __table_args__ = (
        Index("idx_predictions_transaction_id", "transaction_id"),
        Index("idx_predictions_created_at", "created_at"),
        Index("idx_predictions_fraud_prediction", "fraud_prediction"),
    )
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    transaction_id = Column(String(100), nullable=False)
    model_version_id = Column(UUID(as_uuid=True), ForeignKey("model_versions.id"))
    features = Column(JSONB, nullable=False)
    fraud_probability = Column(Float, nullable=False)
    fraud_prediction = Column(Boolean, nullable=False)
    confidence_score = Column(Float)
    processing_time_ms = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    model_version = relationship("ModelVersion", back_populates="predictions")
    explanation = relationship("ShapExplanation", back_populates="prediction", uselist=False)


class ShapExplanation(Base):
    """SHAP explanations for predictions."""
    __tablename__ = "shap_explanations"
    __table_args__ = (
        Index("idx_shap_explanations_prediction_id", "prediction_id"),
    )
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id = Column(UUID(as_uuid=True), ForeignKey("predictions.id", ondelete="CASCADE"))
    base_value = Column(Float, nullable=False)
    shap_values = Column(JSONB, nullable=False)
    top_features = Column(JSONB)
    explanation_time_ms = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    prediction = relationship("Prediction", back_populates="explanation")


class EvaluationMetric(Base):
    """Model evaluation metrics."""
    __tablename__ = "evaluation_metrics"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id = Column(UUID(as_uuid=True), ForeignKey("model_versions.id", ondelete="CASCADE"))
    dataset_split = Column(String(50), nullable=False)  # train, validation, test
    accuracy = Column(Float)
    precision_score = Column(Float)
    recall_score = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    pr_auc = Column(Float)
    confusion_matrix = Column(JSONB)
    classification_report = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    model_version = relationship("ModelVersion", back_populates="evaluation_metrics")


class StreamingMetric(Base):
    """Real-time streaming performance metrics."""
    __tablename__ = "streaming_metrics"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    transactions_processed = Column(Integer)
    avg_latency_ms = Column(Float)
    p95_latency_ms = Column(Float)
    p99_latency_ms = Column(Float)
    fraud_rate = Column(Float)
    window_size_seconds = Column(Integer)


class AdaptiveLearningLog(Base):
    """Logs for adaptive/online learning updates."""
    __tablename__ = "adaptive_learning_logs"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_type = Column(String(100), nullable=False)
    transaction_id = Column(String(100))
    pre_update_prediction = Column(Float)
    post_update_prediction = Column(Float)
    actual_label = Column(Boolean)
    model_state = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
