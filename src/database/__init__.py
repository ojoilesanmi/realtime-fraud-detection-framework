"""Database module for PostgreSQL operations."""

from src.database.connection import init_db, close_db, get_db_session, Base
from src.database.models import (
    Experiment,
    ModelVersion,
    Prediction,
    ShapExplanation,
    EvaluationMetric,
    StreamingMetric,
    AdaptiveLearningLog,
)
from src.database.repositories import (
    BaseRepository,
    PredictionRepository,
    ExperimentRepository,
    MetricsRepository,
)

__all__ = [
    # Connection
    "init_db",
    "close_db",
    "get_db_session",
    "Base",
    # Models
    "Experiment",
    "ModelVersion",
    "Prediction",
    "ShapExplanation",
    "EvaluationMetric",
    "StreamingMetric",
    "AdaptiveLearningLog",
    # Repositories
    "BaseRepository",
    "PredictionRepository",
    "ExperimentRepository",
    "MetricsRepository",
]
