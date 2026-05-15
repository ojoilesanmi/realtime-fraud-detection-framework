"""Application configuration using Pydantic Settings."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    app_name: str = "Fraud Detection API"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"
    
    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://fraud_user:fraud_password@localhost:5432/fraud_detection",
        description="PostgreSQL connection string"
    )
    db_pool_size: int = 5
    db_max_overflow: int = 10
    
    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_transactions: str = "transactions"
    kafka_topic_predictions: str = "predictions"
    kafka_consumer_group: str = "fraud-detection-group"
    
    # Model
    model_path: str = "./data/models"
    active_model_version: str = "latest"
    fraud_threshold: float = 0.5
    
    # SHAP
    shap_sample_size: int = 100
    shap_max_features: int = 10
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = ["*"]
    
    # Streaming
    batch_size: int = 100
    processing_interval_ms: int = 100
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Global settings instance
settings = get_settings()
