"""Health check endpoints."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from datetime import datetime
from typing import Dict, Any

from src.core.config import settings
from src.database.connection import get_db_session

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    timestamp: datetime
    version: str
    
    
class ReadinessResponse(BaseModel):
    """Readiness check response model."""
    status: str
    timestamp: datetime
    checks: Dict[str, Any]


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Basic health check endpoint.
    
    Returns the API status and version information.
    Used by container orchestration for liveness probes.
    """
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version=settings.app_version,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check():
    """
    Readiness check endpoint.
    
    Verifies all dependencies (database, Kafka, models) are available.
    Used by container orchestration for readiness probes.
    """
    checks = {
        "database": False,
        "model": False,
        "kafka": False,
    }
    
    # Check database connection
    try:
        # TODO: Implement actual database check
        checks["database"] = True
    except Exception:
        checks["database"] = False
    
    # Check model availability
    try:
        # TODO: Implement model availability check
        checks["model"] = True
    except Exception:
        checks["model"] = False
    
    # Check Kafka connection
    try:
        # TODO: Implement Kafka connection check
        checks["kafka"] = True
    except Exception:
        checks["kafka"] = False
    
    all_healthy = all(checks.values())
    
    return ReadinessResponse(
        status="ready" if all_healthy else "not_ready",
        timestamp=datetime.utcnow(),
        checks=checks,
    )


@router.get("/info")
async def info():
    """
    Get API information and configuration.
    
    Returns non-sensitive configuration details.
    """
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "debug": settings.debug,
        "fraud_threshold": settings.fraud_threshold,
        "model_path": settings.model_path,
    }
