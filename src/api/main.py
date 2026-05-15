"""FastAPI Application Entry Point."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time

from src.api.routes import health, predictions, explanations
from src.core.config import settings
from src.core.logging import setup_logging, get_logger
from src.core.exceptions import FraudDetectionError
from src.database.connection import init_db, close_db

# Initialize logging
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown events."""
    # Startup
    logger.info("Starting Fraud Detection API", version=settings.app_version)
    await init_db()
    logger.info("Database connection established")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Fraud Detection API")
    await close_db()
    logger.info("Database connection closed")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    description="""
    ## Real-Time Fraud Detection API
    
    An adaptive, explainable, and privacy-preserving fraud detection system.
    
    ### Features
    - **Real-time predictions**: Score transactions in milliseconds
    - **Explainability**: SHAP-based explanations for flagged transactions
    - **Adaptive learning**: Models that improve over time
    - **Streaming support**: Kafka-based event processing
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time header to all responses."""
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
    return response


# Global exception handler
@app.exception_handler(FraudDetectionError)
async def fraud_detection_exception_handler(request: Request, exc: FraudDetectionError):
    """Handle custom fraud detection exceptions."""
    logger.error(
        "Fraud detection error",
        error=exc.message,
        details=exc.details,
        path=request.url.path,
    )
    return JSONResponse(
        status_code=400,
        content={
            "error": exc.message,
            "details": exc.details,
            "type": type(exc).__name__,
        },
    )


# Include routers
app.include_router(health.router, tags=["Health"])
app.include_router(predictions.router, prefix="/api/v1", tags=["Predictions"])
app.include_router(explanations.router, prefix="/api/v1", tags=["Explanations"])


# Root endpoint
@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirecting to documentation."""
    return {
        "message": "Fraud Detection API",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }
