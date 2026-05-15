"""Prediction endpoints for fraud detection."""

from fastapi import APIRouter, Depends, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Literal
from datetime import datetime
import time
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import settings
from src.core.logging import get_logger
from src.api.dependencies import get_model_service, ModelService, get_db
from src.database.repositories.prediction_repo import PredictionRepository
from src.database.models import Prediction as PredictionModel

router = APIRouter()
logger = get_logger(__name__)


class TransactionInput(BaseModel):
    """Input schema for a PaySim-style transaction."""
    transaction_id: str = Field(..., description="Unique transaction identifier")
    step: int = Field(..., ge=1, description="PaySim time step; one step is one hour")
    type: Literal["CASH_OUT", "TRANSFER"] = Field(
        ..., description="Transaction type supported by the deployed PaySim model"
    )
    amount: float = Field(..., gt=0, description="Transaction amount")
    oldbalance_org: float = Field(..., ge=0, alias="oldbalanceOrg")
    newbalance_orig: float = Field(..., ge=0, alias="newbalanceOrig")
    oldbalance_dest: float = Field(..., ge=0, alias="oldbalanceDest")
    newbalance_dest: float = Field(..., ge=0, alias="newbalanceDest")

    def to_model_features(self) -> dict:
        """Return model-service feature keys with original PaySim-style names."""
        return {
            "step": self.step,
            "type": self.type,
            "amount": self.amount,
            "oldbalanceOrg": self.oldbalance_org,
            "newbalanceOrig": self.newbalance_orig,
            "oldbalanceDest": self.oldbalance_dest,
            "newbalanceDest": self.newbalance_dest,
        }
    
    class Config:
        json_schema_extra = {
            "example": {
                "transaction_id": "txn_12345",
                "step": 100,
                "type": "TRANSFER",
                "amount": 50000.0,
                "oldbalanceOrg": 100000.0,
                "newbalanceOrig": 50000.0,
                "oldbalanceDest": 20000.0,
                "newbalanceDest": 70000.0,
            }
        }


class PredictionOutput(BaseModel):
    """Output schema for fraud prediction."""
    prediction_id: str
    transaction_id: str
    fraud_probability: float = Field(..., ge=0, le=1)
    fraud_prediction: bool
    confidence: float = Field(..., ge=0, le=1)
    risk_level: str
    processing_time_ms: float
    timestamp: datetime
    model_version: str


class BatchPredictionInput(BaseModel):
    """Input schema for batch predictions."""
    transactions: List[TransactionInput]


class BatchPredictionOutput(BaseModel):
    """Output schema for batch predictions."""
    predictions: List[PredictionOutput]
    total_processed: int
    total_time_ms: float


def get_risk_level(probability: float) -> str:
    """Determine risk level based on fraud probability."""
    if probability >= 0.8:
        return "critical"
    elif probability >= 0.6:
        return "high"
    elif probability >= 0.4:
        return "medium"
    elif probability >= 0.2:
        return "low"
    return "minimal"


async def save_prediction_to_db(
    db: AsyncSession,
    prediction_id: str,
    transaction_id: str,
    features: dict,
    prediction_result: dict,
    processing_time_ms: float,
    model_version: str,
):
    """Save prediction to database in background."""
    try:
        repo = PredictionRepository(db)
        
        prediction = PredictionModel(
            id=uuid.UUID(prediction_id),
            transaction_id=transaction_id,
            model_version_id=None,  # Would need to look up from registry
            features=features,
            fraud_probability=prediction_result["fraud_probability"],
            fraud_prediction=prediction_result["fraud_prediction"],
            confidence_score=prediction_result["confidence"],
            processing_time_ms=processing_time_ms,
        )
        
        await repo.create(prediction)
        logger.debug("Prediction saved to database", prediction_id=prediction_id)
    except Exception as e:
        logger.error("Failed to save prediction to database", error=str(e))
        # Don't raise - this is background task


@router.post("/predict", response_model=PredictionOutput)
async def predict_fraud(
    transaction: TransactionInput,
    background_tasks: BackgroundTasks,
    model_service: ModelService = Depends(get_model_service),
    db: AsyncSession = Depends(get_db),
    store_in_db: bool = True,
):
    """
    Predict fraud probability for a single transaction.

    Returns fraud probability, prediction, and confidence score.
    Optionally stores prediction in database for audit trail.

    Args:
        transaction: Transaction data to score
        store_in_db: Whether to store prediction in database (default: True)
    """
    start_time = time.perf_counter()

    logger.info("Processing prediction request", transaction_id=transaction.transaction_id)

    # Convert transaction to model-service feature dict
    features = transaction.to_model_features()

    # Get prediction from model service
    prediction_result = model_service.predict(features)

    processing_time = (time.perf_counter() - start_time) * 1000
    prediction_id = str(uuid.uuid4())

    result = PredictionOutput(
        prediction_id=prediction_id,
        transaction_id=transaction.transaction_id,
        fraud_probability=prediction_result["fraud_probability"],
        fraud_prediction=prediction_result["fraud_prediction"],
        confidence=prediction_result["confidence"],
        risk_level=get_risk_level(prediction_result["fraud_probability"]),
        processing_time_ms=processing_time,
        timestamp=datetime.utcnow(),
        model_version="paysim_lightgbm_1.0.0",
    )

    # Save to database in background (non-blocking)
    if store_in_db:
        background_tasks.add_task(
            save_prediction_to_db,
            db,
            prediction_id,
            transaction.transaction_id,
            features,
            prediction_result,
            processing_time,
            "paysim_lightgbm_1.0.0",
        )

    logger.info(
        "Prediction completed",
        transaction_id=transaction.transaction_id,
        fraud_probability=prediction_result["fraud_probability"],
        processing_time_ms=processing_time,
        stored_in_db=store_in_db,
    )

    return result


@router.post("/predict/batch", response_model=BatchPredictionOutput)
async def predict_fraud_batch(
    batch: BatchPredictionInput,
    model_service: ModelService = Depends(get_model_service),
):
    """
    Predict fraud probability for multiple transactions.

    Efficient batch processing for high-throughput scenarios.
    """
    start_time = time.perf_counter()

    logger.info("Processing batch prediction", batch_size=len(batch.transactions))

    predictions = []
    for transaction in batch.transactions:
        item_start = time.perf_counter()
        features = transaction.to_model_features()
        prediction_result = model_service.predict(features)
        predictions.append(
            PredictionOutput(
                prediction_id=str(uuid.uuid4()),
                transaction_id=transaction.transaction_id,
                fraud_probability=prediction_result["fraud_probability"],
                fraud_prediction=prediction_result["fraud_prediction"],
                confidence=prediction_result["confidence"],
                risk_level=get_risk_level(prediction_result["fraud_probability"]),
                processing_time_ms=(time.perf_counter() - item_start) * 1000,
                timestamp=datetime.utcnow(),
                model_version="paysim_lightgbm_1.0.0",
            )
        )

    total_time = (time.perf_counter() - start_time) * 1000

    return BatchPredictionOutput(
        predictions=predictions,
        total_processed=len(predictions),
        total_time_ms=total_time,
    )
