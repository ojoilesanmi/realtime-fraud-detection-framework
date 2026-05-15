"""SHAP explanation endpoints."""

from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
import time
import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID

from src.core.logging import get_logger
from src.api.routes.predictions import TransactionInput
from src.api.dependencies import get_model_service, ModelService, get_db
from src.database.repositories.prediction_repo import PredictionRepository, ShapExplanationRepository
from src.database.models import Prediction as PredictionModel, ShapExplanation as ShapExplanationModel

router = APIRouter()
logger = get_logger(__name__)


class FeatureContribution(BaseModel):
    """Single feature contribution to the prediction."""
    feature: str
    value: float
    shap_value: float
    impact: str  # "increases_fraud" or "decreases_fraud"


class ExplanationOutput(BaseModel):
    """Output schema for SHAP explanation."""
    explanation_id: str
    transaction_id: str
    fraud_probability: float
    base_value: float = Field(..., description="Expected value (average prediction)")
    top_features: List[FeatureContribution]
    full_shap_values: Dict[str, float]
    explanation_time_ms: float
    timestamp: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "explanation_id": "exp_12345",
                "transaction_id": "txn_12345",
                "fraud_probability": 0.85,
                "base_value": 0.017,
                "top_features": [
                    {"feature": "balance_diff_orig", "value": -1.4, "shap_value": 0.32, "impact": "increases_fraud"},
                    {"feature": "amount", "value": 0.8, "shap_value": 0.18, "impact": "increases_fraud"},
                ],
                "full_shap_values": {"balance_diff_orig": 0.32, "amount": 0.18},
                "explanation_time_ms": 45.5,
                "timestamp": "2024-01-15T10:30:00Z",
            }
        }


class ExplanationRequest(BaseModel):
    """Request schema for generating explanation."""
    transaction: TransactionInput
    include_full_shap: bool = True
    top_n_features: int = Field(default=5, ge=1, le=14)


async def save_explanation_to_db(
    db: AsyncSession,
    prediction_id: str,
    base_value: float,
    shap_values: Dict[str, float],
    top_features: List[Dict[str, Any]],
    explanation_time_ms: float,
):
    """Save SHAP explanation to database in background."""
    try:
        # First check if prediction exists
        pred_repo = PredictionRepository(db)
        prediction = await pred_repo.get_by_id(UUID(prediction_id))
        
        if not prediction:
            logger.warning("Prediction not found, cannot save explanation", prediction_id=prediction_id)
            return
        
        # Save explanation
        expl_repo = ShapExplanationRepository(db)
        explanation = ShapExplanationModel(
            prediction_id=UUID(prediction_id),
            base_value=base_value,
            shap_values=shap_values,
            top_features=top_features,
            explanation_time_ms=explanation_time_ms,
        )
        
        await expl_repo.create(explanation)
        logger.debug("Explanation saved to database", prediction_id=prediction_id)
    except Exception as e:
        logger.error("Failed to save explanation to database", error=str(e))
        # Don't raise - this is background task


@router.post("/explain", response_model=ExplanationOutput)
async def explain_prediction(
    request: ExplanationRequest,
    background_tasks: BackgroundTasks,
    model_service: ModelService = Depends(get_model_service),
    db: AsyncSession = Depends(get_db),
    store_in_db: bool = True,
    prediction_id: Optional[str] = None,
):
    """
    Generate SHAP explanation for a transaction prediction.

    Provides feature-level explanations showing which features
    contributed most to the fraud prediction.
    Optionally stores explanation in database linked to prediction.

    Args:
        request: Transaction and explanation parameters
        store_in_db: Whether to store explanation in database (default: True)
        prediction_id: Optional prediction ID to link explanation to
    """
    start_time = time.perf_counter()

    logger.info(
        "Generating explanation",
        transaction_id=request.transaction.transaction_id,
        top_n=request.top_n_features,
    )

    # Convert transaction to model-service feature dict
    features = request.transaction.to_model_features()

    # Get prediction
    prediction_result = model_service.predict(features)

    # Get explanation
    explanation = model_service.explain(features, top_n=request.top_n_features)

    # Format top features
    top_features = [
        FeatureContribution(
            feature=f["feature"],
            value=f["value"],
            shap_value=f["shap_value"],
            impact=f["impact"],
        )
        for f in explanation.get("top_features", [])
    ]

    explanation_time = (time.perf_counter() - start_time) * 1000
    explanation_id = str(uuid.uuid4())

    result = ExplanationOutput(
        explanation_id=explanation_id,
        transaction_id=request.transaction.transaction_id,
        fraud_probability=prediction_result["fraud_probability"],
        base_value=explanation.get("base_value", 0.017),
        top_features=top_features,
        full_shap_values=explanation.get("shap_values", {}) if request.include_full_shap else {},
        explanation_time_ms=explanation_time,
        timestamp=datetime.utcnow(),
    )

    # Save to database in background (non-blocking)
    if store_in_db and prediction_id:
        background_tasks.add_task(
            save_explanation_to_db,
            db,
            prediction_id,
            result.base_value,
            result.full_shap_values,
            [tf.dict() for tf in top_features],
            explanation_time,
        )

    logger.info(
        "Explanation generated",
        transaction_id=request.transaction.transaction_id,
        explanation_time_ms=explanation_time,
        stored_in_db=store_in_db and bool(prediction_id),
    )

    return result


@router.get("/explanations/{prediction_id}")
async def get_stored_explanation(prediction_id: str):
    """
    Retrieve a stored explanation by prediction ID.
    
    Returns previously generated explanation from the database.
    """
    # TODO: Implement database retrieval
    raise HTTPException(
        status_code=404,
        detail=f"Explanation for prediction {prediction_id} not found"
    )
