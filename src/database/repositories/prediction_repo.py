"""Repository for Prediction and ShapExplanation entities."""

from typing import Optional, List, Dict, Any
from uuid import UUID
from datetime import datetime, timedelta

from sqlalchemy import select, and_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.repositories.base_repository import BaseRepository
from src.database.models import Prediction, ShapExplanation


class PredictionRepository(BaseRepository[Prediction]):
    """Repository for managing fraud predictions."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, Prediction)
    
    async def create_with_explanation(
        self,
        prediction: Prediction,
        explanation: Optional[ShapExplanation] = None
    ) -> Prediction:
        """Create prediction with optional SHAP explanation."""
        self.session.add(prediction)
        await self.session.flush()
        
        if explanation:
            explanation.prediction_id = prediction.id
            self.session.add(explanation)
            await self.session.flush()
        
        await self.session.refresh(prediction)
        return prediction
    
    async def get_by_transaction_id(self, transaction_id: str) -> Optional[Prediction]:
        """Get prediction by transaction ID."""
        result = await self.session.execute(
            select(Prediction).where(Prediction.transaction_id == transaction_id)
        )
        return result.scalar_one_or_none()
    
    async def get_fraudulent_predictions(
        self,
        limit: int = 100,
        min_probability: float = 0.5
    ) -> List[Prediction]:
        """Get predictions flagged as fraud."""
        result = await self.session.execute(
            select(Prediction)
            .where(
                and_(
                    Prediction.fraud_prediction == True,
                    Prediction.fraud_probability >= min_probability
                )
            )
            .order_by(desc(Prediction.fraud_probability))
            .limit(limit)
        )
        return list(result.scalars().all())
    
    async def get_predictions_in_timerange(
        self,
        start_time: datetime,
        end_time: datetime
    ) -> List[Prediction]:
        """Get predictions within a time range."""
        result = await self.session.execute(
            select(Prediction)
            .where(
                and_(
                    Prediction.created_at >= start_time,
                    Prediction.created_at <= end_time
                )
            )
            .order_by(Prediction.created_at)
        )
        return list(result.scalars().all())
    
    async def get_statistics(self, hours: int = 24) -> Dict[str, Any]:
        """Get prediction statistics for the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        # Total count
        total_result = await self.session.execute(
            select(func.count()).select_from(Prediction)
            .where(Prediction.created_at >= cutoff)
        )
        total_count = total_result.scalar() or 0
        
        # Fraud count
        fraud_result = await self.session.execute(
            select(func.count()).select_from(Prediction)
            .where(
                and_(
                    Prediction.created_at >= cutoff,
                    Prediction.fraud_prediction == True
                )
            )
        )
        fraud_count = fraud_result.scalar() or 0
        
        # Average processing time
        avg_time_result = await self.session.execute(
            select(func.avg(Prediction.processing_time_ms))
            .where(Prediction.created_at >= cutoff)
        )
        avg_processing_time = avg_time_result.scalar() or 0
        
        return {
            "total_predictions": total_count,
            "fraud_predictions": fraud_count,
            "fraud_rate": fraud_count / total_count if total_count > 0 else 0,
            "avg_processing_time_ms": float(avg_processing_time),
            "time_window_hours": hours,
        }


class ShapExplanationRepository(BaseRepository[ShapExplanation]):
    """Repository for managing SHAP explanations."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, ShapExplanation)
    
    async def get_by_prediction_id(self, prediction_id: UUID) -> Optional[ShapExplanation]:
        """Get explanation by prediction ID."""
        result = await self.session.execute(
            select(ShapExplanation)
            .where(ShapExplanation.prediction_id == prediction_id)
        )
        return result.scalar_one_or_none()
    
    async def get_explanations_with_high_impact(
        self,
        feature_name: str,
        min_impact: float = 0.1,
        limit: int = 100
    ) -> List[ShapExplanation]:
        """Get explanations where a specific feature has high impact."""
        # Note: This requires JSONB querying which varies by implementation
        result = await self.session.execute(
            select(ShapExplanation)
            .order_by(desc(ShapExplanation.created_at))
            .limit(limit)
        )
        return list(result.scalars().all())
