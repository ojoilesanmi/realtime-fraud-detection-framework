"""Repository for streaming metrics and adaptive learning logs."""

from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta

from sqlalchemy import select, and_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.repositories.base_repository import BaseRepository
from src.database.models import StreamingMetric, AdaptiveLearningLog


class MetricsRepository(BaseRepository[StreamingMetric]):
    """Repository for managing streaming metrics."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, StreamingMetric)
    
    async def get_recent_metrics(
        self,
        hours: int = 1,
        limit: int = 100
    ) -> List[StreamingMetric]:
        """Get recent streaming metrics."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        result = await self.session.execute(
            select(StreamingMetric)
            .where(StreamingMetric.timestamp >= cutoff)
            .order_by(desc(StreamingMetric.timestamp))
            .limit(limit)
        )
        return list(result.scalars().all())
    
    async def get_aggregated_metrics(
        self,
        hours: int = 24
    ) -> Dict[str, Any]:
        """Get aggregated streaming metrics for the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        result = await self.session.execute(
            select(
                func.sum(StreamingMetric.transactions_processed),
                func.avg(StreamingMetric.avg_latency_ms),
                func.max(StreamingMetric.p99_latency_ms),
                func.avg(StreamingMetric.fraud_rate),
            )
            .where(StreamingMetric.timestamp >= cutoff)
        )
        
        row = result.one()
        return {
            "total_transactions": int(row[0] or 0),
            "avg_latency_ms": float(row[1] or 0),
            "max_p99_latency_ms": float(row[2] or 0),
            "avg_fraud_rate": float(row[3] or 0),
            "time_window_hours": hours,
        }
    
    async def record_window_metrics(
        self,
        transactions_processed: int,
        avg_latency_ms: float,
        p95_latency_ms: float,
        p99_latency_ms: float,
        fraud_rate: float,
        window_size_seconds: int = 60
    ) -> StreamingMetric:
        """Record metrics for a time window."""
        metric = StreamingMetric(
            transactions_processed=transactions_processed,
            avg_latency_ms=avg_latency_ms,
            p95_latency_ms=p95_latency_ms,
            p99_latency_ms=p99_latency_ms,
            fraud_rate=fraud_rate,
            window_size_seconds=window_size_seconds,
        )
        return await self.create(metric)


class AdaptiveLearningLogRepository(BaseRepository[AdaptiveLearningLog]):
    """Repository for managing adaptive learning logs."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, AdaptiveLearningLog)
    
    async def log_update(
        self,
        model_type: str,
        transaction_id: str,
        pre_prediction: float,
        post_prediction: float,
        actual_label: bool,
        model_state: Optional[Dict[str, Any]] = None
    ) -> AdaptiveLearningLog:
        """Log an adaptive learning update."""
        log_entry = AdaptiveLearningLog(
            model_type=model_type,
            transaction_id=transaction_id,
            pre_update_prediction=pre_prediction,
            post_update_prediction=post_prediction,
            actual_label=actual_label,
            model_state=model_state,
        )
        return await self.create(log_entry)
    
    async def get_logs_by_model(
        self,
        model_type: str,
        limit: int = 100
    ) -> List[AdaptiveLearningLog]:
        """Get learning logs for a specific model type."""
        result = await self.session.execute(
            select(AdaptiveLearningLog)
            .where(AdaptiveLearningLog.model_type == model_type)
            .order_by(desc(AdaptiveLearningLog.created_at))
            .limit(limit)
        )
        return list(result.scalars().all())
    
    async def get_adaptation_summary(
        self,
        model_type: str,
        hours: int = 24
    ) -> Dict[str, Any]:
        """Get summary of model adaptations."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        result = await self.session.execute(
            select(
                func.count(),
                func.avg(AdaptiveLearningLog.pre_update_prediction),
                func.avg(AdaptiveLearningLog.post_update_prediction),
            )
            .where(
                and_(
                    AdaptiveLearningLog.model_type == model_type,
                    AdaptiveLearningLog.created_at >= cutoff
                )
            )
        )
        
        row = result.one()
        return {
            "total_updates": int(row[0] or 0),
            "avg_pre_prediction": float(row[1] or 0),
            "avg_post_prediction": float(row[2] or 0),
            "time_window_hours": hours,
        }
