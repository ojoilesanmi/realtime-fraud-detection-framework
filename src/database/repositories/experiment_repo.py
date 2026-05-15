"""Repository for Experiment and ModelVersion entities."""

from typing import Optional, List, Dict, Any
from uuid import UUID

from sqlalchemy import select, and_, desc
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.database.repositories.base_repository import BaseRepository
from src.database.models import Experiment, ModelVersion, EvaluationMetric
from src.core.exceptions import ModelNotFoundError


class ExperimentRepository(BaseRepository[Experiment]):
    """Repository for managing ML experiments."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, Experiment)
    
    async def get_with_versions(self, experiment_id: UUID) -> Optional[Experiment]:
        """Get experiment with all model versions."""
        result = await self.session.execute(
            select(Experiment)
            .options(selectinload(Experiment.model_versions))
            .where(Experiment.id == experiment_id)
        )
        return result.scalar_one_or_none()
    
    async def get_by_name(self, name: str) -> Optional[Experiment]:
        """Get experiment by name."""
        result = await self.session.execute(
            select(Experiment).where(Experiment.name == name)
        )
        return result.scalar_one_or_none()
    
    async def get_by_model_type(self, model_type: str) -> List[Experiment]:
        """Get all experiments for a model type."""
        result = await self.session.execute(
            select(Experiment)
            .where(Experiment.model_type == model_type)
            .order_by(desc(Experiment.created_at))
        )
        return list(result.scalars().all())


class ModelVersionRepository(BaseRepository[ModelVersion]):
    """Repository for managing model versions."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, ModelVersion)
    
    async def get_active_version(self, experiment_id: UUID) -> Optional[ModelVersion]:
        """Get currently active model version for an experiment."""
        result = await self.session.execute(
            select(ModelVersion)
            .where(
                and_(
                    ModelVersion.experiment_id == experiment_id,
                    ModelVersion.is_active == True
                )
            )
        )
        return result.scalar_one_or_none()
    
    async def set_active(self, version_id: UUID) -> ModelVersion:
        """Set a model version as active (deactivates others)."""
        # Get the version
        version = await self.get_by_id(version_id)
        if not version:
            raise ModelNotFoundError(
                f"Model version {version_id} not found",
                details={"version_id": str(version_id)},
            )
        
        # Deactivate all versions for this experiment
        from sqlalchemy import update
        await self.session.execute(
            update(ModelVersion)
            .where(ModelVersion.experiment_id == version.experiment_id)
            .values(is_active=False)
        )
        
        # Activate the specified version
        version.is_active = True
        await self.session.flush()
        await self.session.refresh(version)
        return version
    
    async def get_best_version(
        self,
        experiment_id: UUID,
        metric: str = "roc_auc"
    ) -> Optional[ModelVersion]:
        """Get the best performing model version based on a metric."""
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.experiment_id == experiment_id)
            .order_by(desc(ModelVersion.created_at))
        )
        versions = list(result.scalars().all())
        
        # Find best by metric (stored in JSONB)
        best_version = None
        best_score = -float("inf")
        
        for version in versions:
            if version.metrics and metric in version.metrics:
                score = version.metrics[metric]
                if score > best_score:
                    best_score = score
                    best_version = version
        
        return best_version
    
    async def get_versions_for_experiment(
        self,
        experiment_id: UUID
    ) -> List[ModelVersion]:
        """Get all versions for an experiment."""
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.experiment_id == experiment_id)
            .order_by(desc(ModelVersion.created_at))
        )
        return list(result.scalars().all())


class EvaluationMetricRepository(BaseRepository[EvaluationMetric]):
    """Repository for managing evaluation metrics."""
    
    def __init__(self, session: AsyncSession):
        super().__init__(session, EvaluationMetric)
    
    async def get_by_model_version(
        self,
        model_version_id: UUID,
        dataset_split: Optional[str] = None
    ) -> List[EvaluationMetric]:
        """Get metrics for a model version."""
        query = select(EvaluationMetric).where(
            EvaluationMetric.model_version_id == model_version_id
        )
        
        if dataset_split:
            query = query.where(EvaluationMetric.dataset_split == dataset_split)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def create_metrics(
        self,
        model_version_id: UUID,
        dataset_split: str,
        metrics: Dict[str, Any]
    ) -> EvaluationMetric:
        """Create evaluation metrics for a model version."""
        eval_metric = EvaluationMetric(
            model_version_id=model_version_id,
            dataset_split=dataset_split,
            accuracy=metrics.get("accuracy"),
            precision_score=metrics.get("precision"),
            recall_score=metrics.get("recall"),
            f1_score=metrics.get("f1"),
            roc_auc=metrics.get("roc_auc"),
            pr_auc=metrics.get("pr_auc"),
            confusion_matrix=metrics.get("confusion_matrix"),
            classification_report=metrics.get("classification_report"),
        )
        return await self.create(eval_metric)
