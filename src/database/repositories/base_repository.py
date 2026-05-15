"""Base repository with common CRUD operations."""

from abc import ABC, abstractmethod
from typing import TypeVar, Generic, Optional, List, Any, Type
from uuid import UUID

from sqlalchemy import select, delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.connection import Base

T = TypeVar("T", bound=Base)


class BaseRepository(ABC, Generic[T]):
    """Abstract base repository implementing common CRUD operations.
    
    Follows the Repository Pattern to abstract data access logic.
    Uses SQLAlchemy async sessions for database operations.
    """
    
    def __init__(self, session: AsyncSession, model_class: Type[T]):
        self.session = session
        self.model_class = model_class
    
    async def create(self, entity: T) -> T:
        """Create a new entity in the database."""
        self.session.add(entity)
        await self.session.flush()
        await self.session.refresh(entity)
        return entity
    
    async def get_by_id(self, entity_id: UUID) -> Optional[T]:
        """Get entity by ID."""
        result = await self.session.execute(
            select(self.model_class).where(self.model_class.id == entity_id)
        )
        return result.scalar_one_or_none()
    
    async def get_all(self, limit: int = 100, offset: int = 0) -> List[T]:
        """Get all entities with pagination."""
        result = await self.session.execute(
            select(self.model_class).limit(limit).offset(offset)
        )
        return list(result.scalars().all())
    
    async def update(self, entity_id: UUID, **kwargs) -> Optional[T]:
        """Update entity by ID."""
        await self.session.execute(
            update(self.model_class)
            .where(self.model_class.id == entity_id)
            .values(**kwargs)
        )
        return await self.get_by_id(entity_id)
    
    async def delete(self, entity_id: UUID) -> bool:
        """Delete entity by ID."""
        result = await self.session.execute(
            delete(self.model_class).where(self.model_class.id == entity_id)
        )
        return result.rowcount > 0
    
    async def count(self) -> int:
        """Count total entities."""
        from sqlalchemy import func
        result = await self.session.execute(
            select(func.count()).select_from(self.model_class)
        )
        return result.scalar() or 0
    
    async def exists(self, entity_id: UUID) -> bool:
        """Check if entity exists."""
        entity = await self.get_by_id(entity_id)
        return entity is not None
    
    async def create_many(self, entities: List[T]) -> List[T]:
        """Create multiple entities in batch."""
        self.session.add_all(entities)
        await self.session.flush()
        for entity in entities:
            await self.session.refresh(entity)
        return entities
