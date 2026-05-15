"""Data partitioning for federated learning simulation."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.logging import get_logger
from src.core.exceptions import ValidationError

logger = get_logger(__name__)


class PartitionStrategy(Enum):
    """Strategies for partitioning data across nodes."""
    IID = "iid"  # Independent and Identically Distributed
    NON_IID_LABEL = "non_iid_label"  # Non-IID based on label distribution
    NON_IID_QUANTITY = "non_iid_quantity"  # Non-IID based on data quantity
    TEMPORAL = "temporal"  # Split by time (different time periods)


@dataclass
class DataPartition:
    """Represents a data partition for a single node."""
    node_id: int
    X: np.ndarray
    y: np.ndarray
    n_samples: int = field(init=False)
    fraud_rate: float = field(init=False)
    
    def __post_init__(self):
        self.n_samples = len(self.y)
        self.fraud_rate = float(np.mean(self.y)) if len(self.y) > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "n_samples": self.n_samples,
            "fraud_rate": self.fraud_rate,
        }


class DataPartitioner:
    """Partitions data across simulated federated nodes.
    
    Supports multiple partitioning strategies to simulate different
    federated learning scenarios (IID vs non-IID data distributions).
    """
    
    def __init__(
        self,
        n_nodes: int = 3,
        strategy: PartitionStrategy = PartitionStrategy.IID,
        random_state: int = 42,
    ):
        self.n_nodes = n_nodes
        self.strategy = strategy
        self.random_state = random_state
        self._rng = np.random.RandomState(random_state)
    
    def partition(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> List[DataPartition]:
        """Partition data according to the configured strategy.
        
        Args:
            X: Feature matrix
            y: Labels
            **kwargs: Strategy-specific parameters
            
        Returns:
            List of DataPartition objects
        """
        if self.strategy == PartitionStrategy.IID:
            return self._partition_iid(X, y)
        elif self.strategy == PartitionStrategy.NON_IID_LABEL:
            return self._partition_non_iid_label(X, y, **kwargs)
        elif self.strategy == PartitionStrategy.NON_IID_QUANTITY:
            return self._partition_non_iid_quantity(X, y, **kwargs)
        elif self.strategy == PartitionStrategy.TEMPORAL:
            return self._partition_temporal(X, y, **kwargs)
        else:
            raise ValidationError(
                f"Unknown partition strategy: {self.strategy}",
                details={"allowed_strategies": [strategy.value for strategy in PartitionStrategy]},
            )
    
    def _partition_iid(self, X: np.ndarray, y: np.ndarray) -> List[DataPartition]:
        """IID partition: Equal random splits across nodes."""
        indices = self._rng.permutation(len(y))
        splits = np.array_split(indices, self.n_nodes)
        
        partitions = []
        for node_id, split_indices in enumerate(splits):
            partitions.append(DataPartition(
                node_id=node_id,
                X=X[split_indices],
                y=y[split_indices],
            ))
        
        logger.info(
            "IID partitioning completed",
            n_nodes=self.n_nodes,
            samples_per_node=[p.n_samples for p in partitions],
        )
        return partitions
    
    def _partition_non_iid_label(
        self,
        X: np.ndarray,
        y: np.ndarray,
        fraud_concentration: float = 0.7,
    ) -> List[DataPartition]:
        """Non-IID partition: Concentrate fraud in some nodes.
        
        Args:
            fraud_concentration: Fraction of fraud samples in first half of nodes
        """
        fraud_indices = np.where(y == 1)[0]
        normal_indices = np.where(y == 0)[0]
        
        self._rng.shuffle(fraud_indices)
        self._rng.shuffle(normal_indices)
        
        # Concentrate fraud in first half of nodes
        n_fraud_concentrated = int(len(fraud_indices) * fraud_concentration)
        concentrated_nodes = self.n_nodes // 2 or 1
        
        partitions = []
        
        # First half: more fraud
        fraud_per_node = n_fraud_concentrated // concentrated_nodes
        normal_per_node = len(normal_indices) // self.n_nodes
        
        for node_id in range(concentrated_nodes):
            f_start = node_id * fraud_per_node
            f_end = (node_id + 1) * fraud_per_node
            n_start = node_id * normal_per_node
            n_end = (node_id + 1) * normal_per_node
            
            indices = np.concatenate([
                fraud_indices[f_start:f_end],
                normal_indices[n_start:n_end]
            ])
            self._rng.shuffle(indices)
            
            partitions.append(DataPartition(
                node_id=node_id,
                X=X[indices],
                y=y[indices],
            ))
        
        # Second half: less fraud
        remaining_fraud = fraud_indices[n_fraud_concentrated:]
        remaining_nodes = self.n_nodes - concentrated_nodes
        fraud_per_remaining = len(remaining_fraud) // remaining_nodes if remaining_nodes > 0 else 0
        
        for i, node_id in enumerate(range(concentrated_nodes, self.n_nodes)):
            f_start = i * fraud_per_remaining
            f_end = (i + 1) * fraud_per_remaining
            n_start = node_id * normal_per_node
            n_end = (node_id + 1) * normal_per_node
            
            indices = np.concatenate([
                remaining_fraud[f_start:f_end],
                normal_indices[n_start:n_end]
            ])
            self._rng.shuffle(indices)
            
            partitions.append(DataPartition(
                node_id=node_id,
                X=X[indices],
                y=y[indices],
            ))
        
        logger.info(
            "Non-IID label partitioning completed",
            n_nodes=self.n_nodes,
            fraud_rates=[f"{p.fraud_rate:.4f}" for p in partitions],
        )
        return partitions

    def _partition_non_iid_quantity(
        self,
        X: np.ndarray,
        y: np.ndarray,
        min_samples_ratio: float = 0.1,
    ) -> List[DataPartition]:
        """Non-IID partition: Unequal data quantities across nodes."""
        n = len(y)
        min_samples = int(n * min_samples_ratio)

        # Generate random sizes (Dirichlet distribution)
        proportions = self._rng.dirichlet([1.0] * self.n_nodes)
        sizes = np.maximum((proportions * n).astype(int), min_samples)
        sizes[-1] = n - sizes[:-1].sum()  # Adjust last to match total

        indices = self._rng.permutation(n)
        partitions = []
        start = 0

        for node_id, size in enumerate(sizes):
            end = start + size
            node_indices = indices[start:end]
            partitions.append(DataPartition(
                node_id=node_id,
                X=X[node_indices],
                y=y[node_indices],
            ))
            start = end

        logger.info(
            "Non-IID quantity partitioning completed",
            n_nodes=self.n_nodes,
            samples_per_node=[p.n_samples for p in partitions],
        )
        return partitions

    def _partition_temporal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        time_column_idx: int = -1,
    ) -> List[DataPartition]:
        """Temporal partition: Split by time periods."""
        # Assume time is in the last column or specified
        if time_column_idx == -1:
            time_column_idx = X.shape[1] - 1

        times = X[:, time_column_idx]
        sorted_indices = np.argsort(times)
        splits = np.array_split(sorted_indices, self.n_nodes)

        partitions = []
        for node_id, split_indices in enumerate(splits):
            partitions.append(DataPartition(
                node_id=node_id,
                X=X[split_indices],
                y=y[split_indices],
            ))

        logger.info(
            "Temporal partitioning completed",
            n_nodes=self.n_nodes,
            samples_per_node=[p.n_samples for p in partitions],
        )
        return partitions

    def get_partition_summary(self, partitions: List[DataPartition]) -> Dict[str, Any]:
        """Get summary statistics for all partitions."""
        return {
            "n_nodes": len(partitions),
            "total_samples": sum(p.n_samples for p in partitions),
            "samples_per_node": [p.n_samples for p in partitions],
            "fraud_rates": [p.fraud_rate for p in partitions],
            "strategy": self.strategy.value,
        }
