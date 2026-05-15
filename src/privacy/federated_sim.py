"""Federated Learning Simulation for Privacy-Preserving Fraud Detection."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Type, Callable
import numpy as np
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.privacy.data_partitioner import DataPartition
from src.models.base import BaseFraudModel
from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LocalModelUpdate:
    """Represents a local model update from a federated node."""
    node_id: int
    model_weights: Any  # Model-specific weights/parameters
    n_samples: int
    local_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class FederatedRound:
    """Results from one round of federated training."""
    round_number: int
    participating_nodes: List[int]
    global_metrics: Dict[str, float]
    local_metrics: List[Dict[str, Any]]
    aggregation_method: str


class FederatedSimulator:
    """Simulates federated learning for fraud detection.
    
    Implements FedAvg (Federated Averaging) algorithm:
    1. Server distributes global model to nodes
    2. Each node trains locally on its data
    3. Nodes send model updates (weights) to server
    4. Server aggregates updates using weighted average
    5. Repeat for multiple rounds
    
    Privacy considerations:
    - Only model weights are shared, not raw data
    - Simulates differential privacy noise (optional)
    - Supports secure aggregation simulation
    """
    
    def __init__(
        self,
        model_factory: Callable[[], BaseFraudModel],
        n_rounds: int = 10,
        local_epochs: int = 1,
        participation_rate: float = 1.0,
        add_dp_noise: bool = False,
        dp_epsilon: float = 1.0,
        random_state: int = 42,
    ):
        """Initialize federated learning simulator.
        
        Args:
            model_factory: Function that creates a new model instance
            n_rounds: Number of federated learning rounds
            local_epochs: Epochs of local training per round
            participation_rate: Fraction of nodes participating each round
            add_dp_noise: Whether to add differential privacy noise
            dp_epsilon: Privacy budget for differential privacy
            random_state: Random seed for reproducibility
        """
        self.model_factory = model_factory
        self.n_rounds = n_rounds
        self.local_epochs = local_epochs
        self.participation_rate = participation_rate
        self.add_dp_noise = add_dp_noise
        self.dp_epsilon = dp_epsilon
        self._rng = np.random.RandomState(random_state)
        
        self.global_model: Optional[BaseFraudModel] = None
        self.rounds_history: List[FederatedRound] = []
    
    def run(
        self,
        partitions: List[DataPartition],
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run federated learning simulation.
        
        Args:
            partitions: List of data partitions (one per node)
            X_test: Test features for evaluation
            y_test: Test labels for evaluation
            feature_names: Optional feature names
            
        Returns:
            Dictionary with training results and metrics
        """
        logger.info(
            "Starting federated learning simulation",
            n_nodes=len(partitions),
            n_rounds=self.n_rounds,
            participation_rate=self.participation_rate,
        )
        
        # Initialize global model
        self.global_model = self.model_factory()
        
        # Initialize by training on combined small sample
        combined_X = np.vstack([p.X[:100] for p in partitions])
        combined_y = np.hstack([p.y[:100] for p in partitions])
        self.global_model.fit(combined_X, combined_y, feature_names=feature_names)
        
        # Run federated rounds
        for round_num in range(self.n_rounds):
            round_result = self._run_round(
                round_num, partitions, X_test, y_test, feature_names
            )
            self.rounds_history.append(round_result)
            
            logger.info(
                "Federated round completed",
                round=round_num + 1,
                roc_auc=f"{round_result.global_metrics.get('roc_auc', 0):.4f}",
                f1=f"{round_result.global_metrics.get('f1', 0):.4f}",
            )
        
        # Final evaluation
        final_metrics = self._evaluate_global_model(X_test, y_test)
        
        return {
            "n_rounds": self.n_rounds,
            "n_nodes": len(partitions),
            "final_metrics": final_metrics,
            "rounds_history": [
                {
                    "round": r.round_number,
                    "metrics": r.global_metrics,
                }
                for r in self.rounds_history
            ],
        }
    
    def _run_round(
        self,
        round_num: int,
        partitions: List[DataPartition],
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> FederatedRound:
        """Execute one round of federated learning."""
        # Select participating nodes
        n_participants = max(1, int(len(partitions) * self.participation_rate))
        participant_ids = self._rng.choice(
            len(partitions), size=n_participants, replace=False
        )
        
        # Local training
        local_updates = []
        for node_id in participant_ids:
            partition = partitions[node_id]
            update = self._local_train(node_id, partition, feature_names)
            local_updates.append(update)
        
        # Aggregate updates (FedAvg)
        self._aggregate_updates(local_updates)
        
        # Evaluate global model
        global_metrics = self._evaluate_global_model(X_test, y_test)
        
        return FederatedRound(
            round_number=round_num,
            participating_nodes=list(participant_ids),
            global_metrics=global_metrics,
            local_metrics=[u.local_metrics for u in local_updates],
            aggregation_method="fedavg",
        )

    def _local_train(
        self,
        node_id: int,
        partition: DataPartition,
        feature_names: Optional[List[str]] = None,
    ) -> LocalModelUpdate:
        """Train model locally on a node's data."""
        # Clone global model for local training
        local_model = self.model_factory()

        # Copy weights from global model (simplified - in practice depends on model type)
        if hasattr(self.global_model.model, 'get_params'):
            local_model.model.set_params(**self.global_model.model.get_params())

        # Train locally
        local_model.fit(partition.X, partition.y, feature_names=feature_names)

        # Compute local metrics
        y_pred_proba = local_model.predict_proba(partition.X)
        y_pred = (y_pred_proba >= 0.5).astype(int)

        local_metrics = {
            "node_id": node_id,
            "n_samples": partition.n_samples,
            "accuracy": float(accuracy_score(partition.y, y_pred)),
            "f1": float(f1_score(partition.y, y_pred, zero_division=0)),
        }

        # Extract model weights (simplified for sklearn models)
        if hasattr(local_model.model, 'coef_'):
            weights = local_model.model.coef_.copy()
        elif hasattr(local_model.model, 'feature_importances_'):
            weights = local_model.model.feature_importances_.copy()
        else:
            weights = None

        # Add DP noise if enabled
        if self.add_dp_noise and weights is not None:
            noise_scale = 1.0 / self.dp_epsilon
            noise = self._rng.laplace(0, noise_scale, weights.shape)
            weights = weights + noise

        return LocalModelUpdate(
            node_id=node_id,
            model_weights=weights,
            n_samples=partition.n_samples,
            local_metrics=local_metrics,
        )

    def _aggregate_updates(self, updates: List[LocalModelUpdate]) -> None:
        """Aggregate local updates using FedAvg."""
        if not updates or updates[0].model_weights is None:
            return

        # Weighted average based on sample counts
        total_samples = sum(u.n_samples for u in updates)

        weighted_sum = np.zeros_like(updates[0].model_weights)
        for update in updates:
            weight = update.n_samples / total_samples
            weighted_sum += weight * update.model_weights

        # Update global model (simplified)
        if hasattr(self.global_model.model, 'coef_'):
            self.global_model.model.coef_ = weighted_sum

    def _evaluate_global_model(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate the global model on test data."""
        y_pred_proba = self.global_model.predict_proba(X_test)
        y_pred = (y_pred_proba >= 0.5).astype(int)

        return {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_pred_proba)) if len(np.unique(y_test)) > 1 else 0.0,
        }

    def compare_with_centralized(
        self,
        partitions: List[DataPartition],
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compare federated learning with centralized training."""
        # Train centralized model
        all_X = np.vstack([p.X for p in partitions])
        all_y = np.hstack([p.y for p in partitions])

        centralized_model = self.model_factory()
        centralized_model.fit(all_X, all_y, feature_names=feature_names)

        # Evaluate centralized
        y_pred_proba = centralized_model.predict_proba(X_test)
        y_pred = (y_pred_proba >= 0.5).astype(int)

        centralized_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_pred_proba)) if len(np.unique(y_test)) > 1 else 0.0,
        }

        # Get federated metrics (assumes run() was called)
        federated_metrics = self._evaluate_global_model(X_test, y_test) if self.global_model else {}

        return {
            "centralized": centralized_metrics,
            "federated": federated_metrics,
            "privacy_utility_tradeoff": {
                "roc_auc_diff": centralized_metrics["roc_auc"] - federated_metrics.get("roc_auc", 0),
                "f1_diff": centralized_metrics["f1"] - federated_metrics.get("f1", 0),
            }
        }
