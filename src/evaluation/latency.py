"""Latency tracking and performance benchmarking."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
import time
import numpy as np
from contextlib import contextmanager
from collections import deque

from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LatencyStats:
    """Statistics for latency measurements."""
    count: int
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
        }


class LatencyTracker:
    """Track and analyze prediction latencies.
    
    Features:
    - Rolling window for recent measurements
    - Percentile calculations
    - Anomaly detection for latency spikes
    """
    
    def __init__(
        self,
        window_size: int = 1000,
        anomaly_threshold_std: float = 3.0,
    ):
        """Initialize latency tracker.
        
        Args:
            window_size: Size of rolling window for recent measurements
            anomaly_threshold_std: Standard deviations for anomaly detection
        """
        self.window_size = window_size
        self.anomaly_threshold_std = anomaly_threshold_std
        
        self._measurements: deque = deque(maxlen=window_size)
        self._all_measurements: List[float] = []
        self._anomalies: List[float] = []
    
    @contextmanager
    def measure(self):
        """Context manager for measuring latency.
        
        Usage:
            with tracker.measure():
                # code to measure
                pass
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self.record(elapsed_ms)
    
    def record(self, latency_ms: float) -> None:
        """Record a latency measurement."""
        self._measurements.append(latency_ms)
        self._all_measurements.append(latency_ms)
        
        # Check for anomaly
        if len(self._measurements) > 10:
            mean = np.mean(list(self._measurements)[:-1])
            std = np.std(list(self._measurements)[:-1])
            if std > 0 and latency_ms > mean + self.anomaly_threshold_std * std:
                self._anomalies.append(latency_ms)
                logger.warning(
                    "Latency anomaly detected",
                    latency_ms=latency_ms,
                    mean_ms=mean,
                    threshold_ms=mean + self.anomaly_threshold_std * std,
                )
    
    def get_stats(self, use_window: bool = True) -> LatencyStats:
        """Get latency statistics.
        
        Args:
            use_window: Use rolling window (True) or all measurements (False)
        """
        data = list(self._measurements) if use_window else self._all_measurements
        
        if not data:
            return LatencyStats(
                count=0, mean_ms=0, std_ms=0, min_ms=0, max_ms=0,
                p50_ms=0, p90_ms=0, p95_ms=0, p99_ms=0
            )
        
        arr = np.array(data)
        return LatencyStats(
            count=len(arr),
            mean_ms=float(np.mean(arr)),
            std_ms=float(np.std(arr)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p90_ms=float(np.percentile(arr, 90)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
        )
    
    def reset(self) -> None:
        """Reset all measurements."""
        self._measurements.clear()
        self._all_measurements.clear()
        self._anomalies.clear()
    
    def get_anomaly_count(self) -> int:
        """Get number of detected anomalies."""
        return len(self._anomalies)


def benchmark_inference(
    predict_fn: Callable,
    X: np.ndarray,
    n_iterations: int = 100,
    warmup_iterations: int = 10,
) -> LatencyStats:
    """Benchmark model inference latency.
    
    Args:
        predict_fn: Prediction function to benchmark
        X: Input data
        n_iterations: Number of benchmark iterations
        warmup_iterations: Warmup iterations (not counted)
        
    Returns:
        LatencyStats with benchmark results
    """
    tracker = LatencyTracker(window_size=n_iterations)
    
    # Warmup
    for _ in range(warmup_iterations):
        predict_fn(X)
    
    # Benchmark
    for _ in range(n_iterations):
        with tracker.measure():
            predict_fn(X)
    
    stats = tracker.get_stats()
    logger.info(
        "Inference benchmark completed",
        iterations=n_iterations,
        mean_ms=f"{stats.mean_ms:.3f}",
        p99_ms=f"{stats.p99_ms:.3f}",
    )
    return stats
