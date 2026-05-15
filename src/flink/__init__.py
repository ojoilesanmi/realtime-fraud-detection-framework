"""Apache Flink integration for advanced stream processing.

This module provides Flink integration for complex fraud detection scenarios:

- **Windowing**: Time-windowed aggregations for velocity detection
- **Stateful Processing**: Track customer behavior over time
- **CEP**: Complex Event Processing for multi-transaction patterns
- **Exactly-Once**: Guaranteed processing with checkpointing

Components:
    client: Flink REST API client and job management
    jobs: Pre-built fraud detection job templates
    monitor: Job health monitoring and metrics

Quick Start:
    >>> from src.flink import FlinkClient, FraudDetectionJobBuilder
    >>> 
    >>> # Connect to Flink cluster
    >>> client = FlinkClient("http://localhost:8081")
    >>> 
    >>> # Check cluster health
    >>> if client.is_healthy():
    ...     print("Flink cluster is ready")
    ... 
    >>> # Build a velocity detection job
    >>> builder = FraudDetectionJobBuilder()
    >>> sql = builder.build_velocity_detection_job()
    >>> print(sql)

Deployment:
    The Flink integration provides SQL job templates that can be deployed via:
    1. Flink SQL Client: ./bin/sql-client.sh
    2. Flink REST API: POST /jobs
    3. Flink Dashboard: http://localhost:8081

Architecture:
    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │   Kafka      │────▶│    Flink     │────▶│  PostgreSQL  │
    │(transactions)│     │ (Processing) │     │  (Alerts)    │
    └──────────────┘     └──────────────┘     └──────────────┘
                              │
                              ▼
                       ┌──────────────┐
                       │   Kafka      │
                       │(Alert Topics) │
                       └──────────────┘

Note:
    Flink services are included in docker-compose.yml. Start with:
    $ docker-compose up -d flink-jobmanager flink-taskmanager
    
    Access Flink Dashboard at: http://localhost:8081
"""

from src.flink.client import (
    FlinkClient,
    FraudDetectionJobBuilder,
    FlinkJobMonitor,
    create_fraud_detection_jobs,
    FlinkJobConfig,
    WindowConfig,
)

__all__ = [
    "FlinkClient",
    "FraudDetectionJobBuilder",
    "FlinkJobMonitor",
    "create_fraud_detection_jobs",
    "FlinkJobConfig",
    "WindowConfig",
]
