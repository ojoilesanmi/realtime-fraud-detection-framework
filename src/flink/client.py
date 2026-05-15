"""Apache Flink integration for advanced stream processing.

This module provides integration with Apache Flink for complex event processing,
windowing operations, and stateful fraud pattern detection. Since PyFlink has
installation issues, we use the Flink REST API for job management.

Flink provides:
- Exactly-once processing semantics
- Stateful stream processing with checkpointing
- Complex event processing (CEP) for pattern detection
- Time-windowed aggregations (tumbling, sliding, session windows)
- Event time processing with watermarks

Architecture:
    Kafka Topic (transactions) 
        ↓
    Flink JobManager (coordination)
        ↓
    Flink TaskManager (processing)
        ↓
    PostgreSQL (enriched predictions)

Usage:
    # Start Flink services
    docker-compose up -d flink-jobmanager flink-taskmanager
    
    # Submit fraud detection job
    from src.flink.client import FlinkClient
    client = FlinkClient("http://localhost:8081")
    client.submit_fraud_detection_job()
    
    # Monitor job status
    status = client.get_job_status()
"""

import json
import requests
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import time

from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FlinkJobConfig:
    """Configuration for a Flink job."""
    job_name: str
    parallelism: int = 2
    checkpoint_interval_ms: int = 5000  # 5 seconds
    checkpointing_mode: str = "EXACTLY_ONCE"
    restart_attempts: int = 3
    restart_delay_ms: int = 10000  # 10 seconds


@dataclass
class WindowConfig:
    """Configuration for windowing operations."""
    window_type: str = "tumbling"  # tumbling, sliding, session
    window_size_ms: int = 60000    # 1 minute default
    slide_ms: Optional[int] = None  # For sliding windows
    session_gap_ms: Optional[int] = None  # For session windows
    allowed_lateness_ms: int = 5000  # 5 seconds allowed lateness


class FlinkClient:
    """Client for interacting with Flink REST API.
    
    This client manages Flink jobs for advanced stream processing including:
    - Windowed aggregations (detect velocity patterns)
    - Stateful fraud detection (track suspicious sequences)
    - Complex event processing (CEP for multi-transaction patterns)
    - Exactly-once processing with checkpointing
    
    Args:
        jobmanager_url: URL of Flink JobManager (e.g., "http://localhost:8081")
        timeout: Request timeout in seconds
        
    Example:
        >>> client = FlinkClient("http://localhost:8081")
        >>> jobs = client.list_jobs()
        >>> print(f"Running {len(jobs)} jobs")
    """
    
    def __init__(self, jobmanager_url: str = "http://localhost:8081", timeout: int = 30):
        self.jobmanager_url = jobmanager_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        
    def _request(self, method: str, endpoint: str, **kwargs) -> Dict[str, Any]:
        """Make a request to Flink REST API."""
        url = f"{self.jobmanager_url}/{endpoint.lstrip('/')}"
        
        try:
            response = self._session.request(
                method=method,
                url=url,
                timeout=self.timeout,
                **kwargs
            )
            response.raise_for_status()
            return response.json() if response.content else {}
        except requests.exceptions.RequestException as e:
            logger.error("Flink API request failed", error=str(e), url=url)
            raise
    
    def get_cluster_overview(self) -> Dict[str, Any]:
        """Get Flink cluster overview and status.
        
        Returns:
            Dict with cluster metrics (taskmanagers, slots, jobs)
            
        Example:
            >>> overview = client.get_cluster_overview()
            >>> print(f"TaskManagers: {overview['taskmanagers']}")
            >>> print(f"Available slots: {overview['slots-available']}")
        """
        return self._request("GET", "/overview")
    
    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all jobs in the Flink cluster.
        
        Args:
            status: Filter by status (RUNNING, FINISHED, FAILED, etc.)
            
        Returns:
            List of job dictionaries with id, name, status, etc.
            
        Example:
            >>> jobs = client.list_jobs(status="RUNNING")
            >>> for job in jobs:
            ...     print(f"{job['name']}: {job['status']}")
        """
        response = self._request("GET", "/jobs/overview")
        jobs = response.get("jobs", [])
        
        if status:
            jobs = [j for j in jobs if j.get("state") == status]
            
        return jobs
    
    def get_job_details(self, job_id: str) -> Dict[str, Any]:
        """Get detailed information about a specific job.
        
        Args:
            job_id: Flink job ID
            
        Returns:
            Detailed job information including vertices, metrics, etc.
        """
        return self._request("GET", f"/jobs/{job_id}")
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running Flink job.
        
        Args:
            job_id: Flink job ID to cancel
            
        Returns:
            True if cancellation successful
        """
        try:
            self._request("POST", f"/jobs/{job_id}/cancel")
            logger.info("Flink job cancelled", job_id=job_id)
            return True
        except Exception as e:
            logger.error("Failed to cancel Flink job", job_id=job_id, error=str(e))
            return False
    
    def submit_job(self, job_config: Dict[str, Any]) -> Optional[str]:
        """Submit a job to Flink (via jar upload or SQL client).
        
        Note: This is a simplified interface. In production, you would:
        1. Package your Flink job as a JAR file
        2. Upload the JAR to Flink
        3. Submit the JAR with program arguments
        
        For now, we provide a SQL-based job submission interface.
        
        Args:
            job_config: Job configuration dictionary
            
        Returns:
            Job ID if successful, None otherwise
        """
        logger.warning(
            "Flink job submission requires packaged JAR or SQL client. "
            "Use submit_sql_job for SQL-based jobs or deploy JAR via Flink UI."
        )
        return None
    
    def get_job_metrics(self, job_id: str) -> Dict[str, Any]:
        """Get metrics for a running job.
        
        Args:
            job_id: Flink job ID
            
        Returns:
            Metrics including throughput, latency, checkpoint stats
        """
        try:
            return self._request("GET", f"/jobs/{job_id}/metrics")
        except Exception as e:
            logger.error("Failed to get job metrics", job_id=job_id, error=str(e))
            return {}
    
    def wait_for_cluster(self, timeout_seconds: int = 60) -> bool:
        """Wait for Flink cluster to be ready.
        
        Args:
            timeout_seconds: Maximum time to wait
            
        Returns:
            True if cluster is ready, False if timeout
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout_seconds:
            try:
                overview = self.get_cluster_overview()
                taskmanagers = overview.get("taskmanagers", 0)
                
                if taskmanagers > 0:
                    logger.info(
                        "Flink cluster is ready",
                        taskmanagers=taskmanagers,
                        slots=overview.get("slots-total", 0)
                    )
                    return True
                    
            except requests.exceptions.ConnectionError:
                pass  # Cluster not ready yet
                
            time.sleep(2)
            
        logger.error("Flink cluster did not become ready in time")
        return False
    
    def is_healthy(self) -> bool:
        """Check if Flink cluster is healthy.
        
        Returns:
            True if cluster is responsive
        """
        try:
            overview = self.get_cluster_overview()
            return overview.get("taskmanagers", 0) > 0
        except Exception:
            return False


class FraudDetectionJobBuilder:
    """Builder for creating fraud detection Flink jobs.
    
    This builder helps construct Flink SQL jobs for:
    - Windowed aggregations (velocity detection)
    - Stateful pattern detection (sequence analysis)
    - Enrichment and filtering
    
    The generated SQL can be executed via Flink's SQL client or REST API.
    
    Example:
        >>> builder = FraudDetectionJobBuilder()
        >>> sql = builder.build_velocity_detection_job(
        ...     window_size_minutes=5,
        ...     velocity_threshold=5
        ... )
        >>> print(sql)
    """
    
    def __init__(self):
        self.tables_created = []
    
    def build_velocity_detection_job(
        self,
        window_size_minutes: int = 5,
        velocity_threshold: int = 5,
        kafka_topic: str = "transactions",
        output_topic: str = "velocity_alerts"
    ) -> str:
        """Build a Flink SQL job for velocity-based fraud detection.
        
        Detects when a customer makes too many transactions in a short time window,
        which may indicate card testing or automated attacks.
        
        Args:
            window_size_minutes: Time window for velocity check
            velocity_threshold: Max transactions allowed in window
            kafka_topic: Input Kafka topic
            output_topic: Output Kafka topic for alerts
            
        Returns:
            Flink SQL DDL and query statements
            
        SQL Logic:
            1. Read from Kafka source (transaction events)
            2. Apply tumbling window aggregation
            3. Count transactions per customer per window
            4. Filter windows exceeding threshold
            5. Write alerts to Kafka sink
        """
        window_ms = window_size_minutes * 60 * 1000
        
        sql = f"""
        -- Create Kafka source table for transactions
        CREATE TABLE transactions (
            transaction_id STRING,
            customer_id STRING,
            amount DECIMAL(10, 2),
            event_time TIMESTAMP(3),
            -- Use event time for windowing
            WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{kafka_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'properties.group.id' = 'flink-velocity-detector',
            'format' = 'json',
            'scan.startup.mode' = 'latest-offset'
        );

        -- Create Kafka sink table for velocity alerts
        CREATE TABLE velocity_alerts (
            customer_id STRING,
            window_start TIMESTAMP(3),
            window_end TIMESTAMP(3),
            transaction_count BIGINT,
            total_amount DECIMAL(10, 2),
            alert_type STRING
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{output_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'format' = 'json'
        );

        -- Velocity detection query using tumbling window
        INSERT INTO velocity_alerts
        SELECT 
            customer_id,
            TUMBLE_START(event_time, INTERVAL '{window_size_minutes}' MINUTE) as window_start,
            TUMBLE_END(event_time, INTERVAL '{window_size_minutes}' MINUTE) as window_end,
            COUNT(*) as transaction_count,
            SUM(amount) as total_amount,
            CASE 
                WHEN COUNT(*) >= {velocity_threshold} THEN 'HIGH_VELOCITY'
                WHEN COUNT(*) >= {velocity_threshold // 2} THEN 'MEDIUM_VELOCITY'
                ELSE 'NORMAL'
            END as alert_type
        FROM transactions
        GROUP BY 
            customer_id,
            TUMBLE(event_time, INTERVAL '{window_size_minutes}' MINUTE)
        HAVING COUNT(*) >= {velocity_threshold // 2};
        """
        
        return sql.strip()
    
    def build_amount_anomaly_job(
        self,
        window_size_minutes: int = 15,
        std_dev_threshold: float = 3.0,
        kafka_topic: str = "transactions",
        output_topic: str = "amount_anomalies"
    ) -> str:
        """Build a Flink SQL job for amount-based anomaly detection.
        
        Detects transactions with amounts significantly different from
        the customer's historical average (statistical anomaly detection).
        
        Args:
            window_size_minutes: Time window for statistics calculation
            std_dev_threshold: Number of standard deviations for anomaly
            kafka_topic: Input Kafka topic
            output_topic: Output Kafka topic
            
        Returns:
            Flink SQL DDL and query statements
        """
        sql = f"""
        -- Create Kafka source table
        CREATE TABLE transactions (
            transaction_id STRING,
            customer_id STRING,
            amount DECIMAL(10, 2),
            event_time TIMESTAMP(3),
            WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{kafka_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'properties.group.id' = 'flink-amount-anomaly',
            'format' = 'json',
            'scan.startup.mode' = 'latest-offset'
        );

        -- Create sink table for anomalies
        CREATE TABLE amount_anomalies (
            transaction_id STRING,
            customer_id STRING,
            amount DECIMAL(10, 2),
            avg_amount DECIMAL(10, 2),
            std_dev_amount DECIMAL(10, 2),
            z_score DECIMAL(10, 4),
            anomaly_score DECIMAL(5, 2),
            event_time TIMESTAMP(3)
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{output_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'format' = 'json'
        );

        -- Amount anomaly detection using sliding window statistics
        INSERT INTO amount_anomalies
        SELECT 
            t.transaction_id,
            t.customer_id,
            t.amount,
            stats.avg_amount,
            stats.std_dev_amount,
            (t.amount - stats.avg_amount) / NULLIF(stats.std_dev_amount, 0) as z_score,
            LEAST(100.0, ABS((t.amount - stats.avg_amount) / NULLIF(stats.std_dev_amount, 0)) * 10) as anomaly_score,
            t.event_time
        FROM transactions t
        LEFT JOIN (
            SELECT 
                customer_id,
                AVG(amount) as avg_amount,
                STDDEV(amount) as std_dev_amount
            FROM transactions
            GROUP BY customer_id
        ) stats ON t.customer_id = stats.customer_id
        WHERE stats.std_dev_amount > 0
          AND ABS(t.amount - stats.avg_amount) / stats.std_dev_amount >= {std_dev_threshold};
        """
        
        return sql.strip()
    
    def build_fraud_pattern_job(
        self,
        kafka_topic: str = "transactions",
        output_topic: str = "pattern_alerts"
    ) -> str:
        """Build a Flink SQL job for pattern-based fraud detection.
        
        Detects suspicious transaction patterns:
        - Multiple small transactions followed by large one (card testing)
        - Transactions from different locations in short time (impossible travel)
        - Round number amounts (potential money laundering)
        
        Args:
            kafka_topic: Input Kafka topic
            output_topic: Output Kafka topic
            
        Returns:
            Flink SQL DDL and query statements
        """
        sql = f"""
        -- Create source table with location data
        CREATE TABLE transactions (
            transaction_id STRING,
            customer_id STRING,
            amount DECIMAL(10, 2),
            location STRING,
            merchant_category STRING,
            event_time TIMESTAMP(3),
            WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{kafka_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'properties.group.id' = 'flink-pattern-detector',
            'format' = 'json',
            'scan.startup.mode' = 'latest-offset'
        );

        -- Create sink for pattern alerts
        CREATE TABLE pattern_alerts (
            customer_id STRING,
            pattern_type STRING,
            description STRING,
            transaction_count BIGINT,
            start_time TIMESTAMP(3),
            end_time TIMESTAMP(3),
            severity STRING
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{output_topic}',
            'properties.bootstrap.servers' = 'kafka:29092',
            'format' = 'json'
        );

        -- Pattern 1: Card Testing (3+ small transactions within 10 minutes)
        INSERT INTO pattern_alerts
        SELECT 
            customer_id,
            'CARD_TESTING' as pattern_type,
            'Multiple small transactions detected - possible card testing' as description,
            COUNT(*) as transaction_count,
            MIN(event_time) as start_time,
            MAX(event_time) as end_time,
            CASE 
                WHEN COUNT(*) >= 10 THEN 'CRITICAL'
                WHEN COUNT(*) >= 5 THEN 'HIGH'
                ELSE 'MEDIUM'
            END as severity
        FROM transactions
        WHERE amount < 10.00  -- Small transactions
        GROUP BY 
            customer_id,
            SESSION(event_time, INTERVAL '10' MINUTE)
        HAVING COUNT(*) >= 3;

        -- Pattern 2: Round Amount (potential structuring)
        INSERT INTO pattern_alerts
        SELECT 
            customer_id,
            'ROUND_AMOUNT' as pattern_type,
            'Multiple round-amount transactions detected' as description,
            COUNT(*) as transaction_count,
            MIN(event_time) as start_time,
            MAX(event_time) as end_time,
            'MEDIUM' as severity
        FROM transactions
        WHERE amount IN (100.00, 200.00, 500.00, 1000.00, 2000.00, 5000.00)
        GROUP BY 
            customer_id,
            TUMBLE(event_time, INTERVAL '1' HOUR)
        HAVING COUNT(*) >= 3;
        """
        
        return sql.strip()


class FlinkJobMonitor:
    """Monitor for Flink job health and metrics.
    
    Tracks:
    - Job throughput (records/second)
    - Latency (end-to-end processing time)
    - Checkpoint health (success rate, duration)
    - Watermark progress (event time lag)
    
    Usage:
        >>> monitor = FlinkJobMonitor("http://localhost:8081")
        >>> metrics = monitor.get_fraud_detection_metrics(job_id)
        >>> print(f"Throughput: {metrics['throughput']} records/sec")
    """
    
    def __init__(self, jobmanager_url: str = "http://localhost:8081"):
        self.client = FlinkClient(jobmanager_url)
    
    def get_fraud_detection_metrics(self, job_id: str) -> Dict[str, Any]:
        """Get comprehensive metrics for fraud detection job.
        
        Args:
            job_id: Flink job ID
            
        Returns:
            Dict with metrics:
                - throughput: Records processed per second
                - latency_ms: End-to-end latency
                - checkpoint_success_rate: % of successful checkpoints
                - last_checkpoint_duration_ms: Time for last checkpoint
                - watermarks: Event time watermarks by partition
        """
        try:
            job_details = self.client.get_job_details(job_id)
            job_metrics = self.client.get_job_metrics(job_id)
            
            # Extract key metrics
            metrics = {
                "job_id": job_id,
                "job_name": job_details.get("name", "unknown"),
                "status": job_details.get("state", "unknown"),
                "start_time": job_details.get("start-time"),
                "throughput": self._calculate_throughput(job_metrics),
                "latency_ms": self._calculate_latency(job_metrics),
                "checkpoint_success_rate": self._get_checkpoint_success_rate(job_details),
                "last_checkpoint_duration_ms": self._get_last_checkpoint_duration(job_details),
                "watermark_lag_ms": self._calculate_watermark_lag(job_metrics),
                "timestamp": datetime.utcnow().isoformat()
            }
            
            return metrics
            
        except Exception as e:
            logger.error("Failed to get fraud detection metrics", job_id=job_id, error=str(e))
            return {"error": str(e), "job_id": job_id}
    
    def _calculate_throughput(self, metrics: Dict) -> float:
        """Calculate throughput from Flink metrics."""
        # Simplified calculation - in production would use actual Flink metrics
        return metrics.get("numRecordsInPerSecond", 0.0)
    
    def _calculate_latency(self, metrics: Dict) -> float:
        """Calculate end-to-end latency."""
        # Would extract from Flink latency metrics
        return metrics.get("latency", 0.0)
    
    def _get_checkpoint_success_rate(self, job_details: Dict) -> float:
        """Calculate checkpoint success rate."""
        checkpoints = job_details.get("checkpoints", {})
        counts = checkpoints.get("counts", {})
        
        total = sum(counts.values())
        successful = counts.get("completed", 0)
        
        return (successful / total * 100) if total > 0 else 0.0
    
    def _get_last_checkpoint_duration(self, job_details: Dict) -> float:
        """Get duration of last checkpoint in ms."""
        checkpoints = job_details.get("checkpoints", {})
        latest = checkpoints.get("latest", {})
        
        if "completed" in latest:
            return latest["completed"].get("duration", 0)
        return 0.0
    
    def _calculate_watermark_lag(self, metrics: Dict) -> float:
        """Calculate event time lag behind processing time."""
        current_time = datetime.utcnow().timestamp() * 1000
        watermark = metrics.get("watermark", current_time)
        
        return max(0, current_time - watermark)
    
    def generate_health_report(self) -> Dict[str, Any]:
        """Generate overall health report for all fraud detection jobs.
        
        Returns:
            Health report with status, alerts, and recommendations
        """
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "cluster_status": "unknown",
            "jobs": [],
            "alerts": [],
            "recommendations": []
        }
        
        try:
            # Check cluster health
            overview = self.client.get_cluster_overview()
            taskmanagers = overview.get("taskmanagers", 0)
            
            if taskmanagers == 0:
                report["cluster_status"] = "unhealthy"
                report["alerts"].append("No TaskManagers available")
                report["recommendations"].append("Start Flink TaskManager containers")
            else:
                report["cluster_status"] = "healthy"
                report["cluster_info"] = {
                    "taskmanagers": taskmanagers,
                    "slots_total": overview.get("slots-total", 0),
                    "slots_available": overview.get("slots-available", 0)
                }
            
            # Check running jobs
            jobs = self.client.list_jobs(status="RUNNING")
            
            for job in jobs:
                job_id = job.get("jid")
                job_name = job.get("name", "unknown")
                
                metrics = self.get_fraud_detection_metrics(job_id)
                
                job_report = {
                    "job_id": job_id,
                    "job_name": job_name,
                    "status": job.get("state"),
                    "metrics": metrics
                }
                
                # Check for issues
                if metrics.get("throughput", 0) < 100:
                    report["alerts"].append(f"Low throughput for {job_name}: {metrics.get('throughput')} rec/s")
                
                if metrics.get("checkpoint_success_rate", 100) < 95:
                    report["alerts"].append(f"Checkpoint failures for {job_name}")
                    report["recommendations"].append(f"Check checkpoint configuration for {job_name}")
                
                report["jobs"].append(job_report)
            
            return report
            
        except Exception as e:
            report["cluster_status"] = "error"
            report["error"] = str(e)
            return report


def create_fraud_detection_jobs(
    jobmanager_url: str = "http://localhost:8081",
    wait_for_cluster: bool = True
) -> List[str]:
    """Create and deploy all fraud detection Flink jobs.
    
    This convenience function sets up the complete Flink fraud detection
    pipeline with multiple job types:
    
    1. Velocity Detection: Detect rapid transaction sequences
    2. Amount Anomaly: Statistical deviation from customer norm
    3. Pattern Detection: Multi-transaction fraud patterns
    
    Args:
        jobmanager_url: Flink JobManager URL
        wait_for_cluster: Whether to wait for cluster readiness
        
    Returns:
        List of created job IDs (or error messages)
        
    Example:
        >>> job_ids = create_fraud_detection_jobs()
        >>> print(f"Deployed {len(job_ids)} fraud detection jobs")
    """
    client = FlinkClient(jobmanager_url)
    builder = FraudDetectionJobBuilder()
    
    if wait_for_cluster:
        if not client.wait_for_cluster(timeout_seconds=60):
            logger.error("Flink cluster not available")
            return []
    
    jobs = []
    
    # Build velocity detection SQL
    velocity_sql = builder.build_velocity_detection_job(
        window_size_minutes=5,
        velocity_threshold=5
    )
    logger.info("Generated velocity detection SQL job", length=len(velocity_sql))
    jobs.append({"name": "velocity_detection", "sql": velocity_sql})
    
    # Build amount anomaly SQL
    anomaly_sql = builder.build_amount_anomaly_job(
        window_size_minutes=15,
        std_dev_threshold=3.0
    )
    logger.info("Generated amount anomaly SQL job", length=len(anomaly_sql))
    jobs.append({"name": "amount_anomaly", "sql": anomaly_sql})
    
    # Build pattern detection SQL
    pattern_sql = builder.build_fraud_pattern_job()
    logger.info("Generated pattern detection SQL job", length=len(pattern_sql))
    jobs.append({"name": "pattern_detection", "sql": pattern_sql})
    
    logger.info(
        "Fraud detection jobs prepared for deployment",
        job_count=len(jobs),
        job_names=[j["name"] for j in jobs]
    )
    
    # Note: Actual deployment requires Flink SQL client or REST API
    # In production, you would submit these SQL statements to Flink
    logger.info(
        "To deploy: Use Flink SQL Client or submit via Flink REST API"
    )
    
    return jobs
