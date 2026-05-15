#!/usr/bin/env python3
"""
Demo script for Apache Flink fraud detection integration.

This script demonstrates how to:
1. Connect to a Flink cluster
2. Check cluster health and overview
3. Build and display fraud detection SQL jobs
4. Monitor running jobs

Requirements:
    - Flink cluster running (docker-compose up -d flink-jobmanager flink-taskmanager)
    - Kafka topics created (transactions, velocity_alerts, etc.)

Usage:
    python scripts/flink_demo.py
    
Access Flink Dashboard:
    http://localhost:8081
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.flink import FlinkClient, FraudDetectionJobBuilder, FlinkJobMonitor

setup_logging()
logger = get_logger(__name__)


def main():
    """Run Flink integration demo."""
    logger.info("=" * 80)
    logger.info("APACHE FLINK FRAUD DETECTION DEMO")
    logger.info("=" * 80)
    
    # Initialize Flink client
    flink_url = "http://localhost:8081"
    client = FlinkClient(flink_url)
    
    # Step 1: Check cluster health
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Checking Flink Cluster Health")
    logger.info("=" * 80)
    
    try:
        is_healthy = client.is_healthy()
        logger.info(f"Flink cluster health: {'✅ HEALTHY' if is_healthy else '❌ UNHEALTHY'}")
        
        if not is_healthy:
            logger.warning("Flink cluster not available. Make sure Docker containers are running:")
            logger.warning("  docker-compose up -d flink-jobmanager flink-taskmanager")
            logger.warning("\nContinuing with SQL generation demo...")
        else:
            # Get cluster overview
            overview = client.get_cluster_overview()
            logger.info("\nCluster Overview:")
            logger.info(f"  TaskManagers: {overview.get('taskmanagers', 0)}")
            logger.info(f"  Total Slots: {overview.get('slots-total', 0)}")
            logger.info(f"  Available Slots: {overview.get('slots-available', 0)}")
            logger.info(f"  Running Jobs: {len(client.list_jobs(status='RUNNING'))}")
    except Exception as e:
        logger.error(f"Error checking cluster: {e}")
        logger.warning("\nContinuing with SQL generation demo...")
    
    # Step 2: Build fraud detection jobs
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Building Fraud Detection SQL Jobs")
    logger.info("=" * 80)
    
    builder = FraudDetectionJobBuilder()
    
    # Job 1: Velocity Detection
    logger.info("\n--- Job 1: Velocity Detection ---")
    velocity_sql = builder.build_velocity_detection_job(
        window_size_minutes=5,
        velocity_threshold=5
    )
    logger.info("Generated SQL for velocity detection:")
    print("\n" + "-" * 80)
    print(velocity_sql[:500] + "..." if len(velocity_sql) > 500 else velocity_sql)
    print("-" * 80)
    logger.info(f"SQL length: {len(velocity_sql)} characters")
    logger.info("Purpose: Detect customers making >5 transactions in 5 minutes")
    
    # Job 2: Amount Anomaly Detection
    logger.info("\n--- Job 2: Amount Anomaly Detection ---")
    anomaly_sql = builder.build_amount_anomaly_job(
        window_size_minutes=15,
        std_dev_threshold=3.0
    )
    logger.info("Generated SQL for amount anomaly detection:")
    print("\n" + "-" * 80)
    print(anomaly_sql[:500] + "..." if len(anomaly_sql) > 500 else anomaly_sql)
    print("-" * 80)
    logger.info(f"SQL length: {len(anomaly_sql)} characters")
    logger.info("Purpose: Detect transactions with amounts >3 std dev from customer average")
    
    # Job 3: Pattern Detection
    logger.info("\n--- Job 3: Fraud Pattern Detection ---")
    pattern_sql = builder.build_fraud_pattern_job()
    logger.info("Generated SQL for pattern detection:")
    print("\n" + "-" * 80)
    print(pattern_sql[:500] + "..." if len(pattern_sql) > 500 else pattern_sql)
    print("-" * 80)
    logger.info(f"SQL length: {len(pattern_sql)} characters")
    logger.info("Purpose: Detect card testing and suspicious patterns")
    
    # Step 3: Show deployment instructions
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Deployment Instructions")
    logger.info("=" * 80)
    
    logger.info("\nTo deploy these jobs to Flink:")
    logger.info("\n1. Start Flink SQL Client:")
    logger.info("   docker-compose exec flink-jobmanager ./bin/sql-client.sh")
    logger.info("\n2. Copy and paste the SQL from above")
    logger.info("\n3. Or use Flink REST API:")
    logger.info("   curl -X POST http://localhost:8081/jobs -d @job_config.json")
    logger.info("\n4. Monitor jobs at: http://localhost:8081")
    
    # Step 4: Monitoring example (if cluster available)
    if is_healthy:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: Job Monitoring Example")
        logger.info("=" * 80)
        
        monitor = FlinkJobMonitor(flink_url)
        
        # List running jobs
        running_jobs = client.list_jobs(status="RUNNING")
        logger.info(f"\nRunning Jobs: {len(running_jobs)}")
        
        for job in running_jobs:
            job_id = job.get("jid")
            job_name = job.get("name", "unknown")
            logger.info(f"\n  Job: {job_name}")
            logger.info(f"  ID: {job_id}")
            logger.info(f"  Status: {job.get('state', 'unknown')}")
            logger.info(f"  Started: {job.get('start-time', 'N/A')}")
            
            # Try to get metrics
            try:
                metrics = monitor.get_fraud_detection_metrics(job_id)
                logger.info(f"  Throughput: {metrics.get('throughput', 'N/A')} rec/s")
                logger.info(f"  Latency: {metrics.get('latency_ms', 'N/A')} ms")
            except Exception as e:
                logger.warning(f"  Metrics unavailable: {e}")
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("DEMO SUMMARY")
    logger.info("=" * 80)
    
    logger.info("\n✅ Successfully demonstrated:")
    logger.info("   1. Flink cluster health checking")
    logger.info("   2. SQL job generation for 3 fraud detection scenarios")
    logger.info("   3. Windowing operations (tumbling, sliding, session)")
    logger.info("   4. Stateful stream processing concepts")
    logger.info("   5. Monitoring and metrics collection")
    
    logger.info("\n📊 Generated Jobs:")
    logger.info("   • Velocity Detection: 5-minute windows, >5 transactions")
    logger.info("   • Amount Anomaly: 15-minute stats, >3 std dev")
    logger.info("   • Pattern Detection: Card testing, round amounts")
    
    logger.info("\n🔗 Useful Links:")
    logger.info("   • Flink Dashboard: http://localhost:8081")
    logger.info("   • API Docs: http://localhost:8000/docs")
    logger.info("   • Kafka UI: http://localhost:8080")
    
    logger.info("\n📚 Next Steps:")
    logger.info("   1. Deploy jobs using Flink SQL Client")
    logger.info("   2. Send test transactions via API")
    logger.info("   3. Monitor alerts in Kafka topics")
    logger.info("   4. Check PostgreSQL for persisted alerts")
    
    logger.info("\n" + "=" * 80)
    logger.info("Demo complete!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
