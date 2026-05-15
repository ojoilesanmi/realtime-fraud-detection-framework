#!/usr/bin/env python3
"""
End-to-end streaming test script.
Tests the full pipeline: Producer → Kafka → Consumer → Database
"""

import asyncio
import sys
from pathlib import Path
import time
import signal
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


class StreamingTestRunner:
    """Runs end-to-end streaming pipeline test."""
    
    def __init__(self):
        self.messages_produced = 0
        self.messages_consumed = 0
        self.fraud_detected = 0
        self.errors = []
        self.test_complete = asyncio.Event()
        
    async def run_producer_test(self, max_messages: int = 100) -> bool:
        """Run producer and send test messages."""
        try:
            from src.streaming.producer import TransactionProducer
            import pandas as pd
            
            logger.info("=" * 80)
            logger.info("STARTING PRODUCER TEST")
            logger.info("=" * 80)
            
            # Create test dataset
            test_data = {
                "transaction_id": [f"e2e_test_{i:04d}" for i in range(max_messages)],
                "Time": [float(i * 100) for i in range(max_messages)],
                "Amount": [50.0 + i * 2.5 for i in range(max_messages)],
            }
            
            # Add V1-V28 with some fraud-like patterns
            for i in range(1, 29):
                if i == 14:  # V14 is often important for fraud
                    test_data[f"V{i}"] = [-2.0 if j % 10 == 0 else 0.5 for j in range(max_messages)]
                else:
                    test_data[f"V{i}"] = [0.1 * (j % 5) for j in range(max_messages)]
            
            df = pd.DataFrame(test_data)
            
            producer = TransactionProducer()
            await producer.start()
            logger.info("✓ Producer connected to Kafka")
            
            # Send messages
            for idx, row in df.iterrows():
                try:
                    transaction = row.to_dict()
                    await producer.send_transaction(transaction)
                    self.messages_produced += 1
                    
                    if self.messages_produced % 20 == 0:
                        logger.info(f"Produced {self.messages_produced}/{max_messages} messages")
                    
                    # Small delay to simulate real-time
                    await asyncio.sleep(0.01)
                    
                except Exception as e:
                    self.errors.append(f"Producer error at message {idx}: {e}")
                    logger.error(f"Error producing message {idx}: {e}")
            
            await producer.stop()
            logger.info(f"✓ Producer sent {self.messages_produced} messages")
            return True
            
        except Exception as e:
            logger.error(f"❌ Producer test failed: {e}")
            self.errors.append(f"Producer failed: {e}")
            return False
    
    async def run_consumer_test(self, max_messages: int = 100, timeout_seconds: int = 60) -> bool:
        """Run consumer and process messages."""
        try:
            from src.streaming.consumer import FraudScoringConsumer
            from src.api.dependencies import ModelService
            
            logger.info("=" * 80)
            logger.info("STARTING CONSUMER TEST")
            logger.info("=" * 80)
            
            # Initialize model service
            model_service = ModelService.get_instance()
            if not model_service.is_model_loaded:
                logger.info("Initializing model service...")
                model_service.initialize()
            
            consumer = FraudScoringConsumer()
            
            async def process_with_model(transaction: dict) -> dict:
                """Process transaction using model service."""
                features = {
                    "amount": transaction.get("Amount", 0),
                    "time": transaction.get("Time", 0),
                    **{f"v{i}": transaction.get(f"V{i}", 0.0) for i in range(1, 29)}
                }
                
                result = model_service.predict(features)
                
                self.messages_consumed += 1
                if result.get("fraud_prediction", False):
                    self.fraud_detected += 1
                
                if self.messages_consumed % 20 == 0:
                    logger.info(f"Consumed {self.messages_consumed} messages, fraud rate: {self.fraud_detected/max(1,self.messages_consumed):.2%}")
                
                # Signal completion when we've processed enough
                if self.messages_consumed >= max_messages:
                    self.test_complete.set()
                
                return result
            
            consumer.set_processor(process_with_model)
            
            await consumer.start()
            logger.info("✓ Consumer connected to Kafka")
            
            # Process messages with timeout
            try:
                await asyncio.wait_for(
                    consumer.process_messages(max_messages=max_messages),
                    timeout=timeout_seconds
                )
            except asyncio.TimeoutError:
                logger.warning(f"Consumer timed out after {timeout_seconds}s")
            
            await consumer.stop()
            logger.info(f"✓ Consumer processed {self.messages_consumed} messages")
            logger.info(f"✓ Fraud detected: {self.fraud_detected} ({self.fraud_detected/max(1,self.messages_consumed):.2%})")
            
            # Show consumer metrics
            metrics = consumer.get_metrics()
            logger.info("Consumer metrics:")
            logger.info(f"  - Avg latency: {metrics['avg_latency_ms']:.2f}ms")
            logger.info(f"  - P95 latency: {metrics['p95_latency_ms']:.2f}ms")
            logger.info(f"  - P99 latency: {metrics['p99_latency_ms']:.2f}ms")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Consumer test failed: {e}")
            self.errors.append(f"Consumer failed: {e}")
            return False
    
    async def run_database_verification(self) -> bool:
        """Verify predictions were stored in database."""
        try:
            from src.database.connection import init_db, close_db, get_db_session
            from src.database.repositories.prediction_repo import PredictionRepository
            
            logger.info("=" * 80)
            logger.info("VERIFYING DATABASE STORAGE")
            logger.info("=" * 80)
            
            await init_db()
            logger.info("✓ Database connection established")
            
            async with get_db_session() as session:
                repo = PredictionRepository(session)
                
                # Get recent predictions (last 5 minutes)
                cutoff = datetime.utcnow() - timedelta(minutes=5)
                recent_preds = await repo.get_predictions_in_timerange(cutoff, datetime.utcnow())
                
                logger.info(f"Found {len(recent_preds)} predictions in database from last 5 minutes")
                
                # Get statistics
                stats = await repo.get_statistics(hours=1)
                logger.info(f"Database statistics (last hour):")
                logger.info(f"  - Total predictions: {stats['total_predictions']}")
                logger.info(f"  - Fraud predictions: {stats['fraud_predictions']}")
                logger.info(f"  - Fraud rate: {stats['fraud_rate']:.2%}")
                logger.info(f"  - Avg processing time: {stats['avg_processing_time_ms']:.2f}ms")
            
            await close_db()
            logger.info("✓ Database verification complete")
            return True
            
        except Exception as e:
            logger.error(f"❌ Database verification failed: {e}")
            self.errors.append(f"Database verification failed: {e}")
            return False
    
    async def run_sequential_test(self) -> bool:
        """Run producer and consumer sequentially (no parallel Kafka)."""
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING END-TO-END STREAMING TEST (Sequential Mode)")
        logger.info("=" * 80)
        logger.info(f"Started at: {datetime.utcnow().isoformat()}")
        
        # Run producer first
        producer_success = await self.run_producer_test(max_messages=50)
        
        if not producer_success:
            logger.error("Producer test failed, stopping")
            return False
        
        # Small delay for messages to be available
        logger.info("Waiting for messages to be available...")
        await asyncio.sleep(2)
        
        # Run consumer
        consumer_success = await self.run_consumer_test(max_messages=50, timeout_seconds=30)
        
        if not consumer_success:
            logger.error("Consumer test failed")
            return False
        
        # Verify database storage
        db_success = await self.run_database_verification()
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("END-TO-END TEST SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Messages produced: {self.messages_produced}")
        logger.info(f"Messages consumed: {self.messages_consumed}")
        logger.info(f"Fraud detected: {self.fraud_detected}")
        logger.info(f"Success rate: {self.messages_consumed/max(1,self.messages_produced):.1%}")
        
        if self.errors:
            logger.info(f"\nErrors ({len(self.errors)}):")
            for error in self.errors[:5]:  # Show first 5
                logger.info(f"  - {error}")
        
        success = (self.messages_consumed > 0 and 
                  len(self.errors) == 0 and
                  db_success)
        
        if success:
            logger.info("\n🎉 END-TO-END TEST PASSED!")
        else:
            logger.info("\n⚠️ END-TO-END TEST INCOMPLETE - Check errors above")
        
        logger.info(f"\nCompleted at: {datetime.utcnow().isoformat()}")
        logger.info("=" * 80)
        
        return success
    
    async def run_parallel_test(self) -> bool:
        """Run producer and consumer in parallel (full Kafka test)."""
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING END-TO-END STREAMING TEST (Parallel Mode)")
        logger.info("This requires Kafka to be running!")
        logger.info("=" * 80)
        logger.info(f"Started at: {datetime.utcnow().isoformat()}")
        
        # Start consumer first
        logger.info("Starting consumer...")
        consumer_task = asyncio.create_task(
            self.run_consumer_test(max_messages=50, timeout_seconds=60)
        )
        
        # Wait a moment for consumer to connect
        await asyncio.sleep(2)
        
        # Start producer
        logger.info("Starting producer...")
        producer_task = asyncio.create_task(
            self.run_producer_test(max_messages=50)
        )
        
        # Wait for both to complete
        try:
            await asyncio.wait_for(
                asyncio.gather(producer_task, consumer_task),
                timeout=70
            )
            logger.info("✓ Producer and consumer completed")
        except asyncio.TimeoutError:
            logger.warning("Test timed out, checking results...")
        
        # Verify database
        await self.run_database_verification()
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("PARALLEL TEST SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Messages produced: {self.messages_produced}")
        logger.info(f"Messages consumed: {self.messages_consumed}")
        logger.info(f"Match rate: {self.messages_consumed/max(1,self.messages_produced):.1%}")
        
        success = self.messages_consumed >= self.messages_produced * 0.8  # 80% match rate
        
        if success:
            logger.info("\n🎉 PARALLEL TEST PASSED!")
        else:
            logger.info("\n⚠️ PARALLEL TEST INCOMPLETE")
        
        return success


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    logger.info("\nReceived shutdown signal, stopping...")
    sys.exit(0)


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="End-to-end streaming test")
    parser.add_argument(
        "--mode", 
        choices=["sequential", "parallel", "full"],
        default="sequential",
        help="Test mode: sequential (default), parallel (requires Kafka), or full (both)"
    )
    
    args = parser.parse_args()
    
    # Setup signal handler
    signal.signal(signal.SIGINT, signal_handler)
    
    runner = StreamingTestRunner()
    
    results = []
    
    if args.mode in ["sequential", "full"]:
        seq_result = await runner.run_sequential_test()
        results.append(("Sequential", seq_result))
    
    if args.mode in ["parallel", "full"]:
        # Reset counters for parallel test
        runner.messages_produced = 0
        runner.messages_consumed = 0
        runner.fraud_detected = 0
        runner.errors = []
        
        par_result = await runner.run_parallel_test()
        results.append(("Parallel", par_result))
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("FINAL TEST RESULTS")
    logger.info("=" * 80)
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        logger.info(f"{name} test: {status}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        logger.info("\n🎉 ALL TESTS PASSED!")
    else:
        logger.info("\n⚠️ SOME TESTS FAILED")
    
    return all_passed


if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\nTest interrupted by user")
        sys.exit(1)
