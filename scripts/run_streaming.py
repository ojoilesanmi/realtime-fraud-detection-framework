#!/usr/bin/env python3
"""Script to run Kafka streaming pipeline."""

import argparse
import asyncio
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.logging import setup_logging, get_logger
from src.core.config import settings
from src.streaming.producer import TransactionProducer
from src.streaming.consumer import FraudScoringConsumer
from src.api.dependencies import ModelService

setup_logging()
logger = get_logger(__name__)


async def run_producer(csv_path: str, delay_ms: float = 10, max_transactions: int = None):
    """Run the transaction producer to replay dataset."""
    logger.info("Starting transaction producer", csv_path=csv_path)
    
    df = pd.read_csv(csv_path)
    if max_transactions:
        df = df.head(max_transactions)
    
    producer = TransactionProducer()
    
    try:
        await producer.start()
        sent = await producer.replay_dataset(df, delay_ms=delay_ms)
        logger.info("Producer completed", transactions_sent=sent)
    finally:
        await producer.stop()


async def run_consumer(max_messages: int = None):
    """Run the fraud scoring consumer."""
    logger.info("Starting fraud scoring consumer")
    
    # Initialize model service
    model_service = ModelService.get_instance()
    model_service.initialize()
    
    consumer = FraudScoringConsumer()
    
    async def process_transaction(transaction: dict) -> dict:
        """Process a single transaction."""
        features = {
            "amount": transaction.get("Amount", 0),
            "time": transaction.get("Time", 0),
            **{f"v{i}": transaction.get(f"V{i}", 0) for i in range(1, 29)}
        }
        return model_service.predict(features)
    
    consumer.set_processor(process_transaction)
    
    async def on_prediction(transaction, result):
        """Callback after each prediction."""
        if result["fraud_prediction"]:
            logger.warning(
                "Fraud detected",
                transaction_id=transaction.get("transaction_id"),
                probability=result["fraud_probability"],
            )
    
    try:
        await consumer.start()
        await consumer.process_messages(
            max_messages=max_messages,
            callback=on_prediction,
        )
        
        # Print final metrics
        metrics = consumer.get_metrics()
        logger.info("Consumer metrics", **metrics)
        
    finally:
        await consumer.stop()


async def run_full_pipeline(csv_path: str, delay_ms: float = 10, max_transactions: int = 1000):
    """Run both producer and consumer together."""
    logger.info("Starting full streaming pipeline")
    
    # Start consumer first
    consumer_task = asyncio.create_task(run_consumer(max_messages=max_transactions))
    
    # Give consumer time to start
    await asyncio.sleep(2)
    
    # Start producer
    producer_task = asyncio.create_task(
        run_producer(csv_path, delay_ms=delay_ms, max_transactions=max_transactions)
    )
    
    # Wait for both to complete
    await asyncio.gather(producer_task, consumer_task)
    
    logger.info("Full pipeline completed")


def main():
    parser = argparse.ArgumentParser(description="Run Kafka streaming pipeline")
    parser.add_argument(
        "--mode", type=str, choices=["producer", "consumer", "full"],
        default="full", help="Which component to run"
    )
    parser.add_argument(
        "--csv-path", type=str, default="./data/raw/creditcard.csv",
        help="Path to dataset CSV"
    )
    parser.add_argument(
        "--delay-ms", type=float, default=10,
        help="Delay between messages in milliseconds"
    )
    parser.add_argument(
        "--max-transactions", type=int, default=None,
        help="Maximum transactions to process"
    )
    
    args = parser.parse_args()
    
    if args.mode == "producer":
        asyncio.run(run_producer(args.csv_path, args.delay_ms, args.max_transactions))
    elif args.mode == "consumer":
        asyncio.run(run_consumer(args.max_transactions))
    else:
        asyncio.run(run_full_pipeline(args.csv_path, args.delay_ms, args.max_transactions or 1000))


if __name__ == "__main__":
    main()
