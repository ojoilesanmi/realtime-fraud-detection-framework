"""Kafka producer for replaying transactions."""

import json
import asyncio
from typing import Optional
from aiokafka import AIOKafkaProducer
import pandas as pd

from src.core.config import settings
from src.core.logging import get_logger
from src.core.exceptions import KafkaError

logger = get_logger(__name__)


class TransactionProducer:
    """Kafka producer for streaming transaction events."""
    
    def __init__(
        self,
        bootstrap_servers: Optional[str] = None,
        topic: Optional[str] = None,
    ):
        self.bootstrap_servers = bootstrap_servers or settings.kafka_bootstrap_servers
        self.topic = topic or settings.kafka_topic_transactions
        self.producer: Optional[AIOKafkaProducer] = None
        
    async def start(self) -> None:
        """Start the Kafka producer."""
        self.producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
        )
        await self.producer.start()
        logger.info("Kafka producer started", bootstrap_servers=self.bootstrap_servers)
        
    async def stop(self) -> None:
        """Stop the Kafka producer."""
        if self.producer:
            await self.producer.stop()
            logger.info("Kafka producer stopped")
    
    async def send_transaction(self, transaction: dict) -> None:
        """Send a single transaction to Kafka."""
        if not self.producer:
            raise KafkaError("Producer not started")
        
        key = transaction.get("transaction_id", None)
        await self.producer.send_and_wait(
            self.topic,
            value=transaction,
            key=key,
        )
    
    async def replay_dataset(
        self,
        df: pd.DataFrame,
        delay_ms: float = 10,
        batch_size: int = 100,
    ) -> int:
        """
        Replay transactions from a dataset in chronological order.
        
        Args:
            df: DataFrame with transaction data
            delay_ms: Delay between transactions in milliseconds
            batch_size: Number of transactions to send before logging progress
            
        Returns:
            Number of transactions sent
        """
        if not self.producer:
            await self.start()
        
        # Sort by time for chronological order
        df_sorted = df.sort_values("Time").reset_index(drop=True)
        
        logger.info("Starting dataset replay", total_transactions=len(df_sorted))
        
        sent_count = 0
        for idx, row in df_sorted.iterrows():
            transaction = {
                "transaction_id": f"txn_{idx}",
                **row.to_dict(),
            }
            
            await self.send_transaction(transaction)
            sent_count += 1
            
            if sent_count % batch_size == 0:
                logger.info("Replay progress", sent=sent_count, total=len(df_sorted))
            
            await asyncio.sleep(delay_ms / 1000)
        
        logger.info("Dataset replay completed", total_sent=sent_count)
        return sent_count


async def run_producer(csv_path: str, delay_ms: float = 10):
    """CLI entry point for running the producer."""
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    producer = TransactionProducer()
    
    try:
        await producer.start()
        await producer.replay_dataset(df, delay_ms=delay_ms)
    finally:
        await producer.stop()
