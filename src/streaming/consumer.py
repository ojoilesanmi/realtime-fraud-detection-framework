"""Kafka consumer for real-time fraud scoring."""

import json
import asyncio
from typing import Optional, Callable, Any, Dict
from datetime import datetime
import time

from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaConnectionError

from src.core.config import settings
from src.core.logging import get_logger
from src.core.exceptions import KafkaError

logger = get_logger(__name__)


class FraudScoringConsumer:
    """Kafka consumer that processes transactions for fraud scoring.
    
    Implements the consumer pattern for real-time fraud detection:
    1. Consumes transactions from Kafka topic
    2. Scores each transaction using the fraud model
    3. Optionally generates SHAP explanations for high-risk transactions
    4. Produces results to output topic and/or stores in database
    """
    
    def __init__(
        self,
        bootstrap_servers: Optional[str] = None,
        input_topic: Optional[str] = None,
        output_topic: Optional[str] = None,
        group_id: Optional[str] = None,
    ):
        self.bootstrap_servers = bootstrap_servers or settings.kafka_bootstrap_servers
        self.input_topic = input_topic or settings.kafka_topic_transactions
        self.output_topic = output_topic or settings.kafka_topic_predictions
        self.group_id = group_id or settings.kafka_consumer_group
        
        self.consumer: Optional[AIOKafkaConsumer] = None
        self._running = False
        self._processor: Optional[Callable] = None
        
        # Metrics
        self._messages_processed = 0
        self._processing_times: list = []
        self._fraud_detected = 0
    
    async def start(self) -> None:
        """Start the Kafka consumer."""
        self.consumer = AIOKafkaConsumer(
            self.input_topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=True,
        )
        
        try:
            await self.consumer.start()
            self._running = True
            logger.info(
                "Kafka consumer started",
                topic=self.input_topic,
                group_id=self.group_id,
            )
        except KafkaConnectionError as e:
            raise KafkaError(f"Failed to connect to Kafka: {e}")
    
    async def stop(self) -> None:
        """Stop the Kafka consumer."""
        self._running = False
        if self.consumer:
            await self.consumer.stop()
            logger.info("Kafka consumer stopped")
    
    def set_processor(self, processor: Callable[[Dict], Dict]) -> None:
        """Set the message processor function.
        
        Args:
            processor: Async function that takes a transaction dict and returns a prediction dict
        """
        self._processor = processor
    
    async def process_messages(
        self,
        max_messages: Optional[int] = None,
        callback: Optional[Callable] = None,
    ) -> None:
        """Process messages from Kafka topic.
        
        Args:
            max_messages: Maximum messages to process (None for infinite)
            callback: Optional callback after each message processed
        """
        if not self.consumer:
            raise KafkaError("Consumer not started")
        
        if not self._processor:
            raise KafkaError("No processor set. Call set_processor first.")
        
        processed = 0
        
        try:
            async for message in self.consumer:
                if not self._running:
                    break
                
                start_time = time.perf_counter()
                
                try:
                    transaction = message.value
                    result = await self._processor(transaction)
                    
                    processing_time = (time.perf_counter() - start_time) * 1000
                    self._processing_times.append(processing_time)
                    self._messages_processed += 1
                    
                    if result.get("fraud_prediction", False):
                        self._fraud_detected += 1
                    
                    if callback:
                        await callback(transaction, result)
                    
                    processed += 1
                    
                    if processed % 100 == 0:
                        logger.info(
                            "Processing progress",
                            processed=processed,
                            fraud_detected=self._fraud_detected,
                            avg_latency_ms=self.get_avg_latency(),
                        )
                    
                except Exception as e:
                    logger.error(
                        "Error processing message",
                        error=str(e),
                        offset=message.offset,
                    )
                
                if max_messages and processed >= max_messages:
                    break
                    
        except asyncio.CancelledError:
            logger.info("Consumer processing cancelled")
        finally:
            logger.info(
                "Consumer processing completed",
                total_processed=processed,
                fraud_detected=self._fraud_detected,
            )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get consumer metrics."""
        return {
            "messages_processed": self._messages_processed,
            "fraud_detected": self._fraud_detected,
            "fraud_rate": self._fraud_detected / max(1, self._messages_processed),
            "avg_latency_ms": self.get_avg_latency(),
            "p95_latency_ms": self.get_percentile_latency(95),
            "p99_latency_ms": self.get_percentile_latency(99),
        }
    
    def get_avg_latency(self) -> float:
        """Get average processing latency in ms."""
        if not self._processing_times:
            return 0.0
        return sum(self._processing_times) / len(self._processing_times)
    
    def get_percentile_latency(self, percentile: int) -> float:
        """Get percentile processing latency in ms."""
        if not self._processing_times:
            return 0.0
        sorted_times = sorted(self._processing_times)
        idx = int(len(sorted_times) * percentile / 100)
        return sorted_times[min(idx, len(sorted_times) - 1)]
