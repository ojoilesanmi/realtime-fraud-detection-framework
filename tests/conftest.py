"""Pytest fixtures for testing."""

import pytest
import numpy as np
import pandas as pd
from typing import Generator, AsyncGenerator
import asyncio

from httpx import AsyncClient, ASGITransport

from src.api.main import app


@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_transaction() -> dict:
    """Create a sample transaction for testing."""
    return {
        "transaction_id": "test_txn_001",
        "amount": 149.62,
        "time": 0.0,
        "v1": -1.359807,
        "v2": -0.072781,
        "v3": 2.536347,
        "v4": 1.378155,
        "v5": -0.338321,
        "v6": 0.462388,
        "v7": 0.239599,
        "v8": 0.098698,
        "v9": 0.363787,
        "v10": 0.090794,
        "v11": -0.551600,
        "v12": -0.617801,
        "v13": -0.991390,
        "v14": -0.311169,
        "v15": 1.468177,
        "v16": -0.470401,
        "v17": 0.207971,
        "v18": 0.025791,
        "v19": 0.403993,
        "v20": 0.251412,
        "v21": -0.018307,
        "v22": 0.277838,
        "v23": -0.110474,
        "v24": 0.066928,
        "v25": 0.128539,
        "v26": -0.189115,
        "v27": 0.133558,
        "v28": -0.021053,
    }


@pytest.fixture
def sample_features() -> np.ndarray:
    """Create sample feature array for model testing."""
    return np.random.randn(1, 30)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Create sample DataFrame for data processing tests."""
    n_samples = 100
    data = {
        "Time": np.random.rand(n_samples) * 172800,
        "Amount": np.random.exponential(100, n_samples),
        "Class": np.random.choice([0, 1], n_samples, p=[0.99, 0.01]),
    }
    for i in range(1, 29):
        data[f"V{i}"] = np.random.randn(n_samples)
    
    return pd.DataFrame(data)


@pytest.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Create async HTTP client for API testing."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
