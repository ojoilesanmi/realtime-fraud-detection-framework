"""Integration tests for API endpoints."""

import pytest
from httpx import AsyncClient

from src.api.main import app


@pytest.mark.asyncio
class TestHealthEndpoints:
    """Test health check endpoints."""
    
    async def test_health_check(self, async_client: AsyncClient):
        """Test basic health check endpoint."""
        response = await async_client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data
    
    async def test_readiness_check(self, async_client: AsyncClient):
        """Test readiness check endpoint."""
        response = await async_client.get("/ready")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "checks" in data
    
    async def test_info_endpoint(self, async_client: AsyncClient):
        """Test info endpoint."""
        response = await async_client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "app_name" in data
        assert "version" in data


@pytest.mark.asyncio
class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    async def test_predict_single(self, async_client: AsyncClient, sample_transaction: dict):
        """Test single transaction prediction."""
        response = await async_client.post(
            "/api/v1/predict",
            json=sample_transaction,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "prediction_id" in data
        assert "transaction_id" in data
        assert data["transaction_id"] == sample_transaction["transaction_id"]
        assert "fraud_probability" in data
        assert 0 <= data["fraud_probability"] <= 1
        assert "fraud_prediction" in data
        assert isinstance(data["fraud_prediction"], bool)
        assert "risk_level" in data
        assert "processing_time_ms" in data
    
    async def test_predict_batch(self, async_client: AsyncClient, sample_transaction: dict):
        """Test batch prediction endpoint."""
        batch = {
            "transactions": [
                sample_transaction,
                {**sample_transaction, "transaction_id": "test_txn_002"},
            ]
        }
        
        response = await async_client.post(
            "/api/v1/predict/batch",
            json=batch,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "predictions" in data
        assert len(data["predictions"]) == 2
        assert "total_processed" in data
        assert data["total_processed"] == 2
        assert "total_time_ms" in data
    
    async def test_predict_invalid_amount(self, async_client: AsyncClient, sample_transaction: dict):
        """Test prediction with invalid amount."""
        invalid_transaction = {**sample_transaction, "amount": -100}
        
        response = await async_client.post(
            "/api/v1/predict",
            json=invalid_transaction,
        )
        
        assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
class TestExplanationEndpoints:
    """Test SHAP explanation endpoints."""
    
    async def test_explain_prediction(self, async_client: AsyncClient, sample_transaction: dict):
        """Test explanation generation endpoint."""
        request = {
            "transaction": sample_transaction,
            "include_full_shap": True,
            "top_n_features": 5,
        }
        
        response = await async_client.post(
            "/api/v1/explain",
            json=request,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "explanation_id" in data
        assert "transaction_id" in data
        assert "fraud_probability" in data
        assert "base_value" in data
        assert "top_features" in data
        assert len(data["top_features"]) <= 5
        assert "explanation_time_ms" in data
    
    async def test_explain_without_full_shap(self, async_client: AsyncClient, sample_transaction: dict):
        """Test explanation without full SHAP values."""
        request = {
            "transaction": sample_transaction,
            "include_full_shap": False,
            "top_n_features": 3,
        }
        
        response = await async_client.post(
            "/api/v1/explain",
            json=request,
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # full_shap_values should be empty
        assert data["full_shap_values"] == {}
