"""Unit tests for fraud detection models."""

import pytest
import numpy as np
from pathlib import Path
import tempfile

from src.models.batch import (
    LogisticRegressionFraudModel,
    RandomForestFraudModel,
    XGBoostFraudModel,
    LightGBMFraudModel,
    get_model_class,
)
from src.models.base import BaseFraudModel


class TestBatchModels:
    """Test suite for batch ML models."""
    
    @pytest.fixture
    def training_data(self):
        """Create training data for model tests."""
        np.random.seed(42)
        n_samples = 1000
        n_features = 30
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.choice([0, 1], n_samples, p=[0.98, 0.02])
        
        feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        
        return X, y, feature_names
    
    def test_logistic_regression_fit(self, training_data):
        """Test LogisticRegression training."""
        X, y, feature_names = training_data
        
        model = LogisticRegressionFraudModel()
        model.fit(X, y, feature_names=feature_names)
        
        assert model.is_fitted is True
        assert model.feature_names == feature_names
    
    def test_random_forest_fit(self, training_data):
        """Test RandomForest training."""
        X, y, feature_names = training_data
        
        model = RandomForestFraudModel(params={"n_estimators": 10})
        model.fit(X, y, feature_names=feature_names)
        
        assert model.is_fitted is True
        assert model.metadata["n_trees"] == 10
    
    def test_xgboost_fit(self, training_data):
        """Test XGBoost training."""
        X, y, feature_names = training_data
        X_train, X_val = X[:800], X[800:]
        y_train, y_val = y[:800], y[800:]
        
        model = XGBoostFraudModel(params={"n_estimators": 10})
        model.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            feature_names=feature_names,
        )
        
        assert model.is_fitted is True
    
    def test_lightgbm_fit(self, training_data):
        """Test LightGBM training."""
        X, y, feature_names = training_data
        
        model = LightGBMFraudModel(params={"n_estimators": 10})
        model.fit(X, y, feature_names=feature_names)
        
        assert model.is_fitted is True
    
    def test_predict(self, training_data):
        """Test prediction output shape."""
        X, y, feature_names = training_data
        
        model = LogisticRegressionFraudModel()
        model.fit(X, y, feature_names=feature_names)
        
        predictions = model.predict(X[:10])
        
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
    
    def test_predict_proba(self, training_data):
        """Test probability prediction output."""
        X, y, feature_names = training_data
        
        model = RandomForestFraudModel(params={"n_estimators": 10})
        model.fit(X, y, feature_names=feature_names)
        
        probabilities = model.predict_proba(X[:10])
        
        assert len(probabilities) == 10
        assert all(0 <= p <= 1 for p in probabilities)
    
    def test_predict_not_fitted(self, training_data):
        """Test prediction raises error when not fitted."""
        X, _, _ = training_data
        model = LogisticRegressionFraudModel()
        
        with pytest.raises(ValueError):
            model.predict(X)
    
    def test_feature_importance(self, training_data):
        """Test feature importance extraction."""
        X, y, feature_names = training_data
        
        model = RandomForestFraudModel(params={"n_estimators": 10})
        model.fit(X, y, feature_names=feature_names)
        
        importance = model.get_feature_importance()
        
        assert importance is not None
        assert len(importance) == len(feature_names)
    
    def test_save_and_load(self, training_data):
        """Test model serialization."""
        X, y, feature_names = training_data
        
        model = LogisticRegressionFraudModel()
        model.fit(X, y, feature_names=feature_names)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save
            save_path = model.save(tmpdir)
            assert Path(save_path).exists()
            
            # Load
            loaded_model = LogisticRegressionFraudModel.load(str(save_path))
            
            assert loaded_model.is_fitted is True
            assert loaded_model.name == model.name
            
            # Compare predictions
            original_pred = model.predict_proba(X[:5])
            loaded_pred = loaded_model.predict_proba(X[:5])
            
            np.testing.assert_array_almost_equal(original_pred, loaded_pred)
    
    def test_get_model_class(self):
        """Test model factory function."""
        assert get_model_class("logistic_regression") == LogisticRegressionFraudModel
        assert get_model_class("xgboost") == XGBoostFraudModel
        
        with pytest.raises(ValueError):
            get_model_class("unknown_model")
