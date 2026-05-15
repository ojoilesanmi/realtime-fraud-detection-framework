"""Unit tests for data preprocessing."""

import pytest
import numpy as np
import pandas as pd

from src.data.preprocessor import CreditCardPreprocessor, PreprocessorConfig
from src.core.exceptions import FeatureEngineeringError


class TestCreditCardPreprocessor:
    """Test suite for CreditCardPreprocessor."""
    
    def test_init_default_config(self):
        """Test preprocessor initialization with default config."""
        preprocessor = CreditCardPreprocessor()
        assert preprocessor.config is not None
        assert preprocessor.config.scale_amount is True
        assert preprocessor.config.use_robust_scaler is True
    
    def test_init_custom_config(self):
        """Test preprocessor initialization with custom config."""
        config = PreprocessorConfig(
            scale_amount=False,
            use_robust_scaler=False,
        )
        preprocessor = CreditCardPreprocessor(config=config)
        assert preprocessor.config.scale_amount is False
        assert preprocessor.config.use_robust_scaler is False
    
    def test_fit_success(self, sample_dataframe):
        """Test successful fit operation."""
        preprocessor = CreditCardPreprocessor()
        result = preprocessor.fit(sample_dataframe)
        
        assert result is preprocessor
        assert preprocessor._fitted is True
        assert preprocessor._feature_stats is not None
    
    def test_fit_missing_columns(self):
        """Test fit with missing columns raises error."""
        df = pd.DataFrame({"V1": [1, 2, 3]})
        preprocessor = CreditCardPreprocessor()
        
        with pytest.raises(FeatureEngineeringError):
            preprocessor.fit(df)
    
    def test_transform_not_fitted(self, sample_dataframe):
        """Test transform raises error when not fitted."""
        preprocessor = CreditCardPreprocessor()
        
        with pytest.raises(FeatureEngineeringError):
            preprocessor.transform(sample_dataframe)
    
    def test_transform_success(self, sample_dataframe):
        """Test successful transform operation."""
        preprocessor = CreditCardPreprocessor()
        preprocessor.fit(sample_dataframe)
        
        result = preprocessor.transform(sample_dataframe)
        
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == len(sample_dataframe)
        assert result.shape[1] == 30  # 28 V features + Amount + Time
    
    def test_fit_transform(self, sample_dataframe):
        """Test fit_transform operation."""
        preprocessor = CreditCardPreprocessor()
        result = preprocessor.fit_transform(sample_dataframe)
        
        assert preprocessor._fitted is True
        assert isinstance(result, np.ndarray)
    
    def test_get_feature_names(self):
        """Test getting feature names."""
        preprocessor = CreditCardPreprocessor()
        names = preprocessor.get_feature_names()
        
        assert len(names) == 30
        assert "V1" in names
        assert "V28" in names
        assert "Amount" in names
        assert "Time" in names
    
    def test_handle_missing_values(self, sample_dataframe):
        """Test handling of missing values."""
        df_with_na = sample_dataframe.copy()
        df_with_na.loc[0, "V1"] = np.nan
        df_with_na.loc[1, "Amount"] = np.nan
        
        preprocessor = CreditCardPreprocessor()
        preprocessor.fit(sample_dataframe)  # Fit on clean data
        
        result = preprocessor.transform(df_with_na)
        
        # Should not contain NaN
        assert not np.isnan(result).any()
    
    def test_scaling_applied(self, sample_dataframe):
        """Test that scaling is applied to Amount and Time."""
        preprocessor = CreditCardPreprocessor()
        preprocessor.fit(sample_dataframe)
        result = preprocessor.transform(sample_dataframe)
        
        # Amount is at index -2, Time at -1
        amount_idx = preprocessor.ALL_FEATURES.index("Amount")
        time_idx = preprocessor.ALL_FEATURES.index("Time")
        
        # Check that values are scaled (mean closer to 0)
        assert abs(result[:, amount_idx].mean()) < sample_dataframe["Amount"].mean()
    
    def test_no_scaling_when_disabled(self, sample_dataframe):
        """Test that scaling is not applied when disabled."""
        config = PreprocessorConfig(scale_amount=False, scale_time=False)
        preprocessor = CreditCardPreprocessor(config=config)
        preprocessor.fit(sample_dataframe)
        result = preprocessor.transform(sample_dataframe)
        
        amount_idx = preprocessor.ALL_FEATURES.index("Amount")
        
        # Values should be unchanged
        np.testing.assert_array_almost_equal(
            result[:, amount_idx],
            sample_dataframe["Amount"].values
        )
