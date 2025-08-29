import pytest
import pandas as pd
import numpy as np
from src.data_preprocessing import load_data, preprocess_data, get_feature_names
import os

class TestDataPreprocessing:
    
    def test_load_data_success(self):
        """Test loading data from existing file"""
        # Create a temporary test file
        test_data = pd.DataFrame({
            'age': [50, 60],
            'sex': [1, 0],
            'cp': [0, 1],
            'trestbps': [120, 140],
            'chol': [200, 240],
            'fbs': [0, 1],
            'restecg': [0, 1],
            'thalach': [150, 160],
            'exang': [0, 1],
            'oldpeak': [1.0, 2.0],
            'slope': [0, 1],
            'ca': [0, 1],
            'thal': [1, 2],
            'target': [0, 1]
        })
        test_data.to_csv('test_heart.csv', index=False)
        
        df = load_data('test_heart.csv')
        assert df is not None
        assert df.shape == (2, 14)
        
        # Clean up
        os.remove('test_heart.csv')
    
    def test_load_data_file_not_found(self):
        """Test loading data from non-existent file"""
        df = load_data('non_existent_file.csv')
        assert df is None
    
    def test_preprocess_data_structure(self):
        """Test data preprocessing returns correct structure"""
        # Create test data
        test_data = pd.DataFrame({
            'age': [50, 60, 45],
            'sex': [1, 0, 1],
            'cp': [0, 1, 2],
            'trestbps': [120, 140, 130],
            'chol': [200, 240, 180],
            'fbs': [0, 1, 0],
            'restecg': [0, 1, 0],
            'thalach': [150, 160, 170],
            'exang': [0, 1, 0],
            'oldpeak': [1.0, 2.0, 0.5],
            'slope': [0, 1, 2],
            'ca': [0, 1, 0],
            'thal': [1, 2, 3],
            'target': [0, 1, 2]  # Multiple target values to test conversion
        })
        
        X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(test_data)
        
        # Test shapes
        assert X_train.shape[0] + X_test.shape[0] == len(test_data)
        assert y_train.shape[0] == X_train.shape[0]
        assert y_test.shape[0] == X_test.shape[0]
        
        # Test target conversion (should be binary)
        assert set(y_train.unique()).issubset({0, 1})
        assert set(y_test.unique()).issubset({0, 1})
    
    def test_preprocess_data_feature_engineering(self):
        """Test feature engineering and scaling"""
        test_data = pd.DataFrame({
            'age': [50, 60],
            'sex': [1, 0],
            'cp': [0, 1],
            'trestbps': [120, 140],
            'chol': [200, 240],
            'fbs': [0, 1],
            'restecg': [0, 1],
            'thalach': [150, 160],
            'exang': [0, 1],
            'oldpeak': [1.0, 2.0],
            'slope': [0, 1],
            'ca': [0, 1],
            'thal': [1, 2],
            'target': [0, 1]
        })
        
        X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(test_data)
        
        # Test column renaming
        assert 'chest_pain_type' in X_train.columns
        assert 'resting_blood_pressure' in X_train.columns
        
        # Test numerical scaling
        numerical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'st_depression']
        for col in numerical_cols:
            if col in X_train.columns:
                # Scaled values should have mean ~0 and std ~1
                assert abs(X_train[col].mean()) < 1.0
                assert abs(X_train[col].std() - 1.0) < 0.5
    
    def test_preprocess_data_with_missing_values(self):
        """Test handling of missing values"""
        test_data = pd.DataFrame({
            'age': [50, 60, None],
            'sex': [1, 0, 1],
            'cp': [0, 1, 2],
            'trestbps': [120, 140, 130],
            'chol': [200, 240, 180],
            'fbs': [0, 1, 0],
            'restecg': [0, 1, 0],
            'thalach': [150, 160, 170],
            'exang': [0, 1, 0],
            'oldpeak': [1.0, 2.0, 0.5],
            'slope': [0, 1, 2],
            'ca': [0, 1, 0],
            'thal': [1, 2, 3],
            'target': [0, 1, 1]
        })
        
        # This should handle missing values gracefully
        X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(test_data)
        assert X_train is not None
    
    def test_get_feature_names(self):
        """Test feature names retrieval"""
        feature_names = get_feature_names()
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert all(isinstance(name, str) for name in feature_names)
    
    def test_data_split_stratification(self):
        """Test that data split maintains class distribution"""
        # Create imbalanced test data
        test_data = pd.DataFrame({
            'age': [50, 60, 45, 55, 65] * 4,
            'sex': [1, 0, 1, 0, 1] * 4,
            'cp': [0, 1, 2, 0, 1] * 4,
            'trestbps': [120, 140, 130, 125, 135] * 4,
            'chol': [200, 240, 180, 220, 260] * 4,
            'fbs': [0, 1, 0, 0, 1] * 4,
            'restecg': [0, 1, 0, 1, 0] * 4,
            'thalach': [150, 160, 170, 155, 165] * 4,
            'exang': [0, 1, 0, 0, 1] * 4,
            'oldpeak': [1.0, 2.0, 0.5, 1.5, 2.5] * 4,
            'slope': [0, 1, 2, 0, 1] * 4,
            'ca': [0, 1, 0, 0, 1] * 4,
            'thal': [1, 2, 3, 1, 2] * 4,
            'target': [0] * 10 + [1] * 10  # Balanced 10 each
        })
        
        X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(test_data)
        
        # Check stratification (should maintain similar class ratios)
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        assert abs(train_ratio - test_ratio) < 0.2  # Should be similar

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
