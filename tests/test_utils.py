import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.utils import (
    plot_feature_importance,
    evaluate_model_performance,
    save_model_artifacts,
    load_model_artifacts,
    create_sample_data,
    plot_correlation_heatmap
)
import joblib
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

class TestUtils:
    
    @pytest.fixture
    def sample_model(self):
        """Create a sample model for testing"""
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        model.fit(X, y)
        return model
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing"""
        return pd.DataFrame({
            'age': np.random.randint(30, 80, 50),
            'sex': np.random.randint(0, 2, 50),
            'chol': np.random.randint(150, 300, 50),
            'target': np.random.randint(0, 2, 50)
        })
    
    def test_plot_feature_importance_with_importance(self, sample_model):
        """Test feature importance plotting with valid model"""
        feature_names = ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']
        
        # This should work without errors
        result = plot_feature_importance(sample_model, feature_names, top_n=3)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert 'feature' in result.columns
        assert 'importance' in result.columns
    
    def test_plot_feature_importance_no_importance(self):
        """Test feature importance with model that doesn't have importance"""
        mock_model = MagicMock()
        mock_model.feature_importances_ = None  # No feature importance
        
        feature_names = ['feature1', 'feature2']
        result = plot_feature_importance(mock_model, feature_names)
        
        assert result is None
    
    def test_evaluate_model_performance_basic(self):
        """Test basic model evaluation"""
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 0])  # Perfect prediction
        y_pred_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
        
        metrics = evaluate_model_performance(y_true, y_pred, y_pred_proba, "Test Model")
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1'] == 1.0
        assert metrics['roc_auc'] == 1.0
    
    def test_evaluate_model_performance_no_proba(self):
        """Test evaluation without probability predictions"""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        
        metrics = evaluate_model_performance(y_true, y_pred, None, "Test Model")
        
        assert metrics['accuracy'] == 1.0
        assert metrics['roc_auc'] is None
    
    def test_evaluate_model_performance_imperfect(self):
        """Test evaluation with imperfect predictions"""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 0, 0, 1])  # One false negative
        
        metrics = evaluate_model_performance(y_true, y_pred, None, "Test Model")
        
        assert metrics['accuracy'] == 0.75
        assert metrics['recall'] == 0.5  # Only 1 out of 2 positives correctly identified
    
    def test_save_model_artifacts(self, sample_model, tmp_path):
        """Test saving model artifacts"""
        scaler = StandardScaler()
        scaler.fit(np.random.randn(10, 3))
        
        feature_names = ['age', 'sex', 'chol']
        metrics = {'accuracy': 0.85, 'precision': 0.8}
        
        # Change to temporary directory
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        
        try:
            save_model_artifacts(sample_model, scaler, feature_names, "test_model", metrics)
            
            # Check files were created
            assert os.path.exists('models/test_model.pkl')
            assert os.path.exists('models/scaler_test_model.pkl')
            assert os.path.exists('models/feature_names_test_model.json')
            assert os.path.exists('models/metrics_test_model.json')
            
            # Test that files can be loaded
            loaded_model = joblib.load('models/test_model.pkl')
            assert hasattr(loaded_model, 'predict')
            
            with open('models/feature_names_test_model.json', 'r') as f:
                loaded_features = json.load(f)
            assert loaded_features == feature_names
            
            with open('models/metrics_test_model.json', 'r') as f:
                loaded_metrics = json.load(f)
            assert loaded_metrics == metrics
            
        finally:
            os.chdir(original_cwd)
    
    def test_load_model_artifacts(self, tmp_path):
        """Test loading model artifacts"""
        # Create test artifacts
        os.makedirs(tmp_path / 'models', exist_ok=True)
        
        # Create a simple model
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        X = np.random.randn(10, 2)
        y = np.random.randint(0, 2, 10)
        model.fit(X, y)
        
        joblib.dump(model, tmp_path / 'models' / 'test_model.pkl')
        joblib.dump(StandardScaler(), tmp_path / 'models' / 'scaler_test_model.pkl')
        
        feature_names = ['feature1', 'feature2']
        with open(tmp_path / 'models' / 'feature_names_test_model.json', 'w') as f:
            json.dump(feature_names, f)
        
        metrics = {'accuracy': 0.9}
        with open(tmp_path / 'models' / 'metrics_test_model.json', 'w') as f:
            json.dump(metrics, f)
        
        # Test loading
        with patch('src.utils.joblib.load') as mock_load:
            def side_effect(path):
                if 'test_model.pkl' in path:
                    return model
                elif 'scaler_test_model.pkl' in path:
                    return StandardScaler()
            mock_load.side_effect = side_effect
            
            with patch('builtins.open') as mock_open:
                mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(feature_names)
                
                loaded_model, loaded_scaler, loaded_features, loaded_metrics = load_model_artifacts("test_model")
                
                assert loaded_model is not None
                assert loaded_scaler is not None
                assert loaded_features == feature_names
                assert loaded_metrics == metrics
    
    def test_load_model_artifacts_not_found(self):
        """Test loading non-existent artifacts"""
        model, scaler, features, metrics = load_model_artifacts("non_existent_model")
        
        assert model is None
        assert scaler is None
        assert features is None
        assert metrics is None
    
    def test_create_sample_data(self):
        """Test sample data creation"""
        sample_df = create_sample_data()
        
        assert isinstance(sample_df, pd.DataFrame)
        assert len(sample_df) == 5  # 5 sample records
        expected_columns = [
            'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
            'cholesterol', 'fasting_blood_sugar', 'resting_ecg', 
            'max_heart_rate', 'exercise_induced_angina', 'st_depression', 
            'st_slope', 'num_major_vessels', 'thalassemia'
        ]
        assert all(col in sample_df.columns for col in expected_columns)
    
    def test_plot_correlation_heatmap(self, sample_data):
        """Test correlation heatmap plotting"""
        # This should work without errors
        corr_matrix = plot_correlation_heatmap(sample_data, figsize=(8, 6))
        
        assert isinstance(corr_matrix, pd.DataFrame)
        assert corr_matrix.shape == (len(sample_data.columns), len(sample_data.columns))
        assert all(-1 <= val <= 1 for val in corr_matrix.values.flatten())
    
    def test_plot_correlation_heatmap_small_data(self):
        """Test correlation with very small dataset"""
        small_data = pd.DataFrame({
            'age': [50, 60],
            'chol': [200, 240],
            'target': [0, 1]
        })
        
        # Should handle small data gracefully
        corr_matrix = plot_correlation_heatmap(small_data)
        assert corr_matrix is not None
    
    def test_edge_case_handling(self):
        """Test edge case handling in utility functions"""
        # Test with empty data
        empty_data = pd.DataFrame()
        corr_matrix = plot_correlation_heatmap(empty_data)
        assert corr_matrix is not None
        
        # Test with single column data
        single_col_data = pd.DataFrame({'age': [50, 60, 70]})
        corr_matrix = plot_correlation_heatmap(single_col_data)
        assert corr_matrix is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
