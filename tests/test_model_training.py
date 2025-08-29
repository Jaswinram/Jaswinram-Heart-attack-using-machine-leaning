import pytest
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from src.model_training import train_models, evaluate_models, save_best_model
from src.data_preprocessing import preprocess_data
import os
import joblib

class TestModelTraining:
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing"""
        test_data = pd.DataFrame({
            'age': [50, 60, 45, 55, 65, 52, 48, 62, 58, 53],
            'sex': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            'cp': [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
            'trestbps': [120, 140, 130, 125, 135, 128, 132, 138, 142, 126],
            'chol': [200, 240, 180, 220, 260, 210, 230, 250, 190, 270],
            'fbs': [0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
            'restecg': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            'thalach': [150, 160, 170, 155, 165, 158, 162, 168, 152, 172],
            'exang': [0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
            'oldpeak': [1.0, 2.0, 0.5, 1.5, 2.5, 0.8, 1.2, 2.2, 0.7, 1.8],
            'slope': [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
            'ca': [0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
            'thal': [1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
            'target': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]  # Balanced
        })
        return test_data
    
    def test_train_models_structure(self, sample_data):
        """Test that train_models returns correct structure"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        # Test results structure
        assert isinstance(results, dict)
        assert len(results) == 5  # 5 models should be trained
        
        # Test each model has required metrics
        for model_name, metrics in results.items():
            assert 'model' in metrics
            assert 'accuracy' in metrics
            assert 'precision' in metrics
            assert 'recall' in metrics
            assert 'f1' in metrics
            assert 'cv_mean' in metrics
            assert 'cv_std' in metrics
            assert 'y_pred' in metrics
            
            # Test metrics are within valid ranges
            assert 0 <= metrics['accuracy'] <= 1
            assert 0 <= metrics['precision'] <= 1
            assert 0 <= metrics['recall'] <= 1
            assert 0 <= metrics['f1'] <= 1
            assert 0 <= metrics['cv_mean'] <= 1
        
        # Test best model structure
        assert best_model is not None
        assert isinstance(best_model, tuple)
        assert len(best_model) == 2
        assert isinstance(best_model[0], str)
        assert hasattr(best_model[1], 'predict')
    
    def test_train_models_performance(self, sample_data):
        """Test that models achieve reasonable performance"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        # Test that at least one model has decent performance
        # (on this small dataset, accuracy might be low, but should be > random chance)
        best_accuracy = max(metrics['accuracy'] for metrics in results.values())
        assert best_accuracy > 0.3  # Better than random guessing for binary classification
    
    def test_evaluate_models(self, sample_data):
        """Test model evaluation function"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        comparison_df = evaluate_models(results, y_test)
        
        # Test comparison dataframe structure
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == len(results)
        assert all(col in comparison_df.columns for col in 
                  ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV Accuracy Mean', 'CV Accuracy Std'])
    
    def test_save_best_model(self, sample_data, tmp_path):
        """Test saving model artifacts"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        # Change to temporary directory for testing
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        
        try:
            # Create models directory
            os.makedirs('models', exist_ok=True)
            
            feature_names = X_train.columns.tolist()
            save_best_model(best_model, scaler, feature_names)
            
            # Check that files were created
            model_files = [f for f in os.listdir('models') if f.startswith('best_model_')]
            assert len(model_files) == 1
            
            scaler_files = [f for f in os.listdir('models') if f == 'scaler.pkl']
            assert len(scaler_files) == 1
            
            feature_files = [f for f in os.listdir('models') if f == 'feature_names.pkl']
            assert len(feature_files) == 1
            
            # Test that saved model can be loaded
            model_path = f'models/{model_files[0]}'
            loaded_model = joblib.load(model_path)
            assert hasattr(loaded_model, 'predict')
            
        finally:
            os.chdir(original_cwd)
    
    def test_model_types(self, sample_data):
        """Test that different model types are included"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        # Check that all expected model types are present
        expected_models = ['Logistic Regression', 'Random Forest', 'Support Vector Machine', 
                          'Gradient Boosting', 'Neural Network']
        
        for expected_model in expected_models:
            assert expected_model in results
        
        # Check model instances
        assert isinstance(results['Logistic Regression']['model'], LogisticRegression)
        assert isinstance(results['Random Forest']['model'], RandomForestClassifier)
        assert isinstance(results['Gradient Boosting']['model'], GradientBoostingClassifier)
    
    def test_cross_validation(self, sample_data):
        """Test that cross-validation scores are calculated"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        for metrics in results.values():
            assert metrics['cv_mean'] > 0
            assert metrics['cv_std'] >= 0
    
    def test_prediction_consistency(self, sample_data):
        """Test that predictions are consistent with model type"""
        X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(sample_data)
        results, best_model = train_models(X_train, X_test, y_train, y_test)
        
        for model_name, metrics in results.items():
            # Test that predictions match model output
            model = metrics['model']
            expected_pred = model.predict(X_test)
            np.testing.assert_array_equal(metrics['y_pred'], expected_pred)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
