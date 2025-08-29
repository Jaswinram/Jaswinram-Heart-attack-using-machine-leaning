import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.predict import load_models, get_user_input, predict_heart_attack, display_results
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

class TestPredict:
    
    @pytest.fixture
    def mock_models(self):
        """Create mock model objects for testing"""
        # Create a mock model
        mock_model = MagicMock(spec=RandomForestClassifier)
        mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])  # 70% probability of heart disease
        mock_model.predict.return_value = np.array([1])  # Predict heart disease
        
        # Create a mock scaler
        mock_scaler = MagicMock(spec=StandardScaler)
        mock_scaler.transform.return_value = np.array([[0.5, 0.5, 0.5, 0.5, 0.5]])
        
        feature_names = ['age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
                        'cholesterol', 'fasting_blood_sugar', 'resting_ecg', 
                        'max_heart_rate', 'exercise_induced_angina', 'st_depression', 
                        'st_slope', 'num_major_vessels', 'thalassemia']
        
        return mock_model, mock_scaler, feature_names
    
    def test_load_models_success(self, tmp_path, mock_models):
        """Test successful loading of models"""
        mock_model, mock_scaler, feature_names = mock_models
        
        # Create temporary model files
        os.makedirs(tmp_path / 'models', exist_ok=True)
        joblib.dump(mock_model, tmp_path / 'models' / 'best_model_test.pkl')
        joblib.dump(mock_scaler, tmp_path / 'models' / 'scaler.pkl')
        joblib.dump(feature_names, tmp_path / 'models' / 'feature_names.pkl')
        
        with patch('src.predict.os.listdir') as mock_listdir:
            mock_listdir.return_value = ['best_model_test.pkl']
            
            with patch('src.predict.joblib.load') as mock_load:
                def side_effect(path):
                    if 'best_model' in path:
                        return mock_model
                    elif 'scaler' in path:
                        return mock_scaler
                    elif 'feature_names' in path:
                        return feature_names
                mock_load.side_effect = side_effect
                
                model, scaler, features = load_models()
                
                assert model is not None
                assert scaler is not None
                assert features is not None
                assert len(features) == 13
    
    def test_load_models_no_files(self):
        """Test loading when no model files exist"""
        with patch('src.predict.os.listdir') as mock_listdir:
            mock_listdir.return_value = []  # No model files
            
            model, scaler, features = load_models()
            
            assert model is None
            assert scaler is None
            assert features is None
    
    @patch('builtins.input')
    def test_get_user_input_valid(self, mock_input):
        """Test getting valid user input"""
        # Mock input sequence for all required fields
        input_sequence = [
            '50',  # age
            '1',   # sex (male)
            '0',   # chest pain type (typical angina)
            '120', # resting blood pressure
            '200', # cholesterol
            '0',   # fasting blood sugar (no)
            '0',   # resting ecg (normal)
            '150', # max heart rate
            '0',   # exercise induced angina (no)
            '1.0', # st depression
            '0',   # st slope (upsloping)
            '0',   # num major vessels
            '1'    # thalassemia (normal)
        ]
        
        mock_input.side_effect = input_sequence
        
        feature_names = ['age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
                        'cholesterol', 'fasting_blood_sugar', 'resting_ecg', 
                        'max_heart_rate', 'exercise_induced_angina', 'st_depression', 
                        'st_slope', 'num_major_vessels', 'thalassemia']
        
        patient_data = get_user_input(feature_names)
        
        assert isinstance(patient_data, dict)
        assert len(patient_data) == len(feature_names)
        assert patient_data['age'] == 50.0
        assert patient_data['sex'] == 1
        assert patient_data['chest_pain_type'] == 0
    
    @patch('builtins.input')
    def test_get_user_input_invalid_retry(self, mock_input):
        """Test user input with invalid values that require retry"""
        # Mock input sequence with invalid then valid values
        input_sequence = [
            'invalid', '50',  # age (invalid then valid)
            '1',              # sex
            '0',              # chest pain type
            '120',            # resting blood pressure
            '200',            # cholesterol
            '0',              # fasting blood sugar
            '0',              # resting ecg
            '150',            # max heart rate
            '0',              # exercise induced angina
            '1.0',            # st depression
            '0',              # st slope
            '0',              # num major vessels
            '1'               # thalassemia
        ]
        
        mock_input.side_effect = input_sequence
        
        feature_names = ['age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
                        'cholesterol', 'fasting_blood_sugar', 'resting_ecg', 
                        'max_heart_rate', 'exercise_induced_angina', 'st_depression', 
                        'st_slope', 'num_major_vessels', 'thalassemia']
        
        patient_data = get_user_input(feature_names)
        
        # Should eventually get valid data
        assert patient_data['age'] == 50.0
    
    def test_predict_heart_attack(self, mock_models):
        """Test heart attack prediction"""
        mock_model, mock_scaler, feature_names = mock_models
        
        patient_data = {
            'age': 50.0,
            'sex': 1,
            'chest_pain_type': 0,
            'resting_blood_pressure': 120.0,
            'cholesterol': 200.0,
            'fasting_blood_sugar': 0,
            'resting_ecg': 0,
            'max_heart_rate': 150.0,
            'exercise_induced_angina': 0,
            'st_depression': 1.0,
            'st_slope': 0,
            'num_major_vessels': 0,
            'thalassemia': 1
        }
        
        prediction, probability = predict_heart_attack(mock_model, mock_scaler, feature_names, patient_data)
        
        assert prediction == 1  # Should predict heart disease
        assert probability == 0.7  # Should match mock probability
        mock_model.predict_proba.assert_called_once()
        mock_scaler.transform.assert_called_once()
    
    def test_predict_heart_attack_missing_features(self, mock_models):
        """Test prediction with missing features"""
        mock_model, mock_scaler, feature_names = mock_models
        
        patient_data = {
            'age': 50.0,
            'sex': 1,
            # Missing some features intentionally
        }
        
        prediction, probability = predict_heart_attack(mock_model, mock_scaler, feature_names, patient_data)
        
        # Should handle missing features gracefully
        assert prediction is not None
        assert 0 <= probability <= 1
    
    @patch('builtins.print')
    def test_display_results_high_risk(self, mock_print):
        """Test displaying high risk results"""
        patient_data = {
            'age': 50.0,
            'sex': 1,
            'chest_pain_type': 0,
            'resting_blood_pressure': 120.0
        }
        
        display_results(1, 0.85, patient_data)  # High risk prediction
        
        # Should print high risk message
        assert any('HIGH RISK' in str(call) for call in mock_print.call_args_list)
        assert any('consult a cardiologist' in str(call).lower() for call in mock_print.call_args_list)
    
    @patch('builtins.print')
    def test_display_results_low_risk(self, mock_print):
        """Test displaying low risk results"""
        patient_data = {
            'age': 50.0,
            'sex': 1,
            'chest_pain_type': 0,
            'resting_blood_pressure': 120.0
        }
        
        display_results(0, 0.15, patient_data)  # Low risk prediction
        
        # Should print low risk message
        assert any('LOW RISK' in str(call) for call in mock_print.call_args_list)
        assert any('healthy lifestyle' in str(call).lower() for call in mock_print.call_args_list)
    
    def test_prediction_edge_cases(self, mock_models):
        """Test edge cases in prediction"""
        mock_model, mock_scaler, feature_names = mock_models
        
        # Test with extreme values
        patient_data = {
            'age': 20.0,  # Very young
            'sex': 0,     # Female
            'chest_pain_type': 3,  # Asymptomatic
            'resting_blood_pressure': 180.0,  # Very high
            'cholesterol': 300.0,  # Very high
            'fasting_blood_sugar': 1,  # High
            'resting_ecg': 2,  # Abnormal
            'max_heart_rate': 220.0,  # Very high
            'exercise_induced_angina': 1,  # Yes
            'st_depression': 4.0,  # Very high
            'st_slope': 2,  # Downsloping
            'num_major_vessels': 3,  # Maximum
            'thalassemia': 2  # Reversible defect
        }
        
        prediction, probability = predict_heart_attack(mock_model, mock_scaler, feature_names, patient_data)
        
        # Should handle extreme values without crashing
        assert prediction is not None
        assert 0 <= probability <= 1

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
