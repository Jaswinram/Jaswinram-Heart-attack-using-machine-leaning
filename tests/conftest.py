import pytest
import pandas as pd
import numpy as np
import os
import sys

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

@pytest.fixture(scope="session")
def sample_heart_data():
    """Create a sample heart disease dataset for testing"""
    data = {
        'age': [52, 63, 45, 57, 41, 56, 44, 57, 52, 57],
        'sex': [1, 1, 0, 1, 0, 1, 1, 1, 1, 0],
        'cp': [2, 3, 1, 0, 2, 1, 1, 2, 2, 0],
        'trestbps': [125, 145, 130, 120, 130, 120, 130, 150, 172, 140],
        'chol': [212, 233, 204, 236, 204, 236, 263, 168, 199, 192],
        'fbs': [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
        'restecg': [1, 0, 1, 1, 0, 1, 1, 1, 1, 1],
        'thalach': [168, 150, 172, 178, 172, 178, 173, 174, 162, 148],
        'exang': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'oldpeak': [1.0, 2.3, 0.0, 0.8, 0.0, 0.8, 0.0, 1.6, 0.5, 0.4],
        'slope': [2, 0, 2, 2, 2, 2, 2, 2, 2, 1],
        'ca': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'thal': [2, 1, 2, 2, 2, 2, 3, 3, 3, 1],
        'target': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]  # All with heart disease for testing
    }
    return pd.DataFrame(data)

@pytest.fixture(scope="session")
def sample_heart_data_balanced():
    """Create a balanced sample dataset for testing"""
    data = {
        'age': [52, 63, 45, 57, 41, 56, 44, 57, 52, 57,  # Disease cases
                35, 42, 38, 48, 55, 60, 50, 45, 52, 58],  # Healthy cases
        'sex': [1, 1, 0, 1, 0, 1, 1, 1, 1, 0,  # Disease
                0, 1, 0, 1, 0, 1, 0, 1, 0, 1],  # Healthy
        'cp': [2, 3, 1, 0, 2, 1, 1, 2, 2, 0,  # Disease
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Healthy
        'trestbps': [125, 145, 130, 120, 130, 120, 130, 150, 172, 140,  # Disease
                     110, 120, 115, 125, 130, 135, 120, 125, 130, 135],  # Healthy
        'chol': [212, 233, 204, 236, 204, 236, 263, 168, 199, 192,  # Disease
                 180, 190, 185, 195, 200, 205, 190, 195, 200, 205],  # Healthy
        'fbs': [0, 1, 0, 0, 0, 0, 0, 0, 1, 0,  # Disease
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Healthy
        'restecg': [1, 0, 1, 1, 0, 1, 1, 1, 1, 1,  # Disease
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Healthy
        'thalach': [168, 150, 172, 178, 172, 178, 173, 174, 162, 148,  # Disease
                    180, 175, 170, 165, 160, 155, 170, 165, 160, 155],  # Healthy
        'exang': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # Disease
                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Healthy
        'oldpeak': [1.0, 2.3, 0.0, 0.8, 0.0, 0.8, 0.0, 1.6, 0.5, 0.4,  # Disease
                    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.2, 0.3, 0.4],  # Healthy
        'slope': [2, 0, 2, 2, 2, 2, 2, 2, 2, 1,  # Disease
                  1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # Healthy
        'ca': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # Disease
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Healthy
        'thal': [2, 1, 2, 2, 2, 2, 3, 3, 3, 1,  # Disease
                 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # Healthy
        'target': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # Disease cases
                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Healthy cases
    }
    return pd.DataFrame(data)

@pytest.fixture(scope="session")
def sample_preprocessed_data(sample_heart_data_balanced):
    """Create preprocessed data for testing"""
    from src.data_preprocessing import preprocess_data
    
    X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(sample_heart_data_balanced)
    return X_train, X_test, y_train, y_test, scaler

@pytest.fixture(scope="session")
def trained_models(sample_preprocessed_data):
    """Create trained models for testing"""
    from src.model_training import train_models
    
    X_train, X_test, y_train, y_test, scaler = sample_preprocessed_data
    results, best_model = train_models(X_train, X_test, y_train, y_test)
    return results, best_model

@pytest.fixture(scope="session")
def mock_model_artifacts(tmp_path_factory):
    """Create mock model artifacts for testing"""
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    
    # Create temporary directory
    temp_dir = tmp_path_factory.mktemp("models")
    
    # Create a simple model
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    X = np.random.randn(20, 5)
    y = np.random.randint(0, 2, 20)
    model.fit(X, y)
    
    # Create scaler
    scaler = StandardScaler()
    scaler.fit(np.random.randn(20, 5))
    
    # Save artifacts
    joblib.dump(model, temp_dir / "best_model_test.pkl")
    joblib.dump(scaler, temp_dir / "scaler.pkl")
    
    feature_names = ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']
    joblib.dump(feature_names, temp_dir / "feature_names.pkl")
    
    return temp_dir

@pytest.fixture(autouse=True)
def cleanup_test_files():
    """Clean up any test files created during testing"""
    yield
    
    # Clean up any test files
    test_files = [
        'test_heart.csv',
        'confusion_matrices.png',
        'roc_curves.png'
    ]
    
    for file in test_files:
        if os.path.exists(file):
            os.remove(file)

@pytest.fixture(scope="session")
def test_data_directory():
    """Return the test data directory path"""
    return os.path.join(os.path.dirname(__file__), '..', 'data')

@pytest.fixture(scope="session")
def test_models_directory():
    """Return the test models directory path"""
    return os.path.join(os.path.dirname(__file__), '..', 'models')
