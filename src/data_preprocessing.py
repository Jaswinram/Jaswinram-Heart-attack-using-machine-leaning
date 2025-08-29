import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_data(file_path='data/heart.csv'):
    """
    Load the heart disease dataset
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully with shape: {df.shape}")
        return df
    except FileNotFoundError:
        print("Dataset file not found. Please ensure the file exists in the data/ directory.")
        return None

def preprocess_data(df):
    """
    Preprocess the heart disease dataset
    """
    # Create a copy to avoid modifying the original
    df_processed = df.copy()
    
    # Rename columns for better readability
    column_names = {
        'age': 'age',
        'sex': 'sex',
        'cp': 'chest_pain_type',
        'trestbps': 'resting_blood_pressure',
        'chol': 'cholesterol',
        'fbs': 'fasting_blood_sugar',
        'restecg': 'resting_ecg',
        'thalach': 'max_heart_rate',
        'exang': 'exercise_induced_angina',
        'oldpeak': 'st_depression',
        'slope': 'st_slope',
        'ca': 'num_major_vessels',
        'thal': 'thalassemia',
        'target': 'target'
    }
    df_processed = df_processed.rename(columns=column_names)
    
    # Handle missing values (if any)
    print("Checking for missing values...")
    print(df_processed.isnull().sum())
    
    # Convert target to binary (0 = no disease, 1 = disease)
    df_processed['target'] = df_processed['target'].apply(lambda x: 1 if x > 0 else 0)
    
    # Handle categorical variables
    categorical_cols = ['chest_pain_type', 'resting_ecg', 'st_slope', 'thalassemia']
    for col in categorical_cols:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].astype('category')
    
    # Separate features and target
    X = df_processed.drop('target', axis=1)
    y = df_processed['target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    numerical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'st_depression']
    scaler = StandardScaler()
    
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test, scaler, df_processed

def get_feature_names():
    """
    Return feature names for reference
    """
    return [
        'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
        'cholesterol', 'fasting_blood_sugar', 'resting_ecg', 
        'max_heart_rate', 'exercise_induced_angina', 'st_depression', 
        'st_slope', 'num_major_vessels', 'thalassemia'
    ]

if __name__ == "__main__":
    # Example usage
    df = load_data()
    if df is not None:
        X_train, X_test, y_train, y_test, scaler, df_processed = preprocess_data(df)
        print("Data preprocessing completed successfully!")
