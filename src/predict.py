import pandas as pd
import numpy as np
import joblib
import os
from data_preprocessing import get_feature_names

def load_models():
    """
    Load the trained model and preprocessing objects
    """
    try:
        # Find the best model file
        model_files = [f for f in os.listdir('../models') if f.startswith('best_model_') and f.endswith('.pkl')]
        if not model_files:
            raise FileNotFoundError("No trained model found in models/ directory")
        
        # Load the first model found (should be the best one)
        model_path = f'../models/{model_files[0]}'
        model = joblib.load(model_path)
        
        # Load scaler and feature names
        scaler = joblib.load('../models/scaler.pkl')
        feature_names = joblib.load('../models/feature_names.pkl')
        
        print(f"Loaded model: {model_files[0]}")
        return model, scaler, feature_names
        
    except FileNotFoundError as e:
        print(f"Error loading models: {e}")
        print("Please run model_training.py first to train and save the models.")
        return None, None, None

def get_user_input(feature_names):
    """
    Get input from user for prediction
    """
    print("Please enter the patient's information:")
    print("=" * 40)
    
    patient_data = {}
    
    # Numerical features with descriptions
    numerical_features = {
        'age': 'Age (years)',
        'resting_blood_pressure': 'Resting Blood Pressure (mm Hg)',
        'cholesterol': 'Serum Cholesterol (mg/dl)',
        'max_heart_rate': 'Maximum Heart Rate Achieved',
        'st_depression': 'ST Depression Induced by Exercise'
    }
    
    # Categorical features with descriptions and options
    categorical_features = {
        'sex': {
            'desc': 'Sex',
            'options': {'0': 'Female', '1': 'Male'}
        },
        'chest_pain_type': {
            'desc': 'Chest Pain Type',
            'options': {
                '0': 'Typical Angina',
                '1': 'Atypical Angina', 
                '2': 'Non-anginal Pain',
                '3': 'Asymptomatic'
            }
        },
        'fasting_blood_sugar': {
            'desc': 'Fasting Blood Sugar > 120 mg/dl',
            'options': {'0': 'No', '1': 'Yes'}
        },
        'resting_ecg': {
            'desc': 'Resting ECG Results',
            'options': {
                '0': 'Normal',
                '1': 'ST-T Wave Abnormality',
                '2': 'Left Ventricular Hypertrophy'
            }
        },
        'exercise_induced_angina': {
            'desc': 'Exercise Induced Angina',
            'options': {'0': 'No', '1': 'Yes'}
        },
        'st_slope': {
            'desc': 'Slope of Peak Exercise ST Segment',
            'options': {
                '0': 'Upsloping',
                '1': 'Flat',
                '2': 'Downsloping'
            }
        },
        'num_major_vessels': {
            'desc': 'Number of Major Vessels Colored by Fluoroscopy (0-3)',
            'options': {str(i): str(i) for i in range(4)}
        },
        'thalassemia': {
            'desc': 'Thalassemia',
            'options': {
                '0': 'Normal',
                '1': 'Fixed Defect',
                '2': 'Reversible Defect'
            }
        }
    }
    
    # Get numerical inputs
    for feature, desc in numerical_features.items():
        while True:
            try:
                value = float(input(f"{desc}: "))
                patient_data[feature] = value
                break
            except ValueError:
                print("Please enter a valid number.")
    
    # Get categorical inputs
    for feature, info in categorical_features.items():
        print(f"\n{info['desc']}:")
        for key, option in info['options'].items():
            print(f"  {key}: {option}")
        
        while True:
            choice = input("Enter choice: ").strip()
            if choice in info['options']:
                patient_data[feature] = int(choice)
                break
            else:
                print("Invalid choice. Please try again.")
    
    return patient_data

def predict_heart_attack(model, scaler, feature_names, patient_data):
    """
    Make prediction using the trained model
    """
    # Create DataFrame with the same structure as training data
    input_df = pd.DataFrame([patient_data])
    
    # Ensure all features are present and in correct order
    for feature in feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0  # Default value if missing
    
    input_df = input_df[feature_names]
    
    # Scale numerical features
    numerical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'st_depression']
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
    
    # Make prediction
    probability = model.predict_proba(input_df)[0][1]  # Probability of heart disease
    prediction = model.predict(input_df)[0]
    
    return prediction, probability

def display_results(prediction, probability, patient_data):
    """
    Display prediction results in a user-friendly format
    """
    print("\n" + "=" * 50)
    print("PREDICTION RESULTS")
    print("=" * 50)
    
    # Display patient summary
    print("\nPatient Summary:")
    for feature, value in patient_data.items():
        feature_name = feature.replace('_', ' ').title()
        print(f"  {feature_name}: {value}")
    
    # Display prediction
    print(f"\nHeart Attack Risk Prediction:")
    if prediction == 1:
        print("  🔴 HIGH RISK - Potential heart disease detected")
        print(f"  Probability: {probability:.1%}")
        print("\nRecommendation: Please consult a cardiologist immediately.")
    else:
        print("  🟢 LOW RISK - No significant heart disease detected")
        print(f"  Probability: {probability:.1%}")
        print("\nRecommendation: Maintain healthy lifestyle and regular checkups.")
    
    # Risk interpretation
    print("\nRisk Interpretation:")
    if probability < 0.3:
        print("  Very Low Risk")
    elif probability < 0.5:
        print("  Low Risk")
    elif probability < 0.7:
        print("  Moderate Risk")
    elif probability < 0.9:
        print("  High Risk")
    else:
        print("  Very High Risk")

def main():
    """
    Main prediction interface
    """
    print("Heart Attack Prediction System")
    print("=" * 40)
    print("This system predicts the likelihood of heart disease based on medical parameters.")
    print("Note: This is a prediction tool, not a medical diagnosis. Always consult a doctor.")
    print("=" * 40)
    
    # Load models
    model, scaler, feature_names = load_models()
    if model is None:
        return
    
    while True:
        try:
            # Get user input
            patient_data = get_user_input(feature_names)
            
            # Make prediction
            prediction, probability = predict_heart_attack(model, scaler, feature_names, patient_data)
            
            # Display results
            display_results(prediction, probability, patient_data)
            
            # Ask if user wants to make another prediction
            another = input("\nWould you like to make another prediction? (y/n): ").lower()
            if another != 'y':
                print("Thank you for using the Heart Attack Prediction System!")
                break
                
        except KeyboardInterrupt:
            print("\n\nPrediction cancelled.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            break

if __name__ == "__main__":
    main()
