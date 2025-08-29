import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import joblib

def plot_feature_importance(model, feature_names, top_n=10):
    """
    Plot feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1]
        
        plt.figure(figsize=(12, 8))
        plt.title("Feature Importance")
        plt.bar(range(min(top_n, len(feature_names))), 
                importance[indices][:top_n])
        plt.xticks(range(min(top_n, len(feature_names))), 
                  [feature_names[i] for i in indices[:top_n]], rotation=45)
        plt.tight_layout()
        plt.show()
        
        return pd.DataFrame({
            'feature': [feature_names[i] for i in indices],
            'importance': importance[indices]
        }).head(top_n)
    
    else:
        print("Model doesn't have feature_importances_ attribute")
        return None

def evaluate_model_performance(y_true, y_pred, y_pred_proba=None, model_name=""):
    """
    Comprehensive model evaluation with multiple metrics
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix, classification_report
    )
    
    print(f"\n{'='*50}")
    print(f"MODEL EVALUATION: {model_name}")
    print(f"{'='*50}")
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # ROC-AUC if probabilities are available
    if y_pred_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_pred_proba)
            print(f"ROC-AUC:   {roc_auc:.4f}")
        except:
            print("ROC-AUC: Not available")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    # Detailed classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc if y_pred_proba is not None else None,
        'confusion_matrix': cm
    }

def save_model_artifacts(model, scaler, feature_names, model_name, metrics):
    """
    Save model artifacts and performance metrics
    """
    import json
    import os
    
    # Create models directory if it doesn't exist
    os.makedirs('../models', exist_ok=True)
    
    # Save model
    model_path = f'../models/{model_name}.pkl'
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = f'../models/scaler_{model_name}.pkl'
    joblib.dump(scaler, scaler_path)
    
    # Save feature names
    features_path = f'../models/feature_names_{model_name}.json'
    with open(features_path, 'w') as f:
        json.dump(feature_names, f)
    
    # Save metrics
    metrics_path = f'../models/metrics_{model_name}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Model artifacts saved for {model_name}")

def load_model_artifacts(model_name):
    """
    Load saved model artifacts
    """
    import json
    
    try:
        model = joblib.load(f'../models/{model_name}.pkl')
        scaler = joblib.load(f'../models/scaler_{model_name}.pkl')
        
        with open(f'../models/feature_names_{model_name}.json', 'r') as f:
            feature_names = json.load(f)
        
        with open(f'../models/metrics_{model_name}.json', 'r') as f:
            metrics = json.load(f)
        
        return model, scaler, feature_names, metrics
    
    except FileNotFoundError:
        print(f"Model artifacts for {model_name} not found")
        return None, None, None, None

def create_sample_data():
    """
    Create sample data for testing and demonstration
    """
    sample_data = {
        'age': [52, 63, 45, 57, 41],
        'sex': [1, 1, 0, 0, 1],
        'chest_pain_type': [2, 3, 1, 0, 2],
        'resting_blood_pressure': [125, 140, 130, 120, 110],
        'cholesterol': [212, 223, 204, 236, 250],
        'fasting_blood_sugar': [0, 0, 0, 0, 1],
        'resting_ecg': [1, 0, 1, 1, 0],
        'max_heart_rate': [168, 150, 172, 178, 187],
        'exercise_induced_angina': [0, 0, 0, 0, 0],
        'st_depression': [1.0, 2.3, 0.0, 0.8, 1.4],
        'st_slope': [2, 0, 2, 2, 2],
        'num_major_vessels': [0, 0, 0, 0, 0],
        'thalassemia': [2, 1, 2, 2, 2]
    }
    
    return pd.DataFrame(sample_data)

def plot_correlation_heatmap(df, figsize=(12, 10)):
    """
    Plot correlation heatmap for dataframe
    """
    corr_matrix = df.corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.show()
    
    return corr_matrix

if __name__ == "__main__":
    print("Utility functions for Heart Attack Prediction ML Project")
    print("Available functions:")
    print("- plot_feature_importance")
    print("- evaluate_model_performance")
    print("- save_model_artifacts")
    print("- load_model_artifacts")
    print("- create_sample_data")
    print("- plot_correlation_heatmap")
