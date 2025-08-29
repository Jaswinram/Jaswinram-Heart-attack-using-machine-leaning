import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os

from data_preprocessing import load_data, preprocess_data

def train_models(X_train, X_test, y_train, y_test):
    """
    Train multiple machine learning models and evaluate their performance
    """
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Support Vector Machine': SVC(random_state=42, probability=True),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Neural Network': MLPClassifier(random_state=42, max_iter=1000)
    }
    
    results = {}
    best_model = None
    best_score = 0
    
    print("Training models...")
    print("=" * 50)
    
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-score: {f1:.4f}")
        print(f"  CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        print("-" * 30)
        
        # Track best model
        if accuracy > best_score:
            best_score = accuracy
            best_model = (name, model)
    
    return results, best_model

def evaluate_models(results, y_test):
    """
    Evaluate and compare all trained models
    """
    print("\nModel Comparison:")
    print("=" * 50)
    
    comparison_df = pd.DataFrame({
        'Model': [],
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'F1-Score': [],
        'CV Accuracy Mean': [],
        'CV Accuracy Std': []
    })
    
    for name, metrics in results.items():
        comparison_df = pd.concat([comparison_df, pd.DataFrame({
            'Model': [name],
            'Accuracy': [metrics['accuracy']],
            'Precision': [metrics['precision']],
            'Recall': [metrics['recall']],
            'F1-Score': [metrics['f1']],
            'CV Accuracy Mean': [metrics['cv_mean']],
            'CV Accuracy Std': [metrics['cv_std']]
        })], ignore_index=True)
    
    print(comparison_df.sort_values('Accuracy', ascending=False))
    
    # Plot confusion matrices
    plot_confusion_matrices(results, y_test)
    
    # Plot ROC curves
    plot_roc_curves(results, y_test)
    
    return comparison_df

def plot_confusion_matrices(results, y_test):
    """
    Plot confusion matrices for all models
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for i, (name, metrics) in enumerate(results.items()):
        cm = confusion_matrix(y_test, metrics['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'{name}\nAccuracy: {metrics["accuracy"]:.3f}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curves(results, y_test):
    """
    Plot ROC curves for models that support probability predictions
    """
    plt.figure(figsize=(10, 8))
    
    for name, metrics in results.items():
        if metrics['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(y_test, metrics['y_pred_proba'])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Heart Attack Prediction')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

def save_best_model(best_model, scaler, feature_names):
    """
    Save the best model and preprocessing objects
    """
    model_name, model = best_model
    
    # Create models directory if it doesn't exist
    os.makedirs('../models', exist_ok=True)
    
    # Save model
    joblib.dump(model, f'../models/best_model_{model_name.lower().replace(" ", "_")}.pkl')
    
    # Save scaler
    joblib.dump(scaler, '../models/scaler.pkl')
    
    # Save feature names
    joblib.dump(feature_names, '../models/feature_names.pkl')
    
    print(f"\nBest model ({model_name}) and preprocessing objects saved to models/ directory")

def main():
    """
    Main function to run the entire training pipeline
    """
    print("Heart Attack Prediction - Model Training")
    print("=" * 50)
    
    # Load and preprocess data
    df = load_data('../data/heart.csv')
    if df is None:
        return
    
    X_train, X_test, y_train, y_test, scaler, _ = preprocess_data(df)
    feature_names = [col for col in X_train.columns if col != 'target']
    
    # Train models
    results, best_model = train_models(X_train, X_test, y_train, y_test)
    
    # Evaluate models
    comparison_df = evaluate_models(results, y_test)
    
    # Save best model
    save_best_model(best_model, scaler, feature_names)
    
    print("\nTraining completed successfully!")
    print(f"Best model: {best_model[0]} with accuracy: {results[best_model[0]]['accuracy']:.4f}")

if __name__ == "__main__":
    main()
