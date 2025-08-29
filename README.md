# Heart Attack Prediction ML Project

A machine learning project that predicts the likelihood of heart attacks using various classification algorithms and medical data.

## 📋 Project Overview

This project uses machine learning to predict the risk of heart attacks based on patient medical data. It includes data preprocessing, multiple model implementations, evaluation, and a simple prediction interface.

## 🚀 Features

- **Data Preprocessing**: Comprehensive data cleaning and feature engineering
- **Multiple Models**: Implementation of various ML algorithms for comparison
- **Model Evaluation**: Detailed performance metrics and visualization
- **Prediction Interface**: Simple command-line interface for making predictions
- **Cross-Validation**: Robust model validation techniques

## 📊 Dataset

The project uses the Cleveland Heart Disease dataset from UCI Machine Learning Repository, which contains:
- 303 instances with 14 attributes
- Features include age, sex, chest pain type, resting blood pressure, cholesterol, etc.
- Target variable: presence of heart disease (0 = no, 1-4 = yes)

## 🛠️ Technologies Used

- Python 3.8+
- scikit-learn
- pandas & numpy
- matplotlib & seaborn
- jupyter notebook (for exploration)

## 📁 Project Structure

```
heart-attack-prediction/
├── data/
│   └── heart.csv                 # Dataset
├── notebooks/
│   └── data_exploration.ipynb    # Data analysis notebook
├── src/
│   ├── data_preprocessing.py     # Data cleaning and preparation
│   ├── model_training.py         # Model training and evaluation
│   ├── predict.py               # Prediction interface
│   └── utils.py                 # Utility functions
├── models/                      # Saved trained models
├── requirements.txt             # Python dependencies
└── README.md                   # Project documentation
```

## 🏃‍♂️ Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the training**:
   ```bash
   python src/model_training.py
   ```

3. **Make predictions**:
   ```bash
   python src/predict.py
   ```

## 📈 Model Performance

The project compares multiple algorithms:
- Logistic Regression
- Random Forest
- Support Vector Machine
- Gradient Boosting
- Neural Network

Performance metrics include accuracy, precision, recall, F1-score, and ROC curves.

## 🤝 Contributing

Feel free to contribute by:
- Adding new models
- Improving data preprocessing
- Enhancing visualization
- Adding new features

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- scikit-learn community for excellent ML tools
