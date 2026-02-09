"""
Prediction script for the logistic regression baseline model.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from logistic_regression_baseline import LogisticRegressionBaseline
from data_utils import generate_sample_data
import numpy as np


def predict():
    """Make predictions using a trained model."""
    # Load trained model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'baseline_model.pkl')
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first by running: python train.py")
        return
    
    print(f"Loading model from {model_path}...")
    model = LogisticRegressionBaseline.load(model_path)
    print("Model loaded successfully!")
    
    # Generate sample data for prediction
    print("\nGenerating sample data for prediction...")
    X_sample, y_true = generate_sample_data(n_samples=10, n_features=20, n_classes=2)
    
    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_sample)
    y_proba = model.predict_proba(X_sample)
    
    # Display results
    print("\n=== Prediction Results ===")
    for i in range(len(X_sample)):
        print(f"\nSample {i+1}:")
        print(f"  True label: {y_true[i]}")
        print(f"  Predicted label: {y_pred[i]}")
        print(f"  Prediction probabilities: {y_proba[i]}")
        print(f"  Confidence: {max(y_proba[i]):.4f}")
    
    # Calculate accuracy on these samples
    accuracy = np.mean(y_pred == y_true)
    print(f"\nAccuracy on these samples: {accuracy:.4f}")


if __name__ == '__main__':
    predict()
