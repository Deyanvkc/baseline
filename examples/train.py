"""
Training script for the logistic regression baseline model.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from logistic_regression_baseline import LogisticRegressionBaseline
from data_utils import generate_sample_data, split_data
import yaml


def load_config(config_path: str = '../config.yaml'):
    """Load configuration from YAML file."""
    config_file = os.path.join(os.path.dirname(__file__), config_path)
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def train_model():
    """Train the logistic regression baseline model."""
    # Load configuration
    config = load_config()
    
    print("Generating sample data...")
    X, y = generate_sample_data(n_samples=1000, n_features=20, n_classes=2)
    
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=config['training']['test_size'],
        random_state=config['training']['random_state']
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Initialize model
    print("\nInitializing model...")
    model = LogisticRegressionBaseline(
        max_iter=config['model']['max_iter'],
        random_state=config['model']['random_state'],
        solver=config['model']['solver'],
        C=config['model']['C'],
        penalty=config['model']['penalty'],
        class_weight=config['model']['class_weight'],
        scale_features=config['data']['scale_features']
    )
    
    # Train model
    print("Training model...")
    model.fit(X_train, y_train)
    print("Model training complete!")
    
    # Evaluate on training set
    print("\n=== Training Set Performance ===")
    train_metrics = model.evaluate(X_train, y_train)
    print(f"Accuracy: {train_metrics['accuracy']:.4f}")
    print(f"Precision: {train_metrics['precision']:.4f}")
    print(f"Recall: {train_metrics['recall']:.4f}")
    print(f"F1 Score: {train_metrics['f1_score']:.4f}")
    if 'roc_auc' in train_metrics:
        print(f"ROC AUC: {train_metrics['roc_auc']:.4f}")
    
    # Evaluate on test set
    print("\n=== Test Set Performance ===")
    test_metrics = model.evaluate(X_test, y_test)
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1 Score: {test_metrics['f1_score']:.4f}")
    if 'roc_auc' in test_metrics:
        print(f"ROC AUC: {test_metrics['roc_auc']:.4f}")
    
    print("\n=== Classification Report ===")
    print(test_metrics['classification_report'])
    
    # Save model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'baseline_model.pkl')
    print(f"\nSaving model to {model_path}...")
    model.save(model_path)
    
    print("\nTraining complete!")


if __name__ == '__main__':
    train_model()
