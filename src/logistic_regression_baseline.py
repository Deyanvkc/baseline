"""
Logistic Regression Baseline Model

This module provides a baseline logistic regression model for binary and multi-class
classification tasks. It includes functionality for training, evaluation, and prediction.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
import joblib
import os
from typing import Tuple, Optional, Dict, Any


class LogisticRegressionBaseline:
    """
    A baseline logistic regression model wrapper with preprocessing capabilities.
    
    This class provides a simple interface for training and using logistic regression
    models as baselines for classification tasks.
    """
    
    def __init__(
        self,
        max_iter: int = 1000,
        random_state: int = 42,
        solver: str = 'lbfgs',
        C: float = 1.0,
        penalty: str = 'l2',
        class_weight: Optional[str] = None,
        scale_features: bool = True
    ):
        """
        Initialize the Logistic Regression Baseline model.
        
        Args:
            max_iter: Maximum number of iterations for optimization
            random_state: Random state for reproducibility
            solver: Algorithm to use in optimization
            C: Inverse of regularization strength
            penalty: Type of penalty ('l1', 'l2', 'elasticnet', or 'none')
            class_weight: Weights associated with classes ('balanced' or None)
            scale_features: Whether to scale features using StandardScaler
        """
        self.max_iter = max_iter
        self.random_state = random_state
        self.solver = solver
        self.C = C
        self.penalty = penalty
        self.class_weight = class_weight
        self.scale_features = scale_features
        
        self.model = None
        self.scaler = None
        self._is_fitted = False
        
    def _initialize_model(self) -> None:
        """Initialize the logistic regression model."""
        self.model = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver=self.solver,
            C=self.C,
            penalty=self.penalty,
            class_weight=self.class_weight
        )
        
        if self.scale_features:
            self.scaler = StandardScaler()
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionBaseline':
        """
        Fit the logistic regression model.
        
        Args:
            X: Training features of shape (n_samples, n_features)
            y: Training labels of shape (n_samples,)
            
        Returns:
            self: The fitted model
        """
        self._initialize_model()
        
        # Scale features if required
        if self.scale_features:
            X = self.scaler.fit_transform(X)
        
        # Train the model
        self.model.fit(X, y)
        self._is_fitted = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features of shape (n_samples, n_features)
            
        Returns:
            Predicted labels of shape (n_samples,)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        # Scale features if required
        if self.scale_features:
            X = self.scaler.transform(X)
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for new data.
        
        Args:
            X: Features of shape (n_samples, n_features)
            
        Returns:
            Class probabilities of shape (n_samples, n_classes)
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        # Scale features if required
        if self.scale_features:
            X = self.scaler.transform(X)
        
        return self.model.predict_proba(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the model on test data.
        
        Args:
            X: Test features of shape (n_samples, n_features)
            y: True labels of shape (n_samples,)
            
        Returns:
            Dictionary containing evaluation metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        # Calculate metrics
        results = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
            'classification_report': classification_report(y, y_pred)
        }
        
        # Add ROC AUC for binary classification
        if len(np.unique(y)) == 2:
            results['roc_auc'] = roc_auc_score(y, y_proba[:, 1])
        
        return results
    
    def save(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Args:
            filepath: Path where the model should be saved
        """
        if not self._is_fitted:
            raise ValueError("Cannot save a model that hasn't been fitted.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'params': {
                'max_iter': self.max_iter,
                'random_state': self.random_state,
                'solver': self.solver,
                'C': self.C,
                'penalty': self.penalty,
                'class_weight': self.class_weight,
                'scale_features': self.scale_features
            }
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'LogisticRegressionBaseline':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded model instance
        """
        model_data = joblib.load(filepath)
        
        # Create new instance with saved parameters
        instance = cls(**model_data['params'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance._is_fitted = True
        
        return instance
