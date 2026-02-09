"""
Data utilities for loading and preprocessing data for the baseline model.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


def load_csv_data(
    filepath: str,
    target_column: str,
    drop_columns: Optional[list] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load data from a CSV file.
    
    Args:
        filepath: Path to the CSV file
        target_column: Name of the target column
        drop_columns: List of columns to drop (optional)
        
    Returns:
        Tuple of (X, y) where X is features and y is labels
    """
    df = pd.read_csv(filepath)
    
    # Drop specified columns
    if drop_columns:
        df = df.drop(columns=drop_columns, errors='ignore')
    
    # Separate features and target
    y = df[target_column].values
    X = df.drop(columns=[target_column]).values
    
    return X, y


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and testing sets.
    
    Args:
        X: Features array
        y: Labels array
        test_size: Proportion of data to use for testing
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def handle_missing_values(
    X: np.ndarray,
    strategy: str = 'mean'
) -> np.ndarray:
    """
    Handle missing values in the dataset.
    
    Args:
        X: Features array
        strategy: Strategy for handling missing values ('mean', 'median', or 'drop')
        
    Returns:
        Array with missing values handled
    """
    if strategy == 'mean':
        col_mean = np.nanmean(X, axis=0)
        indices = np.where(np.isnan(X))
        X[indices] = np.take(col_mean, indices[1])
    elif strategy == 'median':
        col_median = np.nanmedian(X, axis=0)
        indices = np.where(np.isnan(X))
        X[indices] = np.take(col_median, indices[1])
    elif strategy == 'drop':
        X = X[~np.isnan(X).any(axis=1)]
    
    return X


def generate_sample_data(
    n_samples: int = 1000,
    n_features: int = 20,
    n_classes: int = 2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate sample synthetic data for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        n_classes: Number of classes
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of (X, y) with synthetic data
    """
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(0, n_features // 4),
        n_classes=n_classes,
        random_state=random_state
    )
    
    return X, y
