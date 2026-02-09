"""
Baseline Logistic Regression Package

A simple and effective logistic regression baseline model for classification tasks.
"""

from .logistic_regression_baseline import LogisticRegressionBaseline
from .data_utils import (
    load_csv_data,
    split_data,
    handle_missing_values,
    generate_sample_data
)

__version__ = '1.0.0'
__all__ = [
    'LogisticRegressionBaseline',
    'load_csv_data',
    'split_data',
    'handle_missing_values',
    'generate_sample_data'
]
