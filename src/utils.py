import os
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    
    Args:
        data_path: Path to CSV file
        
    Returns:
        Loaded DataFrame
    """
    return pd.read_csv(data_path)


def save_data(df: pd.DataFrame, save_path: str) -> None:
    """
    Save DataFrame to CSV file.
    
    Args:
        df: DataFrame to save
        save_path: Path to save CSV
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets.
    
    Args:
        X: Features
        y: Target variable
        test_size: Proportion of test set
        random_state: Random state for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
