import pandas as pd
import numpy as np
from typing import Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='most_frequent')
        self.categorical_cols = []
        self.numerical_cols = []

    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        Fit preprocessor to data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Fitted preprocessor
        """
        # Identify categorical and numerical columns
        self.categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Fit imputer
        self.imputer.fit(df)
        
        # Fit label encoders for categorical columns
        for col in self.categorical_cols:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.label_encoders[col] = le
            
        # Fit scaler on numerical columns
        temp_df = df.copy()
        for col in self.categorical_cols:
            temp_df[col] = self.label_encoders[col].transform(temp_df[col].astype(str))
        self.scaler.fit(temp_df[self.numerical_cols])
        
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        df_transformed = df.copy()
        
        # Impute missing values
        df_transformed = pd.DataFrame(
            self.imputer.transform(df_transformed),
            columns=df_transformed.columns
        )
        
        # Encode categorical variables
        for col in self.categorical_cols:
            df_transformed[col] = self.label_encoders[col].transform(df_transformed[col].astype(str))
            
        # Scale numerical variables
        df_transformed[self.numerical_cols] = self.scaler.transform(df_transformed[self.numerical_cols])
        
        return df_transformed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Transformed DataFrame
        """
        return self.fit(df).transform(df)


def prepare_features_target(df: pd.DataFrame, target_col: str = 'Revenue') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features and target.
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
        
    Returns:
        X (features), y (target)
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col].astype(int)
    return X, y
