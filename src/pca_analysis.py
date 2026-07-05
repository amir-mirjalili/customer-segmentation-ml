import pandas as pd
import numpy as np
from typing import Tuple
from sklearn.decomposition import PCA


class PCAAnalyzer:
    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)

    def fit(self, X: pd.DataFrame) -> 'PCAAnalyzer':
        """
        Fit PCA to data.
        
        Args:
            X: Input data
            
        Returns:
            Fitted PCAAnalyzer
        """
        self.pca.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted PCA.
        
        Args:
            X: Input data
            
        Returns:
            Transformed data
        """
        return self.pca.transform(X)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit and transform data.
        
        Args:
            X: Input data
            
        Returns:
            Transformed data
        """
        return self.pca.fit_transform(X)

    def get_explained_variance_ratio(self) -> np.ndarray:
        """
        Get explained variance ratio.
        
        Returns:
            Explained variance ratios
        """
        return self.pca.explained_variance_ratio_

    def get_eigenvalues(self) -> np.ndarray:
        """
        Get eigenvalues.
        
        Returns:
            Eigenvalues
        """
        return self.pca.explained_variance_

    def get_eigenvectors(self) -> np.ndarray:
        """
        Get eigenvectors.
        
        Returns:
            Eigenvectors
        """
        return self.pca.components_
