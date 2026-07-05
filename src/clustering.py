import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.cluster import KMeans, DBSCAN


class KMeansClustering:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.inertias = []
        self.k_values = []

    def elbow_method(self, X: pd.DataFrame, max_k: int = 10) -> Tuple[List[int], List[float]]:
        """
        Compute inertia for different K values.
        
        Args:
            X: Input data
            max_k: Maximum K to test
            
        Returns:
            k_values, inertias
        """
        self.k_values = list(range(1, max_k + 1))
        self.inertias = []
        
        for k in self.k_values:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(X)
            self.inertias.append(kmeans.inertia_)
        
        return self.k_values, self.inertias

    def fit(self, X: pd.DataFrame, n_clusters: int) -> 'KMeansClustering':
        """
        Fit K-Means model.
        
        Args:
            X: Input data
            n_clusters: Number of clusters
            
        Returns:
            Fitted KMeansClustering
        """
        self.model = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        self.model.fit(X)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict clusters.
        
        Args:
            X: Input data
            
        Returns:
            Cluster labels
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)


class DBSCANClustering:
    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples
        self.model = None

    def fit(self, X: pd.DataFrame) -> 'DBSCANClustering':
        """
        Fit DBSCAN model.
        
        Args:
            X: Input data
            
        Returns:
            Fitted DBSCANClustering
        """
        self.model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        self.model.fit(X)
        return self

    def get_labels(self) -> np.ndarray:
        """
        Get cluster labels.
        
        Returns:
            Cluster labels
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.labels_

    def get_core_samples_mask(self) -> np.ndarray:
        """
        Get core samples mask.
        
        Returns:
            Core samples mask
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        core_samples_mask = np.zeros_like(self.model.labels_, dtype=bool)
        core_samples_mask[self.model.core_sample_indices_] = True
        return core_samples_mask
