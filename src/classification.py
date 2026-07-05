import pandas as pd
import numpy as np
from typing import Dict, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)


class ClassificationModels:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = self._initialize_models()
        self.results = {}
        self.confusion_matrices = {}

    def _initialize_models(self) -> Dict:
        """
        Initialize all classification models.
        
        Returns:
            Dictionary of models
        """
        return {
            'Logistic Regression': LogisticRegression(random_state=self.random_state, max_iter=1000),
            'KNN (K=3)': KNeighborsClassifier(n_neighbors=3),
            'KNN (K=5)': KNeighborsClassifier(n_neighbors=5),
            'KNN (K=7)': KNeighborsClassifier(n_neighbors=7),
            'Linear SVM': SVC(kernel='linear', random_state=self.random_state),
            'RBF SVM': SVC(kernel='rbf', random_state=self.random_state),
            'Random Forest': RandomForestClassifier(random_state=self.random_state),
            'AdaBoost': AdaBoostClassifier(random_state=self.random_state, algorithm='SAMME')
        }

    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train all models.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)

    def evaluate_all(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """
        Evaluate all models.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with evaluation results
        """
        results_list = []
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            # Compute metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            cm = confusion_matrix(y_test, y_pred)
            
            # Store results
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1-score': f1
            }
            self.confusion_matrices[name] = cm
            
            results_list.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1
            })
            
            print(f"\n{name} Results:")
            print(classification_report(y_test, y_pred, zero_division=0))
        
        return pd.DataFrame(results_list)
