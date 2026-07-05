import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, Optional

# Set style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def save_figure(filename: str, save_dir: str = 'reports/figures') -> None:
    """
    Save figure to file.
    
    Args:
        filename: Name of file
        save_dir: Directory to save
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, labels: list, title: str = 'Confusion Matrix', save_path: Optional[str] = None) -> None:
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        labels: Class labels
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_model_comparison(results: pd.DataFrame, metric: str = 'f1-score', save_path: Optional[str] = None) -> None:
    """
    Plot model comparison based on metric.
    
    Args:
        results: DataFrame with model results
        metric: Metric to compare
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Model', y=metric, data=results)
    plt.title(f'Model Comparison - {metric}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_pca_2d(X_pca: np.ndarray, y: Optional[pd.Series] = None, title: str = 'PCA 2D Projection', save_path: Optional[str] = None) -> None:
    """
    Plot PCA 2D projection.
    
    Args:
        X_pca: PCA transformed data
        y: Target labels (optional)
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 8))
    if y is not None:
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6)
        plt.colorbar(scatter, label='Class')
    else:
        plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(title)
    plt.grid(True)
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_explained_variance(explained_variance_ratio: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot explained variance ratio.
    
    Args:
        explained_variance_ratio: Explained variance ratios
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Individual explained variance
    ax1.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio)
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Explained Variance Ratio')
    ax1.set_title('Individual Explained Variance')
    
    # Cumulative explained variance
    cumulative_variance = np.cumsum(explained_variance_ratio)
    ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'bo-')
    ax2.set_xlabel('Principal Component')
    ax2.set_ylabel('Cumulative Explained Variance')
    ax2.set_title('Cumulative Explained Variance')
    ax2.grid(True)
    
    plt.tight_layout()
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_elbow_method(inertias: list, k_values: list, save_path: Optional[str] = None) -> None:
    """
    Plot elbow method for K-Means.
    
    Args:
        inertias: List of inertia values
        k_values: List of K values
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, inertias, 'bo-')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal K')
    plt.grid(True)
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_clusters_2d(X_pca: np.ndarray, labels: np.ndarray, title: str = 'Clusters Visualization', save_path: Optional[str] = None) -> None:
    """
    Plot clusters in 2D.
    
    Args:
        X_pca: PCA transformed data
        labels: Cluster labels
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(title)
    plt.grid(True)
    if save_path:
        save_figure(save_path)
    else:
        plt.show()


def plot_dbscan_points(X_pca: np.ndarray, labels: np.ndarray, core_samples_mask: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot DBSCAN points with core, border, and noise points.
    
    Args:
        X_pca: PCA transformed data
        labels: Cluster labels
        core_samples_mask: Mask for core samples
        save_path: Path to save figure
    """
    unique_labels = set(labels)
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]
    
    plt.figure(figsize=(10, 8))
    for k, col in zip(unique_labels, colors):
        if k == -1:
            col = [0, 0, 0, 1]
        
        class_member_mask = (labels == k)
        
        # Core points
        xy = X_pca[class_member_mask & core_samples_mask]
        plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=tuple(col),
                 markeredgecolor='k', markersize=10, label=f'Cluster {k} (Core)' if k != -1 else 'Noise')
        
        # Border points
        xy = X_pca[class_member_mask & ~core_samples_mask]
        plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=tuple(col),
                 markeredgecolor='k', markersize=5, label=f'Cluster {k} (Border)' if k != -1 else '')
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('DBSCAN Clustering - Core, Border, and Noise Points')
    plt.legend()
    plt.grid(True)
    if save_path:
        save_figure(save_path)
    else:
        plt.show()
