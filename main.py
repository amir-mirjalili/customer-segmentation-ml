import os
import pandas as pd

from src.utils import load_data, split_data, save_data
from src.preprocessing import DataPreprocessor, prepare_features_target
from src.classification import ClassificationModels
from src.pca_analysis import PCAAnalyzer
from src.clustering import KMeansClustering, DBSCANClustering
from src.visualization import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pca_2d,
    plot_explained_variance,
    plot_elbow_method,
    plot_clusters_2d,
    plot_dbscan_points,
    save_figure
)


def main():
    print("="*60)
    print("Customer Segmentation and Purchase Prediction System")
    print("="*60)
    
    # Create directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    
    # Phase 1: Load data
    print("\nPhase 1: Loading data...")
    data_path = 'data/online_shoppers_intention.csv'
    df = load_data(data_path)
    print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Phase 2: Preprocess data
    print("\nPhase 2: Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.fit_transform(df)
    X, y = prepare_features_target(df_processed)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Phase 3: Classification
    print("\nPhase 3: Training and evaluating classification models...")
    classifiers = ClassificationModels()
    classifiers.train_all(X_train, y_train)
    results_df = classifiers.evaluate_all(X_test, y_test)
    results_df.to_csv('reports/classification_results.csv', index=False)
    print("\nClassification results saved to reports/classification_results.csv")
    
    # Plot confusion matrices
    for model_name, cm in classifiers.confusion_matrices.items():
        safe_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')
        plot_confusion_matrix(cm, ['No Purchase', 'Purchase'], 
                            f'Confusion Matrix - {model_name}',
                            save_path=f'confusion_matrix_{safe_name}.png')
    
    # Plot model comparison
    plot_model_comparison(results_df.rename(columns={'F1-Score': 'f1-score', 'Accuracy': 'accuracy'}), 
                         metric='f1-score', save_path='model_comparison_f1.png')
    plot_model_comparison(results_df.rename(columns={'F1-Score': 'f1-score', 'Accuracy': 'accuracy'}), 
                         metric='accuracy', save_path='model_comparison_accuracy.png')
    
    # Phase 4: PCA
    print("\nPhase 4: Performing PCA analysis...")
    pca = PCAAnalyzer(n_components=2)
    X_pca = pca.fit_transform(X)
    
    print(f"\nExplained variance ratio: {pca.get_explained_variance_ratio()}")
    print(f"Total explained variance: {sum(pca.get_explained_variance_ratio()):.4f}")
    print(f"\nEigenvalues: {pca.get_eigenvalues()}")
    
    plot_pca_2d(X_pca, y, title='PCA 2D Projection with Class Labels', 
                save_path='pca_2d_classes.png')
    plot_explained_variance(pca.get_explained_variance_ratio(), 
                           save_path='pca_explained_variance.png')
    
    # Phase 5: K-Means
    print("\nPhase 5: Performing K-Means clustering...")
    kmeans = KMeansClustering()
    k_values, inertias = kmeans.elbow_method(X, max_k=10)
    plot_elbow_method(inertias, k_values, save_path='kmeans_elbow.png')
    
    optimal_k = 4
    print(f"\nUsing K = {optimal_k} for K-Means")
    kmeans.fit(X, n_clusters=optimal_k)
    kmeans_labels = kmeans.predict(X)
    
    plot_clusters_2d(X_pca, kmeans_labels, title=f'K-Means Clusters (K={optimal_k})', 
                    save_path='kmeans_clusters.png')
    
    # Phase 6: DBSCAN
    print("\nPhase 6: Performing DBSCAN clustering...")
    dbscan = DBSCANClustering(eps=1.5, min_samples=10)
    dbscan.fit(X)
    dbscan_labels = dbscan.get_labels()
    core_samples_mask = dbscan.get_core_samples_mask()
    
    n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise = list(dbscan_labels).count(-1)
    print(f"Estimated number of clusters: {n_clusters}")
    print(f"Estimated number of noise points: {n_noise}")
    
    plot_clusters_2d(X_pca, dbscan_labels, title='DBSCAN Clusters', 
                    save_path='dbscan_clusters.png')
    plot_dbscan_points(X_pca, dbscan_labels, core_samples_mask, 
                      save_path='dbscan_core_border_noise.png')
    
    print("\n" + "="*60)
    print("All phases completed successfully!")
    print("Results and visualizations saved to reports/ directory.")
    print("="*60)


if __name__ == "__main__":
    main()
