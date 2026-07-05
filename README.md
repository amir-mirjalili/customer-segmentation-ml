# Customer Segmentation and Purchase Prediction System

A complete end-to-end machine learning project demonstrating classification, clustering, and dimensionality reduction techniques.

## Project Overview

This project implements a customer segmentation and purchase prediction system using the Online Shoppers Intention dataset. It covers key machine learning concepts taught in university courses, including data preprocessing, feature engineering, multiple classification algorithms, PCA, K-Means, and DBSCAN clustering.

## Tech Stack

- Python 3.13+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- Jupyter Notebook
- uv (dependency management)

## Dataset

The project uses the [Online Shoppers Intention Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+Dataset) from the UCI Machine Learning Repository. The dataset contains feature vectors belonging to 12,330 online shopping sessions.

## Installation

### Using uv (recommended)

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
cd customer-segmentation-ml
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Using pip

```bash
cd customer-segmentation-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project Structure

```
customer-segmentation-ml/
├── data/                          # Dataset directory
│   └── online_shoppers_intention.csv
├── notebooks/                     # Jupyter notebooks
├── src/                           # Source code
│   ├── preprocessing.py           # Data preprocessing module
│   ├── visualization.py           # Visualization functions
│   ├── classification.py          # Classification models
│   ├── clustering.py              # Clustering algorithms
│   ├── pca_analysis.py            # PCA analysis
│   └── utils.py                   # Utility functions
├── reports/                       # Reports and figures
│   └── figures/
├── requirements.txt
├── pyproject.toml
├── README.md
└── main.py                        # Main entry point
```

## Running Instructions

### Run the complete pipeline

```bash
cd customer-segmentation-ml
python main.py
```

### Launch Jupyter Notebook

```bash
cd customer-segmentation-ml
jupyter notebook
```

Then open the notebook in the `notebooks/` directory.

## Features Implemented

### 1. Classification Models
- Logistic Regression
- KNN (K=3, 5, 7)
- Linear SVM
- RBF SVM
- Random Forest
- AdaBoost

### 2. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 3. Dimensionality Reduction
- PCA (Principal Component Analysis)
- 2D visualization
- Explained variance analysis

### 4. Clustering
- K-Means with Elbow Method
- DBSCAN
- Cluster visualization
- Core/Border/Noise point identification

## License

MIT License
