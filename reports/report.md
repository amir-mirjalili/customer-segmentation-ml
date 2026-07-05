# Customer Segmentation and Purchase Prediction System

## 1. Introduction

This report presents a complete end-to-end machine learning project for customer segmentation and purchase prediction using the Online Shoppers Intention dataset. The project demonstrates key machine learning concepts taught in university courses, including data preprocessing, classification, dimensionality reduction, and clustering.

## 2. Problem Statement

The goal of this project is twofold:
1. Predict whether a customer will make a purchase (binary classification)
2. Segment customers into distinct groups (clustering)

## 3. Dataset Description

The Online Shoppers Intention dataset contains 12,330 samples with 18 attributes:
- **Numerical features**: Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay
- **Categorical features**: Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend
- **Target variable**: Revenue (boolean indicating whether a purchase was made)

## 4. Methodology

### 4.1 Data Preprocessing
- **Missing Values**: Handled using most frequent imputation
- **Categorical Variables**: Encoded using LabelEncoder
- **Feature Scaling**: StandardScaler applied to numerical features
- **Train/Test Split**: 70% training, 30% testing, stratified

### 4.2 Classification Models
The following models were implemented and compared:
- Logistic Regression
- K-Nearest Neighbors (K=3, 5, 7)
- Support Vector Machine (Linear and RBF kernels)
- Random Forest
- AdaBoost

### 4.3 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 4.4 Dimensionality Reduction
- Principal Component Analysis (PCA) to 2 dimensions

### 4.5 Clustering
- K-Means with Elbow Method for optimal K selection
- DBSCAN with eps=1.5 and min_samples=10

## 5. Model Implementation

The project follows a modular structure with separate components for:
- Data preprocessing
- Visualization
- Classification
- Clustering
- PCA analysis

## 6. Results

(Note: Actual results will be generated when running the main script)

## 7. Conclusions

This project successfully demonstrates a complete machine learning pipeline covering all key concepts taught in university courses. The modular, well-documented code makes it suitable for educational purposes.
