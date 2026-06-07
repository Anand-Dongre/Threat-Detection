# Threat Detection Using Data Analytics and Machine Learning

## Overview

Welcome to the **Intelligent Cyber Threat Detection System**, a robust and modular Machine Learning pipeline built to analyze network security logs and identify anomalous behaviors in real-time. Designed specifically to handle large-scale network data like the **CICIDS2017** dataset, this project implements both Unsupervised Anomaly Detection (Z-score, Isolation Forest, Local Outlier Factor) and Supervised Classification (Random Forest, XGBoost, etc.) to detect various network intrusions including DDoS, Web Attacks, and PortScans.

The system encapsulates high standards of software engineering, leveraging Object-Oriented paradigms, structured logging, intelligent data-sampling for resource management, and state-of-the-art Explainable AI (SHAP) methodologies, all wrapped inside a sleek Streamlit real-time dashboard.

## System Architecture

```mermaid
graph TD;
    A[Raw Network Traffic / CSV] --> B[Data Loader & Sub-Sampling];
    B --> C[Data Preprocessing];
    C --> D[StandardScaler & LabelEncoder];
    
    D --> E[Exploratory Data Analysis];
    E --> F[Plotly & Seaborn Viz];
    
    D --> G[Anomaly Detection - Unsupervised];
    G --> H(Isolation Forest, LOF, Z-Score);
    
    D --> I[Threat Classification - Supervised];
    I --> J(Random Forest, XGBoost, Logistic Reg);
    
    H --> K[Explainable AI - SHAP];
    J --> K;
    
    K --> L[Streamlit Dashboard & Alerts];
    L --> M[Automated Report Generator - FPDF];
```

## Setup & Deployment Guide

### Prerequisites
- Python 3.10+
- Git

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/threat-detection.git
cd threat-detection
pip install -r requirements.txt
```

### 2. Dataset Acquisition
Due to the massive size of the CICIDS2017 dataset, we provide a synthetic data generator out of the box so you can run the dashboard immediately. 

To use the real dataset:
1. Visit the [CICIDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) or Kaggle (`kaggle datasets download -d cicdataset/cicids2017`).
2. Download the CSV files (MachineLearningCSV.zip).
3. Extract and combine the files if necessary. 
4. Place the file at `data/cicids2017.csv` in the root of this project.

### 3. Running the Dashboard
```bash
streamlit run dashboard.py
```

## Features

- **Robust Preprocessing Pipeline**: Handles missing data, dropping infinities, scaling numerical distributions, and categorical encodings automatically.
- **Deep EDA Framework**: High-res Interactive Plotly data visualizations plotting distribution disparities and identifying correlations.
- **Double-edged Engine**: Couples pure Anomaly Detection (`OneClassSVM`, `DBSCAN`) for zero-day threats, alongside Supervised Models for pattern-based intrusion recognition.
- **Explainable AI**: Features SHAP tree explainers indicating exactly which packet lengths or payload metrics triggered security alerts.
- **Exporting**: Features raw PDF generation providing instantaneous executive summaries for security teams.

## Advanced Concepts Included (DRDO Ready)
- Extensible OOP codebase.
- Defensive memory protection via intelligent under-sampling.
- Multi-threaded processing capabilities built into Sklearn configurations.
- Threat severity scoring implementations based on anomaly volume.
