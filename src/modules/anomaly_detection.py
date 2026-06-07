import numpy as np
import pandas as pd
from typing import Dict, Any
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from src.modules.utils import setup_logger

logger = setup_logger(__name__)

class AnomalyDetector:
    """Class for statistical and ML-based anomaly detection techniques."""
    
    def __init__(self, contamination: float = 0.05):
        """
        Args:
            contamination (float): The proportion of outliers in the data set.
        """
        self.contamination = contamination
        self.models = {
            'Isolation_Forest': IsolationForest(contamination=self.contamination, random_state=42),
            'LOF': LocalOutlierFactor(contamination=self.contamination, novelty=True),
            'One_Class_SVM': OneClassSVM(nu=self.contamination),
            'DBSCAN': DBSCAN(eps=3.0, min_samples=10) # Parameters are arbitrary baselines
        }

    def detect_zscore(self, df: pd.DataFrame, threshold: float = 3.0) -> pd.Series:
        """Detect anomalies using Z-Score. Returns a boolean mask of anomalies."""
        logger.info(f"Running Z-Score anomaly detection (threshold={threshold})...")
        z_scores = np.abs(stats.zscore(df))
        # Anomaly if any feature has z_score > threshold
        return (z_scores > threshold).any(axis=1)

    def detect_iqr(self, df: pd.DataFrame) -> pd.Series:
        """Detect anomalies using Inter-Quartile Range (IQR)."""
        logger.info("Running IQR anomaly detection...")
        Q1 = df.quantile(0.25)
        Q3 = df.quantile(0.75)
        IQR = Q3 - Q1
        
        # Condition for outliers
        outlier_condition = ((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR)))
        return outlier_condition.any(axis=1)

    def fit_predict_ml(self, model_name: str, df: pd.DataFrame) -> pd.Series:
        """
        Fit and predict using scikit-learn anomaly models.
        Returns 1 for anomaly, 0 for normal, aiming to match conventional binary logic.
        (Sklearn return -1 for anomaly, 1 for normal).
        """
        logger.info(f"Running ML anomaly detection: {model_name}...")
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not supported.")
            
        model = self.models[model_name]
        
        if model_name == 'DBSCAN':
            # DBSCAN doesn't have a separate predict method. -1 means noise.
            preds = model.fit_predict(df)
            anomalies = (preds == -1).astype(int)
        else:
            model.fit(df)
            preds = model.predict(df)
            # Convert sklearn standard (-1 anomaly, 1 normal) to (1 anomaly, 0 normal)
            anomalies = (preds == -1).astype(int)
            
        return pd.Series(anomalies, index=df.index, name=f'{model_name}_Anomaly')
        
    def evaluate_unsupervised(self, true_binary_labels: pd.Series, pred_anomalies: pd.Series) -> Dict[str, float]:
        """
        Evaluate an unsupervised model if ground truth is available (for academic purposes).
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        return {
            'Accuracy': accuracy_score(true_binary_labels, pred_anomalies),
            'Precision': precision_score(true_binary_labels, pred_anomalies, zero_division=0),
            'Recall': recall_score(true_binary_labels, pred_anomalies, zero_division=0),
            'F1_Score': f1_score(true_binary_labels, pred_anomalies, zero_division=0)
        }
