import pandas as pd
import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
from typing import Dict, Any, List
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from src.modules.utils import setup_logger

logger = setup_logger(__name__)

class ThreatClassifier:
    """Supervised Classification models for Threat Detection."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {
            'Logistic_Regression': LogisticRegression(max_iter=1000, random_state=self.random_state),
            'Decision_Tree': DecisionTreeClassifier(random_state=self.random_state),
            'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1),
            'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=self.random_state)
        }
        self.trained_models = {}

    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train all initialized classification models."""
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
        logger.info("All supervised models trained successfully.")

    def evaluate_model(self, model_name: str, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate a specific trained model."""
        if model_name not in self.trained_models:
            raise KeyError(f"Model {model_name} is not trained yet.")
            
        model = self.trained_models[model_name]
        logger.info(f"Evaluating {model_name}...")
        
        y_pred = model.predict(X_test)
        
        # Try to get probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)
            
            # Binary vs multi-class handling for roc_auc
            if len(np.unique(y_test)) == 2:
                # Binary classification
                auc = roc_auc_score(y_test, y_prob[:, 1])
            else:
                # Multi-class
                try:
                    auc = roc_auc_score(pd.get_dummies(y_test), y_prob, multi_class='ovr')
                except ValueError:
                    auc = np.nan
        else:
            auc = np.nan

        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'F1_Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'ROC_AUC': auc,
            'Confusion_Matrix': confusion_matrix(y_test, y_pred)
        }
        return metrics

    def compare_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """Returns a DataFrame comparing the performance of all trained models."""
        results = []
        for name in self.trained_models.keys():
            m = self.evaluate_model(name, X_test, y_test)
            results.append({
                'Model': name,
                'Accuracy': m['Accuracy'],
                'Precision': m['Precision'],
                'Recall': m['Recall'],
                'F1_Score': m['F1_Score'],
                'ROC_AUC': m['ROC_AUC']
            })
        return pd.DataFrame(results).sort_values(by='F1_Score', ascending=False)
        
    def plot_confusion_matrix(self, conf_matrix: np.ndarray, labels: List[str], title: str) -> go.Figure:
        """Plots an interactive confusion matrix using Plotly Figure Factory."""
        fig = ff.create_annotated_heatmap(
            z=conf_matrix,
            x=labels,
            y=labels,
            colorscale='Blues',
            showscale=True
        )
        fig.update_layout(title_text=title, xaxis_title='Predicted', yaxis_title='Actual')
        return fig
