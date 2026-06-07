import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Any
from src.modules.utils import setup_logger

logger = setup_logger(__name__)

class EDAVisualizer:
    """Class for generating EDA plots using Plotly, Seaborn, and Matplotlib."""
    
    @staticmethod
    def plot_attack_distribution(df: pd.DataFrame, label_col: str = 'Label') -> go.Figure:
        """Plots the distribution of different attack types."""
        logger.info("Generating attack distribution plot...")
        counts = df[label_col].value_counts().reset_index()
        counts.columns = ['Attack Type', 'Count']
        
        fig = px.bar(
            counts, x='Attack Type', y='Count', 
            color='Attack Type', text='Count',
            title='Distribution of Attack Types',
            template='plotly_white'
        )
        fig.update_traces(textposition='outside')
        return fig
        
    @staticmethod
    def plot_correlation_heatmap(df: pd.DataFrame, max_features: int = 15) -> go.Figure:
        """Plots a correlation heatmap for the top numeric features."""
        logger.info("Generating correlation heatmap...")
        num_df = df.select_dtypes(include=[np.number])
        
        # Select top features with highest variance to keep heatmap readable
        variances = num_df.var().sort_values(ascending=False)
        top_features = variances.head(max_features).index
        
        corr_matrix = num_df[top_features].corr()
        
        fig = px.imshow(
            corr_matrix, 
            text_auto=".2f", 
            aspect="auto",
            title=f"Correlation Heatmap (Top {max_features} varying features)",
            color_continuous_scale="RdBu_r"
        )
        return fig
        
    @staticmethod
    def plot_feature_distribution(df: pd.DataFrame, 
                                 feature: str, 
                                 label_col: str = 'Label',
                                 top_n_classes: int = 3) -> go.Figure:
        """Plots the distribution of a specific feature grouped by the top classes."""
        logger.info(f"Generating distribution plot for feature: {feature}")
        
        # Filter top N classes to avoid clutter
        top_classes = df[label_col].value_counts().head(top_n_classes).index
        filtered_df = df[df[label_col].isin(top_classes)]
        
        fig = px.box(
            filtered_df, x=label_col, y=feature, color=label_col,
            title=f"Distribution of {feature} by Class",
            template='plotly_white'
        )
        return fig

    @staticmethod
    def generate_statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
        """Returns statistical summary of numerical columns."""
        return df.describe().T
