import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple
from src.modules.utils import setup_logger, ThreatDetectionException

logger = setup_logger(__name__)

class DataPreprocessor:
    """Class responsible for cleaning, encoding, and scaling the data."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.numeric_features = []
        self.is_fitted = False
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes duplicates and handles missing/infinite values."""
        logger.info("Starting data cleaning process...")
        df_clean = df.copy()
        
        # Remove duplicates
        initial_len = len(df_clean)
        df_clean.drop_duplicates(inplace=True)
        logger.info(f"Dropped {initial_len - len(df_clean)} duplicate rows.")
        
        # Replace infinite values with NaN
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Drop or fill NaN
        missing_count = df_clean.isna().sum().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing/inf values. Imputing with median.")
            # For simplicity, filling numeric missing with median
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
            
            # Any remaining NaNs (e.g. categorical) drop
            df_clean.dropna(inplace=True)
            
        logger.info(f"Data cleaning complete. New shape: {df_clean.shape}")
        return df_clean

    def transform(self, df: pd.DataFrame, target_col: str = 'Label', fit: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Encodes target variable, scales numerical features.
        
        Args:
            df: Cleaned dataframe.
            target_col: Name of the label column.
            fit: Whether to fit the scaler/encoder (True for train, False for test).
            
        Returns:
            X_scaled: Scaled feature dataframe.
            y_encoded: Encoded target series.
        """
        logger.info(f"Applying transformations (fit={fit})...")
        
        if target_col not in df.columns:
            raise ThreatDetectionException(f"Target column '{target_col}' not found in dataframe.")
            
        y = df[target_col]
        X = df.drop(columns=[target_col])
        
        # Feature Engineering: Select numeric types
        self.numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if fit:
            y_encoded = self.label_encoder.fit_transform(y)
            X_scaled_array = self.scaler.fit_transform(X[self.numeric_features])
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ThreatDetectionException("Preprocessor must be fitted before calling transform with fit=False.")
            # Handle unknown labels gracefully in testing
            # (In production, a more robust unknown-class handler is needed)
            y_encoded = y.map(lambda s: self.label_encoder.transform([s])[0] if s in self.label_encoder.classes_ else -1)
            X_scaled_array = self.scaler.transform(X[self.numeric_features])
            
        X_scaled = pd.DataFrame(X_scaled_array, columns=self.numeric_features, index=X.index)
        
        logger.info("Transformation complete.")
        return X_scaled, pd.Series(y_encoded, index=y.index, name=target_col)
        
    def get_binary_labels(self, y: pd.Series, benign_label: str = 'BENIGN') -> pd.Series:
        """
        Converts multiclass labels to binary (0: Normal, 1: Attack).
        Assumes y is still string format (before label encoding).
        """
        return (y != benign_label).astype(int)
