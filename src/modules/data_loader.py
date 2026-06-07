import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional
from src.modules.utils import setup_logger, ThreatDetectionException

logger = setup_logger(__name__)

class DataLoader:
    """Class responsible for loading and sampling the dataset safely."""
    
    def __init__(self, data_path: str = "data/cicids2017.csv"):
        self.data_path = data_path
        
    def load_data(self, sample_frac: float = 0.1, random_state: int = 42) -> pd.DataFrame:
        """
        Loads the dataset if it exists. If not, generates a highly realistic 
        synthetic dataset for testing the pipeline out-of-the-box.
        
        Args:
            sample_frac (float): Fraction of data to sample (avoids memory crash).
            random_state (int): Random seed for reproducibility.
            
        Returns:
            pd.DataFrame: The loaded (or generated) dataset.
        """
        if os.path.exists(self.data_path):
            logger.info(f"Loading dataset from {self.data_path}...")
            try:
                # Load with sampling to save memory
                # Reading chunk by chunk or using sample directly if small enough.
                # Here we assume it can be read into memory or we use an iterator.
                df = pd.read_csv(self.data_path)
                
                logger.info(f"Original dataset shape: {df.shape}")
                
                if sample_frac < 1.0:
                    df = df.sample(frac=sample_frac, random_state=random_state)
                    logger.info(f"Down-sampled dataset shape: {df.shape}")
                
                # Standardize column names (CICIDS2017 often has leading spaces)
                df.columns = df.columns.str.strip()
                
                return df
                
            except Exception as e:
                logger.error(f"Failed to load dataset: {str(e)}")
                raise ThreatDetectionException(f"Error loading dataset from {self.data_path}: {e}")
        else:
            logger.warning(f"Dataset not found at {self.data_path}. Generating realistic synthetic sample data.")
            return self._generate_synthetic_data()
            
    def _generate_synthetic_data(self, num_samples: int = 5000) -> pd.DataFrame:
        """Generates a synthetic subset mimicking CICIDS2017 for testing."""
        np.random.seed(42)
        
        data = {
            'Destination Port': np.random.choice([80, 443, 22, 21, 53, 3389], num_samples),
            'Flow Duration': np.abs(np.random.normal(10000, 50000, num_samples)),
            'Total Fwd Packets': np.random.poisson(10, num_samples),
            'Total Backward Packets': np.random.poisson(10, num_samples),
            'Total Length of Fwd Packets': np.abs(np.random.normal(500, 2000, num_samples)),
            'Total Length of Bwd Packets': np.abs(np.random.normal(500, 3000, num_samples)),
            'Fwd Packet Length Max': np.abs(np.random.normal(200, 100, num_samples)),
            'Fwd Packet Length Min': np.abs(np.random.normal(40, 20, num_samples)),
            'Fwd Packet Length Mean': np.abs(np.random.normal(100, 50, num_samples)),
            'Bwd Packet Length Max': np.abs(np.random.normal(300, 150, num_samples)),
            'Bwd Packet Length Min': np.abs(np.random.normal(40, 20, num_samples)),
            'Bwd Packet Length Mean': np.abs(np.random.normal(150, 70, num_samples)),
            'Flow Bytes/s': np.abs(np.random.normal(1000, 5000, num_samples)),
            'Flow Packets/s': np.abs(np.random.normal(100, 500, num_samples)),
            'Label': np.random.choice(
                ['BENIGN', 'DoS Hulk', 'PortScan', 'DDoS', 'FTP-Patator', 'SSH-Patator', 'Web Attack'], 
                num_samples, p=[0.7, 0.1, 0.05, 0.05, 0.03, 0.03, 0.04]
            )
        }
        
        df = pd.DataFrame(data)
        # Introduce some missing values and duplicates for preprocessing testing
        df.loc[np.random.choice(df.index, 50), 'Flow Bytes/s'] = np.nan
        df = pd.concat([df, df.iloc[:10]]).reset_index(drop=True)
        
        logger.info(f"Synthetic dataset generated with shape: {df.shape}")
        return df

    @staticmethod
    def get_download_instructions() -> str:
        """Returns instructions for downloading the real CICIDS2017 dataset."""
        return '''
        To use the real CICIDS2017 dataset:
        1. Go to the Canadian Institute for Cybersecurity website or Kaggle (e.g. `kaggle datasets download -d cicdataset/cicids2017`).
        2. Download the CSV files (MachineLearningCSV.zip).
        3. Extract and merge the CSV files, or use the single combined CSV.
        4. Place the combined file at `data/cicids2017.csv` in this project.
        '''
