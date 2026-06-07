import logging
import os
import sys
from typing import Optional

def setup_logger(name: str, log_file: Optional[str] = "threat_detection.log", level: int = logging.INFO) -> logging.Logger:
    """
    Sets up a logger with standard formatting for the project.
    
    Args:
        name (str): Name of the logger.
        log_file (Optional[str]): Path to the output log file.
        level (int): Logging level.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if logger.hasHandlers():
        logger.handlers.clear()
        
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)) or '.', exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger

class ThreatDetectionException(Exception):
    """Custom exception class for Threat Detection modules."""
    pass
