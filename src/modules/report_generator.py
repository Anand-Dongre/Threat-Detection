from fpdf import FPDF
import pandas as pd
import tempfile
from typing import Dict, Any
from src.modules.utils import setup_logger
import os

logger = setup_logger(__name__)

class ReportGenerator:
    """Class for generating PDF executive summaries for Threat Detection."""
    
    def __init__(self, title: str = "Cybersecurity Threat Detection Report"):
        self.title = title
        
    def _create_base_pdf(self) -> FPDF:
        pdf = FPDF()
        pdf.add_page()
        
        # Header
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, self.title, ln=True, align='C')
        pdf.ln(10)
        
        return pdf

    def generate_executive_summary(self, 
                                   system_stats: Dict[str, Any],
                                   model_performance: pd.DataFrame,
                                   output_path: str = "threat_report.pdf") -> str:
        """
        Generates a PDF report containing high-level stats and model performance.
        Returns the path to the saved PDF.
        """
        logger.info(f"Generating PDF report to {output_path}...")
        pdf = self._create_base_pdf()
        
        # Section 1: Executive Overview
        pdf.set_font("Arial", 'B', 14)
        pdf.cell(0, 10, "1. Executive Overview", ln=True)
        pdf.set_font("Arial", '', 12)
        pdf.multi_cell(0, 10, 
                       f"The threat detection system analyzed a dataset of {system_stats.get('total_records', 'N/A')} records. "
                       f"Overall, {system_stats.get('anomaly_count', 'N/A')} anomalies were detected representing "
                       f"{system_stats.get('anomaly_percentage', 'N/A')}% of the network traffic.")
        pdf.ln(5)
        
        # Section 2: Model Performance Comparison
        pdf.set_font("Arial", 'B', 14)
        pdf.cell(0, 10, "2. Supervised Model Performance", ln=True)
        pdf.ln(5)
        
        # Table Header
        pdf.set_font("Arial", 'B', 10)
        col_width = pdf.w / 5.5
        headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score']
        for h in headers:
            pdf.cell(col_width, 10, h, border=1, align='C')
        pdf.ln()
        
        # Table Content
        pdf.set_font("Arial", '', 10)
        if not model_performance.empty:
            for _, row in model_performance.iterrows():
                pdf.cell(col_width, 10, str(row['Model']), border=1)
                pdf.cell(col_width, 10, f"{row.get('Accuracy', 0):.4f}", border=1, align='C')
                pdf.cell(col_width, 10, f"{row.get('Precision', 0):.4f}", border=1, align='C')
                pdf.cell(col_width, 10, f"{row.get('Recall', 0):.4f}", border=1, align='C')
                pdf.cell(col_width, 10, f"{row.get('F1_Score', 0):.4f}", border=1, align='C')
                pdf.ln()
        
        pdf.ln(10)
        
        # Section 3: Recommendations based on top model
        best_model_row = model_performance.iloc[0] if not model_performance.empty else None
        
        pdf.set_font("Arial", 'B', 14)
        pdf.cell(0, 10, "3. System Recommendations", ln=True)
        pdf.set_font("Arial", '', 12)
        if best_model_row is not None:
            best_model_name = best_model_row['Model']
            pdf.multi_cell(0, 10, f"Recommendation: Deploy the {best_model_name} model for real-time threat monitoring "
                                f"due to its top F1-Score of {best_model_row.get('F1_Score', 0):.4f}. It offers the best balance "
                                f"between false positives and false negatives.")
        else:
            pdf.multi_cell(0, 10, "No model performance data available to generate recommendations.")
            
        pdf.output(output_path)
        return output_path
