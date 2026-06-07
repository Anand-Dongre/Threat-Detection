import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
import tempfile
from sklearn.model_selection import train_test_split

from src.modules.data_loader import DataLoader
from src.modules.preprocess import DataPreprocessor
from src.modules.eda import EDAVisualizer
from src.modules.anomaly_detection import AnomalyDetector
from src.modules.classification import ThreatClassifier
from src.modules.report_generator import ReportGenerator
from src.modules.utils import setup_logger

logger = setup_logger(__name__)

st.set_page_config(page_title="Threat Intelligence Platform", layout="wide")

@st.cache_resource
def load_and_preprocess_data():
    dl = DataLoader()
    raw_df = dl.load_data(sample_frac=1.0) # Small sample generated if no CSV
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(raw_df)
    
    # We will need standard target encoded for classification
    # For anomaly detection, we use features
    X_scaled, y_encoded = preprocessor.transform(df_clean, fit=True)
    return raw_df, df_clean, X_scaled, y_encoded, preprocessor

def main():
    st.sidebar.image("https://img.icons8.com/color/150/000000/cyber-security.png", width=100)
    st.sidebar.title("Threat Analytics System")
    st.sidebar.markdown("---")
    
    pages = ["Overview & EDA", "Anomaly Detection", "Supervised ML", "Reporting"]
    choice = st.sidebar.radio("Navigation", pages)
    
    st.sidebar.markdown("---")
    
    st.title("Threat Intelligence Platform")
    
    with st.spinner("Loading and preprocessing dataset..."):
        try:
            raw_df, df_clean, X_scaled, y_encoded, prep = load_and_preprocess_data()
        except Exception as e:
            st.error(f"Error loading system: {e}")
            return
            
    if choice == "Overview & EDA":
        st.header("Exploratory Data Analysis")
        st.write("In-depth analysis of the CICIDS2017 Dataset.")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", f"{len(df_clean):,}")
        
        attack_count = len(df_clean[df_clean['Label'] != 'BENIGN'])
        col2.metric("Total Malicious Flows", f"{attack_count:,}")
        col3.metric("Features Extracted", f"{X_scaled.shape[1]}")
        
        st.markdown("### Attack Type Distribution")
        fig1 = EDAVisualizer.plot_attack_distribution(df_clean)
        st.plotly_chart(fig1, use_container_width=True)
        
        st.markdown("### Feature Correlation Heatmap")
        fig2 = EDAVisualizer.plot_correlation_heatmap(df_clean)
        st.plotly_chart(fig2, use_container_width=True)
        
        st.markdown("### System Statistics")
        st.dataframe(EDAVisualizer.generate_statistical_summary(df_clean).head(10))

    elif choice == "Anomaly Detection":
        st.header("Unsupervised Anomaly Detection")
        st.markdown("Detecting Zero-Day attacks using advanced statistical and ML bounds.")
        
        algo = st.selectbox("Select Anomaly Algorithm", ["Isolation Forest", "Local Outlier Factor", "Z-Score"])
        
        if st.button("Run Detection"):
            detector = AnomalyDetector()
            with st.spinner(f"Running {algo}..."):
                if algo == "Z-Score":
                    anomalies = detector.detect_zscore(X_scaled)
                elif algo == "Isolation Forest":
                    anomalies = detector.fit_predict_ml('Isolation_Forest', X_scaled)
                elif algo == "Local Outlier Factor":
                    anomalies = detector.fit_predict_ml('LOF', X_scaled)
                    
                total_anomalies = anomalies.sum()
                st.success("Analysis Complete!")
                st.metric(label="Anomalies Detected", value=f"{total_anomalies:,}")
                st.write(f"Anomaly Rate: **{(total_anomalies/len(X_scaled))*100:.2f}%**")
                
                # Adding Threat Severity Score concept
                st.markdown("### Threat Severity Scoring")
                severity = "HIGH" if total_anomalies/len(X_scaled) > 0.3 else ("MEDIUM" if total_anomalies/len(X_scaled) > 0.1 else "LOW")
                color = "red" if severity == "HIGH" else ("orange" if severity == "MEDIUM" else "green")
                st.markdown(f"Current System Risk Categorization: <span style='color:{color}; font-size: 20px; font-weight:bold;'>{severity}</span>", unsafe_allow_html=True)

    elif choice == "Supervised ML":
        st.header("Supervised Classification & Explainable AI")
        
        st.write("Evaluating Random Forest, XGBoost, Logistic Regression, and Decision Trees.")
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42)
        
        if st.button("Train and Compare Models"):
            with st.spinner("Training classification models..."):
                cls_model = ThreatClassifier()
                cls_model.train_all(X_train, y_train)
                
                results_df = cls_model.compare_models(X_test, y_test)
                st.markdown("### Model Comparison Matrix")
                st.dataframe(results_df.style.highlight_max(subset=['F1_Score'], color='lightgreen'))
                
                best_model_name = results_df.iloc[0]['Model']
                st.success(f"Champion Model: **{best_model_name}** automatically selected for interpretation.")
                
                # SHAP Explainability
                if best_model_name in ['Random_Forest', 'XGBoost', 'Decision_Tree']:
                    st.markdown("### Explainable AI (SHAP Feature Importance)")
                    model = cls_model.trained_models[best_model_name]
                    # Compute SHAP on a smaller subset to save time
                    sample_X = X_test.sample(min(200, len(X_test)), random_state=42)
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample_X)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    # Handle binary vs multi-class shap values
                    if isinstance(shap_values, list):
                        shap.summary_plot(shap_values[1], sample_X, plot_type="bar", show=False)
                    else:
                        shap.summary_plot(shap_values, sample_X, plot_type="bar", show=False)
                    st.pyplot(fig)
                else:
                    st.warning("SHAP visualization only configured for tree-based models in this demo.")

    elif choice == "Reporting":
        st.header("Executive Reporting")
        st.write("Generate comprehensive threat summaries for offline analysis.")
        
        if st.button("Generate PDF Report"):
            with st.spinner("Compiling insights..."):
                X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42)
                cls_model = ThreatClassifier()
                cls_model.train_all(X_train, y_train)
                perf_df = cls_model.compare_models(X_test, y_test)
                
                stats = {
                    'total_records': len(df_clean),
                    'anomaly_count': len(df_clean[df_clean['Label'] != 'BENIGN']),
                    'anomaly_percentage': round(len(df_clean[df_clean['Label'] != 'BENIGN']) / len(df_clean) * 100, 2)
                }
                
                rg = ReportGenerator()
                pdf_path = rg.generate_executive_summary(stats, perf_df)
                
                with open(pdf_path, "rb") as pdf_file:
                    PDFbyte = pdf_file.read()

                st.success("Report generated successfully!")
                st.download_button(label="Download PDF Report", 
                                   data=PDFbyte, 
                                   file_name="Threat_Detection_Report.pdf", 
                                   mime='application/octet-stream')

if __name__ == "__main__":
    main()
