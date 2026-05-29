import streamlit as st
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import joblib
from tensorflow.keras.models import load_model
import numpy as np
from test_model import load_saved_model, main as test_model_main
from train_and_save_model import main as train_model_main

# Configure the page
st.set_page_config(
    page_title="Zero-Day Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-size: 1.1em;
        background-color: #262730;
        color: #FAFAFA;
    }
    .metric-card {
        background-color: #262730;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        margin: 10px;
        color: #FAFAFA;
    }
    .header {
        color: #FAFAFA;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .subheader {
        color: #FAFAFA;
        font-size: 1.5em;
        margin-bottom: 1em;
    }
    .objective-card {
        background-color: #262730;
        border-radius: 10px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        border: 1px solid #1E2028;
        color: #FAFAFA;
    }
    .objective-title {
        color: #FF4B4B;
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 15px;
        border-bottom: 2px solid #FF4B4B;
        padding-bottom: 8px;
    }
    .achievement {
        margin-left: 25px;
        margin-bottom: 10px;
        font-size: 16px;
        color: #FAFAFA;
    }
    .metric-highlight {
        color: #00CC66;
        font-weight: bold;
        font-size: 18px;
        background-color: rgba(0, 204, 102, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
    }
    .tech-tag {
        background-color: #FF4B4B;
        color: #FAFAFA;
        padding: 4px 12px;
        border-radius: 15px;
        font-size: 14px;
        margin-right: 8px;
        margin-bottom: 5px;
        display: inline-block;
        font-weight: 500;
    }
    .achievement-header {
        font-weight: 600;
        color: #FAFAFA;
        margin-bottom: 8px;
        font-size: 18px;
    }
    .achievement-list {
        list-style-type: none;
        padding-left: 0;
    }
    .achievement-item {
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        color: #FAFAFA;
    }
    .check-mark {
        color: #00CC66;
        font-size: 20px;
        margin-right: 8px;
    }
    .metric-row {
        display: flex;
        align-items: center;
        margin-bottom: 5px;
    }
    .metric-label {
        min-width: 150px;
        color: #A3A8B8;
    }
    </style>
""", unsafe_allow_html=True)

def check_model_exists():
    """Check if the model files exist"""
    model_dir = 'saved_models/ensemble_model'
    required_files = [
        'autoencoder.keras',
        'random_forest.joblib',
        'isolation_forest.joblib',
        'scaler.joblib',
        'thresholds.json',
        'feature_columns.json'
    ]
    
    if not os.path.exists(model_dir):
        return False
    
    for file in required_files:
        if not os.path.exists(os.path.join(model_dir, file)):
            return False
    
    return True

def load_test_results():
    """Load test results from the CSV file"""
    try:
        results_df = pd.read_csv('detection_results.csv')
        
        # Check if the dataframe is empty
        if results_df.empty:
            return None
            
        # If the data is in long format (Metric, Value columns)
        if 'Metric' in results_df.columns and 'Value' in results_df.columns:
            # Pivot the data to wide format
            results_df = results_df.pivot_table(
                index=['Day', 'Attack Type'],
                columns='Metric',
                values='Value',
                aggfunc='first'
            ).reset_index()
        
        # Ensure all required columns exist
        required_columns = ['Day', 'Attack Type', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC Score']
        for col in required_columns:
            if col not in results_df.columns:
                if col in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC Score']:
                    results_df[col] = 0.0  # Default value for missing metrics
                else:
                    results_df[col] = 'Unknown'  # Default value for missing categorical columns
        
        return results_df
    except Exception as e:
        st.error(f"Error loading results: {str(e)}")
        return None

def plot_metrics(results_df):
    """Create interactive plots for the metrics"""
    try:
        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["Daily Performance", "Attack Type Analysis", "Overall Metrics"])
        
        with tab1:
            # Daily metrics line chart
            daily_metrics = results_df[results_df['Attack Type'] == 'Overall'].copy()
            
            if len(daily_metrics) > 0:
                fig = go.Figure()
                
                metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC Score']
                colors = ['#3498db', '#2ecc71', '#e74c3c', '#f1c40f', '#9b59b6']
                
                for metric, color in zip(metrics, colors):
                    fig.add_trace(go.Scatter(
                        x=daily_metrics['Day'],
                        y=daily_metrics[metric],
                        name=metric,
                        line=dict(color=color, width=2),
                        mode='lines+markers'
                    ))
                
                fig.update_layout(
                    title='Daily Detection Performance',
                    xaxis_title='Day',
                    yaxis_title='Score',
                    height=500,
                    template='plotly_white',
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    )
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No daily performance data available")
        
        with tab2:
            # Attack type analysis
            attack_metrics = results_df[results_df['Attack Type'] != 'Overall'].copy()
            
            if len(attack_metrics) > 0:
                fig = go.Figure()
                
                metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
                colors = ['#3498db', '#2ecc71', '#e74c3c', '#f1c40f']
                
                for metric, color in zip(metrics, colors):
                    fig.add_trace(go.Bar(
                        x=attack_metrics['Attack Type'],
                        y=attack_metrics[metric],
                        name=metric,
                        marker_color=color
                    ))
                
                fig.update_layout(
                    title='Attack Type Performance Analysis',
                    xaxis_title='Attack Type',
                    yaxis_title='Score',
                    barmode='group',
                    height=500,
                    template='plotly_white'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No attack type analysis data available")
        
        with tab3:
            # Overall metrics cards
            overall_metrics = results_df[results_df['Attack Type'] == 'Overall']
            
            if len(overall_metrics) > 0:
                col1, col2, col3, col4, col5 = st.columns(5)
                
                metrics_mapping = {
                    col1: ("Overall Accuracy", "Accuracy"),
                    col2: ("Overall Precision", "Precision"),
                    col3: ("Overall Recall", "Recall"),
                    col4: ("Overall F1 Score", "F1 Score"),
                    col5: ("Overall ROC-AUC", "ROC-AUC Score")
                }
                
                for col, (label, metric) in metrics_mapping.items():
                    with col:
                        value = overall_metrics[metric].mean()
                        st.metric(
                            label=label,
                            value=f"{value:.2%}" if not pd.isna(value) else "N/A",
                            delta=None
                        )
            else:
                st.warning("No overall metrics available")
    
    except Exception as e:
        st.error(f"Error plotting metrics: {str(e)}")
        st.exception(e)

def load_log_file(filename):
    """Load and return the contents of a log file"""
    try:
        with open(filename, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error loading log file: {str(e)}"

def show_full_screen_logs(title, logs):
    """Display logs in a full-screen container"""
    with st.expander(title, expanded=True):
        # Custom CSS for full-screen container
        st.markdown("""
            <style>
            .stExpander {
                min-height: 80vh !important;
            }
            .streamlit-expanderContent {
                height: calc(80vh - 40px);
                overflow-y: auto;
            }
            .log-container {
                background-color: #1e1e1e;
                color: #d4d4d4;
                padding: 20px;
                border-radius: 5px;
                font-family: 'Courier New', Courier, monospace;
                height: 100%;
                overflow-y: auto;
                white-space: pre-wrap;
            }
            </style>
        """, unsafe_allow_html=True)
        
        st.markdown(f'<div class="log-container">{logs}</div>', unsafe_allow_html=True)

def show_project_summary():
    """Display a summary of project objectives and achievements"""
    st.markdown("""
    <style>
    .objective-card {
        background-color: #262730;
        border-radius: 10px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        border: 1px solid #1E2028;
        color: #FAFAFA;
    }
    .objective-title {
        color: #FF4B4B;
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 15px;
        border-bottom: 2px solid #FF4B4B;
        padding-bottom: 8px;
    }
    .achievement {
        margin-left: 25px;
        margin-bottom: 10px;
        font-size: 16px;
        color: #FAFAFA;
    }
    .metric-highlight {
        color: #00CC66;
        font-weight: bold;
        font-size: 18px;
        background-color: rgba(0, 204, 102, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
    }
    .tech-tag {
        background-color: #FF4B4B;
        color: #FAFAFA;
        padding: 4px 12px;
        border-radius: 15px;
        font-size: 14px;
        margin-right: 8px;
        margin-bottom: 5px;
        display: inline-block;
        font-weight: 500;
    }
    .achievement-header {
        font-weight: 600;
        color: #FAFAFA;
        margin-bottom: 8px;
        font-size: 18px;
    }
    .achievement-list {
        list-style-type: none;
        padding-left: 0;
    }
    .achievement-item {
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        color: #FAFAFA;
    }
    .check-mark {
        color: #00CC66;
        font-size: 20px;
        margin-right: 8px;
    }
    .metric-row {
        display: flex;
        align-items: center;
        margin-bottom: 5px;
    }
    .metric-label {
        min-width: 150px;
        color: #A3A8B8;
    }
    </style>
    """, unsafe_allow_html=True)

    # Objective 1
    st.markdown("""
    <div class="objective-card">
        <div class="objective-title">1. Training on Small Datasets</div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Advanced Data Augmentation Techniques
        </div>
        <div class="achievement">
            <span class="tech-tag">SMOTE</span>
            <span class="tech-tag">ADASYN</span>
            <span class="tech-tag">BorderlineSMOTE</span>
            <span class="tech-tag">SVMSMOTE</span>
        </div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Performance Metrics
        </div>
        <div class="achievement">
            <div class="metric-row">
                <span class="metric-label">Overall Precision:</span>
                <span class="metric-highlight">100%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">Heartbleed:</span>
                <span class="metric-highlight">100%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">DoS Slowhttptest:</span>
                <span class="metric-highlight">94.58%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">DoS GoldenEye:</span>
                <span class="metric-highlight">93.45%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">Infiltration:</span>
                <span class="metric-highlight">92.54%</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Objective 2
    st.markdown("""
    <div class="objective-card">
        <div class="objective-title">2. Detection of Unknown Attacks</div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Ensemble Learning Approach
        </div>
        <div class="achievement">
            <span class="tech-tag">Autoencoder</span>
            <span class="tech-tag">Random Forest</span>
            <span class="tech-tag">Isolation Forest</span>
        </div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Advanced Detection Features
        </div>
        <div class="achievement">
            <ul class="achievement-list">
                <li class="achievement-item">
                    <span class="check-mark">•</span>Adaptive threshold mechanism
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Anomaly detection using reconstruction errors
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Multi-model voting system
                </li>
            </ul>
        </div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>ROC-AUC Scores
        </div>
        <div class="achievement">
            <div class="metric-row">
                <span class="metric-label">Thursday:</span>
                <span class="metric-highlight">88.39%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">Wednesday:</span>
                <span class="metric-highlight">80.49%</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Objective 3
    st.markdown("""
    <div class="objective-card">
        <div class="objective-title">3. Performance Improvement with Augmented Data</div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Data Enhancement Strategies
        </div>
        <div class="achievement">
            <ul class="achievement-list">
                <li class="achievement-item">
                    <span class="check-mark">•</span>Synthetic sample generation
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Class balancing
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Feature engineering
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Ensemble voting
                </li>
            </ul>
        </div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Detection Improvements
        </div>
        <div class="achievement">
            <div class="metric-row">
                <span class="metric-label">DDoS F1-Score:</span>
                <span class="metric-highlight">77.77%</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">DoS Average F1:</span>
                <span class="metric-highlight">85.25%</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Objective 4
    st.markdown("""
    <div class="objective-card">
        <div class="objective-title">4. Interactive User Interface</div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>Visualization Dashboard
        </div>
        <div class="achievement">
            <ul class="achievement-list">
                <li class="achievement-item">
                    <span class="check-mark">•</span>Real-time model training and testing
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Interactive performance metrics
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Detailed attack-type analysis
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Full-screen log monitoring
                </li>
            </ul>
        </div>
        <div class="achievement-header">
            <span class="check-mark">✓</span>User Controls
        </div>
        <div class="achievement">
            <ul class="achievement-list">
                <li class="achievement-item">
                    <span class="check-mark">•</span>One-click model training
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Automated testing
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Visual performance analysis
                </li>
                <li class="achievement-item">
                    <span class="check-mark">•</span>Detailed logging system
                </li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="header">Zero-Day Intrusion Detection System</h1>', unsafe_allow_html=True)
    
    # Check if model exists
    model_exists = check_model_exists()
    
    if not model_exists:
        st.warning("No trained model found. Please train the model first.")
        if st.button("Train Model", key="train_button"):
            with st.spinner("Training model... This may take a while."):
                try:
                    train_model_main()
                    st.success("Model trained and saved successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
                    st.exception(e)
    else:
        # Model exists, show testing options
        st.success("Trained model found!")
        
        # Create tabs for different sections
        main_tab, logs_tab, summary_tab = st.tabs(["Main Controls", "Logs", "Project Summary"])
        
        with main_tab:
            # Create columns for main control buttons
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Test Model", key="test_button", use_container_width=True):
                    with st.spinner("Testing model... This may take a while."):
                        try:
                            test_model_main()
                            st.success("Testing completed successfully!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error during testing: {str(e)}")
                            st.exception(e)
            
            with col2:
                if st.button("Retrain Model", key="retrain_button", use_container_width=True):
                    with st.spinner("Retraining model... This may take a while."):
                        try:
                            train_model_main()
                            st.success("Model retrained and saved successfully!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error during retraining: {str(e)}")
                            st.exception(e)
            
            # Load and display results if available
            results_df = load_test_results()
            if results_df is not None:
                st.markdown('<h2 class="subheader">Test Results Analysis</h2>', unsafe_allow_html=True)
                plot_metrics(results_df)
                
                # Display raw data
                st.markdown('<h2 class="subheader">Detailed Results</h2>', unsafe_allow_html=True)
                st.dataframe(results_df, use_container_width=True)
            else:
                st.info("No test results available. Please run the test to see the results.")
        
        with logs_tab:
            log_type = st.radio("Select Log Type", ["Training Logs", "Testing Logs"], horizontal=True)
            
            if log_type == "Training Logs":
                train_logs = load_log_file('training.log')
                show_full_screen_logs("Training Logs", train_logs)
            else:
                test_logs = load_log_file('testing.log')
                show_full_screen_logs("Testing Logs", test_logs)
        
        with summary_tab:
            show_project_summary()

if __name__ == "__main__":
    main() 