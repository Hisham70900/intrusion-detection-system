# Intrusion Detection System

A comprehensive Intrusion Detection System (IDS) that uses machine learning to detect various types of cyber attacks. The system includes a user-friendly web interface for model training, testing, and result visualization.

## Features

- Ensemble model combining Autoencoder, Random Forest, and Isolation Forest
- Support for multiple types of cyber attacks
- Interactive visualization of detection results
- Real-time model training and testing
- Detailed performance metrics and analysis

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository-directory>
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the web application:
```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL shown in the terminal (usually http://localhost:8501)

3. The application will:
   - Check if a trained model exists
   - If no model exists, provide an option to train one
   - If a model exists, allow testing and visualization of results
   - Display interactive charts and metrics for analysis

## Interface Features

- **Model Status**: Shows whether a trained model exists
- **Training**: Option to train or retrain the model
- **Testing**: Run tests on the trained model
- **Visualizations**:
  - Daily Performance Charts
  - Attack Type Analysis
  - Overall Metrics Dashboard
- **Detailed Results**: View raw data and metrics

## Data Requirements

The system expects training and test data in CSV format in the `CIC2` directory. The data should follow the CICIDS2017 dataset format.

## Model Architecture

The system uses an ensemble of three models:
1. Autoencoder for anomaly detection
2. Random Forest for classification
3. Isolation Forest for outlier detection

## License

[Your License Here]

## Contact

[Your Contact Information] 