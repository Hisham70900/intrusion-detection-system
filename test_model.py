import os
import numpy as np
import pandas as pd
import joblib
import json
import logging
import sys
from intrusion_detection import IntrusionDetectionSystem
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('testing.log')
    ]
)

logger = logging.getLogger(__name__)

def build_autoencoder(input_dim):
    """Build the autoencoder model architecture"""
    # Input layer
    input_layer = Input(shape=(input_dim,))
    
    # Encoder
    x = Dense(256, activation='relu')(input_layer)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)
    
    x = Dense(128, activation='relu')(x)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Bottleneck
    encoded = Dense(64, activation='relu')(x)
    
    # Decoder
    x = Dense(128, activation='relu')(encoded)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)
    
    x = Dense(256, activation='relu')(x)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Output layer
    decoded = Dense(input_dim, activation='sigmoid')(x)
    
    # Create and compile model
    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder

def load_saved_model(model_dir='saved_models/ensemble_model'):
    """Load the saved ensemble model and its components"""
    try:
        logger.info(f"Loading model from {model_dir}")
        
        # Initialize IDS system
        ids = IntrusionDetectionSystem()
        
        # Load scaler
        scaler_path = os.path.join(model_dir, 'scaler.joblib')
        logger.info(f"Loading scaler from {scaler_path}")
        ids.scaler = joblib.load(scaler_path)
        
        # Load thresholds
        thresholds_path = os.path.join(model_dir, 'thresholds.json')
        logger.info(f"Loading thresholds from {thresholds_path}")
        with open(thresholds_path, 'r') as f:
            ids.thresholds = json.load(f)
        
        # Load feature columns
        features_path = os.path.join(model_dir, 'feature_columns.json')
        logger.info(f"Loading feature columns from {features_path}")
        with open(features_path, 'r') as f:
            ids.feature_columns = json.load(f)
        
        # Load ensemble models
        ids.ensemble = []
        
        # Load autoencoder
        autoencoder_path = os.path.join(model_dir, 'autoencoder.keras')
        logger.info(f"Loading autoencoder from {autoencoder_path}")
        
        # First build the model architecture
        input_dim = len(ids.feature_columns)
        autoencoder = build_autoencoder(input_dim)
        
        # Then load the weights
        autoencoder.load_weights(autoencoder_path)
        ids.ensemble.append(('autoencoder', autoencoder))
        
        # Load random forest
        rf_path = os.path.join(model_dir, 'random_forest.joblib')
        logger.info(f"Loading random forest from {rf_path}")
        rf = joblib.load(rf_path)
        ids.ensemble.append(('random_forest', rf))
        
        # Load isolation forest
        iso_path = os.path.join(model_dir, 'isolation_forest.joblib')
        logger.info(f"Loading isolation forest from {iso_path}")
        iso_forest = joblib.load(iso_path)
        ids.ensemble.append(('isolation_forest', iso_forest))
        
        logger.info("Model loaded successfully")
        return ids
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def main():
    try:
        # Load the saved model
        logger.info("Loading saved model...")
        ids = load_saved_model()
        
        # Define test file paths
        data_dir = 'CIC2'
        test_files = [
            os.path.join(data_dir, 'Tuesday-WorkingHours.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Wednesday-workingHours.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Morning.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')
        ]
        
        # Check if test files exist
        logger.info("Checking test files...")
        test_dfs = []
        for test_file in test_files:
            if not os.path.exists(test_file):
                logger.warning(f"Test file not found: {test_file}")
            else:
                logger.info(f"Loading test file: {test_file}")
                test_df = pd.read_csv(test_file)
                test_df['source_file'] = test_file
                test_dfs.append(test_df)
        
        if not test_dfs:
            raise ValueError("No test files could be loaded!")
        
        # Combine test data
        logger.info("Combining test data...")
        test_df = pd.concat(test_dfs, axis=0, ignore_index=True)
        logger.info(f"Combined test data shape: {test_df.shape}")
        
        # Preprocess test data
        logger.info("Preprocessing test data...")
        test_data, test_labels, test_files, test_attacks = ids.preprocess_data(test_df, is_training=False)
        logger.info(f"Preprocessed test data shape: {test_data.shape}")
        
        # Detect anomalies using ensemble
        logger.info("Detecting anomalies...")
        anomalies = ids.detect_anomalies_ensemble(test_data, test_attacks)
        logger.info(f"Detected {sum(anomalies)} anomalies")
        
        # Evaluate results
        logger.info("Evaluating results...")
        ids.evaluate_results(anomalies, test_labels, test_files, test_attacks, test_data)
        
        logger.info("Testing completed successfully!")
        
    except Exception as e:
        logger.error(f"\nError occurred during testing: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    main() 