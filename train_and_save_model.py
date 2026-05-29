import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization
import tensorflow as tf
import joblib
import json
import logging
import traceback
import sys
from intrusion_detection import IntrusionDetectionSystem

# Configure logging with more detailed output
logging.basicConfig(
    level=logging.DEBUG,  # Changed to DEBUG for more detailed logging
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log')
    ]
)

logger = logging.getLogger(__name__)

# Add custom exception handler
def handle_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))

sys.excepthook = handle_exception

class ModelSaver:
    def __init__(self, save_dir='saved_models'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def save_ensemble(self, ids, model_name='ensemble_model'):
        """Save the entire ensemble model and its components"""
        try:
            model_dir = os.path.join(self.save_dir, model_name)
            os.makedirs(model_dir, exist_ok=True)
            
            logger.debug(f"Saving models to {model_dir}")
            
            # Save each model in the ensemble
            for name, model in ids.ensemble:
                try:
                    if name == 'autoencoder':
                        model_path = os.path.join(model_dir, f'{name}.keras')
                        logger.debug(f"Saving {name} to {model_path}")
                        model.save(model_path, save_format='keras')
                    else:
                        model_path = os.path.join(model_dir, f'{name}.joblib')
                        logger.debug(f"Saving {name} to {model_path}")
                        joblib.dump(model, model_path)
                except Exception as e:
                    logger.error(f"Error saving {name}: {str(e)}")
                    raise
            
            # Save scaler
            scaler_path = os.path.join(model_dir, 'scaler.joblib')
            logger.debug(f"Saving scaler to {scaler_path}")
            joblib.dump(ids.scaler, scaler_path)
            
            # Save thresholds
            thresholds_path = os.path.join(model_dir, 'thresholds.json')
            logger.debug(f"Saving thresholds to {thresholds_path}")
            with open(thresholds_path, 'w') as f:
                json.dump({str(k): float(v) for k, v in ids.thresholds.items()}, f)
            
            # Save feature columns
            features_path = os.path.join(model_dir, 'feature_columns.json')
            logger.debug(f"Saving feature columns to {features_path}")
            with open(features_path, 'w') as f:
                json.dump(ids.feature_columns, f)
            
            logger.info(f"Ensemble model saved successfully in {model_dir}")
        except Exception as e:
            logger.error(f"Error in save_ensemble: {str(e)}")
            raise

def validate_attack_types(train_labels, attack_patterns):
    """Validate that all attack types exist in the training data"""
    unique_attacks = np.unique(train_labels)
    logger.debug(f"Found attack types in training data: {unique_attacks}")
    
    missing_attacks = []
    for attack in attack_patterns.keys():
        if attack not in unique_attacks:
            missing_attacks.append(attack)
            logger.warning(f"Attack type '{attack}' not found in training data")
    
    if missing_attacks:
        logger.warning(f"Missing attack types: {missing_attacks}")
        logger.warning("Consider updating attack_patterns to match actual attack types in the data")
        return False
    return True

def main():
    try:
        # Initialize the IDS system
        logger.info("Initializing IntrusionDetectionSystem...")
        ids = IntrusionDetectionSystem()
        
        # Define file paths
        data_dir = 'CIC2'
        train_file = os.path.join(data_dir, 'Monday-WorkingHours.pcap_ISCX.csv')
        test_files = [
            os.path.join(data_dir, 'Tuesday-WorkingHours.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Wednesday-workingHours.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Morning.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'),
            os.path.join(data_dir, 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')
        ]
        
        # Check if files exist
        logger.info("Checking file existence...")
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"Training file not found: {train_file}")
        for test_file in test_files:
            if not os.path.exists(test_file):
                logger.warning(f"Test file not found: {test_file}")
        
        # Load and preprocess data
        logger.info("Loading training data...")
        train_df, test_df = ids.load_data(train_file, test_files)
        logger.debug(f"Training data shape: {train_df.shape}")
        logger.debug(f"Test data shape: {test_df.shape}")
        
        # Preprocess training data
        logger.info("Preprocessing training data...")
        train_data, train_labels, _, _ = ids.preprocess_data(train_df, is_training=True)
        logger.debug(f"Preprocessed training data shape: {train_data.shape}")
        
        # Define attack patterns
        attack_patterns = {
            'Web Attack': 'Web',
            'PortScan': 'Port',
            'FTP-Patator': 'FTP',
            'SSH-Patator': 'SSH',
            'DDoS': 'DDoS',
            'DoS': 'DoS',
            'Infiltration': 'Infiltration'
        }
        
        # Validate attack types
        if not validate_attack_types(train_labels, attack_patterns):
            logger.warning("Proceeding with training despite missing attack types")
        
        # Analyze feature importance
        logger.info("Analyzing feature importance...")
        top_features = ids.analyze_feature_importance(train_data, train_labels)
        logger.debug(f"Top features: {top_features[:5]}")
        
        # Split training data for validation
        logger.info("Splitting data for validation...")
        train_data, val_data, train_labels, val_labels = train_test_split(
            train_data, train_labels, test_size=0.2, random_state=42
        )
        logger.debug(f"Training split shape: {train_data.shape}")
        logger.debug(f"Validation split shape: {val_data.shape}")
        
        # Train the ensemble model
        logger.info("Training ensemble model...")
        history = ids.train_ensemble(train_data, train_labels)
        
        # Determine adaptive thresholds
        logger.info("Determining adaptive thresholds...")
        thresholds = ids.determine_adaptive_thresholds(val_data, val_labels, attack_patterns)
        logger.debug(f"Determined thresholds: {thresholds}")
        
        # Save the trained model
        logger.info("Saving trained model...")
        saver = ModelSaver()
        saver.save_ensemble(ids)
        
        logger.info("Training and saving completed successfully!")
        
    except Exception as e:
        logger.error(f"\nError occurred: {str(e)}")
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    main() 