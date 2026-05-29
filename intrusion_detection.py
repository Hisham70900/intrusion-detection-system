import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from imblearn.over_sampling import SMOTE, ADASYN
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, Layer
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import logging

class SelfAttention(Layer):
    def __init__(self, **kwargs):
        super(SelfAttention, self).__init__(**kwargs)
        
    def build(self, input_shape):
        self.hidden_size = input_shape[-1]
        self.query = Dense(self.hidden_size)
        self.key = Dense(self.hidden_size)
        self.value = Dense(self.hidden_size)
        super(SelfAttention, self).build(input_shape)
    
    def call(self, inputs):
        # Get input shape
        input_shape = tf.shape(inputs)
        
        # Reshape inputs to 3D if needed
        if len(inputs.shape) == 2:
            inputs = tf.expand_dims(inputs, axis=1)
        
        query = self.query(inputs)
        key = self.key(inputs)
        value = self.value(inputs)
        
        # Scale dot-product attention
        scores = tf.matmul(query, key, transpose_b=True)
        scores = scores / tf.math.sqrt(tf.cast(self.hidden_size, tf.float32))
        scores = tf.nn.softmax(scores, axis=-1)
        
        # Apply attention
        attention = tf.matmul(scores, value)
        
        # Reshape back to original shape if needed
        if len(inputs.shape) == 3 and inputs.shape[1] == 1:
            attention = tf.squeeze(attention, axis=1)
            inputs = tf.squeeze(inputs, axis=1)
        
        return inputs + attention
    
    def compute_output_shape(self, input_shape):
        return input_shape

class IntrusionDetectionSystem:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.thresholds = {}  # Dictionary to store attack-specific thresholds
        self.feature_columns = None
        self.feature_importance = None
        self.smote = SMOTE(random_state=42)
        
    def load_data(self, train_file, test_files):
        """Load and combine training and test data."""
        try:
            # Load training data (Monday benign traffic)
            print(f"Loading training data from {train_file}...")
            train_df = pd.read_csv(train_file)
            print(f"Training data loaded. Shape: {train_df.shape}")
            
            # Load test data
            test_dfs = []
            for file in test_files:
                print(f"Loading test data from {file}...")
                test_df = pd.read_csv(file)
                test_df['source_file'] = file  # Add source file information
                test_dfs.append(test_df)
                print(f"Test data loaded. Shape: {test_df.shape}")
            
            # Combine test data
            test_df = pd.concat(test_dfs, axis=0, ignore_index=True)
            print(f"Combined test data shape: {test_df.shape}")
            
            return train_df, test_df
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_data(self, df, is_training=False):
        """Enhanced preprocessing with attack-specific feature engineering."""
        try:
            print("Starting data preprocessing...")
            
            # Store label and source file if present
            label_col = None
            source_file = None
            attack_type = None
            
            # Check for different possible label column names
            label_columns = ['Label', ' Label', 'label']
            for col in label_columns:
                if col in df.columns:
                    attack_type = df[col]
                    label_col = (df[col] != 'BENIGN').astype(int)
                    print(f"Found label column: {col}")
                    break
            
            if label_col is None:
                print("Warning: No label column found. Assuming all samples are benign.")
                label_col = np.zeros(len(df))
            
            if 'source_file' in df.columns:
                source_file = df['source_file']
            
            # Drop non-numeric columns and store feature names
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            self.feature_columns = numeric_columns.tolist()
            df = df[numeric_columns]
            print(f"Selected {len(numeric_columns)} numeric features")
            
            # Replace infinite values with NaN
            df = df.replace([np.inf, -np.inf], np.nan)
            
            # Handle missing values
            df = df.fillna(df.mean())
            print("Handled missing values")
            
            # Normalize features
            if is_training:
                self.scaler.fit(df)
                print("Fitted scaler on training data")
            
            normalized_data = self.scaler.transform(df)
            print("Normalized data")
            
            # Apply SMOTE only if there are multiple classes
            if is_training and len(np.unique(label_col)) > 1:
                normalized_data, label_col = self.smote.fit_resample(normalized_data, label_col)
                print("Applied SMOTE for class balancing")
            
            print("Preprocessing completed successfully")
            return normalized_data, label_col, source_file, attack_type
            
        except Exception as e:
            print(f"Error in preprocessing: {str(e)}")
            raise
    
    def analyze_feature_importance(self, train_data, train_labels):
        """Analyze feature importance using Random Forest with attack-specific analysis."""
        print("Analyzing feature importance...")
        
        # Initialize feature importance dictionary
        self.feature_importance = {}
        
        # Get unique attack types
        unique_attacks = np.unique(train_labels)
        
        # Analyze features for each attack type
        for attack in unique_attacks:
            if attack == 'BENIGN':
                continue
                
            print(f"\nAnalyzing features for attack type: {attack}")
            
            # Create binary labels for this attack
            attack_labels = (train_labels == attack).astype(int)
            
            # Train Random Forest
            rf = RandomForestClassifier(
                n_estimators=100,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            
            try:
                rf.fit(train_data, attack_labels)
                
                # Store feature importance
                self.feature_importance[attack] = pd.DataFrame({
                    'Feature': self.feature_columns,
                    'Importance': rf.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                # Print top features for this attack
                print(f"Top 5 features for {attack}:")
                print(self.feature_importance[attack].head(5))
                
            except Exception as e:
                print(f"Warning: Could not analyze features for {attack}: {str(e)}")
                continue
        
        # Plot feature importance for each attack type
        plt.figure(figsize=(15, 5 * len(unique_attacks)))
        for i, attack in enumerate(unique_attacks):
            if attack == 'BENIGN' or attack not in self.feature_importance:
                continue
                
            plt.subplot(len(unique_attacks), 1, i+1)
            sns.barplot(
                x='Importance',
                y='Feature',
                data=self.feature_importance[attack].head(10)
            )
            plt.title(f'Top 10 Features for {attack}')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()
        
        # Select top features across all attacks
        all_features = pd.concat([
            df.head(10) for df in self.feature_importance.values()
        ])
        top_features = all_features['Feature'].unique()[:20]
        
        print(f"\nSelected top {len(top_features)} features across all attacks")
        return top_features
    
    def build_autoencoder(self, input_dim):
        """Build an improved autoencoder with self-attention mechanism."""
        # Input layer
        input_layer = Input(shape=(input_dim,))
        
        # Encoder
        x = Dense(256, activation='relu')(input_layer)
        x = LayerNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Dense(128, activation='relu')(x)
        x = LayerNormalization()(x)
        x = Dropout(0.3)(x)
        
        # Self-attention
        x = SelfAttention()(x)
        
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
    
    def train_model(self, train_data, train_labels, epochs=100, batch_size=1024):
        """Train the autoencoder with improved callbacks and class weights."""
        self.model = self.build_autoencoder(train_data.shape[1])
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        
        # Calculate class weights
        class_weights = {}
        unique_labels, counts = np.unique(train_labels, return_counts=True)
        total_samples = len(train_labels)
        for label, count in zip(unique_labels, counts):
            class_weights[label] = total_samples / (len(unique_labels) * count)
        
        history = self.model.fit(
            train_data, train_data,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_split=0.2,
            verbose=1,
            callbacks=[early_stopping, reduce_lr],
            class_weight=class_weights
        )
        
        return history
    
    def determine_thresholds(self, val_data, train_labels, test_attacks):
        """Determine attack-specific thresholds using validation data."""
        print("\nDetermining attack-specific thresholds...")
        
        # Get predictions for validation data
        predictions = self.model.predict(val_data)
        mse = np.mean(np.power(val_data - predictions, 2), axis=1)
        
        # Initialize thresholds dictionary
        self.thresholds = {}
        
        # Get unique attack types from training data
        unique_attacks = np.unique(train_labels)
        
        for attack in unique_attacks:
            # Create mask for this attack type
            attack_mask = (train_labels == attack).astype(int)
            
            # Ensure mask length matches MSE array length
            if len(attack_mask) > len(mse):
                attack_mask = attack_mask[:len(mse)]
            elif len(attack_mask) < len(mse):
                mse = mse[:len(attack_mask)]
            
            # Skip if there are no positive samples for this attack type
            if np.sum(attack_mask) == 0:
                print(f"Warning: No samples found for attack type '{attack}'. Using default threshold.")
                self.thresholds[attack] = np.percentile(mse, 95)
                continue
            
            try:
                # Calculate ROC curve for this attack type
                fpr, tpr, thresholds = roc_curve(attack_mask, mse)
                
                # Find optimal threshold (Youden's J statistic)
                j_scores = tpr - fpr
                optimal_idx = np.argmax(j_scores)
                optimal_threshold = thresholds[optimal_idx]
                
                self.thresholds[attack] = optimal_threshold
                
                # Print ROC-AUC score
                roc_auc = roc_auc_score(attack_mask, mse)
                print(f"{attack}: ROC-AUC = {roc_auc:.4f}, Optimal threshold = {optimal_threshold:.6f}")
            except ValueError as e:
                print(f"Warning: Could not calculate ROC curve for attack type '{attack}': {str(e)}")
                print("Using default threshold instead.")
                self.thresholds[attack] = np.percentile(mse, 95)
        
        # Set default threshold for unknown attack types
        self.thresholds['default'] = np.percentile(mse, 95)
        
        print("\nFinal thresholds:")
        for attack, threshold in self.thresholds.items():
            print(f"{attack}: {threshold:.6f}")
    
    def detect_anomalies(self, test_data, attack_types):
        """Detect anomalies using attack-specific thresholds."""
        predictions = self.model.predict(test_data)
        mse = np.mean(np.power(test_data - predictions, 2), axis=1)
        
        # Initialize anomaly predictions
        anomalies = np.zeros(len(test_data), dtype=bool)
        
        # Check each sample against appropriate threshold
        for i, (error, attack) in enumerate(zip(mse, attack_types)):
            if attack in self.thresholds:
                anomalies[i] = error > self.thresholds[attack]
            else:
                anomalies[i] = error > self.thresholds['default']
        
        return anomalies
    
    def plot_training_history(self, history):
        """Plot training history."""
        plt.figure(figsize=(10, 6))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig('training_history.png')
        plt.close()
    
    def plot_attack_scores(self, attack_metrics):
        """Plot bar chart of attack scores."""
        plt.figure(figsize=(15, 8))
        
        # Prepare data for plotting
        attacks = []
        accuracy_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for attack, metrics in attack_metrics.items():
            attacks.append(attack)
            accuracy_scores.append(metrics['accuracy'])
            precision_scores.append(metrics['precision'])
            recall_scores.append(metrics['recall'])
            f1_scores.append(metrics['f1'])
        
        # Set up the bar positions
        x = np.arange(len(attacks))
        width = 0.2
        
        # Create bars
        plt.bar(x - 1.5*width, accuracy_scores, width, label='Accuracy', color='#1f77b4')
        plt.bar(x - 0.5*width, precision_scores, width, label='Precision', color='#ff7f0e')
        plt.bar(x + 0.5*width, recall_scores, width, label='Recall', color='#2ca02c')
        plt.bar(x + 1.5*width, f1_scores, width, label='F1 Score', color='#d62728')
        
        # Add labels and title
        plt.xlabel('Attack Types')
        plt.ylabel('Scores')
        plt.title('Attack Detection Performance Metrics')
        plt.xticks(x, attacks, rotation=45, ha='right')
        plt.legend()
        
        # Add value labels on top of bars
        def add_labels(bars):
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom', rotation=0)
        
        add_labels(plt.gca().patches)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save the plot
        plt.savefig('attack_scores.png', dpi=300, bbox_inches='tight')
        plt.close()

    def evaluate_results(self, anomalies, test_labels, test_files, test_attacks, test_data):
        """Enhanced evaluation with confusion matrices and precision-recall curves."""
        print("\nEvaluating results...")
        
        # Convert anomalies to binary predictions
        predictions = np.zeros_like(anomalies)
        predictions[anomalies] = 1
        
        # Calculate overall metrics
        accuracy = accuracy_score(test_labels, predictions)
        precision = precision_score(test_labels, predictions)
        recall = recall_score(test_labels, predictions)
        f1 = f1_score(test_labels, predictions)
        
        try:
            # For ROC-AUC, we need probability scores rather than binary predictions
            # We'll use the raw anomaly scores from the ensemble
            combined_scores = []
            for name, model in self.ensemble:
                try:
                    if name == 'autoencoder':
                        pred = model.predict(test_data)
                        mse = np.mean(np.power(test_data - pred, 2), axis=1)
                        combined_scores.append(mse)
                    elif name == 'random_forest' and hasattr(model, 'predict_proba'):
                        prob = model.predict_proba(test_data)[:, 1]
                        combined_scores.append(prob)
                    elif name == 'isolation_forest':
                        scores = -model.score_samples(test_data)
                        combined_scores.append(scores)
                except Exception as e:
                    print(f"Warning: Could not get scores from {name}: {str(e)}")
                    continue
            
            if combined_scores:
                anomaly_scores = np.mean(combined_scores, axis=0)
                roc_auc = roc_auc_score(test_labels, anomaly_scores)
            else:
                roc_auc = roc_auc_score(test_labels, predictions)
        except ValueError:
            print("Warning: Could not calculate overall ROC-AUC score (only one class present)")
            roc_auc = 0.5
        
        print("\nOverall Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        
        # Initialize lists to store results
        results_data = []
        
        # Calculate per-attack type metrics
        print("\nPer-Attack Type Metrics:")
        unique_attacks = np.unique(test_attacks)
        
        for attack in unique_attacks:
            # Create mask for this attack type
            attack_mask = (test_attacks == attack)
            
            if np.sum(attack_mask) == 0:
                print(f"\nNo samples found for attack type '{attack}'")
                continue
                
            attack_labels = test_labels[attack_mask]
            attack_predictions = predictions[attack_mask]
            
            try:
                # Calculate metrics
                attack_accuracy = accuracy_score(attack_labels, attack_predictions)
                attack_precision = precision_score(attack_labels, attack_predictions)
                attack_recall = recall_score(attack_labels, attack_predictions)
                attack_f1 = f1_score(attack_labels, attack_predictions)
                
                # Calculate ROC-AUC for attack type if possible
                try:
                    if combined_scores:
                        attack_scores = anomaly_scores[attack_mask]
                        attack_roc_auc = roc_auc_score(attack_labels, attack_scores)
                    else:
                        attack_roc_auc = roc_auc_score(attack_labels, attack_predictions)
                except ValueError:
                    print(f"Warning: Could not calculate ROC-AUC for {attack}")
                    attack_roc_auc = 0.5
                
                # Store results
                results_data.extend([
                    {'Day': 'All', 'Attack Type': attack, 'Metric': 'Accuracy', 'Value': attack_accuracy},
                    {'Day': 'All', 'Attack Type': attack, 'Metric': 'Precision', 'Value': attack_precision},
                    {'Day': 'All', 'Attack Type': attack, 'Metric': 'Recall', 'Value': attack_recall},
                    {'Day': 'All', 'Attack Type': attack, 'Metric': 'F1 Score', 'Value': attack_f1},
                    {'Day': 'All', 'Attack Type': attack, 'Metric': 'ROC-AUC Score', 'Value': attack_roc_auc}
                ])
                
                print(f"\nAttack Type: {attack}")
                print(f"Accuracy: {attack_accuracy:.4f}")
                print(f"Precision: {attack_precision:.4f}")
                print(f"Recall: {attack_recall:.4f}")
                print(f"F1 Score: {attack_f1:.4f}")
                print(f"ROC-AUC Score: {attack_roc_auc:.4f}")
                
            except Exception as e:
                print(f"\nError evaluating attack type '{attack}': {str(e)}")
                continue
        
        # Per-day metrics
        unique_files = np.unique(test_files)
        print("\nPer-day Metrics:")
        
        for file in unique_files:
            file_mask = (test_files == file)
            file_predictions = predictions[file_mask]
            file_labels = test_labels[file_mask]
            file_attacks = test_attacks[file_mask]
            
            try:
                file_accuracy = accuracy_score(file_labels, file_predictions)
                file_precision = precision_score(file_labels, file_predictions, zero_division=0)
                file_recall = recall_score(file_labels, file_predictions, zero_division=0)
                file_f1 = f1_score(file_labels, file_predictions, zero_division=0)
                
                # Calculate ROC-AUC for daily data
                try:
                    if combined_scores:
                        file_scores = anomaly_scores[file_mask]
                        file_roc_auc = roc_auc_score(file_labels, file_scores)
                    else:
                        file_roc_auc = roc_auc_score(file_labels, file_predictions)
                except ValueError:
                    print(f"Warning: Could not calculate ROC-AUC for {file}")
                    file_roc_auc = 0.5
            except ValueError:
                file_roc_auc = 0.5
            
            day = file.split('\\')[-1].split('-')[0]  # Extract day from filename
            
            # Store results
            results_data.extend([
                {'Day': day, 'Attack Type': 'Overall', 'Metric': 'Accuracy', 'Value': file_accuracy},
                {'Day': day, 'Attack Type': 'Overall', 'Metric': 'Precision', 'Value': file_precision},
                {'Day': day, 'Attack Type': 'Overall', 'Metric': 'Recall', 'Value': file_recall},
                {'Day': day, 'Attack Type': 'Overall', 'Metric': 'F1 Score', 'Value': file_f1},
                {'Day': day, 'Attack Type': 'Overall', 'Metric': 'ROC-AUC Score', 'Value': file_roc_auc}
            ])
            
            print(f"\n{day} ({file}):")
            print(f"Total Samples: {len(file_labels)}")
            print(f"Attack Samples: {sum(file_labels)}")
            print(f"Detected Anomalies: {sum(file_predictions)}")
            print(f"Accuracy: {file_accuracy:.4f}")
            print(f"Precision: {file_precision:.4f}")
            print(f"Recall: {file_recall:.4f}")
            print(f"F1 Score: {file_f1:.4f}")
            print(f"ROC-AUC Score: {file_roc_auc:.4f}")
        
        # Save results to CSV
        results_df = pd.DataFrame(results_data)
        results_df.to_csv('detection_results.csv', index=False)
        
        print("\nResults have been saved to 'detection_results.csv'")

    def build_ensemble_model(self, input_dim):
        """Build an ensemble of models for improved detection."""
        models = []
        
        # Autoencoder
        autoencoder = self.build_autoencoder(input_dim)
        models.append(('autoencoder', autoencoder))
        
        # Random Forest with balanced class weights
        rf = RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        models.append(('random_forest', rf))
        
        # Isolation Forest
        iso_forest = IsolationForest(
            n_estimators=100,
            contamination='auto',
            random_state=42,
            n_jobs=-1
        )
        models.append(('isolation_forest', iso_forest))
        
        return models

    def train_ensemble(self, train_data, train_labels, epochs=100, batch_size=1024):
        """Train the ensemble of models with improved handling of imbalanced classes."""
        print("\nTraining ensemble of models...")
        self.ensemble = self.build_ensemble_model(train_data.shape[1])
        
        # Initialize thresholds dictionary
        self.thresholds = {'default': 0.5}
        
        # Get unique attack types
        unique_attacks = np.unique(train_labels)
        
        # Train each model
        for name, model in self.ensemble:
            print(f"\nTraining {name}...")
            
            if name == 'autoencoder':
                # For autoencoder, use weighted reconstruction loss
                history = model.fit(
                    train_data, train_data,
                    epochs=epochs,
                    batch_size=batch_size,
                    shuffle=True,
                    validation_split=0.2,
                    verbose=1,
                    callbacks=[
                        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)
                    ]
                )
                
            elif name == 'random_forest':
                # For Random Forest, implement attack-specific training
                try:
                    # Calculate class weights
                    class_weights = {}
                    for attack in unique_attacks:
                        if attack != 'BENIGN':
                            class_weights[attack] = len(train_labels) / (2 * np.sum(train_labels == attack))
                    
                    # Train with balanced class weights
                    model.set_params(class_weight=class_weights)
                    model.fit(train_data, train_labels)
                    print(f"{name} training completed successfully")
                    
                    # Initialize thresholds for each attack type
                    for attack in unique_attacks:
                        if attack != 'BENIGN':
                            self.thresholds[attack] = 0.5  # Default threshold for each attack type
                    
                except Exception as e:
                    print(f"Warning: Error training {name}: {str(e)}")
                    print("Skipping this model and continuing with others...")
                    continue
                    
            else:  # isolation_forest
                try:
                    # Adjust contamination based on attack prevalence
                    attack_ratio = np.sum(train_labels != 'BENIGN') / len(train_labels)
                    model.set_params(contamination=min(0.5, max(0.1, attack_ratio)))
                    model.fit(train_data)
                    print(f"{name} training completed successfully")
                    
                except Exception as e:
                    print(f"Warning: Error training {name}: {str(e)}")
                    print("Skipping this model and continuing with others...")
                    continue
        
        return history

    def detect_anomalies_ensemble(self, test_data, attack_types):
        """Detect anomalies using ensemble of models."""
        predictions = []
        model_weights = []
        
        # Initialize default threshold if not set
        if 'default' not in self.thresholds:
            self.thresholds['default'] = 0.5
            print("Warning: Using default threshold of 0.5")
        
        for name, model in self.ensemble:
            try:
                if name == 'autoencoder':
                    # Get reconstruction error
                    pred = model.predict(test_data)
                    mse = np.mean(np.power(test_data - pred, 2), axis=1)
                    predictions.append(mse)
                    model_weights.append(0.4)  # Higher weight for autoencoder
                    
                elif name == 'random_forest':
                    try:
                        # Try to get probability predictions
                        if hasattr(model, 'predict_proba'):
                            prob = model.predict_proba(test_data)
                            if prob.shape[1] > 1:  # Ensure we have probabilities for both classes
                                predictions.append(prob[:, 1])  # Use probability of anomaly class
                                model_weights.append(0.3)
                            else:
                                print("Warning: Random Forest only has one class probability")
                                continue
                        else:
                            # Fallback to binary predictions
                            pred = model.predict(test_data)
                            predictions.append(pred.astype(float))
                            model_weights.append(0.3)
                    except Exception as e:
                        print(f"Warning: Error in Random Forest prediction: {str(e)}")
                        continue
                    
                elif name == 'isolation_forest':
                    # Get anomaly scores (negative scores are anomalies)
                    scores = model.score_samples(test_data)
                    predictions.append(-scores)
                    model_weights.append(0.3)  # Medium weight for isolation forest
                    
            except Exception as e:
                print(f"Warning: Could not get predictions from {name}: {str(e)}")
                continue
        
        if not predictions:
            print("Error: No valid predictions from any model")
            return np.zeros(len(test_data), dtype=bool)
        
        # Combine predictions using weighted average
        combined_scores = np.average(predictions, axis=0, weights=model_weights)
        
        # Initialize anomaly predictions
        anomalies = np.zeros(len(test_data), dtype=bool)
        
        # Check each sample against appropriate threshold
        for i, (score, attack) in enumerate(zip(combined_scores, attack_types)):
            if attack in self.thresholds:
                anomalies[i] = score > self.thresholds[attack]
            else:
                anomalies[i] = score > self.thresholds['default']
        
        return anomalies

    def determine_adaptive_thresholds(self, val_data, val_labels, attack_patterns):
        """Determine adaptive thresholds for each attack type"""
        print("\nDetermining adaptive thresholds...")
        thresholds = {}
        
        # Get predictions from ensemble
        predictions = []
        for name, model in self.ensemble:
            try:
                if name == 'autoencoder':
                    pred = model.predict(val_data)
                    mse = np.mean(np.power(val_data - pred, 2), axis=1)
                    predictions.append(mse)
                elif name == 'random_forest':
                    if hasattr(model, 'predict_proba'):
                        try:
                            pred = model.predict_proba(val_data)
                            if pred.shape[1] >= 2:  # Ensure we have probabilities for both classes
                                predictions.append(pred[:, 1])  # Use probability of anomaly class
                        except Exception as e:
                            print(f"Warning: Error getting probabilities from random_forest: {str(e)}")
                elif name == 'isolation_forest':
                    pred = -model.score_samples(val_data)  # Negative score for anomaly detection
                    predictions.append(pred)
            except Exception as e:
                print(f"Warning: Error getting predictions from {name}: {str(e)}")
                continue
        
        if not predictions:
            print("Warning: No valid predictions available for threshold determination")
            # Set a default threshold
            thresholds['default'] = 0.5
            return thresholds
        
        # Combine predictions
        combined_predictions = np.mean(predictions, axis=0)
        
        # Set default threshold as 95th percentile of all scores
        thresholds['default'] = np.percentile(combined_predictions, 95)
        print(f"Default threshold: {thresholds['default']:.4f}")
        
        # Calculate thresholds for each attack type
        for attack_type, pattern in attack_patterns.items():
            try:
                # Convert attack type to string for comparison
                attack_type_str = str(attack_type)
                pattern_str = str(pattern)
                
                # Get indices of samples with this attack type
                attack_indices = np.where(val_labels == attack_type_str)[0]
                
                if len(attack_indices) > 0:
                    # Calculate threshold based on attack samples
                    attack_scores = combined_predictions[attack_indices]
                    threshold = np.percentile(attack_scores, 95)  # 95th percentile
                    thresholds[attack_type] = threshold
                    print(f"Threshold for attack type {attack_type}: {threshold:.4f}")
                else:
                    print(f"Warning: No samples found for attack type {attack_type}")
                    thresholds[attack_type] = thresholds['default']  # Use default threshold
            except Exception as e:
                print(f"Warning: Error determining threshold for attack type {attack_type}: {str(e)}")
                thresholds[attack_type] = thresholds['default']  # Use default threshold
        
        return thresholds

    def process_streaming_data(self, data_stream, window_size=1000, step_size=500):
        """Process streaming data with sliding window analysis."""
        print("\nProcessing streaming data...")
        
        # Initialize results
        all_predictions = []
        all_scores = []
        window_start = 0
        
        while window_start + window_size <= len(data_stream):
            # Get current window
            window_data = data_stream[window_start:window_start + window_size]
            
            # Get predictions from ensemble
            predictions = []
            for name, model in self.ensemble:
                try:
                    if name == 'autoencoder':
                        pred = model.predict(window_data)
                        mse = np.mean(np.power(window_data - pred, 2), axis=1)
                        predictions.append(mse)
                    elif name == 'random_forest' and hasattr(model, 'predict_proba'):
                        prob = model.predict_proba(window_data)[:, 1]
                        predictions.append(prob)
                    elif name == 'isolation_forest':
                        scores = model.score_samples(window_data)
                        predictions.append(-scores)
                except Exception as e:
                    print(f"Warning: Could not get predictions from {name}: {str(e)}")
                    continue
            
            if not predictions:
                print("Error: No valid predictions from any model")
                continue
            
            # Combine predictions using weighted average
            weights = [1.0/len(predictions)] * len(predictions)
            combined_scores = np.average(predictions, axis=0, weights=weights)
            
            # Store results
            all_scores.extend(combined_scores)
            
            # Move window
            window_start += step_size
        
        # Convert scores to predictions using thresholds
        all_predictions = np.zeros(len(data_stream), dtype=bool)
        for i, score in enumerate(all_scores):
            if i < len(data_stream):
                all_predictions[i] = score > self.thresholds['default']
        
        return all_predictions, all_scores

    def update_thresholds_adaptive(self, recent_predictions, recent_labels, recent_attacks):
        """Update thresholds adaptively based on recent performance."""
        print("\nUpdating thresholds adaptively...")
        
        # Get unique attack types in recent data
        unique_attacks = np.unique(recent_attacks)
        
        for attack in unique_attacks:
            if attack == 'BENIGN':
                continue
                
            # Create mask for this attack type
            attack_mask = (recent_attacks == attack)
            
            if np.sum(attack_mask) == 0:
                continue
            
            attack_labels = recent_labels[attack_mask]
            attack_predictions = recent_predictions[attack_mask]
            
            try:
                # Calculate current performance
                current_recall = recall_score(attack_labels, attack_predictions)
                current_precision = precision_score(attack_labels, attack_predictions)
                
                # Adjust threshold based on performance
                if current_recall < 0.7 and current_precision > 0.8:
                    # If recall is low but precision is high, lower threshold
                    self.thresholds[attack] *= 0.9
                    print(f"Lowered threshold for {attack} to improve recall")
                elif current_recall > 0.9 and current_precision < 0.6:
                    # If recall is high but precision is low, increase threshold
                    self.thresholds[attack] *= 1.1
                    print(f"Increased threshold for {attack} to improve precision")
                
                print(f"{attack}: New threshold = {self.thresholds[attack]:.6f}")
                
            except Exception as e:
                print(f"Warning: Could not update threshold for {attack}: {str(e)}")
                continue

def main():
    import sys
    import logging
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('intrusion_detection.log')
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Intrusion Detection System...")
    
    try:
        # Initialize the system
        logger.info("Initializing system...")
        ids = IntrusionDetectionSystem()
        
        # Define file paths
        train_file = 'Monday-WorkingHours.pcap_ISCX.csv'
        test_files = [
            'Tuesday-WorkingHours.pcap_ISCX.csv',
            'Wednesday-workingHours.pcap_ISCX.csv',
            'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
            'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
            'Friday-WorkingHours-Morning.pcap_ISCX.csv',
            'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
            'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'
        ]
        
        logger.info("\n1. Loading data...")
        logger.info(f"Training file: {train_file}")
        logger.info(f"Test files: {test_files}")
        
        try:
            # Load and preprocess data
            logger.info("Loading training data...")
            train_df, test_df = ids.load_data(train_file, test_files)
            logger.info(f"Training data shape: {train_df.shape}")
            logger.info(f"Test data shape: {test_df.shape}")
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
        
        logger.info("\n2. Preprocessing training data...")
        try:
            logger.info("Starting preprocessing...")
            train_data, train_labels, _, _ = ids.preprocess_data(train_df, is_training=True)
            logger.info(f"Preprocessed training data shape: {train_data.shape}")
        except Exception as e:
            logger.error(f"Error preprocessing training data: {str(e)}")
            raise
        
        logger.info("\n3. Analyzing feature importance...")
        try:
            logger.info("Starting feature analysis...")
            top_features = ids.analyze_feature_importance(train_data, train_labels)
            logger.info(f"Top features: {top_features[:5]}...")
        except Exception as e:
            logger.error(f"Error analyzing feature importance: {str(e)}")
            raise
        
        logger.info("\n4. Preprocessing test data...")
        try:
            logger.info("Starting test data preprocessing...")
            test_data, test_labels, test_files, test_attacks = ids.preprocess_data(test_df, is_training=False)
            logger.info(f"Preprocessed test data shape: {test_data.shape}")
        except Exception as e:
            logger.error(f"Error preprocessing test data: {str(e)}")
            raise
        
        logger.info("\n5. Splitting training data...")
        try:
            # Split training data for validation
            logger.info("Splitting data...")
            train_data, val_data, train_labels, val_labels = train_test_split(
                train_data, train_labels, test_size=0.2, random_state=42
            )
            logger.info(f"Training data shape: {train_data.shape}")
            logger.info(f"Validation data shape: {val_data.shape}")
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise
        
        logger.info("\n6. Training ensemble model...")
        try:
            # Train the ensemble model
            logger.info("Starting ensemble training...")
            ids.train_ensemble(train_data, train_labels)
            logger.info("Ensemble model training completed successfully")
        except Exception as e:
            logger.error(f"Error training ensemble model: {str(e)}")
            raise
        
        logger.info("\n7. Plotting training history...")
        try:
            # Plot training history
            logger.info("Generating training history plot...")
            ids.plot_training_history(ids.train_model(train_data, train_labels))
            logger.info("Training history plot saved successfully")
        except Exception as e:
            logger.error(f"Error plotting training history: {str(e)}")
            raise
        
        logger.info("\n8. Determining adaptive thresholds...")
        try:
            # Determine adaptive thresholds
            logger.info("Calculating thresholds...")
            attack_patterns = {
                'Web Attack': 'Web',
                'PortScan': 'Port',
                'FTP-Patator': 'FTP',
                'SSH-Patator': 'SSH',
                'DDoS': 'DDoS',
                'DoS': 'DoS',
                'Infiltration': 'Infiltration'
            }
            thresholds = ids.determine_adaptive_thresholds(val_data, val_labels, attack_patterns)
            logger.info("Adaptive thresholds determined successfully")
        except Exception as e:
            logger.error(f"Error determining thresholds: {str(e)}")
            raise
        
        logger.info("\n9. Detecting anomalies...")
        try:
            # Detect anomalies using ensemble
            logger.info("Starting anomaly detection...")
            anomalies = ids.detect_anomalies_ensemble(test_data, test_attacks)
            logger.info(f"Detected {sum(anomalies)} anomalies")
        except Exception as e:
            logger.error(f"Error detecting anomalies: {str(e)}")
            raise
        
        logger.info("\n10. Evaluating results...")
        try:
            # Evaluate results
            logger.info("Starting evaluation...")
            ids.evaluate_results(anomalies, test_labels, test_files, test_attacks)
            logger.info("Results evaluation completed successfully")
        except Exception as e:
            logger.error(f"Error evaluating results: {str(e)}")
            raise
        
        logger.info("\nResults have been saved to 'detection_results.csv'")
        logger.info("Visualizations have been saved as:")
        logger.info("- training_history.png")
        logger.info("- detection_metrics.png")
        logger.info("- feature_importance.png")
        logger.info("- attack_scores.png")
        
    except Exception as e:
        logger.error(f"\nFatal error occurred: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 