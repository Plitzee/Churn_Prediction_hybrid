"""
Churn Prediction using CNN + BiLSTM with SMOTE and Cost-Sensitive Learning
Pipeline: Raw Data → SMOTE → Scaler → Feature Ordering → Reshape → CNN+BiLSTM → Threshold Tuning
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class ChurnCNNBiLSTM:
    def __init__(self, seq_len=20, use_pca=False, n_components=15):
        self.seq_len = seq_len
        self.use_pca = use_pca
        self.n_components = n_components
        self.scaler = None
        self.pca = None
        self.model = None
        self.history = None
        self.optimal_threshold = 0.5
        
    def load_data(self, filepath):
        """Load and preprocess data"""
        print("="*80)
        print("STEP 1: LOADING DATA")
        print("="*80)
        
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Drop unnecessary columns
        features_to_drop = ['id', 'full_name', 'address', 'last_active_date', 'created_date']
        df_model = df.drop(columns=features_to_drop)
        
        # Separate features and target
        X = df_model.drop('exit', axis=1)
        y = df_model['exit'].astype(int)
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        X_encoded = X.copy()
        le = LabelEncoder()
        for col in categorical_cols:
            X_encoded[col] = le.fit_transform(X[col].astype(str))
        
        print(f"Features: {X_encoded.shape[1]}")
        print(f"Churn rate: {y.mean():.2%}")
        
        return X_encoded.values, y.values
    
    def apply_smote(self, X_train, y_train):
        """Apply SMOTE oversampling"""
        print("\n" + "="*80)
        print("STEP 2: SMOTE OVERSAMPLING")
        print("="*80)
        
        print(f"Original distribution: {np.bincount(y_train)}")
        
        smote = SMOTE(random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        
        print(f"After SMOTE: {np.bincount(y_train_smote)}")
        print(f"Samples increased: {len(X_train)} → {len(X_train_smote)}")
        
        return X_train_smote, y_train_smote
    
    def scale_features(self, X_train, X_test):
        """Apply StandardScaler"""
        print("\n" + "="*80)
        print("STEP 3: FEATURE SCALING")
        print("="*80)
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Scaled to mean=0, std=1")
        print(f"Train shape: {X_train_scaled.shape}")
        print(f"Test shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled
    
    def feature_ordering(self, X_train, X_test, y_train):
        """Order features by importance to reduce local noise"""
        print("\n" + "="*80)
        print("STEP 4: FEATURE ORDERING")
        print("="*80)
        
        from sklearn.ensemble import RandomForestClassifier
        
        # Train quick RF to get feature importance
        rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        
        # Get feature importance order
        importance = rf.feature_importances_
        indices = np.argsort(importance)[::-1]
        
        # Reorder features
        X_train_ordered = X_train[:, indices]
        X_test_ordered = X_test[:, indices]
        
        print(f"Features reordered by importance")
        print(f"Top 5 most important feature indices: {indices[:5]}")
        
        return X_train_ordered, X_test_ordered
    
    def apply_pca(self, X_train, X_test):
        """Optional: Apply PCA for smoothing"""
        if not self.use_pca:
            return X_train, X_test
            
        print("\n" + "="*80)
        print("STEP 5: PCA SMOOTHING (OPTIONAL)")
        print("="*80)
        
        from sklearn.decomposition import PCA
        
        self.pca = PCA(n_components=self.n_components)
        X_train_pca = self.pca.fit_transform(X_train)
        X_test_pca = self.pca.transform(X_test)
        
        explained_var = self.pca.explained_variance_ratio_.sum()
        print(f"Reduced to {self.n_components} components")
        print(f"Explained variance: {explained_var:.2%}")
        
        return X_train_pca, X_test_pca
    
    def reshape_to_sequence(self, X):
        """Reshape to sequence format for CNN+BiLSTM"""
        print("\n" + "="*80)
        print("STEP 6: RESHAPE TO SEQUENCE")
        print("="*80)
        
        # Pad or truncate to seq_len
        n_samples, n_features = X.shape
        
        if n_features < self.seq_len:
            # Pad with zeros
            padding = np.zeros((n_samples, self.seq_len - n_features))
            X_padded = np.concatenate([X, padding], axis=1)
        else:
            # Truncate
            X_padded = X[:, :self.seq_len]
        
        # Reshape to (batch, seq_len, 1)
        X_reshaped = X_padded.reshape(n_samples, self.seq_len, 1)
        
        print(f"Reshaped: {X.shape} → {X_reshaped.shape}")
        print(f"Format: (batch={n_samples}, seq_len={self.seq_len}, features=1)")
        
        return X_reshaped
    
    def build_model(self, input_shape):
        """Build CNN + BiLSTM model"""
        print("\n" + "="*80)
        print("STEP 7: BUILD CNN + BiLSTM MODEL")
        print("="*80)
        
        model = models.Sequential([
            # CNN layers for local pattern extraction
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            layers.Conv1D(filters=128, kernel_size=3, activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            # BiLSTM layers for sequential dependencies
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.Dropout(0.4),
            
            layers.Bidirectional(layers.LSTM(32)),
            layers.Dropout(0.4),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            
            # Output layer
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.summary()
        
        return model
    
    def compile_model(self, class_weight=None):
        """Compile model with cost-sensitive learning"""
        print("\n" + "="*80)
        print("STEP 8: COMPILE MODEL (COST-SENSITIVE)")
        print("="*80)
        
        # Custom weighted loss for cost-sensitive learning
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        
        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        if class_weight:
            print(f"Class weights: {class_weight}")
        print("Optimizer: Adam (lr=0.001)")
        print("Loss: binary_crossentropy")
        
    def train(self, X_train, y_train, X_val, y_val, class_weight=None, epochs=50, batch_size=64):
        """Train the model"""
        print("\n" + "="*80)
        print("STEP 9: TRAINING")
        print("="*80)
        
        # Callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        print(f"\nTraining completed!")
        
    def find_optimal_threshold(self, X_val, y_val, metric='f1'):
        """Find optimal threshold for classification"""
        print("\n" + "="*80)
        print("STEP 10: THRESHOLD TUNING")
        print("="*80)
        
        y_proba = self.model.predict(X_val, verbose=0).flatten()
        
        thresholds = np.arange(0.1, 0.9, 0.01)
        scores = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_val, y_pred)
            elif metric == 'recall':
                score = recall_score(y_val, y_pred)
            else:
                score = f1_score(y_val, y_pred)
            
            scores.append(score)
        
        optimal_idx = np.argmax(scores)
        self.optimal_threshold = thresholds[optimal_idx]
        optimal_score = scores[optimal_idx]
        
        print(f"Optimal threshold: {self.optimal_threshold:.3f}")
        print(f"Metric ({metric}): {optimal_score:.4f}")
        
        return self.optimal_threshold
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n" + "="*80)
        print("STEP 11: EVALUATION")
        print("="*80)
        
        y_proba = self.model.predict(X_test, verbose=0).flatten()
        
        # Default threshold (0.5)
        y_pred_default = (y_proba >= 0.5).astype(int)
        
        # Optimal threshold
        y_pred_optimal = (y_proba >= self.optimal_threshold).astype(int)
        
        print("\nResults with DEFAULT threshold (0.5):")
        print(f"  Accuracy:  {accuracy_score(y_test, y_pred_default):.4f}")
        print(f"  Precision: {precision_score(y_test, y_pred_default):.4f}")
        print(f"  Recall:    {recall_score(y_test, y_pred_default):.4f}")
        print(f"  F1-Score:  {f1_score(y_test, y_pred_default):.4f}")
        print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}")
        
        print(f"\nResults with OPTIMAL threshold ({self.optimal_threshold:.3f}):")
        print(f"  Accuracy:  {accuracy_score(y_test, y_pred_optimal):.4f}")
        print(f"  Precision: {precision_score(y_test, y_pred_optimal):.4f}")
        print(f"  Recall:    {recall_score(y_test, y_pred_optimal):.4f}")
        print(f"  F1-Score:  {f1_score(y_test, y_pred_optimal):.4f}")
        print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}")
        
        print("\nConfusion Matrix (Optimal):")
        print(confusion_matrix(y_test, y_pred_optimal))
        
        print("\nClassification Report (Optimal):")
        print(classification_report(y_test, y_pred_optimal, target_names=['No Churn', 'Churn']))
        
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Train Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Train Acc')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Val Acc')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Recall
        axes[1, 0].plot(self.history.history['recall'], label='Train Recall')
        axes[1, 0].plot(self.history.history['val_recall'], label='Val Recall')
        axes[1, 0].set_title('Model Recall')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Recall')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # AUC
        axes[1, 1].plot(self.history.history['auc'], label='Train AUC')
        axes[1, 1].plot(self.history.history['val_auc'], label='Val AUC')
        axes[1, 1].set_title('Model AUC')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
        print("Saved: training_history.png")
        plt.show()


def main():
    """Main execution pipeline"""
    print("="*80)
    print("CHURN PREDICTION: CNN + BiLSTM WITH SMOTE & COST-SENSITIVE LEARNING")
    print("="*80)
    
    # Initialize model
    model = ChurnCNNBiLSTM(seq_len=20, use_pca=False)
    
    # Load data
    X, y = model.load_data('../dataset/bank_churn_dataset_80k.csv')
    
    # Split data (initial split before SMOTE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Apply SMOTE (only on training data)
    X_train_smote, y_train_smote = model.apply_smote(X_train, y_train)
    
    # Scale features (after SMOTE)
    X_train_scaled, X_test_scaled = model.scale_features(X_train_smote, X_test)
    
    # Feature ordering
    X_train_ordered, X_test_ordered = model.feature_ordering(
        X_train_scaled, X_test_scaled, y_train_smote
    )
    
    # Optional PCA
    X_train_pca, X_test_pca = model.apply_pca(X_train_ordered, X_test_ordered)
    
    # Reshape to sequence
    X_train_seq = model.reshape_to_sequence(X_train_pca)
    X_test_seq = model.reshape_to_sequence(X_test_pca)
    
    # Split for validation
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_seq, y_train_smote, test_size=0.15, random_state=42
    )
    
    # Build model
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    model.model = model.build_model(input_shape)
    
    # Calculate class weights for cost-sensitive learning
    class_counts = np.bincount(y_train_final)
    class_weight = {
        0: len(y_train_final) / (2 * class_counts[0]),
        1: len(y_train_final) / (2 * class_counts[1])
    }
    
    # Compile model
    model.compile_model(class_weight=class_weight)
    
    # Train model
    model.train(
        X_train_final, y_train_final,
        X_val, y_val,
        class_weight=class_weight,
        epochs=50,
        batch_size=64
    )
    
    # Find optimal threshold
    model.find_optimal_threshold(X_val, y_val, metric='f1')
    
    # Evaluate
    model.evaluate(X_test_seq, y_test)
    
    # Plot training history
    model.plot_training_history()
    
    # Save model
    import os
    os.makedirs('../models', exist_ok=True)
    model.model.save('../models/churn_cnn_bilstm.h5')
    print("\nModel saved: models/churn_cnn_bilstm.h5")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED!")
    print("="*80)


if __name__ == "__main__":
    main()
