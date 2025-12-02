"""
Churn Prediction with TabTransformer + MLP
Full pipeline with SMOTE, cost-sensitive learning, and threshold tuning
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score, recall_score, fbeta_score, 
    confusion_matrix, classification_report, accuracy_score, precision_score
)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class ChurnDataset(Dataset):
    """PyTorch Dataset for Churn data"""
    def __init__(self, cat_features, num_features, labels):
        self.cat_features = torch.LongTensor(cat_features)
        self.num_features = torch.FloatTensor(num_features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.cat_features[idx], self.num_features[idx], self.labels[idx]


class TabTransformer(nn.Module):
    """
    TabTransformer architecture:
    - Embeddings for categorical features
    - Transformer Encoder (2 layers, 4 heads)
    - Concatenate with numeric features
    - MLP (128 → 64 → 1)
    """
    def __init__(self, cat_dims, num_features, emb_dim=16, n_heads=4, n_layers=2, dropout=0.3):
        super(TabTransformer, self).__init__()
        
        # Embedding layers for each categorical column
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=dim, embedding_dim=emb_dim)
            for dim in cat_dims
        ])
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=n_heads,
            dim_feedforward=64,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Calculate flattened dimension
        self.cat_flatten_dim = len(cat_dims) * emb_dim
        
        # MLP layers
        self.mlp = nn.Sequential(
            nn.Linear(self.cat_flatten_dim + num_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, cat_x, num_x):
        # Embed categorical features
        embeddings = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_embeddings = torch.stack(embeddings, dim=1)  # (batch, n_cat, emb_dim)
        
        # Pass through transformer
        transformer_out = self.transformer(cat_embeddings)  # (batch, n_cat, emb_dim)
        
        # Flatten transformer output
        transformer_flat = transformer_out.reshape(transformer_out.size(0), -1)
        
        # Concatenate with numeric features
        combined = torch.cat([transformer_flat, num_x], dim=1)
        
        # Pass through MLP
        output = self.mlp(combined)
        
        return output.squeeze()


class ChurnTabTransformer:
    """Complete pipeline for churn prediction with TabTransformer"""
    
    def __init__(self, emb_dim=16, n_heads=4, n_layers=2, dropout=0.3):
        self.emb_dim = emb_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        
        self.cat_encoders = {}
        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Define categorical and numeric columns
        self.cat_columns = [
            'gender', 'occupation', 'origin_province', 'married',
            'active_member', 'customer_segment', 'loyalty_level',
            'digital_behavior', 'risk_segment', 'cluster_group'
        ]
        self.num_columns = None  # Will be set after loading data
        
        print(f"Using device: {self.device}")
    
    def load_data(self, filepath):
        """Load and preprocess data"""
        print("\n" + "="*80)
        print("STEP 1: LOADING DATA")
        print("="*80)
        
        df = pd.read_csv(filepath)
        print(f"Loaded dataset: {df.shape}")
        
        # Drop non-feature columns
        drop_cols = [
            'id', 'full_name', 'address', 'last_active_date', 
            'last_transaction_month', 'created_date'
        ]
        df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')
        
        # Separate features and target
        X = df.drop(columns=['exit'])
        y = df['exit'].astype(int).values
        
        # Identify numeric columns (all except categorical)
        self.num_columns = [col for col in X.columns if col not in self.cat_columns]
        
        print(f"Categorical columns: {len(self.cat_columns)}")
        print(f"Numeric columns: {len(self.num_columns)}")
        print(f"Target distribution: {np.bincount(y)}")
        print(f"Churn rate: {y.mean():.2%}")
        
        return X, y
    
    def preprocess_features(self, X_train, X_test, fit=True):
        """Encode categorical and scale numeric features"""
        print("\n" + "="*80)
        print("STEP 2: PREPROCESSING FEATURES")
        print("="*80)
        
        # Encode categorical features
        cat_train = X_train[self.cat_columns].copy()
        cat_test = X_test[self.cat_columns].copy()
        
        if fit:
            for col in self.cat_columns:
                le = LabelEncoder()
                cat_train[col] = le.fit_transform(cat_train[col].astype(str))
                cat_test[col] = le.transform(cat_test[col].astype(str))
                self.cat_encoders[col] = le
        else:
            for col in self.cat_columns:
                cat_train[col] = self.cat_encoders[col].transform(cat_train[col].astype(str))
                cat_test[col] = self.cat_encoders[col].transform(cat_test[col].astype(str))
        
        # Get categorical dimensions for embeddings
        cat_dims = [len(self.cat_encoders[col].classes_) for col in self.cat_columns]
        
        # Scale numeric features
        num_train = X_train[self.num_columns].values
        num_test = X_test[self.num_columns].values
        
        if fit:
            num_train = self.scaler.fit_transform(num_train)
            num_test = self.scaler.transform(num_test)
        else:
            num_train = self.scaler.transform(num_train)
            num_test = self.scaler.transform(num_test)
        
        print(f"Encoded {len(self.cat_columns)} categorical features")
        print(f"Scaled {len(self.num_columns)} numeric features")
        print(f"Categorical dimensions: {cat_dims}")
        
        return cat_train.values, num_train, cat_test.values, num_test, cat_dims
    
    def apply_smote(self, cat_train, num_train, y_train):
        """Apply SMOTE to balance dataset"""
        print("\n" + "="*80)
        print("STEP 3: APPLYING SMOTE")
        print("="*80)
        
        # Combine features for SMOTE
        X_combined = np.concatenate([cat_train, num_train], axis=1)
        
        print(f"Before SMOTE: {np.bincount(y_train)}")
        
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_combined, y_train)
        
        # Split back into categorical and numeric
        n_cat = cat_train.shape[1]
        cat_resampled = X_resampled[:, :n_cat].astype(int)
        num_resampled = X_resampled[:, n_cat:]
        
        print(f"After SMOTE: {np.bincount(y_resampled)}")
        print(f"New dataset size: {len(y_resampled)}")
        
        return cat_resampled, num_resampled, y_resampled
    
    def build_model(self, cat_dims, num_features):
        """Build TabTransformer model"""
        print("\n" + "="*80)
        print("STEP 4: BUILDING MODEL")
        print("="*80)
        
        self.model = TabTransformer(
            cat_dims=cat_dims,
            num_features=num_features,
            emb_dim=self.emb_dim,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Model architecture: TabTransformer")
        print(f"Embedding dimension: {self.emb_dim}")
        print(f"Transformer heads: {self.n_heads}")
        print(f"Transformer layers: {self.n_layers}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
    
    def train(self, train_loader, val_loader, epochs=30, lr=0.001, class_weight=2.0):
        """Train model with cost-sensitive loss"""
        print("\n" + "="*80)
        print("STEP 5: TRAINING MODEL")
        print("="*80)
        
        # Loss function with class weight
        pos_weight = torch.tensor([class_weight]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        # Optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        history = {
            'train_loss': [], 'val_loss': [],
            'train_auc': [], 'val_auc': [],
            'train_recall': [], 'val_recall': []
        }
        
        best_val_auc = 0
        patience_counter = 0
        early_stop_patience = 10
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_losses = []
            train_preds = []
            train_labels = []
            
            for cat_batch, num_batch, label_batch in train_loader:
                cat_batch = cat_batch.to(self.device)
                num_batch = num_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(cat_batch, num_batch)
                loss = criterion(outputs, label_batch)
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
                train_preds.extend(torch.sigmoid(outputs).detach().cpu().numpy())
                train_labels.extend(label_batch.cpu().numpy())
            
            # Validation phase
            self.model.eval()
            val_losses = []
            val_preds = []
            val_labels = []
            
            with torch.no_grad():
                for cat_batch, num_batch, label_batch in val_loader:
                    cat_batch = cat_batch.to(self.device)
                    num_batch = num_batch.to(self.device)
                    label_batch = label_batch.to(self.device)
                    
                    outputs = self.model(cat_batch, num_batch)
                    loss = criterion(outputs, label_batch)
                    
                    val_losses.append(loss.item())
                    val_preds.extend(torch.sigmoid(outputs).cpu().numpy())
                    val_labels.extend(label_batch.cpu().numpy())
            
            # Calculate metrics
            train_loss = np.mean(train_losses)
            val_loss = np.mean(val_losses)
            
            train_preds_binary = (np.array(train_preds) > 0.5).astype(int)
            val_preds_binary = (np.array(val_preds) > 0.5).astype(int)
            
            train_auc = roc_auc_score(train_labels, train_preds)
            val_auc = roc_auc_score(val_labels, val_preds)
            
            train_recall = recall_score(train_labels, train_preds_binary)
            val_recall = recall_score(val_labels, val_preds_binary)
            
            # Store history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_auc'].append(train_auc)
            history['val_auc'].append(val_auc)
            history['train_recall'].append(train_recall)
            history['val_recall'].append(val_recall)
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} "
                      f"AUC: {train_auc:.4f}/{val_auc:.4f} "
                      f"Recall: {train_recall:.4f}/{val_recall:.4f}")
            
            # Learning rate scheduling
            scheduler.step(val_auc)
            
            # Early stopping
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                import os
                os.makedirs('../../models', exist_ok=True)
                torch.save(self.model.state_dict(), '../../models/tabtransformer_best.pth')
            else:
                patience_counter += 1
            
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
        
        print(f"\nTraining completed!")
        print(f"Best validation AUC: {best_val_auc:.4f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('../../models/tabtransformer_best.pth'))
        
        return history
    
    def evaluate(self, test_loader, threshold=0.4):
        """Evaluate model on test set"""
        print("\n" + "="*80)
        print(f"STEP 6: EVALUATION (threshold={threshold})")
        print("="*80)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for cat_batch, num_batch, label_batch in test_loader:
                cat_batch = cat_batch.to(self.device)
                num_batch = num_batch.to(self.device)
                
                outputs = self.model(cat_batch, num_batch)
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(label_batch.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Apply threshold
        preds_binary = (all_preds > threshold).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, preds_binary)
        precision = precision_score(all_labels, preds_binary)
        recall = recall_score(all_labels, preds_binary)
        f1 = fbeta_score(all_labels, preds_binary, beta=1)
        f2 = fbeta_score(all_labels, preds_binary, beta=2)
        auc = roc_auc_score(all_labels, all_preds)
        
        print(f"\nMetrics with threshold {threshold}:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  F2-Score:  {f2:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, preds_binary)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(all_labels, preds_binary, 
                                   target_names=['No Churn', 'Churn']))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'f2': f2,
            'auc': auc,
            'predictions': all_preds,
            'labels': all_labels
        }
    
    def plot_history(self, history):
        """Plot training history"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Loss
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # AUC
        axes[1].plot(history['train_auc'], label='Train AUC')
        axes[1].plot(history['val_auc'], label='Val AUC')
        axes[1].set_title('ROC-AUC Score')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('AUC')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Recall
        axes[2].plot(history['train_recall'], label='Train Recall')
        axes[2].plot(history['val_recall'], label='Val Recall')
        axes[2].set_title('Recall')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Recall')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('tabtransformer_history.png', dpi=100, bbox_inches='tight')
        print("\nSaved: tabtransformer_history.png")
        plt.show()
    
    def predict(self, cat_features, num_features, threshold=0.4):
        """Inference function for new data"""
        self.model.eval()
        
        with torch.no_grad():
            cat_tensor = torch.LongTensor(cat_features).to(self.device)
            num_tensor = torch.FloatTensor(num_features).to(self.device)
            
            outputs = self.model(cat_tensor, num_tensor)
            probs = outputs.cpu().numpy()
            preds = (probs > threshold).astype(int)
        
        return probs, preds


def main():
    """Main execution pipeline"""
    print("="*80)
    print("CHURN PREDICTION: TabTransformer + MLP")
    print("="*80)
    
    # Initialize model
    model = ChurnTabTransformer(emb_dim=16, n_heads=4, n_layers=2, dropout=0.3)
    
    # Load data
    X, y = model.load_data('../../dataset/bank_churn_dataset_80k.csv')
    
    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Preprocess features
    cat_train, num_train, cat_test, num_test, cat_dims = model.preprocess_features(
        X_train, X_test, fit=True
    )
    
    # Apply SMOTE on training data
    cat_train_smote, num_train_smote, y_train_smote = model.apply_smote(
        cat_train, num_train, y_train
    )
    
    # Create validation split
    cat_train_final, cat_val, num_train_final, num_val, y_train_final, y_val = train_test_split(
        cat_train_smote, num_train_smote, y_train_smote, 
        test_size=0.15, random_state=42
    )
    
    # Create datasets and dataloaders
    train_dataset = ChurnDataset(cat_train_final, num_train_final, y_train_final)
    val_dataset = ChurnDataset(cat_val, num_val, y_val)
    test_dataset = ChurnDataset(cat_test, num_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # Build model
    model.build_model(cat_dims=cat_dims, num_features=num_train.shape[1])
    
    # Train model
    history = model.train(
        train_loader, val_loader, 
        epochs=50, lr=0.001, class_weight=2.5
    )
    
    # Plot training history
    model.plot_history(history)
    
    # Evaluate on test set with threshold 0.4
    results = model.evaluate(test_loader, threshold=0.4)
    
    # Save model
    import os
    os.makedirs('../../models', exist_ok=True)
    torch.save(model.model.state_dict(), '../../models/tabtransformer_final.pth')
    print("\nModel saved: ../../models/tabtransformer_final.pth")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED!")
    print("="*80)


if __name__ == "__main__":
    main()
