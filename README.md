# Churn Prediction - Hybrid Deep Learning Models

Customer churn prediction using hybrid deep learning architectures with SMOTE balancing and threshold optimization.

## 📊 Dataset

**Source:** [Vietnam Bank Churn Dataset 2025](https://www.kaggle.com/datasets/tranhuunhan/vietnam-bank-churn-dataset-2025/data)

- **Size:** 80,000 customers
- **Features:** 26 attributes (numeric + categorical)
- **Target:** Binary classification (Churn: 18%, No Churn: 82%)
- **Features include:** Credit score, age, balance, engagement score, risk score, loyalty level, etc.

## 🎯 Problem Statement

Predict customer churn in Vietnamese banking sector using advanced deep learning techniques with focus on maximizing **Recall** to catch potential churners.

## 🏗️ Model Architectures

### 1. CNN + BiLSTM (TensorFlow/Keras)
- **Architecture:** Conv1D → BiLSTM → Dense
- **Parameters:** ~500K
- **Training:** 48 epochs (~10 minutes)
- **Performance:**
  - Recall: **63.3%**
  - Precision: 46.3%
  - Accuracy: 80.2%
  - AUC: 84.7%

### 2. TabTransformer (PyTorch) 🏆
- **Architecture:** Embeddings → Transformer Encoder → MLP
- **Parameters:** 37K (13x smaller)
- **Training:** 23 epochs (~5 minutes, 2x faster)
- **Performance:**
  - Recall: **88.7%** ⭐
  - Precision: 34.8%
  - Accuracy: 68.1%
  - AUC: 84.5%

## 🔄 Pipeline

```
Raw Data (80k samples, 18% churn)
    ↓
Train/Test Split (80/20, stratified)
    ↓
SMOTE Balancing (18% → 50% on training only)
    ↓
Feature Engineering
    ├─ Categorical: LabelEncoder
    └─ Numeric: StandardScaler
    ↓
Model Training
    ├─ Cost-Sensitive Learning (class weights)
    ├─ Early Stopping (patience=10)
    └─ Learning Rate Scheduling
    ↓
Threshold Tuning (optimal: 0.4 instead of 0.5)
    ↓
Evaluation
```

## 📈 Results Comparison

| Metric | CNN+BiLSTM | TabTransformer | Winner |
|--------|------------|----------------|---------|
| **Churn Recall** | 63.3% | **88.7%** | 🏆 TabTransformer (+40%) |
| Churn Precision | 46.3% | 34.8% | CNN+BiLSTM |
| Overall Accuracy | 80.2% | 68.1% | CNN+BiLSTM |
| ROC-AUC | 84.7% | 84.5% | ≈ Tied |
| Parameters | 500K | 37K | TabTransformer (13x smaller) |
| Training Time | 10 min | 5 min | TabTransformer (2x faster) |

### Confusion Matrix Comparison

**CNN+BiLSTM:**
```
Predicted:     No Churn  Churn
Actual No      11,011    2,109
Actual Churn    1,058    1,822  (63% caught)
```

**TabTransformer:**
```
Predicted:     No Churn  Churn
Actual No       8,341    4,779
Actual Churn      325    2,555  (89% caught)
```

**Business Impact:** TabTransformer catches **733 more churners** (2,555 vs 1,822) but generates 2,670 more false positives.

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Plitzee/Churn_Prediction_hybrid.git
cd Churn_Prediction_hybrid

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

Download from [Kaggle](https://www.kaggle.com/datasets/tranhuunhan/vietnam-bank-churn-dataset-2025/data) and place in `dataset/` folder:
```
dataset/bank_churn_dataset_80k.csv
```

### Run Models

**CNN + BiLSTM:**
```bash
cd src/cnn_bilstm
python churn_cnn_bilstm.py
```

**TabTransformer:**
```bash
cd src/tabtransformer
python churn_tabtransformer.py
```

**Compare Models:**
```bash
cd src
python comprehensive_comparison.py
```

## 📁 Project Structure

```
Churn_Prediction_hybrid/
├── dataset/
│   └── bank_churn_dataset_80k.csv
├── models/
│   ├── churn_cnn_bilstm.h5
│   └── tabtransformer_best.pth
├── src/
│   ├── cnn_bilstm/
│   │   ├── churn_cnn_bilstm.py
│   │   ├── classification_report.py
│   │   └── training_history.png
│   ├── tabtransformer/
│   │   ├── churn_tabtransformer.py
│   │   └── tabtransformer_history.png
│   └── comprehensive_comparison.py
├── code.ipynb
├── requirements.txt
└── README.md
```

## 🔧 Key Features

### 1. Class Imbalance Handling
- **SMOTE:** Synthetic Minority Over-sampling (18% → 50%)
- **Cost-Sensitive Learning:** Higher penalty for churn class errors
- **Threshold Tuning:** Optimal threshold 0.4 (not default 0.5)

### 2. Advanced Architectures
- **CNN+BiLSTM:** Captures sequential patterns and temporal dependencies
- **TabTransformer:** Attention mechanism for tabular categorical features

### 3. Performance Optimization
- Early Stopping (patience=10)
- Learning Rate Scheduling (ReduceLROnPlateau)
- Stratified train/test split

## 📊 Technical Details

### CNN + BiLSTM Architecture
```python
Input (batch, 20, 1)
    ↓
Conv1D(64 filters) → MaxPooling → Dropout(0.3)
    ↓
Conv1D(128 filters) → MaxPooling → Dropout(0.3)
    ↓
BiLSTM(64 units) → Dropout(0.3)
    ↓
BiLSTM(32 units) → Dropout(0.3)
    ↓
Dense(64) → Dense(32) → Dense(1, sigmoid)
```

### TabTransformer Architecture
```python
Categorical Input → Embeddings (dim=16)
    ↓
TransformerEncoder (2 layers, 4 heads)
    ↓
Flatten + Concat Numeric Features
    ↓
MLP: Linear(128) → Linear(64) → Linear(1, sigmoid)
```

## 💡 Key Insights

1. **TabTransformer Superior for Churn Detection:**
   - 88.7% recall (industry-leading)
   - Catches 733 more churners than CNN+BiLSTM
   - 13x more efficient (37K vs 500K params)

2. **Trade-off Analysis:**
   - TabTransformer: High recall, lower precision (aggressive)
   - CNN+BiLSTM: Balanced accuracy, moderate recall (conservative)

3. **Recommendation:**
   - **Primary:** TabTransformer (when cost of losing customer > retention cost)
   - **Secondary:** CNN+BiLSTM (when false positives are costly)
   - **Hybrid:** Use both in 2-stage filtering

## 📚 Requirements

```
tensorflow>=2.15.0
torch>=2.0.0
numpy>=1.26.0
pandas>=2.2.0
scikit-learn>=1.5.0
imbalanced-learn>=0.12.0
matplotlib>=3.8.0
seaborn>=0.13.0
```

## 🎯 Use Cases

- **Banking:** Customer retention programs
- **Telecom:** Subscriber churn prediction
- **SaaS:** User churn forecasting
- **E-commerce:** Customer lifecycle management

## 📝 Citation

```
@misc{churn_prediction_hybrid_2025,
  author = {Plitzee},
  title = {Churn Prediction with Hybrid Deep Learning Models},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/Plitzee/Churn_Prediction_hybrid}
}
```

**Dataset:**
```
@misc{vietnam_bank_churn_2025,
  author = {Tran Huu Nhan},
  title = {Vietnam Bank Churn Dataset 2025},
  year = {2025},
  publisher = {Kaggle},
  url = {https://www.kaggle.com/datasets/tranhuunhan/vietnam-bank-churn-dataset-2025}
}
```

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

## 📄 License

MIT License

## 👤 Author

**Plitzee**
- GitHub: [@Plitzee](https://github.com/Plitzee)

## 🙏 Acknowledgments

- Dataset by Tran Huu Nhan on Kaggle
- Inspired by state-of-the-art tabular deep learning research
- TabTransformer architecture based on "TabTransformer: Tabular Data Modeling Using Contextual Embeddings"
