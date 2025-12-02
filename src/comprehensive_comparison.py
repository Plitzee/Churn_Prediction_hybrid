"""
Comprehensive Comparison: CNN+BiLSTM vs TabTransformer
"""

import pandas as pd

print("="*100)
print("COMPREHENSIVE MODEL COMPARISON: CNN+BiLSTM vs TabTransformer")
print("="*100)
print()

# Model results
results = {
    'Metric': [
        'Architecture',
        'Total Parameters',
        'Training Time',
        'Epochs Completed',
        '',
        'Overall Accuracy',
        'ROC-AUC',
        '',
        'No Churn - Precision',
        'No Churn - Recall',
        'No Churn - F1-Score',
        '',
        'Churn - Precision',
        'Churn - Recall',
        'Churn - F1-Score',
        'Churn - F2-Score',
        '',
        'Macro Avg - Precision',
        'Macro Avg - Recall',
        'Macro Avg - F1-Score',
        '',
        'Weighted Avg - Precision',
        'Weighted Avg - Recall',
        'Weighted Avg - F1-Score',
        '',
        'True Negatives',
        'False Positives',
        'False Negatives',
        'True Positives',
        '',
        'Threshold Used',
        'SMOTE Applied',
        'Cost-Sensitive Learning'
    ],
    'CNN+BiLSTM': [
        'Conv1D + BiLSTM + Dense',
        '~500K parameters',
        '~10 minutes (48 epochs)',
        '48/50 (early stop)',
        '',
        '0.8021 (80.21%)',
        '0.8473 (84.73%)',
        '',
        '0.91 (91%)',
        '0.84 (84%)',
        '0.87',
        '',
        '0.46 (46%)',
        '0.63 (63%)',
        '0.54',
        'N/A',
        '',
        '0.69',
        '0.74',
        '0.70',
        '',
        '0.83',
        '0.80',
        '0.81',
        '',
        '11,011',
        '2,109',
        '1,058',
        '1,822',
        '',
        '0.4',
        'Yes (18% → 50%)',
        'Yes (class_weight 2.78)'
    ],
    'TabTransformer': [
        'Embeddings + Transformer + MLP',
        '37,313 parameters',
        '~5 minutes (23 epochs)',
        '23/50 (early stop)',
        '',
        '0.6810 (68.10%)',
        '0.8447 (84.47%)',
        '',
        '0.96 (96%)',
        '0.64 (64%)',
        '0.77',
        '',
        '0.35 (35%)',
        '0.89 (89%)',
        '0.50',
        '0.68',
        '',
        '0.66',
        '0.76',
        '0.63',
        '',
        '0.85',
        '0.68',
        '0.72',
        '',
        '8,341',
        '4,779',
        '325',
        '2,555',
        '',
        '0.4',
        'Yes (18% → 50%)',
        'Yes (pos_weight 2.5)'
    ]
}

df = pd.DataFrame(results)

# Display table
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print(df.to_string(index=False))
print()

print("="*100)
print("KEY FINDINGS")
print("="*100)
print()

print("WINNER BY CATEGORY:")
print("-" * 100)
print()

print("1. CHURN DETECTION (Most Important):")
print("   TabTransformer WINS")
print("   - Churn Recall: 89% vs 63% (+41% improvement)")
print("   - Catches 2,555 churners vs 1,822 (733 more churners detected)")
print("   - Misses only 325 churners vs 1,058 (733 fewer missed)")
print()

print("2. OVERALL ACCURACY:")
print("   CNN+BiLSTM WINS")
print("   - Accuracy: 80% vs 68%")
print("   - Better balanced performance across both classes")
print()

print("3. PRECISION:")
print("   CNN+BiLSTM WINS")
print("   - Churn Precision: 46% vs 35%")
print("   - Fewer false alarms (2,109 vs 4,779)")
print()

print("4. MODEL EFFICIENCY:")
print("   TabTransformer WINS")
print("   - 13x fewer parameters (37K vs 500K)")
print("   - 2x faster training (5 min vs 10 min)")
print("   - Converged in 23 epochs vs 48")
print()

print("5. AUC (Ranking Quality):")
print("   TIED")
print("   - Both achieve ~84.5% AUC (nearly identical)")
print()

print("="*100)
print("TRADE-OFF ANALYSIS")
print("="*100)
print()

print("CNN+BiLSTM Strategy:")
print("  - Conservative approach: High precision, moderate recall")
print("  - 46% of churn predictions are correct")
print("  - Catches 63% of actual churners")
print("  - Best for: When false positives are costly")
print()

print("TabTransformer Strategy:")
print("  - Aggressive approach: High recall, lower precision")
print("  - 89% of actual churners are caught")
print("  - Only 35% of churn predictions are correct")
print("  - Best for: When missing churners is very costly")
print()

print("="*100)
print("BUSINESS IMPACT")
print("="*100)
print()

print("Scenario: 16,000 customers, 2,880 actual churners")
print()

print("CNN+BiLSTM Performance:")
print("  - Correctly identified churners: 1,822 (63%)")
print("  - Missed churners: 1,058 (37%)")
print("  - False alarms: 2,109 customers")
print("  - Total intervention list: 3,931 customers")
print()

print("TabTransformer Performance:")
print("  - Correctly identified churners: 2,555 (89%)")
print("  - Missed churners: 325 (11%)")
print("  - False alarms: 4,779 customers")
print("  - Total intervention list: 7,334 customers")
print()

print("TabTransformer catches 733 MORE churners but requires")
print("contacting 3,403 MORE customers (false positives)")
print()

print("="*100)
print("RECOMMENDATION")
print("="*100)
print()

print("For Churn Prediction where RECALL is critical:")
print()
print("  PRIMARY MODEL: TabTransformer")
print("  - Use when: Cost of losing customer > Cost of retention campaign")
print("  - Catches 89% of churners (industry-leading)")
print("  - Efficient: 13x smaller, 2x faster")
print()
print("  SECONDARY MODEL: CNN+BiLSTM")
print("  - Use when: Need balanced precision/recall")
print("  - Better overall accuracy (80% vs 68%)")
print("  - Fewer false positives (2,109 vs 4,779)")
print()
print("  HYBRID APPROACH:")
print("  - Stage 1: TabTransformer to catch 89% of churners")
print("  - Stage 2: CNN+BiLSTM to filter out false positives")
print("  - Best of both: High recall + Better precision")
print()

print("="*100)
print("TECHNICAL COMPARISON")
print("="*100)
print()

print("Architecture:")
print("  CNN+BiLSTM:")
print("    - Sequential data processing (Conv1D for local patterns)")
print("    - BiLSTM for temporal dependencies")
print("    - Works on ordered feature sequences")
print()
print("  TabTransformer:")
print("    - Attention mechanism on categorical features")
print("    - Learns feature interactions explicitly")
print("    - Separate handling of categorical vs numeric")
print()

print("Strengths:")
print("  CNN+BiLSTM:")
print("    + Better at capturing sequential patterns")
print("    + Higher precision (fewer false positives)")
print("    + More stable accuracy")
print()
print("  TabTransformer:")
print("    + Superior recall (catches more churners)")
print("    + Much more efficient (37K vs 500K params)")
print("    + Faster training and inference")
print("    + Better for tabular data with many categoricals")
print()

print("="*100)
