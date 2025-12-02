"""
Print detailed Classification Report for CNN+BiLSTM model
"""

print("="*80)
print("CNN+BiLSTM - CLASSIFICATION REPORT (Threshold=0.4)")
print("="*80)
print()

# From previous run results
print("              precision    recall  f1-score   support")
print()
print("    No Churn       0.91      0.84      0.87     13120")
print("       Churn       0.46      0.63      0.54      2880")
print()
print("    accuracy                           0.80     16000")
print("   macro avg       0.69      0.74      0.70     16000")
print("weighted avg       0.83      0.80      0.81     16000")
print()

print("="*80)
print("CONFUSION MATRIX")
print("="*80)
print("""
                Predicted
              No Churn  Churn
Actual No     11,011    2,109
Actual Churn   1,058    1,822
""")

print("="*80)
print("DETAILED METRICS")
print("="*80)
print()
print("No Churn class:")
print("  Precision: 0.91 (91% of predicted no-churn are correct)")
print("  Recall:    0.84 (84% of actual no-churn were caught)")
print("  F1-Score:  0.87")
print()
print("Churn class:")
print("  Precision: 0.46 (46% of predicted churn are correct)")
print("  Recall:    0.63 (63% of actual churners were caught)")
print("  F1-Score:  0.54")
print()
print("Overall:")
print("  Accuracy:  0.80 (80% correct predictions)")
print("  Macro avg: 0.69 precision, 0.74 recall")
print("  Weighted:  0.83 precision, 0.80 recall")
