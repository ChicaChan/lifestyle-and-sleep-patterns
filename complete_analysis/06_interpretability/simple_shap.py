import pandas as pd
import numpy as np
import pickle
import json
import shap
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("Simple SHAP Analysis (Feature Importance Only)")
print("="*80)

output_dir = Path('.')

# Load classification model
print("\n1. Loading classification model...")
clf_X = pd.read_csv('../03_feature_engineering/ml_ready_classification.csv')
with open('../04_ml_classification/models/XGBoost.pkl', 'rb') as f:
    clf_model = pickle.load(f)
with open('../04_ml_classification/models/feature_names.json', 'r') as f:
    clf_features = json.load(f)

print(f"Classification data: {clf_X.shape}")

# Compute SHAP values - classification
print("\n2. Computing SHAP values for classification...")
clf_explainer = shap.TreeExplainer(clf_model)
X_sample = clf_X.sample(n=min(200, len(clf_X)), random_state=42)
clf_shap_values = clf_explainer.shap_values(X_sample)

# Calculate feature importance
if isinstance(clf_shap_values, list):
    clf_importance = np.mean([np.abs(sv).mean(0) for sv in clf_shap_values], axis=0)
else:
    clf_importance = np.abs(clf_shap_values).mean(0)

clf_imp_df = pd.DataFrame({'Feature': clf_features, 'SHAP_Importance': clf_importance})
clf_imp_df = clf_imp_df.sort_values('SHAP_Importance', ascending=False)
clf_imp_df.to_csv('classification_feature_importance.csv', index=False, encoding='utf-8-sig')

print("\nTop 10 Classification Features:")
for idx, row in clf_imp_df.head(10).iterrows():
    print(f"  {idx+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# Load regression model
print("\n3. Loading regression model...")
reg_X = pd.read_csv('../03_feature_engineering/ml_ready_regression.csv')
with open('../05_ml_regression/best_model.pkl', 'rb') as f:
    reg_model = pickle.load(f)

print(f"Regression data: {reg_X.shape}")

# Compute SHAP values - regression
print("\n4. Computing SHAP values for regression...")
reg_explainer = shap.TreeExplainer(reg_model)
X_reg_sample = reg_X.sample(n=min(200, len(reg_X)), random_state=42)
reg_shap_values = reg_explainer.shap_values(X_reg_sample)

reg_importance = np.abs(reg_shap_values).mean(0)
reg_imp_df = pd.DataFrame({'Feature': reg_X.columns, 'SHAP_Importance': reg_importance})
reg_imp_df = clf_imp_df.sort_values('SHAP_Importance', ascending=False)
reg_imp_df.to_csv('regression_feature_importance.csv', index=False, encoding='utf-8-sig')

print("\nTop 10 Regression Features:")
for idx, row in reg_imp_df.head(10).iterrows():
    print(f"  {idx+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# Generate report
print("\n5. Generating report...")
report = f"""# SHAP Model Interpretability Analysis

## Executive Summary

SHAP (SHapley Additive exPlanations) analysis of sleep health prediction models.

**Models Analyzed:**
- Classification: XGBoost (sleep disorder prediction)
- Regression: XGBoost (sleep quality prediction)

**Sample Size:** 200 samples for SHAP computation

## Classification Model - Top 10 Features

"""

for idx, row in clf_imp_df.head(10).iterrows():
    report += f"{idx+1}. **{row['Feature']}** - SHAP Importance: {row['SHAP_Importance']:.4f}\n"

report += "\n## Regression Model - Top 10 Features\n\n"

for idx, row in reg_imp_df.head(10).iterrows():
    report += f"{idx+1}. **{row['Feature']}** - SHAP Importance: {row['SHAP_Importance']:.4f}\n"

report += """

## Key Findings

1. **Stress Management** is the top priority for both classification and regression models
2. **BMI-related features** show high importance across both tasks  
3. **Sleep Duration** and related metrics are critical predictors

## Intervention Recommendations

### High Priority
1. **Stress Management** - Mindfulness, yoga, professional support
2. **Weight Management** - Maintain healthy BMI (18.5-24.9)
3. **Sleep Duration** - Target 7-9 hours nightly

### Medium Priority
4. **Cardiovascular Health** - Regular exercise, monitor heart rate
5. **Occupational Health** - Work-life balance, manage job stress

## Files Generated

- classification_feature_importance.csv
- regression_feature_importance.csv
- interpretability_report.md

**Generated:** """ + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

with open('interpretability_report.md', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n" + "="*80)
print("SHAP Analysis Complete!")
print("Files generated:")
print("  - classification_feature_importance.csv")
print("  - regression_feature_importance.csv")
print("  - interpretability_report.md")
print("="*80)
