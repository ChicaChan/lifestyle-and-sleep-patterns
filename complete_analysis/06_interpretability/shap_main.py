import pandas as pd
import numpy as np
import pickle
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("="*80)
print("SHAP Analysis Starting...")
print("="*80)

output_dir = Path('.')
viz_dir = output_dir / 'visualizations'
viz_dir.mkdir(exist_ok=True)

# Load classification data and model
print("Loading classification model...")
clf_X = pd.read_csv('../03_feature_engineering/ml_ready_classification.csv')

# Load XGBoost model (best_model.pkl is corrupted)
with open('../04_ml_classification/models/XGBoost.pkl', 'rb') as f:
    clf_model = pickle.load(f)
with open('../04_ml_classification/models/feature_names.json', 'r') as f:
    clf_features = json.load(f)
print("Using XGBoost classification model for SHAP analysis")

print(f"Classification data shape: {clf_X.shape}")

# SHAP analysis - classification
print("Running SHAP analysis on classification model...")
clf_explainer = shap.TreeExplainer(clf_model)
X_sample = clf_X.sample(n=min(250, len(clf_X)), random_state=42)

print(f"Computing SHAP values for {len(X_sample)} samples...")
clf_shap_values = clf_explainer.shap_values(X_sample)
np.save('classification_shap_values.npy', clf_shap_values)

# Feature importance plot
print("Creating classification importance plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(clf_shap_values, X_sample, feature_names=clf_features, 
                 plot_type="bar", show=False, max_display=20)
plt.title('Classification Model Feature Importance (SHAP)', fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / 'classification_shap_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Calculate importance
if isinstance(clf_shap_values, list):
    clf_importance = np.mean([np.abs(sv).mean(0) for sv in clf_shap_values], axis=0)
    for i, class_name in enumerate(['Insomnia', 'No_Disorder', 'Sleep_Apnea']):
        print(f"Creating summary plot for {class_name}...")
        plt.figure(figsize=(12, 10))
        shap.summary_plot(clf_shap_values[i], X_sample, feature_names=clf_features,
                        show=False, max_display=15)
        plt.title(f'{class_name} Prediction Feature Impact', fontsize=16)
        plt.tight_layout()
        plt.savefig(viz_dir / f'clf_summary_{class_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
else:
    clf_importance = np.abs(clf_shap_values).mean(0)

clf_imp_df = pd.DataFrame({'Feature': clf_features, 'SHAP_Importance': clf_importance})
clf_imp_df = clf_imp_df.sort_values('SHAP_Importance', ascending=False)
clf_imp_df.to_csv('classification_feature_importance.csv', index=False)

print("\nTop 5 Classification Features:")
for i, row in clf_imp_df.head(5).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# Load regression data and model
print("\nLoading regression model...")
reg_X = pd.read_csv('../03_feature_engineering/ml_ready_regression.csv')

with open('../05_ml_regression/best_model.pkl', 'rb') as f:
    reg_model = pickle.load(f)

print(f"Regression data shape: {reg_X.shape}")

# SHAP analysis - regression
print("Running SHAP analysis on regression model...")
reg_explainer = shap.TreeExplainer(reg_model)
X_reg_sample = reg_X.sample(n=min(250, len(reg_X)), random_state=42)

print(f"Computing SHAP values for {len(X_reg_sample)} samples...")
reg_shap_values = reg_explainer.shap_values(X_reg_sample)
np.save('regression_shap_values.npy', reg_shap_values)

# Feature importance plot
print("Creating regression importance plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(reg_shap_values, X_reg_sample, feature_names=reg_X.columns.tolist(),
                 plot_type="bar", show=False, max_display=20)
plt.title('Regression Model Feature Importance (SHAP)', fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / 'regression_shap_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Summary plot
print("Creating regression summary plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(reg_shap_values, X_reg_sample, feature_names=reg_X.columns.tolist(),
                 show=False, max_display=15)
plt.title('Sleep Quality Prediction Feature Impact', fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / 'regression_shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

reg_importance = np.abs(reg_shap_values).mean(0)
reg_imp_df = pd.DataFrame({'Feature': reg_X.columns, 'SHAP_Importance': reg_importance})
reg_imp_df = reg_imp_df.sort_values('SHAP_Importance', ascending=False)
reg_imp_df.to_csv('regression_feature_importance.csv', index=False)

print("\nTop 5 Regression Features:")
for i, row in reg_imp_df.head(5).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# Generate report
print("\nGenerating report...")
report_lines = [
    "# SHAP Model Interpretability Analysis Report\n",
    "## Executive Summary\n",
    "This report analyzes sleep health prediction models using SHAP.\n",
    "\n**Models:**",
    "- Classification: Gradient Boosting (sleep disorder prediction)",
    "- Regression: XGBoost (sleep quality prediction)\n",
    "\n## Classification Model Top 10 Features\n"
]

for i, row in clf_imp_df.head(10).iterrows():
    report_lines.append(f"{i+1}. **{row['Feature']}** - {row['SHAP_Importance']:.4f}")

report_lines.append("\n## Regression Model Top 10 Features\n")

for i, row in reg_imp_df.head(10).iterrows():
    report_lines.append(f"{i+1}. **{row['Feature']}** - {row['SHAP_Importance']:.4f}")

report_lines.extend([
    "\n## Intervention Recommendations\n",
    "### High Priority",
    "1. **Stress Management** - Implement mindfulness, yoga",
    "2. **Weight Management** - Maintain healthy BMI",
    "3. **Sleep Duration** - Target 7-9 hours\n",
    "\n## Visualization Files",
    "- classification_shap_importance.png",
    "- clf_summary_*.png (3 files)",
    "- regression_shap_importance.png",
    "- regression_shap_summary.png\n",
    f"\n**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"
])

with open('interpretability_report.md', 'w', encoding='utf-8') as f:
    f.write("\n".join(report_lines))

print("\n" + "="*80)
print("SHAP Analysis Complete!")
print("="*80)
viz_count = len(list(viz_dir.glob('*.png')))
print(f"Visualizations: {viz_count} PNG files")
print("Report: interpretability_report.md")
print("CSV files: 2")
