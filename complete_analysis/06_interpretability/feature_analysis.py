import pandas as pd
import numpy as np
import pickle
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("Feature Importance Analysis")
print("="*80)

sns.set_style("whitegrid")
output_dir = Path(".")
viz_dir = output_dir / "visualizations"
viz_dir.mkdir(exist_ok=True)

# Classification Model
print("
1. Loading classification model...")
clf_X = pd.read_csv("../03_feature_engineering/ml_ready_classification.csv")
with open("../04_ml_classification/models/XGBoost.pkl", "rb") as f:
    clf_model = pickle.load(f)
with open("../04_ml_classification/models/feature_names.json", "r") as f:
    clf_features = json.load(f)

clf_importance = clf_model.feature_importances_
clf_imp_df = pd.DataFrame({
    "Feature": clf_features,
    "Importance": clf_importance
}).sort_values("Importance", ascending=False)

clf_imp_df.to_csv("classification_feature_importance.csv", index=False, encoding="utf-8-sig")

print("
Top 10 Classification Features:")
for idx, row in clf_imp_df.head(10).iterrows():
    print(f"  {idx+1}. {row["Feature"]}: {row["Importance"]:.4f}")

# Plot
plt.figure(figsize=(12, 8))
top_n = 15
plt.barh(range(top_n), clf_imp_df.head(top_n)["Importance"])
plt.yticks(range(top_n), clf_imp_df.head(top_n)["Feature"])
plt.xlabel("Feature Importance", fontsize=12)
plt.title("Classification Model Feature Importance", fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(viz_dir / "classification_feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: classification_feature_importance.png")

# Regression Model
print("
2. Loading regression model...")
reg_X = pd.read_csv("../03_feature_engineering/ml_ready_regression.csv")
with open("../05_ml_regression/best_model.pkl", "rb") as f:
    reg_model = pickle.load(f)

reg_importance = reg_model.feature_importances_
reg_imp_df = pd.DataFrame({
    "Feature": reg_X.columns,
    "Importance": reg_importance
}).sort_values("Importance", ascending=False)

reg_imp_df.to_csv("regression_feature_importance.csv", index=False, encoding="utf-8-sig")

print("
Top 10 Regression Features:")
for idx, row in reg_imp_df.head(10).iterrows():
    print(f"  {idx+1}. {row["Feature"]}: {row["Importance"]:.4f}")

# Plot
plt.figure(figsize=(12, 8))
plt.barh(range(top_n), reg_imp_df.head(top_n)["Importance"])
plt.yticks(range(top_n), reg_imp_df.head(top_n)["Feature"])
plt.xlabel("Feature Importance", fontsize=12)
plt.title("Regression Model Feature Importance", fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(viz_dir / "regression_feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: regression_feature_importance.png")

print("
" + "="*80)
print("Analysis Complete!")
print("="*80)
