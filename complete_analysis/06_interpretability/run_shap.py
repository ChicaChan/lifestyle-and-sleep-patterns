
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

print("=" * 80)
print("SHAP 可解释性分析")
print("=" * 80)

output_dir = Path("complete_analysis/06_interpretability")
viz_dir = output_dir / "visualizations"
viz_dir.mkdir(parents=True, exist_ok=True)

# 加载分类数据和模型
print("
加载分类模型...")
clf_data = pd.read_csv("complete_analysis/03_feature_engineering/ml_ready_classification.csv")
clf_X = clf_data.drop(["Sleep Disorder"], axis=1)

with open("complete_analysis/04_ml_classification/models/best_model.pkl", "rb") as f:
    clf_model = pickle.load(f)

with open("complete_analysis/04_ml_classification/models/feature_names.json", "r", encoding="utf-8") as f:
    clf_features = json.load(f)

print(f"分类数据: {clf_X.shape}")

# SHAP分析 - 分类模型
print("
分类模型SHAP分析...")
clf_explainer = shap.TreeExplainer(clf_model)
X_sample = clf_X.sample(n=min(300, len(clf_X)), random_state=42)

print(f"计算SHAP值... (样本数: {len(X_sample)})")
clf_shap_values = clf_explainer.shap_values(X_sample)
np.save(output_dir / "classification_shap_values.npy", clf_shap_values)

# 生成可视化
print("生成分类模型可视化...")
plt.figure(figsize=(12, 10))
shap.summary_plot(clf_shap_values, X_sample, feature_names=clf_features, 
                 plot_type="bar", show=False, max_display=20)
plt.title("分类模型特征重要性 (SHAP)", fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / "classification_shap_importance.png", dpi=300, bbox_inches="tight")
plt.close()

# 计算特征重要性
if isinstance(clf_shap_values, list):
    clf_importance = np.mean([np.abs(sv).mean(0) for sv in clf_shap_values], axis=0)
    # 各类别汇总图
    for i, class_name in enumerate(["Insomnia", "No_Disorder", "Sleep_Apnea"]):
        plt.figure(figsize=(12, 10))
        shap.summary_plot(clf_shap_values[i], X_sample, feature_names=clf_features,
                        show=False, max_display=15)
        plt.title(f"{class_name.replace('_', ' ')} 预测的特征影响", fontsize=16)
        plt.tight_layout()
        plt.savefig(viz_dir / f"classification_shap_summary_{class_name}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  生成 {class_name} 汇总图")
else:
    clf_importance = np.abs(clf_shap_values).mean(0)

clf_importance_df = pd.DataFrame({
    "Feature": clf_features,
    "SHAP_Importance": clf_importance
}).sort_values("SHAP_Importance", ascending=False)
clf_importance_df.to_csv(output_dir / "classification_feature_importance.csv",
                        index=False, encoding="utf-8-sig")

print("Top 5 分类特征:")
for i, row in clf_importance_df.head(5).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# 加载回归数据和模型
print("
加载回归模型...")
reg_data = pd.read_csv("complete_analysis/03_feature_engineering/ml_ready_regression.csv")
reg_X = reg_data.drop(["Quality of Sleep"], axis=1)

with open("complete_analysis/05_ml_regression/best_model.pkl", "rb") as f:
    reg_model = pickle.load(f)

print(f"回归数据: {reg_X.shape}")

# SHAP分析 - 回归模型
print("
回归模型SHAP分析...")
reg_explainer = shap.TreeExplainer(reg_model)
X_reg_sample = reg_X.sample(n=min(300, len(reg_X)), random_state=42)

print(f"计算SHAP值... (样本数: {len(X_reg_sample)})")
reg_shap_values = reg_explainer.shap_values(X_reg_sample)
np.save(output_dir / "regression_shap_values.npy", reg_shap_values)

# 生成可视化
print("生成回归模型可视化...")
plt.figure(figsize=(12, 10))
shap.summary_plot(reg_shap_values, X_reg_sample, feature_names=reg_X.columns.tolist(),
                 plot_type="bar", show=False, max_display=20)
plt.title("回归模型特征重要性 (SHAP)", fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / "regression_shap_importance.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(12, 10))
shap.summary_plot(reg_shap_values, X_reg_sample, feature_names=reg_X.columns.tolist(),
                 show=False, max_display=15)
plt.title("睡眠质量预测的特征影响分布", fontsize=16)
plt.tight_layout()
plt.savefig(viz_dir / "regression_shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

reg_importance = np.abs(reg_shap_values).mean(0)
reg_importance_df = pd.DataFrame({
    "Feature": reg_X.columns,
    "SHAP_Importance": reg_importance
}).sort_values("SHAP_Importance", ascending=False)
reg_importance_df.to_csv(output_dir / "regression_feature_importance.csv",
                        index=False, encoding="utf-8-sig")

print("Top 5 回归特征:")
for i, row in reg_importance_df.head(5).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

# 生成报告
print("
生成报告...")
report_lines = [
    "# 🎯 SHAP 模型可解释性分析报告
",
    "## 📋 执行摘要
",
    "本报告使用 SHAP 方法分析了睡眠健康预测模型的决策过程。
",
    "
**分析模型:**",
    "- 分类模型: Gradient Boosting (睡眠障碍预测)",
    "- 回归模型: XGBoost (睡眠质量预测)
",
    "
## 🔍 分类模型 Top 10 特征
"
]

for i, row in clf_importance_df.head(10).iterrows():
    report_lines.append(f"{i+1}. **{row['Feature']}** - {row['SHAP_Importance']:.4f}")

report_lines.append("
## 📊 回归模型 Top 10 特征
")

for i, row in reg_importance_df.head(10).iterrows():
    report_lines.append(f"{i+1}. **{row['Feature']}** - {row['SHAP_Importance']:.4f}")

report_lines.extend([
    "
## 🎯 干预建议
",
    "### 高优先级",
    "1. **压力管理** - 实施正念冥想、瑜伽等减压技术",
    "2. **体重管理** - 维持健康BMI范围",
    "3. **睡眠时长优化** - 目标每晚7-9小时
",
    "
## 📊 可视化文件",
    "- classification_shap_importance.png",
    "- classification_shap_summary_*.png (3个)",
    "- regression_shap_importance.png",
    "- regression_shap_summary.png
",
    f"
**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"
])

with open(output_dir / "interpretability_report.md", "w", encoding="utf-8") as f:
    f.write("
".join(report_lines))

print("
" + "=" * 80)
print("SHAP分析完成!")
print("=" * 80)
print(f"可视化文件: {len(list(viz_dir.glob('*.png')))} 个")
print("报告: interpretability_report.md")
