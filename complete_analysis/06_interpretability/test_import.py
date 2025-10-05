"""
SHAP 模型可解释性分析
使用 SHAP (SHapley Additive exPlanations) 分析模型决策过程
"""

import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 设置样式
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["figure.dpi"] = 100

class SHAPAnalyzer:
    """SHAP 分析器"""
    
    def __init__(self, output_dir="complete_analysis/06_interpretability"):
        self.output_dir = Path(output_dir)
        self.viz_dir = self.output_dir / "visualizations"
        self.viz_dir.mkdir(parents=True, exist_ok=True)
        
        print("📊 加载数据和模型...")
        self._load_data_and_models()
    
    def _load_data_and_models(self):
        """加载数据和模型"""
        # 加载分类数据和模型
        self.clf_data = pd.read_csv("complete_analysis/03_feature_engineering/ml_ready_classification.csv")
        self.clf_X = self.clf_data.drop(["Sleep Disorder"], axis=1)
        self.clf_y = self.clf_data["Sleep Disorder"]
        
        with open("complete_analysis/04_ml_classification/models/best_model.pkl", "rb") as f:
            self.clf_model = pickle.load(f)
        
        with open("complete_analysis/04_ml_classification/models/feature_names.json", "r", encoding="utf-8") as f:
            self.clf_features = json.load(f)
        
        # 加载回归数据和模型
        self.reg_data = pd.read_csv("complete_analysis/03_feature_engineering/ml_ready_regression.csv")
        self.reg_X = self.reg_data.drop(["Quality of Sleep"], axis=1)
        self.reg_y = self.reg_data["Quality of Sleep"]
        
        with open("complete_analysis/05_ml_regression/best_model.pkl", "rb") as f:
            self.reg_model = pickle.load(f)
        
        print(f"✅ 已加载分类数据: {self.clf_X.shape}")
        print(f"✅ 已加载回归数据: {self.reg_X.shape}")

if __name__ == "__main__":
    print("SHAP分析脚本已创建")
