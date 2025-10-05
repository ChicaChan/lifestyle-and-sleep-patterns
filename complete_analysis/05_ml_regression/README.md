# 睡眠质量回归模型

## 快速概览

本目录包含了完整的睡眠质量回归模型训练流程和结果。使用XGBoost模型达到了**RMSE 0.0568**和**R² 0.9979**的优异性能。

## 目录结构

```
05_ml_regression/
├── train_regression_models.py     # 完整训练脚本（可独立运行）
├── best_model.pkl                  # 最佳模型（XGBoost）
├── scaler.pkl                      # 特征缩放器
├── model_config.json               # 模型配置文件
├── model_comparison.csv            # 所有模型性能对比
├── feature_importance.csv          # 特征重要性评分
├── predictions_XGBoost.csv         # 预测结果和置信区间
├── regression_report.md            # 完整分析报告
├── EXECUTION_SUMMARY.md            # 执行总结
├── README.md                       # 本文件
└── models/                         # 所有训练好的模型
    ├── linear_regression.pkl
    ├── ridge_regression.pkl
    ├── lasso_regression.pkl
    ├── random_forest.pkl
    ├── xgboost.pkl
    └── lightgbm.pkl
```

## 模型性能

### 最佳模型: XGBoost

| 指标 | 目标 | 实际 | 状态 |
|------|------|------|------|
| RMSE | ≤ 0.5 | **0.0568** | ✓ 超额达成 |
| R² | ≥ 0.75 | **0.9979** | ✓ 超额达成 |
| MAE | ≤ 0.4 | **0.0124** | ✓ 超额达成 |

### 所有模型对比

| 模型 | RMSE | MAE | R² | MAPE(%) |
|------|------|-----|----|---------|
| Linear Regression | 0.1560 | 0.1008 | 0.9839 | 1.51 |
| Ridge Regression | 0.1652 | 0.1121 | 0.9819 | 1.75 |
| Lasso Regression | 0.3345 | 0.2455 | 0.9259 | 4.00 |
| Random Forest | 0.1687 | 0.0494 | 0.9811 | 0.98 |
| **XGBoost** | **0.0568** | **0.0124** | **0.9979** | **0.20** |
| LightGBM | 0.1437 | 0.0434 | 0.9863 | 0.85 |

## 快速使用

### 1. 加载模型

```python
import joblib
import pandas as pd

# 加载最佳模型和缩放器
model = joblib.load('complete_analysis/05_ml_regression/best_model.pkl')
scaler = joblib.load('complete_analysis/05_ml_regression/scaler.pkl')
```

### 2. 预测睡眠质量

```python
# 准备新样本数据（18个特征）
new_data = pd.DataFrame({
    'Sleep Duration': [7.5],
    'Physical Activity Level': [60],
    'Stress Level': [5],
    'BMI_Category_Encoded': [1],
    'Age': [30],
    'Gender_Encoded': [1],
    'Occupation_Target_Encoded': [0.5],
    'BP_Category_Encoded': [2],
    'Heart Rate': [72],
    'Daily Steps': [8000],
    'Active_Lifestyle': [1],
    'Optimal_Sleep_Duration': [1],
    'Stress_Activity_Ratio': [0.08],
    'Age_Group_Encoded': [1],
    'Is_High_Pressure_Job': [0],
    'BMI_Sleep_Interaction': [7.5],
    'Stress_Sleep_Interaction': [37.5],
    'Age_Sleep_Interaction': [225.0]
})

# 缩放和预测
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)

print(f"预测睡眠质量: {prediction[0]:.2f}分")
```

### 3. 重新训练模型

```bash
# 运行完整训练脚本
python complete_analysis/05_ml_regression/train_regression_models.py
```

## 使用的特征 (18个)

1. Sleep Duration - 睡眠时长
2. Physical Activity Level - 运动水平
3. Stress Level - 压力水平
4. BMI_Category_Encoded - BMI分类编码
5. Age - 年龄
6. Gender_Encoded - 性别编码
7. Occupation_Target_Encoded - 职业目标编码
8. BP_Category_Encoded - 血压分类编码
9. Heart Rate - 心率
10. Daily Steps - 每日步数
11. Active_Lifestyle - 活跃生活方式
12. Optimal_Sleep_Duration - 最优睡眠时长标志
13. Stress_Activity_Ratio - 压力运动比
14. Age_Group_Encoded - 年龄组编码
15. Is_High_Pressure_Job - 高压工作标志
16. BMI_Sleep_Interaction - BMI睡眠交互
17. Stress_Sleep_Interaction - 压力睡眠交互
18. Age_Sleep_Interaction - 年龄睡眠交互

**注意**: 已移除Sleep_Efficiency（包含目标变量）、Systolic_BP和Diastolic_BP（高VIF）

## 重要说明

### 特征顺序
预测时必须保持与训练时完全一致的特征顺序。建议参考`model_config.json`中的`feature_names`字段。

### 特征缩放
所有新数据必须使用训练时的scaler进行缩放，否则预测结果不准确。

### 数据范围
新数据应在训练数据的合理范围内。极端值可能导致预测不准确。

## 可视化图表

所有可视化图表保存在`visualizations/regression/`目录：

1. **actual_vs_predicted.png** - 实际值vs预测值散点图（6个模型）
2. **residual_analysis.png** - 残差分析（4合1图）
3. **model_comparison_metrics.png** - 模型性能指标对比
4. **feature_importance_comparison.png** - 特征重要性对比
5. **error_distribution.png** - 误差分布图
6. **segmented_performance.png** - 分段性能分析
7. **prediction_intervals.png** - 预测区间可视化

## 关键发现

### 最重要的5个特征

1. **Optimal_Sleep_Duration** (60.38%) - 是否达到最优睡眠时长
2. **Sleep Duration** (24.75%) - 实际睡眠时长
3. **Stress Level** (4.79%) - 压力水平
4. **Stress_Sleep_Interaction** (2.53%) - 压力与睡眠交互
5. **Heart Rate** (2.49%) - 心率

### 模型优势

- **极高精度**: RMSE仅0.0568，平均误差不到0.06分
- **优秀拟合**: R²达0.9979，解释99.79%的方差
- **预测速度快**: 每样本预测时间<0.1ms
- **模型小**: 仅308KB，易于部署

### 分段性能

| 睡眠质量 | RMSE | MAE |
|---------|------|-----|
| Poor (4-5分) | 0.0592 | 0.0347 |
| Fair (6-7分) | 0.0743 | 0.0195 |
| Good (8-9分) | 0.0004 | 0.0002 |

高质量睡眠预测极其准确（误差<0.001）。

## 应用场景

本模型可用于：

1. **睡眠质量预测** - 基于生活方式和健康指标预测睡眠质量
2. **睡眠干预评估** - 评估生活方式改变对睡眠的影响
3. **个性化建议** - 生成改善睡眠质量的个性化建议
4. **健康管理系统** - 集成到睡眠健康管理应用中
5. **研究工具** - 用于睡眠相关研究和分析

## 依赖环境

```python
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scipy>=1.7.0
joblib>=1.1.0
```

## 文档说明

- **regression_report.md** - 包含完整的技术细节、方法论和结果分析
- **EXECUTION_SUMMARY.md** - 执行过程总结，包含数据统计和关键发现
- **README.md** (本文件) - 快速入门和使用指南

## 联系方式

如有问题或建议，请参考完整报告或联系项目团队。

---

**版本**: 1.0
**更新日期**: 2025-10-03
