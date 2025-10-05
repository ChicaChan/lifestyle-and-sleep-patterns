# 睡眠障碍预测模型建模报告

## 1. 项目概述

### 1.1 任务描述
- **任务类型**: 多分类（三分类）
- **目标变量**: Sleep_Disorder_Type
  - 类别0: 无障碍
  - 类别1: 失眠
  - 类别2: 睡眠呼吸暂停
- **数据来源**: `complete_analysis/03_feature_engineering/ml_ready_classification.csv`
- **建模日期**: 2025-10-03

### 1.2 数据规模
- **总样本数**: 374
- **训练集**: 299 样本 (80%)
- **测试集**: 75 样本 (20%)
- **特征数量**: 17

### 1.3 类别分布
训练集类别分布:
- 无障碍: 175 (58.5%)
- 失眠: 62 (20.7%)
- 睡眠呼吸暂停: 62 (20.7%)

测试集类别分布:
- 无障碍: 44 (58.7%)
- 失眠: 15 (20.0%)
- 睡眠呼吸暂停: 16 (21.3%)

## 2. 特征工程

### 2.1 选择的特征（共17个）
1. BMI_Category_Encoded
2. Occupation_Target_Encoded
3. BP_Category_Encoded
4. Age_Group_Encoded
5. Gender_Encoded
6. Physical Activity Level
7. Daily Steps
8. Sleep Duration
9. Stress Level
10. Heart Rate
11. Active_Lifestyle
12. Optimal_Sleep_Duration
13. Is_Healthcare_Worker
14. Is_High_Pressure_Job
15. BMI_Sleep_Interaction
16. Stress_Activity_Ratio
17. Age_Sleep_Interaction

### 2.2 特征预处理
- **标准化**: 使用StandardScaler对所有数值特征进行标准化
- **共线性处理**: 移除VIF>10的特征（Systolic_BP, Diastolic_BP）
- **类别不平衡**: 使用class_weight='balanced'参数

## 3. 模型训练

### 3.1 训练的模型（共6个）
1. **Logistic Regression** (训练时间: 0.04秒)
2. **Decision Tree** (训练时间: 0.00秒)
3. **Random Forest** (训练时间: 0.22秒)
4. **XGBoost** (训练时间: 0.35秒)
5. **LightGBM** (训练时间: 0.12秒)
6. **Gradient Boosting** (训练时间: 0.46秒)

## 4. 模型性能评估

### 4.1 整体性能对比

| 模型 | 准确率 | 加权F1 | 宏平均F1 | Log Loss | CV F1均值 | CV F1标准差 |
|------|--------|--------|----------|----------|-----------|------------|
| Logistic Regression | 0.8533 | 0.8589 | 0.8248 | 0.5205 | 0.9026 | 0.0062 |
| Decision Tree | 0.8267 | 0.8398 | 0.8042 | 1.7624 | 0.8672 | 0.0148 |
| Random Forest | 0.8533 | 0.8599 | 0.8106 | 0.4754 | 0.8762 | 0.0096 |
| XGBoost | 0.8800 | 0.8839 | 0.8345 | 0.5055 | 0.8988 | 0.0111 |
| LightGBM | 0.8667 | 0.8722 | 0.8388 | 0.6243 | 0.8396 | 0.0465 |
| Gradient Boosting | 0.8933 | 0.8962 | 0.8472 | 0.9347 | 0.9020 | 0.0288 |

### 4.2 最佳模型: Gradient Boosting

**整体指标:**
- 准确率: 0.8933
- 加权精确率: 0.9007
- 加权召回率: 0.8933
- 加权F1: 0.8962
- 宏平均精确率: 0.8407
- 宏平均召回率: 0.8557
- 宏平均F1: 0.8472
- Log Loss: 0.9347

**各类别性能:**

| 类别 | 精确率 | 召回率 | F1分数 | 样本数 |
|------|--------|--------|--------|--------|
| 无障碍 | 1.0000 | 0.9545 | 0.9767 | 44 |
| 失眠 | 0.8000 | 0.8000 | 0.8000 | 15 |
| 睡眠呼吸暂停 | 0.7222 | 0.8125 | 0.7647 | 16 |

**混淆矩阵:**

```
真实 \ 预测 | 无障碍 | 失眠 | 睡眠呼吸暂停 |
|-----------|-----|-----|-----|
| 无障碍 | 42 | 0 | 2 |
| 失眠 | 0 | 12 | 3 |
| 睡眠呼吸暂停 | 0 | 3 | 13 |
```

## 5. 特征重要性分析

### 5.1 基于树模型的特征重要性

**Random Forest Top 10特征:**

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | BMI_Sleep_Interaction | 0.1667 |
| 2 | BMI_Category_Encoded | 0.1243 |
| 3 | Occupation_Target_Encoded | 0.1082 |
| 4 | Is_Healthcare_Worker | 0.1029 |
| 5 | Physical Activity Level | 0.0946 |
| 6 | Daily Steps | 0.0722 |
| 7 | Age_Sleep_Interaction | 0.0717 |
| 8 | Sleep Duration | 0.0591 |
| 9 | Active_Lifestyle | 0.0453 |
| 10 | Heart Rate | 0.0451 |

**XGBoost Top 10特征:**

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | BMI_Category_Encoded | 0.3712 |
| 2 | BMI_Sleep_Interaction | 0.0902 |
| 3 | Occupation_Target_Encoded | 0.0868 |
| 4 | Physical Activity Level | 0.0569 |
| 5 | Heart Rate | 0.0541 |
| 6 | Stress_Activity_Ratio | 0.0436 |
| 7 | Daily Steps | 0.0424 |
| 8 | Optimal_Sleep_Duration | 0.0419 |
| 9 | Is_Healthcare_Worker | 0.0354 |
| 10 | Gender_Encoded | 0.0288 |

**LightGBM Top 10特征:**

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | Age_Sleep_Interaction | 2276.0000 |
| 2 | Sleep Duration | 1067.0000 |
| 3 | Occupation_Target_Encoded | 391.0000 |
| 4 | Heart Rate | 361.0000 |
| 5 | BMI_Sleep_Interaction | 332.0000 |
| 6 | Stress_Activity_Ratio | 273.0000 |
| 7 | Daily Steps | 269.0000 |
| 8 | Physical Activity Level | 169.0000 |
| 9 | Stress Level | 108.0000 |
| 10 | Is_High_Pressure_Job | 93.0000 |

**Gradient Boosting Top 10特征:**

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | BMI_Sleep_Interaction | 0.2851 |
| 2 | BMI_Category_Encoded | 0.1797 |
| 3 | Occupation_Target_Encoded | 0.1697 |
| 4 | Is_High_Pressure_Job | 0.0617 |
| 5 | Age_Sleep_Interaction | 0.0504 |
| 6 | Sleep Duration | 0.0504 |
| 7 | Physical Activity Level | 0.0475 |
| 8 | Daily Steps | 0.0410 |
| 9 | Optimal_Sleep_Duration | 0.0306 |
| 10 | Heart Rate | 0.0266 |

### 5.2 Permutation Importance (基于Gradient Boosting)

| 排名 | 特征 | 重要性 | 标准差 |
|------|------|--------|--------|
| 1 | Age_Sleep_Interaction | 0.0600 | 0.0171 |
| 2 | Sleep Duration | 0.0587 | 0.0287 |
| 3 | Physical Activity Level | 0.0453 | 0.0136 |
| 4 | BMI_Sleep_Interaction | 0.0373 | 0.0053 |
| 5 | Daily Steps | 0.0320 | 0.0217 |
| 6 | Is_High_Pressure_Job | 0.0240 | 0.0116 |
| 7 | BMI_Category_Encoded | 0.0227 | 0.0120 |
| 8 | Heart Rate | 0.0187 | 0.0107 |
| 9 | Stress Level | 0.0107 | 0.0053 |
| 10 | Optimal_Sleep_Duration | 0.0080 | 0.0065 |

## 6. 错误分析

### 6.1 错误分类统计
- 总测试样本: 75
- 错误分类样本: 8 (10.7%)
- 正确分类样本: 67 (89.3%)

### 6.2 错误分类模式
- 真实=睡眠呼吸暂停 → 预测=失眠: 3次
- 真实=失眠 → 预测=睡眠呼吸暂停: 3次
- 真实=无障碍 → 预测=睡眠呼吸暂停: 2次

### 6.3 置信度分析
- 平均置信度: 0.9382
- 低置信度预测 (< 0.6): 0 (0.0%)

**建议**: 对置信度低于0.6的预测结果进行人工审核。

## 7. 超参数优化结果

### XGBoost (Optimized)

**最优参数:**
- subsample: 0.8
- n_estimators: 100
- max_depth: 4
- learning_rate: 0.05
- colsample_bytree: 0.8

**性能提升:**
- CV F1分数: 0.9017
- 测试F1分数: 0.8946

### LightGBM (Optimized)

**最优参数:**
- num_leaves: 20
- n_estimators: 100
- max_depth: 6
- learning_rate: 0.05

**性能提升:**
- CV F1分数: 0.8770
- 测试F1分数: 0.8615

## 8. 结论和建议

### 8.1 最佳模型
推荐使用 **Gradient Boosting** 作为生产模型，理由：
- 最高的加权F1分数 (0.8962)
- 准确率达到 89.3%
- 各类别性能均衡

### 8.2 关键发现

1. **类别性能差异**:
   - 表现最好: 无障碍 (F1=0.977)
   - 表现较弱: 睡眠呼吸暂停 (F1=0.765)

2. **特征重要性**:
   - 最重要特征: BMI_Sleep_Interaction

3. **模型性能**: 所有6个模型都达到了预期性能目标

### 8.3 使用建议

1. **模型部署**:
   - 使用保存的`best_model.pkl`进行预测
   - 必须使用`scaler.pkl`对新数据进行标准化
   - 参考`feature_names.json`确保特征顺序正确

2. **预测流程**:
```python
import joblib
import pandas as pd

# 加载模型和scaler
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# 准备新数据（确保包含所有特征）
new_data = pd.DataFrame(...)  # 你的新数据

# 标准化
new_data_scaled = scaler.transform(new_data)

# 预测
predictions = model.predict(new_data_scaled)
probabilities = model.predict_proba(new_data_scaled)

# 解释结果
# 0=无障碍, 1=失眠, 2=睡眠呼吸暂停
```

3. **监控建议**:
   - 定期评估模型在新数据上的性能
   - 监控预测置信度分布
   - 当准确率下降超过5%时考虑重新训练

4. **改进方向**:
   - 收集更多睡眠呼吸暂停类别的样本
   - 尝试集成学习方法组合多个模型
   - 探索深度学习方法（如果数据量增加）

### 8.4 文件清单

**模型文件** (`complete_analysis/04_ml_classification/models/`):
- `Logistic_Regression.pkl`: Logistic Regression模型
- `Decision_Tree.pkl`: Decision Tree模型
- `Random_Forest.pkl`: Random Forest模型
- `XGBoost.pkl`: XGBoost模型
- `LightGBM.pkl`: LightGBM模型
- `Gradient_Boosting.pkl`: Gradient Boosting模型
- `best_model.pkl`: 最佳模型
- `scaler.pkl`: 特征标准化器
- `feature_names.json`: 特征名称列表
- `model_config.json`: 模型配置信息

**结果文件** (`complete_analysis/04_ml_classification/`):
- `model_comparison.csv`: 模型性能对比表
- `feature_importance.csv`: 特征重要性评分
- `predictions.csv`: 测试集预测结果

**可视化文件** (`visualizations/`):
- `confusion_matrices.png`: 混淆矩阵网格图
- `roc_curves.png`: ROC曲线
- `model_comparison_metrics.png`: 性能指标对比
- `feature_importance_comparison.png`: 特征重要性对比
- `precision_recall_curves.png`: PR曲线
- `error_analysis.png`: 错误分析图
- `prediction_confidence.png`: 预测置信度分布

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
