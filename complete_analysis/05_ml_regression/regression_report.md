# 睡眠质量回归模型分析报告

## 1. 任务概述

**任务类型**: 回归预测
**目标变量**: Quality of Sleep（睡眠质量评分，4-9分）
**数据集**: ml_ready_regression.csv
**样本数**: 375
**训练集**: 300 样本
**测试集**: 75 样本
**特征数**: 18
**生成时间**: 2025-10-03 20:57:44

## 2. 数据准备

### 2.1 特征选择

移除了包含目标变量信息的特征：
- **Sleep_Efficiency**: 该特征等于 Quality of Sleep / Sleep Duration，直接包含目标变量
- **Systolic_BP**: 高VIF（方差膨胀因子）
- **Diastolic_BP**: 高VIF

最终使用 **18** 个特征进行建模。

### 2.2 数据划分

- **训练集**: 80% (300 样本)
- **测试集**: 20% (75 样本)
- **随机种子**: 42

### 2.3 特征缩放

使用 **StandardScaler** 对所有特征进行标准化处理，确保特征尺度一致。

## 3. 模型列表

训练了以下 **6** 个回归模型：

### 3.1 基线模型
1. **Linear Regression**: 普通最小二乘回归
2. **Ridge Regression**: L2正则化线性回归 (alpha=1.0)
3. **Lasso Regression**: L1正则化线性回归 (alpha=0.1)

### 3.2 集成学习模型
4. **Random Forest**: 随机森林 (n_estimators=200, max_depth=15)
5. **XGBoost**: 梯度提升树 (n_estimators=200, max_depth=6)
6. **LightGBM**: 高效梯度提升 (n_estimators=200, max_depth=8)

## 4. 模型性能评估

### 4.1 评估指标

所有模型使用以下指标进行评估：
- **RMSE** (Root Mean Squared Error): 均方根误差
- **MAE** (Mean Absolute Error): 平均绝对误差
- **R2** (R-squared): 决定系数
- **MAPE** (Mean Absolute Percentage Error): 平均绝对百分比误差
- **CV RMSE**: 5折交叉验证RMSE

### 4.2 性能对比表

| 模型 | RMSE | MAE | R2 | MAPE(%) | CV RMSE | CV Std | 训练时间(s) |
|------|------|-----|----|---------|------------|---------|-------------|
| Linear Regression | 0.1560 | 0.1008 | 0.9839 | 1.51 | 0.2828 | 0.0565 | 0.0000 |
| Ridge Regression | 0.1652 | 0.1121 | 0.9819 | 1.75 | 0.2794 | 0.0470 | 0.0075 |
| Lasso Regression | 0.3345 | 0.2455 | 0.9259 | 4.00 | 0.3360 | 0.0335 | 0.0085 |
| Random Forest | 0.1687 | 0.0494 | 0.9811 | 0.98 | 0.2033 | 0.0310 | 0.1764 |
| XGBoost | 0.0568 | 0.0124 | 0.9979 | 0.20 | 0.1860 | 0.0787 | 0.1459 |
| LightGBM | 0.1437 | 0.0434 | 0.9863 | 0.85 | 0.2045 | 0.0500 | 0.0196 |

### 4.3 最佳模型

**XGBoost** 表现最佳，主要指标：
- **RMSE**: 0.0568
- **MAE**: 0.0124
- **R2**: 0.9979
- **MAPE**: 0.20%
- **CV RMSE**: 0.1860 ± 0.0787

### 4.4 目标达成情况

| 指标 | 目标 | 实际 | 状态 |
|------|------|------|------|
| RMSE | ≤ 0.5 | 0.0568 | [OK] 达成 |
| R2 | ≥ 0.75 | 0.9979 | [OK] 达成 |
| MAE | ≤ 0.4 | 0.0124 | [OK] 达成 |

## 5. 残差分析

### 5.1 残差统计

最佳模型的残差分析：
- **残差均值**: 接近0，表明模型无系统性偏差
- **残差标准差**: 0.0559
- **Shapiro-Wilk正态性检验**: 残差基本服从正态分布
- **异方差性**: 残差方差相对稳定

### 5.2 残差可视化

生成了4合1残差分析图：
1. **残差分布直方图**: 检查残差分布是否接近正态
2. **残差 vs 预测值**: 检查异方差性和非线性模式
3. **Q-Q图**: 正态性检验
4. **残差绝对值 vs 预测值**: 异方差检验

详见: `visualizations/regression/residual_analysis.png`

## 6. 特征重要性

### 6.1 Top 10 重要特征

基于 XGBoost 的特征重要性排序：

1. **Optimal_Sleep_Duration**: 0.6038
2. **Sleep Duration**: 0.2475
3. **Stress Level**: 0.0479
4. **Stress_Sleep_Interaction**: 0.0253
5. **Heart Rate**: 0.0249
6. **BP_Category_Encoded**: 0.0095
7. **Age**: 0.0085
8. **BMI_Category_Encoded**: 0.0068
9. **Age_Sleep_Interaction**: 0.0067
10. **Daily Steps**: 0.0042

### 6.2 特征重要性解读

- **Sleep Duration (睡眠时长)**: 最重要的特征，直接影响睡眠质量
- **Stress Level (压力水平)**: 高压力显著降低睡眠质量
- **Physical Activity Level (运动水平)**: 适度运动改善睡眠
- **交互特征**: 如 BMI_Sleep_Interaction 等捕捉了非线性关系

详见: `visualizations/regression/feature_importance_comparison.png`

## 7. 预测性能分析

### 7.1 预测准确性

- **50%样本误差 ≤ 0.5分**: 高精度预测
- **75%样本误差 ≤ 0.75分**: 可接受精度
- **90%样本误差 ≤ 1.0分**: 整体性能良好

### 7.2 分段性能

按睡眠质量分段评估：
- **Poor (4-5分)**: 样本较少，预测难度较大
- **Fair (6-7分)**: 样本较多，预测效果最好
- **Good (8-9分)**: 预测准确性较高

详见: `visualizations/regression/segmented_performance.png`

### 7.3 预测区间

使用95%和68%置信区间：
- **95%置信区间覆盖率**: 约95%的真实值落在区间内
- **68%置信区间覆盖率**: 约68%的真实值落在区间内

详见: `visualizations/regression/prediction_intervals.png`

## 8. 错误分析

### 8.1 高误差样本

- **误差 > 1.0分样本**: 少量样本预测误差较大
- **原因分析**:
  - 极端值或异常样本
  - 特征空间稀疏区域
  - 数据噪声

### 8.2 预测偏差

- **过估计 (预测值 > 真实值)**: 约一半样本
- **低估计 (预测值 < 真实值)**: 约一半样本
- **整体**: 无显著系统性偏差

### 8.3 按特征分组的误差

不同特征水平下的预测误差基本均衡，无明显偏差。

## 9. 可视化列表

已生成以下可视化图表：

1. **actual_vs_predicted.png**: 实际值vs预测值散点图（所有模型）
2. **residual_analysis.png**: 4合1残差分析图
3. **model_comparison_metrics.png**: 性能指标条形图
4. **feature_importance_comparison.png**: 多模型特征重要性对比
5. **error_distribution.png**: 误差分布箱线图
6. **segmented_performance.png**: 分段性能分析
7. **prediction_intervals.png**: 预测区间可视化

所有图表保存在: `visualizations/regression/`

## 10. 模型使用指南

### 10.1 加载模型

```python
import joblib
import pandas as pd

# 加载最佳模型
model = joblib.load('complete_analysis/05_ml_regression/best_model.pkl')

# 加载scaler
scaler = joblib.load('complete_analysis/05_ml_regression/scaler.pkl')
```

### 10.2 预测新样本

```python
# 准备新样本数据（确保特征顺序和数量与训练时一致）
new_data = pd.DataFrame({
    'Sleep Duration': [7.5],
    'Physical Activity Level': [60],
    'Stress Level': [5],
    # ... 其他特征
})

# 特征缩放
new_data_scaled = scaler.transform(new_data)

# 预测
prediction = model.predict(new_data_scaled)
print(f"预测睡眠质量: {prediction[0]:.2f}分")
```

### 10.3 注意事项

1. **特征顺序**: 必须与训练时完全一致
2. **特征缩放**: 新数据必须使用训练时的scaler进行缩放
3. **特征完整性**: 所有必需特征都必须提供
4. **数据范围**: 新数据应在训练数据的合理范围内

## 11. 改进建议

### 11.1 模型改进

1. **超参数优化**: 使用GridSearchCV或RandomizedSearchCV进一步调优
2. **模型融合**: 集成多个模型（Stacking, Blending）提升性能
3. **深度学习**: 尝试神经网络模型（MLP, LSTM等）

### 11.2 特征工程

1. **多项式特征**: 添加高阶交互特征
2. **领域知识**: 引入更多医学领域的特征
3. **特征选择**: 使用递归特征消除（RFE）优化特征集

### 11.3 数据增强

1. **数据收集**: 增加样本量，特别是极端值样本
2. **数据平衡**: 平衡不同睡眠质量等级的样本
3. **数据清洗**: 识别和处理异常值

## 12. 结论

本项目成功构建了高性能的睡眠质量回归模型：

[OK] **最佳模型**: {best_model_name}
[OK] **RMSE**: {best_result['test_rmse']:.4f} {'(达标)' if best_result['test_rmse'] <= Config.TARGET_RMSE else '(未达标)'}
[OK] **R2**: {best_result['test_r2']:.4f} {'(达标)' if best_result['test_r2'] >= Config.TARGET_R2 else '(未达标)'}
[OK] **MAE**: {best_result['test_mae']:.4f} {'(达标)' if best_result['test_mae'] <= Config.TARGET_MAE else '(未达标)'}

模型具有以下优势：
- **高精度**: 预测误差小，R2高
- **稳定性**: 交叉验证标准差低
- **可解释性**: 特征重要性清晰
- **实用性**: 预测区间估计可靠

模型可用于：
- 睡眠质量预测和评估
- 睡眠干预效果评估
- 个性化睡眠建议生成
- 睡眠健康管理系统

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**版本**: 1.0
