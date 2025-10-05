# 睡眠障碍预测模型

## 项目概述

本项目构建了一个高性能的睡眠障碍多分类预测模型，能够识别三种状态：
- **无障碍**：睡眠状况良好
- **失眠**：存在失眠症状
- **睡眠呼吸暂停**：存在睡眠呼吸暂停症状

## 模型性能

### 最佳模型：Gradient Boosting

| 指标 | 值 |
|------|------|
| 准确率 | **89.33%** |
| 加权F1分数 | **0.8962** |
| 宏平均F1分数 | **0.8472** |
| 交叉验证F1均值 | **0.9020** |

### 各类别性能

| 类别 | 精确率 | 召回率 | F1分数 |
|------|--------|--------|--------|
| 无障碍 | 100.0% | 95.5% | 97.7% |
| 失眠 | 80.0% | 80.0% | 80.0% |
| 睡眠呼吸暂停 | 72.2% | 81.2% | 76.5% |

### 所有模型对比

| 模型 | 准确率 | 加权F1 | 宏平均F1 |
|------|--------|--------|----------|
| **Gradient Boosting** | **89.33%** | **0.8962** | **0.8472** |
| XGBoost | 88.00% | 0.8839 | 0.8345 |
| LightGBM | 86.67% | 0.8722 | 0.8388 |
| Logistic Regression | 85.33% | 0.8589 | 0.8248 |
| Random Forest | 85.33% | 0.8599 | 0.8106 |
| Decision Tree | 82.67% | 0.8398 | 0.8042 |

## 关键特征

### Top 10 最重要特征（Gradient Boosting）

1. **BMI_Sleep_Interaction** (28.51%) - BMI与睡眠时长的交互
2. **BMI_Category_Encoded** (17.97%) - BMI类别
3. **Occupation_Target_Encoded** (16.97%) - 职业压力编码
4. **Is_High_Pressure_Job** (6.17%) - 是否高压职业
5. **Age_Sleep_Interaction** (5.04%) - 年龄与睡眠的交互
6. **Sleep Duration** (5.04%) - 睡眠时长
7. **Physical Activity Level** (4.75%) - 体力活动水平
8. **Daily Steps** (4.10%) - 日步数
9. **Optimal_Sleep_Duration** (3.06%) - 是否最佳睡眠时长
10. **Heart Rate** (2.66%) - 心率

## 文件结构

```
04_ml_classification/
├── models/                          # 模型文件目录
│   ├── best_model.pkl              # 最佳模型（Gradient Boosting）
│   ├── Logistic_Regression.pkl     # 逻辑回归模型
│   ├── Decision_Tree.pkl           # 决策树模型
│   ├── Random_Forest.pkl           # 随机森林模型
│   ├── XGBoost.pkl                 # XGBoost模型
│   ├── LightGBM.pkl                # LightGBM模型
│   ├── Gradient_Boosting.pkl       # 梯度提升模型
│   ├── scaler.pkl                  # StandardScaler对象
│   ├── feature_names.json          # 特征名称列表
│   └── model_config.json           # 模型配置信息
│
├── train_classification_models.py  # 模型训练脚本
├── predict_example.py              # 预测示例脚本
├── classification_report.md        # 详细建模报告
├── model_comparison.csv            # 模型性能对比表
├── feature_importance.csv          # 特征重要性评分
├── predictions.csv                 # 测试集预测结果
└── README.md                       # 本文件
```

## 使用说明

### 1. 训练模型

```bash
python train_classification_models.py
```

这将：
- 训练6个不同的分类模型
- 进行超参数优化
- 执行5折交叉验证
- 生成全面的评估报告
- 保存所有模型和结果

### 2. 使用模型进行预测

#### 方法A：使用示例脚本

```bash
python predict_example.py
```

#### 方法B：在你的代码中使用

```python
import joblib
import pandas as pd
import json

# 1. 加载模型和组件
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

with open('models/feature_names.json', 'r', encoding='utf-8') as f:
    feature_names = json.load(f)

# 2. 准备输入数据（必须包含所有17个特征）
input_data = pd.DataFrame({
    'BMI_Category_Encoded': [1],
    'Occupation_Target_Encoded': [0.5],
    'BP_Category_Encoded': [2],
    'Age_Group_Encoded': [1],
    'Gender_Encoded': [0],
    'Physical Activity Level': [40],
    'Daily Steps': [5000],
    'Sleep Duration': [6.5],
    'Stress Level': [7],
    'Heart Rate': [80],
    'Active_Lifestyle': [0],
    'Optimal_Sleep_Duration': [0],
    'Is_Healthcare_Worker': [0],
    'Is_High_Pressure_Job': [1],
    'BMI_Sleep_Interaction': [6.5],
    'Stress_Activity_Ratio': [0.175],
    'Age_Sleep_Interaction': [260.0],
})

# 3. 标准化
input_scaled = scaler.transform(input_data)

# 4. 预测
prediction = model.predict(input_scaled)
probability = model.predict_proba(input_scaled)

# 5. 解释结果
class_names = ['无障碍', '失眠', '睡眠呼吸暂停']
print(f"预测类别: {class_names[prediction[0]]}")
print(f"预测概率: {probability[0]}")
```

## 必需特征说明

模型需要以下17个特征（按顺序）：

| 序号 | 特征名称 | 说明 | 取值范围/类型 |
|------|----------|------|--------------|
| 1 | BMI_Category_Encoded | BMI类别编码 | 0=正常, 1=超重, 2=肥胖 |
| 2 | Occupation_Target_Encoded | 职业目标编码 | 0.0-1.0（连续值） |
| 3 | BP_Category_Encoded | 血压类别编码 | 0/1/2 |
| 4 | Age_Group_Encoded | 年龄组编码 | 0/1/2 |
| 5 | Gender_Encoded | 性别编码 | 0=女, 1=男 |
| 6 | Physical Activity Level | 体力活动水平 | 分钟/天 |
| 7 | Daily Steps | 日步数 | 步数 |
| 8 | Sleep Duration | 睡眠时长 | 小时 |
| 9 | Stress Level | 压力水平 | 1-10 |
| 10 | Heart Rate | 心率 | 次/分钟 |
| 11 | Active_Lifestyle | 积极生活方式 | 0/1 |
| 12 | Optimal_Sleep_Duration | 最佳睡眠时长 | 0/1 |
| 13 | Is_Healthcare_Worker | 医护人员 | 0/1 |
| 14 | Is_High_Pressure_Job | 高压职业 | 0/1 |
| 15 | BMI_Sleep_Interaction | BMI*睡眠时长 | 连续值 |
| 16 | Stress_Activity_Ratio | 压力/活动比率 | 连续值 |
| 17 | Age_Sleep_Interaction | 年龄*睡眠时长 | 连续值 |

## 预测置信度建议

- **高置信度** (≥ 80%)：可直接使用预测结果
- **中等置信度** (60-80%)：建议结合其他信息判断
- **低置信度** (< 60%)：建议人工审核或收集更多信息

## 模型限制和注意事项

1. **数据要求**：
   - 输入数据必须包含所有17个特征
   - 特征值范围应与训练数据相似
   - 需要经过相同的特征工程处理

2. **适用场景**：
   - 成人睡眠障碍初步筛查
   - 睡眠健康风险评估
   - 大规模人群睡眠状况调查

3. **不适用场景**：
   - 儿童或青少年睡眠问题
   - 替代专业医学诊断
   - 急性睡眠障碍治疗

4. **性能边界**：
   - 在训练数据分布内表现最佳
   - 对极端值可能预测不准确
   - 建议定期使用新数据重新训练

## 模型更新建议

建议在以下情况下重新训练模型：

1. 收集到更多样本（建议 > 500条）
2. 模型准确率下降超过5%
3. 数据分布发生显著变化
4. 新增重要特征
5. 距上次训练超过6个月

## 技术栈

- **Python**: 3.8+
- **机器学习框架**:
  - scikit-learn 1.3+
  - XGBoost 3.0+
  - LightGBM 4.6+
- **数据处理**:
  - pandas 2.0+
  - numpy 1.26+
- **可视化**:
  - matplotlib 3.7+
  - seaborn 0.12+

## 性能指标说明

- **准确率 (Accuracy)**: 预测正确的样本比例
- **精确率 (Precision)**: 预测为某类别的样本中真正属于该类别的比例
- **召回率 (Recall)**: 真正属于某类别的样本中被正确预测的比例
- **F1分数 (F1-Score)**: 精确率和召回率的调和平均数
- **加权F1**: 按样本数加权的F1分数
- **宏平均F1**: 各类别F1的简单平均

## 可视化结果

训练过程生成的可视化文件位于 `visualizations/` 目录：

1. **confusion_matrices.png** - 所有模型的混淆矩阵对比
2. **roc_curves.png** - ROC曲线（One-vs-Rest）
3. **model_comparison_metrics.png** - 模型性能指标对比
4. **feature_importance_comparison.png** - 特征重要性对比
5. **precision_recall_curves.png** - Precision-Recall曲线
6. **error_analysis.png** - 错误分类模式分析
7. **prediction_confidence.png** - 预测置信度分布

## 常见问题

### Q1: 为什么选择Gradient Boosting作为最佳模型？

A: Gradient Boosting在测试集上表现最佳：
- 准确率最高（89.33%）
- 加权F1分数最高（0.8962）
- 交叉验证稳定（CV F1: 0.9020）
- 各类别性能均衡

### Q2: 如何处理新的输入特征？

A: 新数据必须经过与训练数据相同的特征工程：
1. 编码分类变量
2. 创建交互特征
3. 生成衍生特征
4. 使用保存的scaler进行标准化

### Q3: 模型预测错误时怎么办？

A: 分析错误原因：
1. 检查输入数据质量
2. 查看预测置信度（低置信度需谨慎）
3. 对比特征值与训练数据分布
4. 考虑是否需要人工审核

### Q4: 可以用于其他数据集吗？

A: 可以，但需要注意：
1. 新数据集必须包含相同特征
2. 特征含义和范围应相似
3. 建议使用新数据重新训练
4. 评估模型在新数据上的性能

## 参考文档

- [完整建模报告](classification_report.md) - 详细的模型训练和评估报告
- [模型对比表](model_comparison.csv) - 所有模型性能对比
- [特征重要性](feature_importance.csv) - 各模型的特征重要性评分
- [预测结果](predictions.csv) - 测试集的详细预测结果

## 联系方式

如有问题或建议，请通过以下方式联系：
- 项目位置：`F:\项目\数分项目\Lifestyle and Sleep Patterns`
- 文档：参见 `complete_analysis/` 目录

---

**最后更新**: 2025-10-03
**版本**: 1.0
