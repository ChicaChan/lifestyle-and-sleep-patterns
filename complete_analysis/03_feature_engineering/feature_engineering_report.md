# 特征工程报告

**生成日期**: 2025-10-03

---

## 1. 执行总结

- **原始数据**: 374 行 × 15 列
- **特征工程后**: 374 行 × 81 列
- **原始特征数**: 15
- **衍生特征数**: 18
- **编码特征数**: 20
- **缩放特征数**: 28
- **总特征数**: 81

## 2. 特征创建详情

### 2.1 健康指标衍生特征

- **Sleep_Efficiency**: 睡眠效率 = 睡眠质量 / 睡眠时长
- **Stress_Activity_Ratio**: 压力运动比 = 压力水平 / (运动水平 + 1)
- **Active_Lifestyle**: 活跃生活方式标记（运动≥60 且 步数≥7000）
- **Optimal_Sleep_Duration**: 最优睡眠时长标记（7.0-8.5小时）

### 2.2 血压相关特征

- **BP_Category**: 血压分类（Normal/Elevated/High）
- **High_Risk_BP**: 高血压风险标记（收缩压≥140 或 舒张压≥90）

### 2.3 心率分类特征

- **Heart_Rate_Category**: 心率分类（Low/Normal/Elevated/High）
  - Low: <60
  - Normal: 60-80
  - Elevated: 80-100
  - High: >100

### 2.4 年龄分组特征

- **Age_Group**: 年龄粗分组
  - Young: 27-35岁
  - Middle: 36-50岁
  - Senior: 51-59岁
- **Age_Category_Fine**: 年龄细分组（5年一档）

### 2.5 职业相关特征

- **Occupation_Stress_Level**: 职业压力等级（High/Medium/Low）
  - High Stress: Sales Representative, Salesperson, Scientist
  - Medium Stress: Nurse, Teacher, Lawyer
  - Low Stress: Doctor, Engineer, Accountant, Software Engineer, Manager
- **Is_Healthcare_Worker**: 医疗工作者标记（Doctor/Nurse）
- **Is_High_Pressure_Job**: 高压职业标记

### 2.6 交互特征

- **BMI_Sleep_Interaction**: BMI类别 × 睡眠时长
- **Stress_Sleep_Interaction**: 压力水平 × 睡眠时长
- **Age_Sleep_Interaction**: 年龄 × 睡眠时长

### 2.7 目标变量

- **Sleep_Disorder_Binary**: 二分类目标（0=无障碍, 1=有障碍）
- **Sleep_Disorder_Type**: 三分类目标（0=无障碍, 1=失眠, 2=睡眠呼吸暂停）
- **Sleep_Quality_Category**: 睡眠质量分类（Poor/Fair/Good）

## 3. 编码策略

### 3.1 Label Encoding（标签编码）

**Gender（性别）**:
- Male → 0
- Female → 1

**Occupation（职业）**: 各职业映射为唯一数值

### 3.2 Ordinal Encoding（有序编码）

**BMI Category（BMI分类）**:
- Normal → 0
- Overweight → 1
- Obese → 2

**BP_Category（血压分类）**:
- Normal → 0
- Elevated → 1
- High → 2

**Heart_Rate_Category（心率分类）**:
- Low → 0
- Normal → 1
- Elevated → 2
- High → 3

**Age_Group（年龄组）**:
- Young → 0
- Middle → 1
- Senior → 2

**Occupation_Stress_Level（职业压力等级）**:
- Low → 0
- Medium → 1
- High → 2

### 3.3 Target Encoding（目标编码）

**Occupation_Target_Encoded**: 基于各职业的睡眠障碍发生率编码

| 职业 | 睡眠障碍率 |
|------|----------|
| Sales Representative | 1.0000 |
| Salesperson | 0.9375 |
| Nurse | 0.8767 |
| Teacher | 0.7750 |
| Scientist | 0.5000 |
| Software Engineer | 0.2500 |
| Accountant | 0.1892 |
| Lawyer | 0.1064 |
| Doctor | 0.0986 |
| Engineer | 0.0952 |
| Manager | 0.0000 |

### 3.4 One-Hot Encoding（独热编码）

为Occupation创建了独热编码，共生成 11 个二进制特征列。

## 4. 特征缩放

对所有连续数值特征应用了两种缩放方法：

1. **StandardScaler（标准化）**: 转换为均值为0、标准差为1的分布（后缀_scaled）
2. **MinMaxScaler（归一化）**: 缩放到[0, 1]范围（后缀_normalized）

缩放的特征包括：Age, Sleep Duration, Physical Activity Level, Stress Level, Heart Rate, Daily Steps, Systolic_BP, Diastolic_BP, 以及所有衍生数值特征。

## 5. 特征相关性分析

### 5.1 与睡眠障碍（二分类）最相关的前20个特征

| 排名 | 特征名称 | 相关系数 |
|------|----------|----------|
| 1 | BMI_Category_Encoded | 0.7854 |
| 2 | BMI_Sleep_Interaction_normalized | 0.7734 |
| 3 | BMI_Sleep_Interaction_scaled | 0.7734 |
| 4 | BMI_Sleep_Interaction | 0.7734 |
| 5 | Occupation_Target_Encoded | 0.7451 |
| 6 | Diastolic_BP_normalized | 0.7050 |
| 7 | Diastolic_BP_scaled | 0.7050 |
| 8 | Diastolic_BP | 0.7050 |
| 9 | Systolic_BP_scaled | 0.6925 |
| 10 | Systolic_BP | 0.6925 |
| 11 | Systolic_BP_normalized | 0.6925 |
| 12 | High_Risk_BP | 0.6323 |
| 13 | Occupation_Encoded | 0.5802 |
| 14 | Occupation_Stress_Encoded | 0.5769 |
| 15 | Optimal_Sleep_Duration | 0.4932 |
| 16 | Age_scaled | 0.4320 |
| 17 | Age | 0.4320 |
| 18 | Age_normalized | 0.4320 |
| 19 | Sleep Duration | 0.3386 |
| 20 | Sleep Duration_normalized | 0.3386 |

### 5.2 与睡眠障碍类型（三分类）最相关的前20个特征

| 排名 | 特征名称 | 相关系数 |
|------|----------|----------|
| 7 | Diastolic_BP_scaled | 0.7688 |
| 8 | Diastolic_BP | 0.7688 |
| 6 | Diastolic_BP_normalized | 0.7688 |
| 4 | BMI_Sleep_Interaction | 0.7385 |
| 2 | BMI_Sleep_Interaction_normalized | 0.7385 |
| 3 | BMI_Sleep_Interaction_scaled | 0.7385 |
| 1 | BMI_Category_Encoded | 0.7325 |
| 10 | Systolic_BP | 0.7301 |
| 9 | Systolic_BP_scaled | 0.7301 |
| 11 | Systolic_BP_normalized | 0.7301 |
| 5 | Occupation_Target_Encoded | 0.7162 |
| 12 | High_Risk_BP | 0.7010 |
| 14 | Occupation_Stress_Encoded | 0.4963 |
| 16 | Age_scaled | 0.4878 |
| 17 | Age | 0.4878 |
| 18 | Age_normalized | 0.4878 |
| 13 | Occupation_Encoded | 0.4632 |
| 24 | Heart Rate_normalized | 0.3843 |
| 23 | Heart Rate_scaled | 0.3843 |
| 22 | Heart Rate | 0.3843 |

## 6. 多重共线性分析（VIF）

**VIF解读**:
- VIF < 5: 无共线性问题
- 5 ≤ VIF < 10: 中等共线性
- VIF ≥ 10: 高度共线性（建议移除或合并）

### 6.1 高度共线性特征（VIF≥10）: 15 个

| 特征名称 | VIF值 |
|----------|-------|
| Systolic_BP | 20724.53 |
| Diastolic_BP | 17976.28 |
| Stress Level | 4662.85 |
| Age | 3895.98 |
| Sleep Duration | 3614.82 |
| Stress_Sleep_Interaction | 3426.88 |
| Age_Sleep_Interaction | 3091.70 |
| Heart Rate | 2095.93 |
| Sleep_Efficiency | 856.34 |
| BMI_Category_Encoded | 423.85 |
| BMI_Sleep_Interaction | 411.98 |
| Daily Steps | 187.81 |
| Stress_Activity_Ratio | 133.91 |
| Physical Activity Level | 129.28 |
| BP_Category_Encoded | 44.66 |

### 6.2 中等共线性特征（5≤VIF<10）: 2 个

| 特征名称 | VIF值 |
|----------|-------|
| Gender_Encoded | 9.95 |
| Occupation_Encoded | 7.68 |

## 7. 生成的数据集

### 7.1 feature_engineered_data.csv
- **用途**: 包含所有原始和衍生特征的完整数据集
- **形状**: 374 行 × 81 列
- **特征类型**: 原始、衍生、编码、缩放

### 7.2 ml_ready_classification.csv
- **用途**: 用于睡眠障碍分类任务
- **目标变量**: Sleep_Disorder_Binary（二分类）, Sleep_Disorder_Type（三分类）
- **特征数**: 包含所有数值型特征（已编码）
- **数据类型**: 仅数值型

### 7.3 ml_ready_regression.csv
- **用途**: 用于睡眠质量回归任务
- **目标变量**: Quality of Sleep
- **特征数**: 包含所有数值型特征（已编码，排除Sleep_Efficiency）
- **数据类型**: 仅数值型

### 7.4 feature_metadata.json
- **用途**: 特征元数据和描述
- **内容**: 特征列表、类型、描述、分组信息

### 7.5 encoding_mappings.json
- **用途**: 分类变量编码映射
- **内容**: 所有编码方法的映射字典

## 8. 建模建议

### 8.1 分类任务建议

**推荐特征子集（基于相关性分析）**:

1. BMI_Category_Encoded
2. BMI_Sleep_Interaction_normalized
3. BMI_Sleep_Interaction_scaled
4. BMI_Sleep_Interaction
5. Occupation_Target_Encoded
6. Diastolic_BP_normalized
7. Diastolic_BP_scaled
8. Diastolic_BP
9. Systolic_BP_scaled
10. Systolic_BP
11. Systolic_BP_normalized
12. High_Risk_BP
13. Occupation_Encoded
14. Occupation_Stress_Encoded
15. Optimal_Sleep_Duration

**推荐模型**:
- Random Forest（对共线性不敏感）
- XGBoost / LightGBM（处理非线性关系）
- Logistic Regression（需先处理共线性）
- SVM（使用标准化特征）

### 8.2 回归任务建议

**注意事项**:
- 避免使用Sleep_Efficiency（包含目标变量）
- 考虑使用交互特征捕捉非线性关系
- 可能需要特征选择以减少共线性

**推荐模型**:
- Ridge/Lasso Regression（处理共线性）
- Random Forest Regressor
- Gradient Boosting Regressor

### 8.3 特征选择建议

**方法1: 基于相关性**
- 选择与目标变量相关性>0.1的特征
- 移除相互之间高度相关（>0.9）的特征

**方法2: 基于VIF**
- 迭代移除VIF>10的特征
- 保留业务重要性高的特征

**方法3: 基于模型**
- 使用Random Forest的feature_importances_
- 使用Lasso的系数进行特征选择
- 递归特征消除（RFE）

## 9. 数据质量验证

### 9.1 缺失值检查

- **总缺失值**: 0
- **结果**: ✓ 无缺失值

### 9.2 数据类型分布

| 数据类型 | 列数 |
|----------|------|
| float64 | 35 |
| int64 | 17 |
| bool | 11 |
| object | 7 |
| int32 | 7 |
| category | 1 |
| category | 1 |
| category | 1 |
| category | 1 |

## 10. 总结与下一步

### 10.1 完成的工作

✓ 创建了全面的衍生特征（健康指标、年龄分组、职业特征等）
✓ 实现了多种编码策略（Label、Ordinal、Target、One-Hot）
✓ 应用了特征缩放（StandardScaler、MinMaxScaler）
✓ 生成了交互特征捕捉非线性关系
✓ 创建了多个目标变量（二分类、三分类、质量分类）
✓ 执行了特征重要性初步评估
✓ 进行了VIF分析识别共线性
✓ 生成了ML就绪的数据集

### 10.2 下一步工作

1. **特征选择**: 基于VIF和相关性分析选择最优特征子集
2. **模型训练**: 使用多种算法训练分类和回归模型
3. **模型评估**: 交叉验证、超参数调优、性能评估
4. **特征重要性分析**: 使用训练好的模型分析特征贡献
5. **模型解释**: SHAP值分析、部分依赖图等

---

**日期**: 2025-10-03
