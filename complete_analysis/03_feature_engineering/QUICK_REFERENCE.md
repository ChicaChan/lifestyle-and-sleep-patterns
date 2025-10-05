# 特征工程快速参考指南

> 快速查找特征定义、编码映射和使用建议

---

## 📊 数据集快速选择

### 用途导航

| 任务类型 | 使用数据集 | 目标变量 | 特征数 |
|---------|-----------|---------|--------|
| 睡眠障碍二分类 | `ml_ready_classification.csv` | `Sleep_Disorder_Binary` | 28 |
| 睡眠障碍多分类 | `ml_ready_classification.csv` | `Sleep_Disorder_Type` | 28 |
| 睡眠质量回归 | `ml_ready_regression.csv` | `Quality of Sleep` | 26 |
| 探索性分析 | `feature_engineered_data.csv` | 多个 | 81 |

---

## 🎯 目标变量速查

### Sleep_Disorder_Binary (二分类)
```
0 = 无睡眠障碍 (219样本, 58.6%)
1 = 有睡眠障碍 (155样本, 41.4%)
```

### Sleep_Disorder_Type (三分类)
```
0 = 无障碍 (219样本, 58.6%)
1 = 失眠症 (77样本, 20.6%)
2 = 睡眠呼吸暂停 (78样本, 20.9%)
```

### Quality of Sleep (回归)
```
范围: 4-9分
均值: 7.31
标准差: 1.20
```

---

## 🔢 编码映射速查表

### Gender (性别)
```python
Male   → 0
Female → 1
```

### BMI Category (BMI分类)
```python
Normal     → 0
Overweight → 1
Obese      → 2
```

### BP_Category (血压分类)
```python
Normal   → 0  # <120/80
Elevated → 1  # 120-129/<80
High     → 2  # ≥130/≥80
```

### Heart_Rate_Category (心率分类)
```python
Low      → 0  # <60 bpm
Normal   → 1  # 60-80 bpm
Elevated → 2  # 80-100 bpm
High     → 3  # >100 bpm
```

### Age_Group (年龄组)
```python
Young  → 0  # 27-35岁
Middle → 1  # 36-50岁
Senior → 2  # 51-59岁
```

### Occupation_Stress_Level (职业压力)
```python
Low    → 0
Medium → 1
High   → 2
```

### Occupation_Target_Encoded (职业睡眠障碍率)
```python
Sales Representative → 1.0000  (100.0%障碍率)
Salesperson         → 0.9375  ( 93.8%障碍率)
Nurse               → 0.8767  ( 87.7%障碍率)
Teacher             → 0.7750  ( 77.5%障碍率)
Scientist           → 0.5000  ( 50.0%障碍率)
Software Engineer   → 0.2500  ( 25.0%障碍率)
Accountant          → 0.1892  ( 18.9%障碍率)
Lawyer              → 0.1064  ( 10.6%障碍率)
Doctor              → 0.0986  (  9.9%障碍率)
Engineer            → 0.0952  (  9.5%障碍率)
Manager             → 0.0000  (  0.0%障碍率)
```

---

## 📐 特征公式速查

### 衍生数值特征
```python
# 睡眠效率 (回归任务不可用)
Sleep_Efficiency = Quality of Sleep / Sleep Duration

# 压力运动比
Stress_Activity_Ratio = Stress Level / (Physical Activity Level + 1)

# BMI-睡眠交互
BMI_Sleep_Interaction = BMI_Category_Encoded × Sleep Duration

# 压力-睡眠交互
Stress_Sleep_Interaction = Stress Level × Sleep Duration

# 年龄-睡眠交互
Age_Sleep_Interaction = Age × Sleep Duration
```

### 二值标记特征
```python
# 活跃生活方式
Active_Lifestyle = 1 if (Physical Activity Level ≥ 60 AND Daily Steps ≥ 7000) else 0

# 最优睡眠时长
Optimal_Sleep_Duration = 1 if (7.0 ≤ Sleep Duration ≤ 8.5) else 0

# 高血压风险
High_Risk_BP = 1 if (Systolic_BP ≥ 140 OR Diastolic_BP ≥ 90) else 0

# 医疗工作者
Is_Healthcare_Worker = 1 if Occupation in [Doctor, Nurse] else 0

# 高压职业
Is_High_Pressure_Job = 1 if Occupation in [Sales Rep, Salesperson, Scientist, Lawyer] else 0
```

---

## ⭐ Top 10 重要特征

### 按相关性排序（与睡眠障碍）

| 排名 | 特征名称 | 相关系数 | 类型 |
|-----|----------|---------|------|
| 1 | BMI_Category_Encoded | 0.785 | 编码 |
| 2 | BMI_Sleep_Interaction | 0.773 | 交互 |
| 3 | Occupation_Target_Encoded | 0.745 | 目标编码 |
| 4 | Diastolic_BP | 0.705 | 原始 |
| 5 | Systolic_BP | 0.692 | 原始 |
| 6 | High_Risk_BP | 0.632 | 衍生 |
| 7 | Occupation_Encoded | 0.580 | 编码 |
| 8 | Occupation_Stress_Encoded | 0.577 | 编码 |
| 9 | Optimal_Sleep_Duration | 0.493 | 衍生 |
| 10 | Age | 0.432 | 原始 |

---

## ⚠️ 共线性警告

### 高VIF特征（VIF > 100）
```
避免同时使用:
├─ Systolic_BP (VIF=20,724)  → 改用 BP_Category_Encoded
├─ Diastolic_BP (VIF=17,976) → 改用 BP_Category_Encoded
├─ Stress Level (VIF=4,663)  → 与交互特征冲突
├─ Age (VIF=3,896)           → 与Age_Group相关
├─ Sleep Duration (VIF=3,615)→ 与交互特征冲突
└─ Sleep_Efficiency (VIF=856)→ 回归任务必须排除
```

### 建议特征组合

**分类任务 - 低共线性特征集**:
```python
features = [
    'Age_Group_Encoded',           # 替代Age
    'Gender_Encoded',
    'BMI_Category_Encoded',
    'BP_Category_Encoded',         # 替代Systolic_BP和Diastolic_BP
    'Heart_Rate_Category_Encoded',
    'Occupation_Target_Encoded',
    'Physical Activity Level',
    'Daily Steps',
    'High_Risk_BP',
    'Active_Lifestyle',
    'Optimal_Sleep_Duration',
    'Is_Healthcare_Worker',
    'Is_High_Pressure_Job',
    'BMI_Sleep_Interaction',
]
```

**回归任务 - 推荐特征集**:
```python
features = [
    'Age',
    'Gender_Encoded',
    'BMI_Category_Encoded',
    'BP_Category_Encoded',
    'Heart_Rate',
    'Occupation_Target_Encoded',
    'Physical Activity Level',
    'Stress Level',
    'Daily Steps',
    'Active_Lifestyle',
    'Optimal_Sleep_Duration',
    'Stress_Activity_Ratio',
    'BMI_Sleep_Interaction',
    'Stress_Sleep_Interaction',
]
# 注意: 不要使用 Sleep_Efficiency（包含目标变量）
```

---

## 🎨 特征缩放选择

### 何时使用StandardScaler (_scaled)
```python
适用模型:
- Logistic Regression
- SVM
- Neural Networks
- K-Nearest Neighbors

使用特征: [特征名]_scaled
```

### 何时使用MinMaxScaler (_normalized)
```python
适用模型:
- Neural Networks (特别是深度学习)
- Image-based models
- 需要[0,1]范围的算法

使用特征: [特征名]_normalized
```

### 何时不需要缩放
```python
适用模型:
- Random Forest
- XGBoost / LightGBM / CatBoost
- Decision Trees

使用特征: 原始数值特征
```

---

## 📝 快速代码模板

### 1. 加载分类数据集
```python
import pandas as pd

# 加载数据
df = pd.read_csv('ml_ready_classification.csv')

# 分离特征和目标
X = df.drop(['Sleep_Disorder_Binary', 'Sleep_Disorder_Type'], axis=1)
y_binary = df['Sleep_Disorder_Binary']
y_multiclass = df['Sleep_Disorder_Type']

print(f"特征形状: {X.shape}")
print(f"二分类目标分布:\n{y_binary.value_counts()}")
print(f"多分类目标分布:\n{y_multiclass.value_counts()}")
```

### 2. 加载回归数据集
```python
import pandas as pd

# 加载数据
df = pd.read_csv('ml_ready_regression.csv')

# 分离特征和目标
X = df.drop('Quality of Sleep', axis=1)
y = df['Quality of Sleep']

print(f"特征形状: {X.shape}")
print(f"目标统计:\n{y.describe()}")
```

### 3. 特征选择（低VIF）
```python
import pandas as pd

# 推荐的低共线性特征
low_vif_features = [
    'Age_Group_Encoded',
    'Gender_Encoded',
    'BMI_Category_Encoded',
    'BP_Category_Encoded',
    'Heart_Rate_Category_Encoded',
    'Occupation_Target_Encoded',
    'Occupation_Stress_Encoded',
    'Physical Activity Level',
    'Daily Steps',
    'High_Risk_BP',
    'Active_Lifestyle',
    'Optimal_Sleep_Duration',
    'Is_Healthcare_Worker',
    'Is_High_Pressure_Job',
    'BMI_Sleep_Interaction',
]

df = pd.read_csv('ml_ready_classification.csv')
X = df[low_vif_features]
y = df['Sleep_Disorder_Binary']
```

### 4. 数据分割
```python
from sklearn.model_selection import train_test_split

# 分类任务（保持类别平衡）
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # 保持类别比例
)

# 回归任务
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
```

### 5. 基线模型训练
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 训练模型
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# 预测
y_pred = rf.predict(X_test)

# 评估
print("分类报告:")
print(classification_report(y_test, y_pred))
print("\n混淆矩阵:")
print(confusion_matrix(y_test, y_pred))

# 特征重要性
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)
print("\nTop 10 重要特征:")
print(feature_importance.head(10))
```

---

## 📂 文件结构速查

```
03_feature_engineering/
├── feature_engineering.py              # 完整特征工程代码
├── feature_engineered_data.csv         # 完整特征集 (374×81)
├── ml_ready_classification.csv         # 分类任务数据 (374×28)
├── ml_ready_regression.csv             # 回归任务数据 (374×26)
├── feature_metadata.json               # 特征元数据
├── encoding_mappings.json              # 编码映射
├── feature_importance.csv              # 特征重要性分析
├── vif_analysis.csv                    # VIF分析结果
├── feature_engineering_report.md       # 详细报告
├── VALIDATION_SUMMARY.md               # 验证总结
├── QUICK_REFERENCE.md                  # 本文档
└── visualizations/
    ├── feature_correlations.png        # 特征相关性图
    ├── feature_distributions.png       # 特征分布图
    ├── vif_analysis.png               # VIF分析图
    └── feature_importance_initial.png  # 特征重要性对比图
```

---

## 🔍 常见问题

### Q1: 应该使用哪个数据集？
**A**:
- 预测是否有睡眠障碍 → `ml_ready_classification.csv` + `Sleep_Disorder_Binary`
- 预测睡眠障碍类型 → `ml_ready_classification.csv` + `Sleep_Disorder_Type`
- 预测睡眠质量分数 → `ml_ready_regression.csv` + `Quality of Sleep`

### Q2: 为什么回归数据集没有Sleep_Efficiency？
**A**: Sleep_Efficiency = Quality of Sleep / Sleep Duration，包含了目标变量，会造成数据泄漏。

### Q3: 应该使用原始血压值还是BP_Category？
**A**: BP_Category更好，因为：
- Systolic_BP和Diastolic_BP的VIF>10,000（严重共线性）
- BP_Category已捕捉血压信息且共线性低（VIF=45）

### Q4: 交互特征什么时候有用？
**A**:
- 树模型：可选（树模型能自动学习交互）
- 线性模型：推荐使用（帮助捕捉非线性关系）
- 神经网络：可选（网络能学习复杂交互）

### Q5: 应该使用哪种编码的Occupation？
**A**:
- Occupation_Target_Encoded：最强相关性（r=0.745）
- Occupation_Encoded：Label encoding，适合树模型
- Occupation_[职业]：One-hot encoding，适合线性模型

### Q6: 如何处理高VIF特征？
**A**:
1. 使用树模型（对共线性不敏感）
2. 使用正则化（Ridge/Lasso）
3. 手动特征选择（移除高VIF特征）
4. 使用分类特征替代连续特征（如BP_Category替代血压值）

---

## 💡 建模最佳实践

### ✅ 推荐做法
- 使用`BP_Category_Encoded`替代原始血压值
- 分类任务使用`Occupation_Target_Encoded`
- 回归任务排除`Sleep_Efficiency`
- 使用交叉验证评估模型
- 分类任务使用StratifiedKFold保持类别平衡
- 尝试多个模型并对比
- 使用特征重要性分析辅助解释

### ❌ 避免做法
- 回归任务使用Sleep_Efficiency
- 同时使用Systolic_BP和Diastolic_BP与BP_Category
- 线性模型不处理共线性
- 只使用单一模型
- 忽略类别不平衡（三分类任务）
- 过度依赖高VIF特征

---

## 📧 需要帮助？

查阅完整文档：
- **详细报告**: `feature_engineering_report.md`
- **验证总结**: `VALIDATION_SUMMARY.md`
- **特征元数据**: `feature_metadata.json`
- **编码映射**: `encoding_mappings.json`

---

**最后更新**: 2025-10-03
**版本**: 1.0
