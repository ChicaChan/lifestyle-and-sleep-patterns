# 特征工程模块

> 生活方式与睡眠模式数据集的全面特征工程

**状态**: ✅ 完成 | **日期**: 2025-10-03 | **版本**: 1.0

---

## 📋 模块概述

本模块对清洗后的数据执行全面的特征工程，创建衍生特征、编码分类变量，并为机器学习建模准备就绪的数据集。

### 核心成果
- ✅ **15列 → 81列**: 特征数量增长440%
- ✅ **18个衍生特征**: 健康指标、生活方式、交互特征
- ✅ **20个编码特征**: Label、Ordinal、Target、One-Hot编码
- ✅ **28个缩放特征**: StandardScaler和MinMaxScaler
- ✅ **3个ML就绪数据集**: 分类、回归任务专用
- ✅ **完整文档**: 报告、元数据、映射、验证

---

## 🎯 快速开始

### 1. 查看快速参考指南
```bash
# 最快速了解特征和使用方法
QUICK_REFERENCE.md
```

### 2. 加载数据集
```python
import pandas as pd

# 分类任务
df_classification = pd.read_csv('ml_ready_classification.csv')
X = df_classification.drop(['Sleep_Disorder_Binary', 'Sleep_Disorder_Type'], axis=1)
y = df_classification['Sleep_Disorder_Binary']  # 或 Sleep_Disorder_Type

# 回归任务
df_regression = pd.read_csv('ml_ready_regression.csv')
X = df_regression.drop('Quality of Sleep', axis=1)
y = df_regression['Quality of Sleep']
```

### 3. 查看特征描述
```python
import json

# 加载特征元数据
with open('feature_metadata.json', 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# 查看所有衍生特征
print("衍生特征:", metadata['derived_features'])

# 查看特征描述
print("特征描述:", metadata['feature_descriptions'])
```

---

## 📁 文件说明

### 核心文件

| 文件名 | 说明 | 用途 |
|--------|------|------|
| `feature_engineering.py` | 完整特征工程代码 | 可重现执行 |
| `QUICK_REFERENCE.md` | 快速参考指南 | 快速查找特征定义 |
| `feature_engineering_report.md` | 详细报告 | 完整分析文档 |
| `VALIDATION_SUMMARY.md` | 验证总结 | 质量验证报告 |
| `README.md` | 本文档 | 模块总览 |

### 数据文件

| 文件名 | 行×列 | 说明 |
|--------|-------|------|
| `feature_engineered_data.csv` | 374×81 | 完整特征集 |
| `ml_ready_classification.csv` | 374×28 | 分类任务数据 |
| `ml_ready_regression.csv` | 374×26 | 回归任务数据 |

### 元数据文件

| 文件名 | 说明 |
|--------|------|
| `feature_metadata.json` | 特征列表、描述、类型、分组 |
| `encoding_mappings.json` | 所有编码的映射字典 |

### 分析结果

| 文件名 | 说明 |
|--------|------|
| `feature_importance.csv` | 54个特征与目标变量的相关性 |
| `vif_analysis.csv` | 17个特征的VIF值（多重共线性） |

### 可视化

| 文件名 | 说明 |
|--------|------|
| `visualizations/feature_correlations.png` | Top 30特征相关性条形图 |
| `visualizations/feature_distributions.png` | 6个关键特征的分布图 |
| `visualizations/vif_analysis.png` | VIF值条形图（共线性分析） |
| `visualizations/feature_importance_initial.png` | 二分类vs三分类特征重要性对比 |

---

## 🔧 运行特征工程

### 方式1: 直接运行Python脚本
```bash
cd complete_analysis/03_feature_engineering
python feature_engineering.py
```

### 方式2: 在Jupyter Notebook中
```python
# 导入并运行
from feature_engineering import FeatureEngineer

data_path = '../00_data/cleaned_data.csv'
output_dir = './'

fe = FeatureEngineer(data_path, output_dir)
fe.run_pipeline()
```

### 方式3: 导入为模块使用
```python
from feature_engineering import FeatureEngineer

# 创建实例
fe = FeatureEngineer(data_path, output_dir)

# 分步执行
fe.load_data()
fe.create_age_groups()
fe.create_bp_category()
fe.create_health_indicators()
fe.encode_categorical_features()
# ... 等等
```

---

## 📊 特征概览

### 原始特征 (15个)
```
Person ID, Gender, Age, Occupation, Sleep Duration,
Quality of Sleep, Physical Activity Level, Stress Level,
BMI Category, Blood Pressure, Heart Rate, Daily Steps,
Sleep Disorder, Systolic_BP, Diastolic_BP
```

### 衍生特征分类

#### 1️⃣ 健康指标 (4个)
- `Sleep_Efficiency`: 睡眠效率
- `Stress_Activity_Ratio`: 压力运动比
- `Active_Lifestyle`: 活跃生活方式标记
- `Optimal_Sleep_Duration`: 最优睡眠时长标记

#### 2️⃣ 血压特征 (2个)
- `BP_Category`: 血压分类（Normal/Elevated/High）
- `High_Risk_BP`: 高血压风险标记

#### 3️⃣ 心率特征 (1个)
- `Heart_Rate_Category`: 心率分类（Low/Normal/Elevated/High）

#### 4️⃣ 年龄特征 (2个)
- `Age_Group`: 年龄粗分组（Young/Middle/Senior）
- `Age_Category_Fine`: 年龄细分组（5年一档）

#### 5️⃣ 职业特征 (3个)
- `Occupation_Stress_Level`: 职业压力等级
- `Is_Healthcare_Worker`: 医疗工作者标记
- `Is_High_Pressure_Job`: 高压职业标记

#### 6️⃣ 交互特征 (3个)
- `BMI_Sleep_Interaction`: BMI×睡眠交互
- `Stress_Sleep_Interaction`: 压力×睡眠交互
- `Age_Sleep_Interaction`: 年龄×睡眠交互

#### 7️⃣ 目标变量 (3个)
- `Sleep_Disorder_Binary`: 二分类目标
- `Sleep_Disorder_Type`: 三分类目标
- `Sleep_Quality_Category`: 睡眠质量分类

---

## 🎨 特征工程技术

### 编码方法
- **Label Encoding**: Gender, Occupation
- **Ordinal Encoding**: BMI Category, BP Category, Heart Rate Category, Age Group, Occupation Stress Level
- **Target Encoding**: Occupation (基于睡眠障碍率)
- **One-Hot Encoding**: Occupation (11个二进制列)

### 特征缩放
- **StandardScaler**: 转换为均值0、标准差1 (后缀_scaled)
- **MinMaxScaler**: 缩放到[0,1]范围 (后缀_normalized)

### 特征选择分析
- **相关性分析**: 计算特征与目标变量的Pearson相关系数
- **VIF分析**: 识别多重共线性（Variance Inflation Factor）

---

## 📈 关键发现

### Top 5 最重要特征（预测睡眠障碍）
1. **BMI_Category_Encoded** (r=0.785) - BMI分类编码
2. **BMI_Sleep_Interaction** (r=0.773) - BMI与睡眠交互
3. **Occupation_Target_Encoded** (r=0.745) - 职业目标编码
4. **Diastolic_BP** (r=0.705) - 舒张压
5. **Systolic_BP** (r=0.692) - 收缩压

### 共线性问题
- **严重共线性**: Systolic_BP和Diastolic_BP (VIF>10,000)
  - **解决方案**: 使用BP_Category_Encoded替代
- **中等共线性**: 交互特征与原始特征存在共线性
  - **解决方案**: 根据模型类型选择（树模型可保留，线性模型需特征选择）

### 数据质量
- ✅ **无缺失值**: 所有81个特征均无缺失
- ✅ **数据类型正确**: 数值、分类、布尔类型分配合理
- ✅ **值域合理**: 所有特征值在预期范围内
- ✅ **编码一致**: 所有映射可逆且无错误

---

## 🎯 使用建议

### 分类任务（预测睡眠障碍）

#### 推荐特征集
```python
features = [
    # 编码特征
    'Age_Group_Encoded',
    'Gender_Encoded',
    'BMI_Category_Encoded',
    'BP_Category_Encoded',           # 替代Systolic_BP/Diastolic_BP
    'Heart_Rate_Category_Encoded',
    'Occupation_Target_Encoded',     # 最强相关性
    'Occupation_Stress_Encoded',

    # 原始数值特征
    'Physical Activity Level',
    'Daily Steps',

    # 衍生特征
    'High_Risk_BP',
    'Active_Lifestyle',
    'Optimal_Sleep_Duration',
    'Is_Healthcare_Worker',
    'Is_High_Pressure_Job',

    # 交互特征
    'BMI_Sleep_Interaction',
]
```

#### 推荐模型
- **Random Forest** / **XGBoost** / **LightGBM**: 对共线性不敏感，可使用所有特征
- **Logistic Regression**: 需要特征选择或正则化（Ridge/Lasso）
- **SVM**: 使用缩放特征（_scaled版本）

### 回归任务（预测睡眠质量）

#### 推荐特征集
```python
features = [
    # 原始特征
    'Age',
    'Physical Activity Level',
    'Stress Level',
    'Heart Rate',
    'Daily Steps',

    # 编码特征
    'Gender_Encoded',
    'BMI_Category_Encoded',
    'BP_Category_Encoded',
    'Occupation_Target_Encoded',

    # 衍生特征（注意：不要使用Sleep_Efficiency）
    'Stress_Activity_Ratio',
    'Active_Lifestyle',
    'Optimal_Sleep_Duration',
    'Is_Healthcare_Worker',

    # 交互特征
    'BMI_Sleep_Interaction',
    'Stress_Sleep_Interaction',
    'Age_Sleep_Interaction',
]
```

#### ⚠️ 重要注意事项
**不要使用** `Sleep_Efficiency` 特征！
- 原因: Sleep_Efficiency = Quality of Sleep / Sleep Duration
- 问题: 包含了目标变量，会导致数据泄漏

#### 推荐模型
- **Ridge/Lasso Regression**: 处理共线性，自动特征选择
- **Random Forest Regressor**: 对共线性不敏感
- **Gradient Boosting Regressor**: 捕捉非线性关系

---

## 📚 文档导航

### 快速参考
🔍 **需要快速查找特征定义？**
→ 查看 `QUICK_REFERENCE.md`

### 详细分析
📊 **需要了解完整分析过程？**
→ 查看 `feature_engineering_report.md`

### 验证结果
✅ **需要查看质量验证？**
→ 查看 `VALIDATION_SUMMARY.md`

### 特征元数据
🗂️ **需要程序化访问特征信息？**
→ 使用 `feature_metadata.json`

### 编码映射
🔢 **需要查看编码映射？**
→ 使用 `encoding_mappings.json`

---

## 🔄 可重现性

### 依赖项
```python
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
statsmodels>=0.13.0
```

### 安装依赖
```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels
```

### 重新运行
```bash
# 确保在正确的目录
cd complete_analysis/03_feature_engineering

# 运行特征工程
python feature_engineering.py
```

---

## 📊 统计摘要

### 数据维度
- **输入**: 374行 × 15列
- **输出**: 374行 × 81列
- **增长率**: 440%

### 特征分布
- **原始特征**: 15 (18.5%)
- **衍生特征**: 18 (22.2%)
- **编码特征**: 20 (24.7%)
- **缩放特征**: 28 (34.6%)

### 目标变量分布
- **无睡眠障碍**: 219 (58.6%)
- **失眠症**: 77 (20.6%)
- **睡眠呼吸暂停**: 78 (20.9%)

### 数据质量
- **缺失值**: 0 (0.0%)
- **异常值**: 已在数据清洗阶段处理
- **数据类型**: 正确分配

---

## ✅ 质量保证

### 验证清单
- [x] 所有衍生特征已创建
- [x] 所有分类变量已编码
- [x] 交互特征已生成
- [x] 特征缩放已应用
- [x] 多个数据集版本已保存
- [x] 特征元数据JSON已生成
- [x] 特征工程报告已完成
- [x] Python脚本已保存且可运行
- [x] 可视化图表已创建
- [x] 特征验证已通过
- [x] VIF分析已完成
- [x] 代码可独立运行

### 测试结果
- ✅ 数据完整性测试: 通过
- ✅ 编码正确性测试: 通过
- ✅ 值域合理性测试: 通过
- ✅ 一致性检查: 通过
- ✅ 可重现性测试: 通过

---

## 🚀 下一步

### 立即可执行
1. ✅ **特征工程** - 已完成
2. 🔜 **特征选择** - 基于VIF和相关性
3. 🔜 **模型训练** - 多种算法对比
4. 🔜 **模型评估** - 交叉验证和性能指标
5. 🔜 **模型解释** - SHAP值和特征重要性

### 推荐工作流
```
当前: 特征工程 ✅
       ↓
下一步: 特征选择
       ↓
之后: 模型训练与评估
       ↓
最后: 模型解释与部署
```

---

## 💡 最佳实践提示

### ✅ 做
- 使用`BP_Category_Encoded`替代原始血压值
- 分类任务使用`Occupation_Target_Encoded`（最高相关性）
- 回归任务排除`Sleep_Efficiency`
- 使用交叉验证评估模型
- 尝试多种模型并对比
- 分析特征重要性以理解模型

### ❌ 不要做
- 回归任务使用Sleep_Efficiency（包含目标变量）
- 同时使用Systolic_BP、Diastolic_BP和BP_Category
- 线性模型忽略共线性问题
- 只依赖单一模型
- 过度拟合训练数据
- 忽略类别不平衡（三分类任务）

---

## 📞 支持

### 遇到问题？
1. 查看 `QUICK_REFERENCE.md` 快速参考
2. 阅读 `feature_engineering_report.md` 详细说明
3. 检查 `VALIDATION_SUMMARY.md` 验证结果
4. 查看代码注释和文档字符串

### 需要定制？
特征工程代码高度模块化，可以轻松修改：
- 添加新的衍生特征
- 修改编码策略
- 调整特征选择标准
- 更改缩放方法

---

## 📝 版本历史

### v1.0 (2025-10-03)
- ✅ 初始版本发布
- ✅ 完整特征工程流程
- ✅ 3个ML就绪数据集
- ✅ 完整文档和可视化
- ✅ 质量验证通过

---

## 👥 贡献者

- **日期**: 2025-10-03
- **项目**: Lifestyle and Sleep Patterns Analysis

---

## 📄 许可

本特征工程模块是"生活方式与睡眠模式分析"项目的一部分。

---

**最后更新**: 2025-10-03
**状态**: ✅ 生产就绪
**下一阶段**: 特征选择与模型训练

---

## 🎉 总结

特征工程模块已成功完成！我们从15个原始特征扩展到81个特征，创建了高质量的衍生特征、完善的编码策略和ML就绪的数据集。所有特征都经过验证，文档完整，可以直接用于机器学习建模。

**准备好进入下一阶段了吗？** 🚀
