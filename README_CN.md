# 生活方式与睡眠模式分析

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![数据分析](https://img.shields.io/badge/分析-综合性-green.svg)]()

一个使用机器学习和统计方法探索生活方式因素与睡眠健康模式关系的综合数据分析项目。

[English](README.md) | 简体中文

## 📊 项目概述

本项目对睡眠健康与生活方式模式进行端到端的数据分析，包括：

- 🔍 **数据质量评估** - 全面的质量检查与数据清洗
- 📈 **探索性数据分析** - 统计分析与可视化
- 🔧 **特征工程** - 高级特征创建与筛选
- 🤖 **机器学习** - 分类与回归建模
- 🧠 **模型可解释性** - SHAP分析与特征重要性
- 🎯 **聚类分析** - 模式发现与用户分群

## 📁 项目结构

```
lifestyle-and-sleep-patterns/
├── data_storage/                      # 数据集文件
│   ├── Sleep_health_and_lifestyle_dataset.csv
│   └── lifestyle-and-sleep-patterns-metadata.json
│
├── visualizations/                    # 生成的图表和图形
│   ├── confusion_matrices.png        # 混淆矩阵
│   ├── roc_curves.png                # ROC曲线
│   ├── feature_importance_comparison.png  # 特征重要性对比
│   └── regression/                   # 回归分析图表
│
├── complete_analysis/                 # 完整分析流程
│   ├── 00_data/                      # 清洗后的数据
│   ├── 01_quality_report/            # 数据质量报告
│   ├── 02_eda/                       # 探索性数据分析
│   ├── 03_feature_engineering/       # 特征工程
│   ├── 04_ml_classification/         # 分类模型
│   ├── 05_ml_regression/             # 回归模型
│   ├── 06_interpretability/          # 模型可解释性
│   ├── 07_clustering/                # 聚类分析
│   ├── README.md                     # 详细分析文档
│   ├── 综合分析报告.md                # 综合报告（中文）
│   └── Sleep_Health_Analysis_Kaggle.ipynb
│
├── README.md                          # 项目说明（英文）
├── README_CN.md                       # 项目说明（中文，本文件）
├── requirements.txt                   # Python依赖
└── LICENSE                            # MIT开源协议

```

## 📦 数据集信息

**数据集名称**：睡眠健康与生活方式数据集
**数据来源**：[Kaggle](https://www.kaggle.com/datasets/minahilfatima12328/lifestyle-and-sleep-patterns)
**数据规模**：374条记录 × 13个特征

### 数据特征

- **人口统计信息**：个人ID、性别、年龄、职业
- **睡眠指标**：睡眠时长、睡眠质量、睡眠障碍
- **生活方式**：体育活动水平、每日步数
- **健康指标**：压力水平、BMI分类、血压、心率

### 数据质量评分：98.41/100（A级 - 优秀）

## 🚀 快速开始

### 环境要求

- Python 3.8 或更高版本
- pip 包管理器

### 安装步骤

1. 克隆仓库
```bash
git clone https://github.com/ChicaChan/lifestyle-and-sleep-patterns.git
cd lifestyle-and-sleep-patterns
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 探索分析
```bash
# 查看主分析笔记本
jupyter notebook complete_analysis/Sleep_Health_Analysis_Kaggle.ipynb

# 或运行独立的分析脚本
python complete_analysis/data_quality_check.py
```

## 🔬 分析流程

### 1. 数据质量评估
- **完整性检查**：95.50/100
- **准确性验证**：99.20/100
- **一致性分析**：100.00/100
- **数据清洗**：缺失值填充、异常值检测

### 2. 探索性数据分析
- 统计汇总与分布分析
- 相关性分析
- 假设检验（t检验、卡方检验、方差分析）
- 分组对比分析

### 3. 特征工程
- 血压拆分（收缩压/舒张压）
- 特征缩放与标准化
- 类别变量编码
- 多重共线性分析（VIF）

### 4. 机器学习模型

#### 分类模型（睡眠障碍预测）
- 逻辑回归
- 决策树
- 随机森林
- XGBoost
- LightGBM
- 梯度提升

**最佳模型**：XGBoost（准确率：~85%）

#### 回归模型（睡眠质量预测）
- 线性回归
- 岭回归/Lasso回归
- 随机森林回归
- XGBoost回归
- LightGBM回归

**最佳模型**：XGBoost（R²评分：~0.85）

### 5. 模型可解释性
- SHAP（SHapley Additive exPlanations）分析
- 特征重要性排序
- 部分依赖图
- 决策路径分析

### 6. 聚类分析
- K-Means聚类
- 最优聚类数确定
- 模式分群
- 群体画像分析

## 📊 主要发现

### 睡眠障碍分布
- **无障碍**：58.56%
- **睡眠呼吸暂停**：20.86%
- **失眠**：20.59%

### 主要影响因素
1. **睡眠时长** - 最重要的预测因子
2. **压力水平** - 与睡眠质量强相关
3. **BMI分类** - 与睡眠障碍相关
4. **体育活动** - 对睡眠健康有积极影响
5. **职业类型** - 不同职业有不同的睡眠模式

### 健康洞察
- 最佳睡眠时长：7-8小时
- 高压力与睡眠质量差相关
- 规律的体育活动改善睡眠
- BMI和血压影响睡眠模式

## 🛠️ 技术栈

### 核心库
- **数据处理**：pandas、numpy
- **可视化**：matplotlib、seaborn
- **统计分析**：scipy、statsmodels
- **机器学习**：scikit-learn、xgboost、lightgbm
- **模型持久化**：joblib
- **可解释性**：shap（可选）

### 开发工具
- Jupyter Notebook
- Python 3.8+
- Git 版本控制

## 📈 结果与可视化

项目包含全面的可视化内容：

- **质量报告**：缺失值、异常值、数据分布
- **EDA图表**：相关性矩阵、分布图、箱线图
- **模型性能**：混淆矩阵、ROC曲线、残差图
- **特征分析**：重要性排序、SHAP图、VIF分析
- **聚类分析**：轮廓系数分析、群体画像

## 📝 文档说明

- [`complete_analysis/README.md`](complete_analysis/README.md) - 详细分析文档
- [`complete_analysis/综合分析报告.md`](complete_analysis/综合分析报告.md) - 综合分析报告（中文）
- 质量报告位于 `complete_analysis/01_quality_report/`
- 各模型文档位于相应的模型目录中

## 🔄 可复现性

所有分析步骤均可复现：

1. 数据质量检查与清洗脚本
2. 特征工程流程
3. 固定随机种子的模型训练
4. 全面的日志和指标跟踪

## 📄 开源协议

本项目采用 MIT 开源协议 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- 数据集来源：[Kaggle - 生活方式与睡眠模式](https://www.kaggle.com/datasets/minahilfatima12328/lifestyle-and-sleep-patterns)
- 原始数据集创建者：Minahil Fatima

## 📧 联系方式

如有问题或反馈，请在 GitHub 上提交 issue。

---

**注意**：本项目仅用于教育和研究目的。分析提供了对睡眠健康模式的洞察，但不应作为医疗建议使用。
