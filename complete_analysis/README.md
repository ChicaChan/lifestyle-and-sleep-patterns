# 睡眠健康与生活方式数据集 - 完整分析项目

## 项目概述

本项目对睡眠健康与生活方式数据集进行了全面的数据质量检查与预处理,为后续的深入分析和建模奠定了坚实的数据基础。

---

## 项目结构

```
complete_analysis/
│
├── 00_data/                          # 数据文件目录
│   └── cleaned_data.csv             # 清洗后的数据集 (374行 × 15列)
│
├── 01_quality_report/                # 质量报告目录
│   ├── data_quality_report.md       # 完整质量检查报告
│   ├── quality_metrics.json         # 质量指标(JSON格式)
│   ├── 执行摘要.md                   # 执行摘要报告
│   └── visualizations/              # 可视化图表
│       ├── missing_values.png       # 缺失值分布图
│       ├── outliers_boxplot.png     # 异常值箱线图
│       └── data_types.png           # 数据类型分布图
│
├── data_quality_check.py            # 质量检查与清洗脚本
└── README.md                        # 本文件
```

---

## 数据质量评估结果

### 总体质量得分: 98.41/100 (A级 - 优秀)

| 维度 | 得分 | 权重 | 评级 |
|------|------|------|------|
| 完整性 | 95.50 | 30% | A |
| 准确性 | 99.20 | 30% | A |
| 一致性 | 100.00 | 20% | A+ |
| 有效性 | 100.00 | 20% | A+ |

---

## 数据集信息

### 基本信息
- **原始数据**: 374行 × 13列
- **清洗后数据**: 374行 × 15列
- **数据质量**: 优秀 (零缺失值,零重复)
- **数据时间**: 2025-10-03

### 特征列表 (15列)

#### 原始特征 (13列)
1. **Person ID** - 个人ID (int)
2. **Gender** - 性别 (Male/Female)
3. **Age** - 年龄 (27-59岁)
4. **Occupation** - 职业 (11种职业)
5. **Sleep Duration** - 睡眠时长 (5.8-8.5小时)
6. **Quality of Sleep** - 睡眠质量 (4-9分)
7. **Physical Activity Level** - 体育活动水平 (30-90)
8. **Stress Level** - 压力水平 (3-8分)
9. **BMI Category** - BMI分类 (Normal/Overweight/Obese)
10. **Blood Pressure** - 血压 (收缩压/舒张压)
11. **Heart Rate** - 心率 (65-86 bpm)
12. **Daily Steps** - 每日步数 (3000-10000步)
13. **Sleep Disorder** - 睡眠障碍 (No Disorder/Sleep Apnea/Insomnia)

#### 新增特征 (2列)
14. **Systolic_BP** - 收缩压 (115-142 mmHg) [从Blood Pressure拆分]
15. **Diastolic_BP** - 舒张压 (75-95 mmHg) [从Blood Pressure拆分]

---

## 数据清洗操作

执行的清洗操作:

1. **缺失值处理**: 将Sleep Disorder的219个缺失值填充为'No Disorder'(表示无睡眠障碍)
2. **数据标准化**: 将BMI Category中的'Normal Weight'统一为'Normal' (21条记录)
3. **字段拆分**: 将Blood Pressure拆分为Systolic_BP(收缩压)和Diastolic_BP(舒张压)

### 清洗效果

| 指标 | 清洗前 | 清洗后 | 改善 |
|------|--------|--------|------|
| 缺失值总数 | 219 | 0 | -100% |
| 重复记录数 | 0 | 0 | - |
| BMI标准化 | 2种表述 | 1种表述 | 标准化 |
| 数值字段数 | 13列 | 15列 | +15.4% |

---

## 主要发现

### 数据质量亮点

✓ **零重复记录** - Person ID具有唯一性
✓ **高完整性** - 清洗后零缺失值
✓ **数值合理** - 所有数值特征均在正常范围内
✓ **分类规范** - 分类变量值域清晰,无异常值

### 异常值检测

使用IQR方法检测结果:
- **Heart Rate**: 检测到15个异常值(4.01%),但均在正常生理范围内(79-86 bpm),建议保留
- **其他特征**: 无异常值

### 数据分布特征

**性别分布** (均衡)
- 男性: 189人 (50.53%)
- 女性: 185人 (49.47%)

**睡眠障碍分布**
- 无障碍(No Disorder): 219人 (58.56%)
- 睡眠呼吸暂停(Sleep Apnea): 78人 (20.86%)
- 失眠(Insomnia): 77人 (20.59%)

**BMI分布**
- 正常(Normal): 216人 (57.75%)
- 超重(Overweight): 148人 (39.57%)
- 肥胖(Obese): 10人 (2.67%)

**职业分布(Top 5)**
1. 护士(Nurse): 73人 (19.52%)
2. 医生(Doctor): 71人 (18.98%)
3. 工程师(Engineer): 63人 (16.84%)
4. 律师(Lawyer): 47人 (12.57%)
5. 教师(Teacher): 40人 (10.70%)

---

## 使用指南

### 1. 加载清洗后的数据

```python
import pandas as pd

# 加载清洗后的数据
df = pd.read_csv('complete_analysis/00_data/cleaned_data.csv')

# 查看数据信息
print(df.info())
print(df.head())

# 确认数据质量
print(f"缺失值总数: {df.isnull().sum().sum()}")
print(f"重复记录数: {df.duplicated().sum()}")
```

### 2. 查看质量报告

**完整报告**:
- 阅读 `01_quality_report/data_quality_report.md`

**执行摘要**:
- 阅读 `01_quality_report/执行摘要.md`

**质量指标** (程序化访问):
```python
import json

with open('complete_analysis/01_quality_report/quality_metrics.json', 'r', encoding='utf-8') as f:
    metrics = json.load(f)

print(f"总体质量得分: {metrics['overall_score']}/100")
print(f"发现的问题: {len(metrics['issues_found'])}个")
```

### 3. 重新执行质量检查

如果需要重新执行质量检查:

```bash
# Windows (使用UTF-8模式)
python -X utf8 complete_analysis/data_quality_check.py

# Linux/Mac
python3 complete_analysis/data_quality_check.py
```

---

## 后续分析建议

### 1. 探索性数据分析 (EDA)

推荐分析方向:
- 各特征的分布分析和可视化
- 特征之间的相关性矩阵
- 按性别、年龄组、职业的分组统计
- 睡眠质量与生活方式因素的关联分析

### 2. 统计检验

建议的统计检验:
- 性别对睡眠质量的影响 (t检验)
- 职业对睡眠障碍的关联 (卡方检验)
- BMI与睡眠质量的相关性 (相关分析)
- 生活方式因素的多变量分析 (回归分析)

### 3. 预测建模

数据质量足以支持:
- **回归模型**: 预测睡眠质量得分
- **分类模型**: 预测睡眠障碍类型
- **聚类分析**: 识别睡眠模式群体
- **健康风险评估**: 构建综合健康评分

### 4. 可视化分析

推荐的可视化:
- 特征分布图 (直方图、核密度图)
- 相关性热图
- 分组对比图 (箱线图、小提琴图)
- 交互式仪表板 (Plotly/Dash)

---

## 技术栈

### 核心依赖
- **Python**: 3.8+
- **pandas**: 数据处理
- **numpy**: 数值计算
- **matplotlib**: 数据可视化
- **seaborn**: 统计可视化
- **scipy**: 统计分析

### 安装依赖

```bash
pip install pandas numpy matplotlib seaborn scipy
```

---

## 文件说明

### 数据文件

**`00_data/cleaned_data.csv`**
- 格式: CSV (UTF-8 with BOM)
- 大小: 374行 × 15列
- 编码: UTF-8-SIG
- 分隔符: 逗号
- 缺失值: 无

### 报告文件

**`01_quality_report/data_quality_report.md`**
- 完整的数据质量检查报告
- 包含所有质量维度的详细分析
- 提供改进建议和后续分析方向

**`01_quality_report/执行摘要.md`**
- 管理层友好的执行摘要
- 突出关键发现和质量评级
- 包含数据分布特征

**`01_quality_report/quality_metrics.json`**
- 机器可读的质量指标
- 可用于自动化质量监控
- 包含所有量化指标和问题列表

### 可视化文件

**`01_quality_report/visualizations/`**
- `missing_values.png`: 缺失值分布柱状图
- `outliers_boxplot.png`: 数值特征异常值箱线图
- `data_types.png`: 数据类型分布饼图

所有图表均为高分辨率(300 DPI),适合报告和演示使用。

---

## 质量保证

### 数据验证检查清单

✓ 数据加载与基本信息检查
✓ 缺失值分析与可视化
✓ 重复值检测
✓ 数据类型验证
✓ 数值范围验证
✓ 分类变量检查
✓ 异常值检测
✓ 数据清洗
✓ 质量评分计算
✓ 质量报告生成
✓ 质量指标保存
✓ 清洗后数据保存
✓ 可视化图表生成
✓ 文档完善

**所有检查项已完成** ✓

---

## 版本历史

### v1.0-cleaned (2025-10-03)
- 初始数据质量检查与清洗
- 总体质量得分: 98.41/100
- 完成所有14项质量检查
- 生成完整的质量报告和可视化

---

## 联系方式

**检查日期**: 2025-10-03
**项目路径**: `F:\项目\数分项目\Lifestyle and Sleep Patterns`

---

## 许可证

本项目中的分析代码和报告可自由使用。数据集的使用请遵循原始数据集的许可协议。

---

**数据已准备完成,可进行后续分析!** ✓
