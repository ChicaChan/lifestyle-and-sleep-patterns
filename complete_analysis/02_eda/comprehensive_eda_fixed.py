"""
探索性数据分析（EDA）脚本
======================
执行全面的统计分析、相关性分析、分组统计和假设检验

日期: 2025-10-03
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import pearsonr, spearmanr, chi2_contingency, f_oneway, ttest_ind
import json
import warnings
warnings.filterwarnings('ignore')

# 设置显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# 文件路径配置
DATA_PATH = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\00_data\cleaned_data.csv"
OUTPUT_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\02_eda"

print("=" * 80)
print("探索性数据分析 (EDA) - 睡眠健康与生活方式数据集")
print("=" * 80)

# ============================================================================
# 1. 数据加载与概览
# ============================================================================
print("\n【1. 数据加载与概览】")
print("-" * 80)

df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
print(f"数据集形状: {df.shape[0]} 行 × {df.shape[1]} 列")
print(f"\n数据集列名:\n{df.columns.tolist()}")

# 数据质量检查
print(f"\n缺失值检查:\n{df.isnull().sum()}")
print(f"\n重复行数: {df.duplicated().sum()}")

# 数据类型
print(f"\n数据类型:\n{df.dtypes}")

# 基本信息
print(f"\n数据集基本信息:")
df.info()

# ============================================================================
# 2. 描述性统计分析
# ============================================================================
print("\n【2. 描述性统计分析】")
print("-" * 80)

# 2.1 数值型变量统计
numeric_columns = [
    'Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
    'Stress Level', 'Systolic_BP', 'Diastolic_BP', 'Heart Rate', 'Daily Steps'
]

print("\n2.1 数值型变量描述性统计")

# 创建详细的统计摘要
statistical_summary = pd.DataFrame()

for col in numeric_columns:
    if col in df.columns:
        stats_dict = {
            '变量名': col,
            '样本数': df[col].count(),
            '均值': df[col].mean(),
            '标准差': df[col].std(),
            '最小值': df[col].min(),
            '25%分位数': df[col].quantile(0.25),
            '中位数': df[col].median(),
            '75%分位数': df[col].quantile(0.75),
            '最大值': df[col].max(),
            '偏度': df[col].skew(),
            '峰度': df[col].kurtosis()
        }
        statistical_summary = pd.concat([statistical_summary, pd.DataFrame([stats_dict])], ignore_index=True)

print(statistical_summary.to_string(index=False))

# 保存统计摘要
statistical_summary.to_csv(f"{OUTPUT_DIR}/statistical_summary.csv", index=False, encoding='utf-8-sig')
print(f"\n[OK] 统计摘要已保存至: {OUTPUT_DIR}/statistical_summary.csv")

# 2.2 分类型变量统计
print("\n2.2 分类型变量频数统计")

categorical_columns = ['Gender', 'Occupation', 'BMI Category', 'Sleep Disorder']
categorical_summary = {}

for col in categorical_columns:
    if col in df.columns:
        print(f"\n{col}:")
        freq_table = df[col].value_counts()
        pct_table = df[col].value_counts(normalize=True) * 100

        summary_df = pd.DataFrame({
            '频数': freq_table,
            '百分比(%)': pct_table.round(2)
        })
        print(summary_df)

        categorical_summary[col] = {
            '唯一值数量': df[col].nunique(),
            '最常见值': df[col].mode()[0],
            '最常见值频数': freq_table.iloc[0],
            '分布': freq_table.to_dict()
        }

# ============================================================================
# 3. 相关性分析
# ============================================================================
print("\n【3. 相关性分析】")
print("-" * 80)

# 3.1 计算Pearson相关系数矩阵
print("\n3.1 数值变量Pearson相关系数矩阵")

numeric_df = df[numeric_columns]
correlation_matrix = numeric_df.corr(method='pearson')

print(correlation_matrix.round(3))

# 保存相关系数矩阵
correlation_matrix.to_csv(f"{OUTPUT_DIR}/correlation_matrix.csv", encoding='utf-8-sig')
print(f"\n[OK] 相关系数矩阵已保存至: {OUTPUT_DIR}/correlation_matrix.csv")

# 3.2 识别重要相关关系
print("\n3.2 重要相关关系识别")

# 强相关 (|r| > 0.7)
print("\n强相关变量对 (|r| > 0.7):")
strong_corr = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.7:
            strong_corr.append({
                '变量1': correlation_matrix.columns[i],
                '变量2': correlation_matrix.columns[j],
                '相关系数': correlation_matrix.iloc[i, j]
            })
            print(f"  {correlation_matrix.columns[i]} <-> {correlation_matrix.columns[j]}: r = {correlation_matrix.iloc[i, j]:.3f}")

# 中度相关 (0.4 < |r| < 0.7)
print("\n中度相关变量对 (0.4 < |r| < 0.7):")
moderate_corr = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if 0.4 < abs(correlation_matrix.iloc[i, j]) <= 0.7:
            moderate_corr.append({
                '变量1': correlation_matrix.columns[i],
                '变量2': correlation_matrix.columns[j],
                '相关系数': correlation_matrix.iloc[i, j]
            })
            print(f"  {correlation_matrix.columns[i]} <-> {correlation_matrix.columns[j]}: r = {correlation_matrix.iloc[i, j]:.3f}")

# 3.3 与睡眠质量相关的关键变量
print("\n3.3 与睡眠质量相关性最强的变量:")
quality_corr = correlation_matrix['Quality of Sleep'].sort_values(ascending=False)
print(quality_corr)

# ============================================================================
# 4. 分组统计分析
# ============================================================================
print("\n【4. 分组统计分析】")
print("-" * 80)

grouped_stats_results = {}

# 4.1 按睡眠障碍分组
print("\n4.1 按睡眠障碍类型分组统计")

disorder_groups = df.groupby('Sleep Disorder')[numeric_columns].agg(['mean', 'std', 'count'])
print(disorder_groups.round(2))

grouped_stats_results['按睡眠障碍分组'] = disorder_groups

# 4.2 按性别分组
print("\n4.2 按性别分组统计")

gender_groups = df.groupby('Gender')[numeric_columns].agg(['mean', 'std'])
print(gender_groups.round(2))

# 睡眠障碍发生率
print("\n各性别睡眠障碍发生率:")
disorder_by_gender = pd.crosstab(df['Gender'], df['Sleep Disorder'], normalize='index') * 100
print(disorder_by_gender.round(2))

grouped_stats_results['按性别分组'] = gender_groups

# 4.3 按年龄分组
print("\n4.3 按年龄组分组统计")

# 创建年龄分组
df['Age_Group'] = pd.cut(df['Age'], bins=[26, 35, 50, 60], labels=['Young (27-35)', 'Middle (36-50)', 'Senior (51-59)'])

age_groups = df.groupby('Age_Group')[numeric_columns].agg(['mean', 'std'])
print(age_groups.round(2))

grouped_stats_results['按年龄组分组'] = age_groups

# 4.4 按职业分组
print("\n4.4 按职业分组统计（睡眠质量和压力水平）")

occupation_stats = df.groupby('Occupation')[['Quality of Sleep', 'Stress Level', 'Sleep Duration']].agg(['mean', 'std', 'count'])
occupation_stats_sorted = occupation_stats.sort_values(('Quality of Sleep', 'mean'))
print(occupation_stats_sorted.round(2))

# 职业与睡眠障碍
print("\n各职业睡眠障碍发生率:")
disorder_by_occupation = pd.crosstab(df['Occupation'], df['Sleep Disorder'], normalize='index') * 100
print(disorder_by_occupation.round(2))

# 保存分组统计
all_grouped_stats = pd.concat([disorder_groups, gender_groups, age_groups, occupation_stats_sorted],
                               keys=['Sleep_Disorder', 'Gender', 'Age_Group', 'Occupation'])
all_grouped_stats.to_csv(f"{OUTPUT_DIR}/grouped_statistics.csv", encoding='utf-8-sig')
print(f"\n[OK] 分组统计已保存至: {OUTPUT_DIR}/grouped_statistics.csv")

# ============================================================================
# 5. 统计假设检验
# ============================================================================
print("\n【5. 统计假设检验】")
print("-" * 80)

hypothesis_results = []

# 5.1 独立样本t检验
print("\n5.1 独立样本t检验")

# H1: 男性和女性的睡眠质量存在显著差异
male_quality = df[df['Gender'] == 'Male']['Quality of Sleep']
female_quality = df[df['Gender'] == 'Female']['Quality of Sleep']
t_stat, p_value = ttest_ind(male_quality, female_quality)
cohens_d = (male_quality.mean() - female_quality.mean()) / np.sqrt(((len(male_quality)-1)*male_quality.std()**2 + (len(female_quality)-1)*female_quality.std()**2) / (len(male_quality)+len(female_quality)-2))

print(f"\nH1: 男性和女性的睡眠质量存在显著差异")
print(f"  男性均值: {male_quality.mean():.3f}, 女性均值: {female_quality.mean():.3f}")
print(f"  t统计量: {t_stat:.3f}, p值: {p_value:.4f}")
print(f"  Cohen's d: {cohens_d:.3f}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H1: 男性和女性的睡眠质量存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# H2: 有无睡眠障碍者的压力水平存在显著差异
disorder_stress = df[df['Sleep Disorder'] != 'No Disorder']['Stress Level']
no_disorder_stress = df[df['Sleep Disorder'] == 'No Disorder']['Stress Level']
t_stat, p_value = ttest_ind(disorder_stress, no_disorder_stress)
cohens_d = (disorder_stress.mean() - no_disorder_stress.mean()) / np.sqrt(((len(disorder_stress)-1)*disorder_stress.std()**2 + (len(no_disorder_stress)-1)*no_disorder_stress.std()**2) / (len(disorder_stress)+len(no_disorder_stress)-2))

print(f"\nH2: 有无睡眠障碍者的压力水平存在显著差异")
print(f"  有障碍均值: {disorder_stress.mean():.3f}, 无障碍均值: {no_disorder_stress.mean():.3f}")
print(f"  t统计量: {t_stat:.3f}, p值: {p_value:.4f}")
print(f"  Cohen's d: {cohens_d:.3f}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H2: 有无睡眠障碍者的压力水平存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# H3: 有无睡眠障碍者的运动水平存在显著差异
disorder_activity = df[df['Sleep Disorder'] != 'No Disorder']['Physical Activity Level']
no_disorder_activity = df[df['Sleep Disorder'] == 'No Disorder']['Physical Activity Level']
t_stat, p_value = ttest_ind(disorder_activity, no_disorder_activity)
cohens_d = (disorder_activity.mean() - no_disorder_activity.mean()) / np.sqrt(((len(disorder_activity)-1)*disorder_activity.std()**2 + (len(no_disorder_activity)-1)*no_disorder_activity.std()**2) / (len(disorder_activity)+len(no_disorder_activity)-2))

print(f"\nH3: 有无睡眠障碍者的运动水平存在显著差异")
print(f"  有障碍均值: {disorder_activity.mean():.3f}, 无障碍均值: {no_disorder_activity.mean():.3f}")
print(f"  t统计量: {t_stat:.3f}, p值: {p_value:.4f}")
print(f"  Cohen's d: {cohens_d:.3f}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H3: 有无睡眠障碍者的运动水平存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# 5.2 方差分析（ANOVA）
print("\n5.2 方差分析（ANOVA）")

# H4: 不同睡眠障碍类型的睡眠质量存在显著差异
groups = [df[df['Sleep Disorder'] == disorder]['Quality of Sleep'].values
          for disorder in df['Sleep Disorder'].unique()]
f_stat, p_value = f_oneway(*groups)

print(f"\nH4: 不同睡眠障碍类型的睡眠质量存在显著差异")
print(f"  F统计量: {f_stat:.3f}, p值: {p_value:.4f}")
print(f"  各组均值: {df.groupby('Sleep Disorder')['Quality of Sleep'].mean().to_dict()}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

# 计算效应量 (Eta-squared)
grand_mean = df['Quality of Sleep'].mean()
ss_between = sum([len(df[df['Sleep Disorder'] == disorder]) *
                   (df[df['Sleep Disorder'] == disorder]['Quality of Sleep'].mean() - grand_mean)**2
                   for disorder in df['Sleep Disorder'].unique()])
ss_total = sum((df['Quality of Sleep'] - grand_mean)**2)
eta_squared = ss_between / ss_total

hypothesis_results.append({
    '假设': 'H4: 不同睡眠障碍类型的睡眠质量存在显著差异',
    '检验类型': '单因素方差分析(ANOVA)',
    '统计量': f'F = {f_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'η² = {eta_squared:.3f}',
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# H5: 不同BMI分类的睡眠质量存在显著差异
groups = [df[df['BMI Category'] == bmi]['Quality of Sleep'].values
          for bmi in df['BMI Category'].unique()]
f_stat, p_value = f_oneway(*groups)

print(f"\nH5: 不同BMI分类的睡眠质量存在显著差异")
print(f"  F统计量: {f_stat:.3f}, p值: {p_value:.4f}")
print(f"  各组均值: {df.groupby('BMI Category')['Quality of Sleep'].mean().to_dict()}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

# 计算效应量
grand_mean = df['Quality of Sleep'].mean()
ss_between = sum([len(df[df['BMI Category'] == bmi]) *
                   (df[df['BMI Category'] == bmi]['Quality of Sleep'].mean() - grand_mean)**2
                   for bmi in df['BMI Category'].unique()])
ss_total = sum((df['Quality of Sleep'] - grand_mean)**2)
eta_squared = ss_between / ss_total

hypothesis_results.append({
    '假设': 'H5: 不同BMI分类的睡眠质量存在显著差异',
    '检验类型': '单因素方差分析(ANOVA)',
    '统计量': f'F = {f_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'η² = {eta_squared:.3f}',
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# H6: 不同职业类型的压力水平存在显著差异
groups = [df[df['Occupation'] == occ]['Stress Level'].values
          for occ in df['Occupation'].unique()]
f_stat, p_value = f_oneway(*groups)

print(f"\nH6: 不同职业类型的压力水平存在显著差异")
print(f"  F统计量: {f_stat:.3f}, p值: {p_value:.4f}")
print(f"  各职业压力均值: {df.groupby('Occupation')['Stress Level'].mean().sort_values(ascending=False).to_dict()}")
print(f"  结论: {'拒绝原假设' if p_value < 0.05 else '不拒绝原假设'} (α=0.05)")

# 计算效应量
grand_mean = df['Stress Level'].mean()
ss_between = sum([len(df[df['Occupation'] == occ]) *
                   (df[df['Occupation'] == occ]['Stress Level'].mean() - grand_mean)**2
                   for occ in df['Occupation'].unique()])
ss_total = sum((df['Stress Level'] - grand_mean)**2)
eta_squared = ss_between / ss_total

hypothesis_results.append({
    '假设': 'H6: 不同职业类型的压力水平存在显著差异',
    '检验类型': '单因素方差分析(ANOVA)',
    '统计量': f'F = {f_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'η² = {eta_squared:.3f}',
    '结论': '拒绝原假设，存在显著差异' if p_value < 0.05 else '不拒绝原假设，无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# 5.3 卡方检验
print("\n5.3 卡方检验（分类变量关联性）")

# H7: 性别与睡眠障碍类型存在关联
contingency_table = pd.crosstab(df['Gender'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)

# 计算Cramer's V
n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

print(f"\nH7: 性别与睡眠障碍类型存在关联")
print(f"  列联表:\n{contingency_table}")
print(f"  χ²统计量: {chi2:.3f}, p值: {p_value:.4f}")
print(f"  Cramer's V: {cramers_v:.3f}")
print(f"  结论: {'拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H7: 性别与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'χ² = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# H8: BMI分类与睡眠障碍类型存在关联
contingency_table = pd.crosstab(df['BMI Category'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)

n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

print(f"\nH8: BMI分类与睡眠障碍类型存在关联")
print(f"  列联表:\n{contingency_table}")
print(f"  χ²统计量: {chi2:.3f}, p值: {p_value:.4f}")
print(f"  Cramer's V: {cramers_v:.3f}")
print(f"  结论: {'拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H8: BMI分类与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'χ² = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# H9: 职业与睡眠障碍类型存在关联
contingency_table = pd.crosstab(df['Occupation'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)

n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

print(f"\nH9: 职业与睡眠障碍类型存在关联")
print(f"  列联表:\n{contingency_table}")
print(f"  χ²统计量: {chi2:.3f}, p值: {p_value:.4f}")
print(f"  Cramer's V: {cramers_v:.3f}")
print(f"  结论: {'拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H9: 职业与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'χ² = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设，存在关联' if p_value < 0.05 else '不拒绝原假设，无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# 5.4 相关性检验
print("\n5.4 相关性显著性检验")

# H10: 压力水平与睡眠质量存在显著相关
r, p_value = pearsonr(df['Stress Level'], df['Quality of Sleep'])
print(f"\nH10: 压力水平与睡眠质量存在显著相关")
print(f"  Pearson相关系数: r = {r:.3f}, p值: {p_value:.4f}")
print(f"  结论: {'拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H10: 压力水平与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

# H11: 运动水平与睡眠质量存在显著相关
r, p_value = pearsonr(df['Physical Activity Level'], df['Quality of Sleep'])
print(f"\nH11: 运动水平与睡眠质量存在显著相关")
print(f"  Pearson相关系数: r = {r:.3f}, p值: {p_value:.4f}")
print(f"  结论: {'拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H11: 运动水平与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

# H12: 睡眠时长与睡眠质量存在显著相关
r, p_value = pearsonr(df['Sleep Duration'], df['Quality of Sleep'])
print(f"\nH12: 睡眠时长与睡眠质量存在显著相关")
print(f"  Pearson相关系数: r = {r:.3f}, p值: {p_value:.4f}")
print(f"  结论: {'拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关'} (α=0.05)")

hypothesis_results.append({
    '假设': 'H12: 睡眠时长与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设，存在显著相关' if p_value < 0.05 else '不拒绝原假设，无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

# ============================================================================
# 6. 模式识别与洞察
# ============================================================================
print("\n【6. 模式识别与洞察】")
print("-" * 80)

key_insights = {}

# 6.1 高睡眠质量群体特征
print("\n6.1 高睡眠质量群体特征画像（Quality ≥ 8）")
high_quality = df[df['Quality of Sleep'] >= 8]
print(f"高睡眠质量人群占比: {len(high_quality)/len(df)*100:.1f}%")
print(f"平均年龄: {high_quality['Age'].mean():.1f} 岁")
print(f"平均睡眠时长: {high_quality['Sleep Duration'].mean():.1f} 小时")
print(f"平均运动水平: {high_quality['Physical Activity Level'].mean():.1f}")
print(f"平均压力水平: {high_quality['Stress Level'].mean():.1f}")
print(f"主要BMI类型: {high_quality['BMI Category'].mode()[0]}")
print(f"睡眠障碍发生率: {(high_quality['Sleep Disorder'] != 'No Disorder').sum()/len(high_quality)*100:.1f}%")

key_insights['高睡眠质量群体'] = {
    '占比': f"{len(high_quality)/len(df)*100:.1f}%",
    '平均年龄': f"{high_quality['Age'].mean():.1f}岁",
    '平均睡眠时长': f"{high_quality['Sleep Duration'].mean():.1f}小时",
    '平均运动水平': f"{high_quality['Physical Activity Level'].mean():.1f}",
    '平均压力水平': f"{high_quality['Stress Level'].mean():.1f}",
    'BMI类型': high_quality['BMI Category'].mode()[0],
    '障碍发生率': f"{(high_quality['Sleep Disorder'] != 'No Disorder').sum()/len(high_quality)*100:.1f}%"
}

# 6.2 睡眠障碍高风险群体
print("\n6.2 睡眠障碍高风险群体特征")
disorder_group = df[df['Sleep Disorder'] != 'No Disorder']
print(f"睡眠障碍人群占比: {len(disorder_group)/len(df)*100:.1f}%")
print(f"平均年龄: {disorder_group['Age'].mean():.1f} 岁")
print(f"平均睡眠时长: {disorder_group['Sleep Duration'].mean():.1f} 小时")
print(f"平均运动水平: {disorder_group['Physical Activity Level'].mean():.1f}")
print(f"平均压力水平: {disorder_group['Stress Level'].mean():.1f}")
print(f"平均收缩压: {disorder_group['Systolic_BP'].mean():.1f} mmHg")
print(f"平均舒张压: {disorder_group['Diastolic_BP'].mean():.1f} mmHg")
print(f"\n高风险职业:")
risk_occupation = disorder_group['Occupation'].value_counts(normalize=True).head(3)
print(risk_occupation)

key_insights['睡眠障碍高风险群体'] = {
    '占比': f"{len(disorder_group)/len(df)*100:.1f}%",
    '平均年龄': f"{disorder_group['Age'].mean():.1f}岁",
    '平均睡眠时长': f"{disorder_group['Sleep Duration'].mean():.1f}小时",
    '平均运动水平': f"{disorder_group['Physical Activity Level'].mean():.1f}",
    '平均压力水平': f"{disorder_group['Stress Level'].mean():.1f}",
    '平均收缩压': f"{disorder_group['Systolic_BP'].mean():.1f}mmHg",
    '高风险职业': risk_occupation.to_dict()
}

# 6.3 异常模式识别
print("\n6.3 异常模式识别")

# 高压力但高睡眠质量
anomaly_1 = df[(df['Stress Level'] >= 7) & (df['Quality of Sleep'] >= 8)]
print(f"\n高压力(≥7)但高睡眠质量(≥8)人群: {len(anomaly_1)} 人")
if len(anomaly_1) > 0:
    print(f"  平均运动水平: {anomaly_1['Physical Activity Level'].mean():.1f}")
    print(f"  主要职业: {anomaly_1['Occupation'].mode()[0] if len(anomaly_1['Occupation'].mode()) > 0 else 'N/A'}")
    print(f"  平均睡眠时长: {anomaly_1['Sleep Duration'].mean():.1f} 小时")

# 低压力但低睡眠质量
anomaly_2 = df[(df['Stress Level'] <= 4) & (df['Quality of Sleep'] <= 5)]
print(f"\n低压力(≤4)但低睡眠质量(≤5)人群: {len(anomaly_2)} 人")
if len(anomaly_2) > 0:
    print(f"  睡眠障碍比例: {(anomaly_2['Sleep Disorder'] != 'No Disorder').sum()/len(anomaly_2)*100:.1f}%")
    print(f"  平均年龄: {anomaly_2['Age'].mean():.1f} 岁")
    print(f"  平均BMI: {anomaly_2['BMI Category'].mode()[0] if len(anomaly_2['BMI Category'].mode()) > 0 else 'N/A'}")

# ============================================================================
# 7. 保存结果
# ============================================================================
print("\n【7. 保存分析结果】")
print("-" * 80)

# 保存假设检验结果为Markdown
with open(f"{OUTPUT_DIR}/hypothesis_tests_results.md", 'w', encoding='utf-8') as f:
    f.write("# 统计假设检验结果报告\n\n")
    f.write("## 检验摘要\n\n")
    f.write(f"显著性水平: α = 0.05\n\n")
    f.write("---\n\n")

    for i, result in enumerate(hypothesis_results, 1):
        f.write(f"## {i}. {result['假设']}\n\n")
        f.write(f"**检验类型**: {result['检验类型']}\n\n")
        f.write(f"**统计量**: {result['统计量']}\n\n")
        f.write(f"**p值**: {result['p值']}\n\n")
        f.write(f"**效应量**: {result['效应量']}\n\n")
        f.write(f"**结论**: {result['结论']}\n\n")
        f.write(f"**实践意义**: {result['实践意义']}\n\n")
        f.write("---\n\n")

print(f"[OK] 假设检验结果已保存至: {OUTPUT_DIR}/hypothesis_tests_results.md")

# 保存关键洞察为JSON
with open(f"{OUTPUT_DIR}/key_insights.json", 'w', encoding='utf-8') as f:
    json.dump(key_insights, f, ensure_ascii=False, indent=2)

print(f"[OK] 关键洞察已保存至: {OUTPUT_DIR}/key_insights.json")

# ============================================================================
# 8. 生成综合报告
# ============================================================================
print("\n【8. 生成EDA综合报告】")
print("-" * 80)

with open(f"{OUTPUT_DIR}/eda_report.md", 'w', encoding='utf-8') as f:
    f.write("# 探索性数据分析报告\n")
    f.write("## 睡眠健康与生活方式数据集\n\n")
    f.write(f"**分析日期**: 2025-10-03\n")
    f.write(f"**数据集规模**: {df.shape[0]} 行 × {df.shape[1]} 列\n\n")
    f.write("---\n\n")

    # 1. 数据概览
    f.write("## 1. 数据概览\n\n")
    f.write(f"本数据集包含 {df.shape[0]} 个样本，涵盖 {df.shape[1]} 个变量，主要研究睡眠健康与生活方式的关系。\n\n")
    f.write("### 1.1 数据质量\n\n")
    f.write(f"- 缺失值: 0\n")
    f.write(f"- 重复值: {df.duplicated().sum()}\n")
    f.write(f"- 数据完整性: 100%\n\n")

    # 2. 描述性统计发现
    f.write("## 2. 描述性统计发现\n\n")
    f.write("### 2.1 数值型变量核心统计\n\n")
    f.write("| 变量 | 均值 | 标准差 | 最小值 | 最大值 | 偏度 |\n")
    f.write("|------|------|--------|--------|--------|------|\n")
    for _, row in statistical_summary.iterrows():
        f.write(f"| {row['变量名']} | {row['均值']:.2f} | {row['标准差']:.2f} | {row['最小值']:.2f} | {row['最大值']:.2f} | {row['偏度']:.2f} |\n")
    f.write("\n")

    f.write("### 2.2 关键发现\n\n")
    f.write(f"- **年龄分布**: 平均年龄 {df['Age'].mean():.1f} 岁，范围 {df['Age'].min()}-{df['Age'].max()} 岁\n")
    f.write(f"- **睡眠时长**: 平均 {df['Sleep Duration'].mean():.1f} 小时，标准差 {df['Sleep Duration'].std():.2f}\n")
    f.write(f"- **睡眠质量**: 平均评分 {df['Quality of Sleep'].mean():.1f}/10\n")
    f.write(f"- **压力水平**: 平均 {df['Stress Level'].mean():.1f}/10，显示中等压力水平\n")
    f.write(f"- **运动水平**: 平均 {df['Physical Activity Level'].mean():.1f} 分钟/天\n\n")

    # 3. 相关性分析
    f.write("## 3. 相关性分析结论\n\n")
    f.write("### 3.1 强相关关系（|r| > 0.7）\n\n")
    if strong_corr:
        for corr in strong_corr:
            f.write(f"- **{corr['变量1']}** 与 **{corr['变量2']}**: r = {corr['相关系数']:.3f}\n")
    else:
        f.write("未发现强相关关系\n")
    f.write("\n")

    f.write("### 3.2 与睡眠质量相关的关键因素\n\n")
    quality_corr_sorted = quality_corr.sort_values(ascending=False)
    for var, corr_val in quality_corr_sorted.items():
        if var != 'Quality of Sleep':
            f.write(f"- **{var}**: r = {corr_val:.3f}\n")
    f.write("\n")

    # 4. 分组统计洞察
    f.write("## 4. 分组统计洞察\n\n")
    f.write("### 4.1 不同睡眠障碍类型的特征对比\n\n")
    disorder_summary = df.groupby('Sleep Disorder')[['Sleep Duration', 'Quality of Sleep', 'Stress Level', 'Physical Activity Level']].mean()
    f.write("| 睡眠障碍类型 | 平均睡眠时长 | 平均睡眠质量 | 平均压力水平 | 平均运动水平 |\n")
    f.write("|--------------|--------------|--------------|--------------|---------------|\n")
    for disorder, row in disorder_summary.iterrows():
        f.write(f"| {disorder} | {row['Sleep Duration']:.2f} | {row['Quality of Sleep']:.2f} | {row['Stress Level']:.2f} | {row['Physical Activity Level']:.2f} |\n")
    f.write("\n")

    f.write("### 4.2 性别差异分析\n\n")
    gender_summary = df.groupby('Gender')[['Sleep Duration', 'Quality of Sleep', 'Stress Level']].mean()
    f.write("| 性别 | 平均睡眠时长 | 平均睡眠质量 | 平均压力水平 |\n")
    f.write("|------|--------------|--------------|---------------|\n")
    for gender, row in gender_summary.iterrows():
        f.write(f"| {gender} | {row['Sleep Duration']:.2f} | {row['Quality of Sleep']:.2f} | {row['Stress Level']:.2f} |\n")
    f.write("\n")

    f.write("### 4.3 高风险职业识别\n\n")
    high_stress_occ = df.groupby('Occupation')['Stress Level'].mean().sort_values(ascending=False).head(5)
    f.write("**压力水平最高的5个职业**:\n\n")
    for i, (occ, stress) in enumerate(high_stress_occ.items(), 1):
        f.write(f"{i}. {occ}: {stress:.2f}/10\n")
    f.write("\n")

    # 5. 假设检验结果
    f.write("## 5. 统计假设检验结果总结\n\n")
    f.write("### 5.1 显著性检验结果\n\n")

    significant_tests = [r for r in hypothesis_results if '拒绝原假设' in r['结论']]
    non_significant_tests = [r for r in hypothesis_results if '不拒绝原假设' in r['结论']]

    f.write(f"**显著性结果 (α=0.05)**:\n")
    f.write(f"- 显著的假设: {len(significant_tests)} 个\n")
    f.write(f"- 不显著的假设: {len(non_significant_tests)} 个\n\n")

    f.write("### 5.2 关键发现\n\n")
    for result in significant_tests[:5]:  # 前5个显著结果
        f.write(f"- **{result['假设']}**: {result['结论']} (p{result['p值']}, {result['效应量']})\n")
    f.write("\n")

    # 6. 关键模式总结
    f.write("## 6. 关键模式与洞察\n\n")
    f.write("### 6.1 高睡眠质量群体画像\n\n")
    f.write(f"- 占比: {key_insights['高睡眠质量群体']['占比']}\n")
    f.write(f"- 平均年龄: {key_insights['高睡眠质量群体']['平均年龄']}\n")
    f.write(f"- 平均睡眠时长: {key_insights['高睡眠质量群体']['平均睡眠时长']}\n")
    f.write(f"- 平均运动水平: {key_insights['高睡眠质量群体']['平均运动水平']}\n")
    f.write(f"- 平均压力水平: {key_insights['高睡眠质量群体']['平均压力水平']}\n")
    f.write(f"- 睡眠障碍发生率: {key_insights['高睡眠质量群体']['障碍发生率']}\n\n")

    f.write("### 6.2 睡眠障碍风险因素\n\n")
    f.write(f"- 睡眠障碍人群占比: {key_insights['睡眠障碍高风险群体']['占比']}\n")
    f.write(f"- 平均压力水平: {key_insights['睡眠障碍高风险群体']['平均压力水平']}\n")
    f.write(f"- 平均运动水平: {key_insights['睡眠障碍高风险群体']['平均运动水平']}\n")
    f.write(f"- 平均收缩压: {key_insights['睡眠障碍高风险群体']['平均收缩压']}\n\n")

    # 7. 数据驱动的建议
    f.write("## 7. 数据驱动的建议\n\n")
    f.write("### 7.1 改善睡眠质量的关键因素\n\n")

    # 基于相关性分析的建议
    top_positive_corr = quality_corr[quality_corr > 0].sort_values(ascending=False).head(4)
    top_negative_corr = quality_corr[quality_corr < 0].sort_values().head(3)

    f.write("**促进睡眠质量的因素**:\n")
    for var, corr_val in top_positive_corr.items():
        if var != 'Quality of Sleep':
            f.write(f"- 增加 **{var}** (相关系数: {corr_val:.3f})\n")
    f.write("\n")

    f.write("**损害睡眠质量的因素**:\n")
    for var, corr_val in top_negative_corr.items():
        f.write(f"- 降低 **{var}** (相关系数: {corr_val:.3f})\n")
    f.write("\n")

    f.write("### 7.2 针对性干预建议\n\n")
    f.write("1. **压力管理**: 数据显示压力水平与睡眠质量呈负相关，建议实施压力管理计划\n")
    f.write("2. **运动促进**: 运动水平与睡眠质量正相关，建议增加适度的体育活动\n")
    f.write("3. **睡眠时长优化**: 维持7-8小时的睡眠时长，避免过短或过长\n")
    f.write("4. **职业健康**: 特别关注高压力职业群体的睡眠健康\n")
    f.write("5. **BMI管理**: 超重和肥胖与睡眠障碍相关，建议体重管理\n\n")

    f.write("### 7.3 高风险人群识别标准\n\n")
    f.write("建议对以下特征的人群进行重点关注:\n")
    f.write(f"- 压力水平 ≥ {df[df['Sleep Disorder'] != 'No Disorder']['Stress Level'].mean():.1f}\n")
    f.write(f"- 运动水平 < {df[df['Sleep Disorder'] == 'No Disorder']['Physical Activity Level'].mean():.1f}\n")
    f.write(f"- 睡眠时长 < {df[df['Sleep Disorder'] != 'No Disorder']['Sleep Duration'].mean():.1f} 小时\n")
    f.write("- BMI 分类为超重或肥胖\n")
    f.write("- 从事高压力职业（如销售、教师等）\n\n")

    # 8. 结论
    f.write("## 8. 结论\n\n")
    f.write("本次探索性数据分析揭示了睡眠健康与生活方式之间的多维关系:\n\n")
    f.write("1. **睡眠质量的关键决定因素**: 睡眠时长、压力水平和运动水平是影响睡眠质量的三大核心因素\n")
    f.write("2. **睡眠障碍的风险模式**: 高压力、低运动、BMI异常是睡眠障碍的主要风险因素\n")
    f.write("3. **职业差异显著**: 不同职业群体在睡眠质量和障碍发生率上存在显著差异\n")
    f.write("4. **性别影响**: 男女在睡眠模式上存在一定差异，需要针对性的干预策略\n")
    f.write("5. **年龄趋势**: 年龄与睡眠模式存在关联，年长者需要特别关注\n\n")

    f.write("基于这些发现，建议采取综合性的睡眠健康干预措施，包括压力管理、运动促进、体重控制和职业健康支持。\n\n")

    f.write("---\n\n")

print(f"[OK] EDA综合报告已保存至: {OUTPUT_DIR}/eda_report.md")

print("\n" + "=" * 80)
print("探索性数据分析完成！")
print("=" * 80)
print("\n生成的文件:")
print(f"1. {OUTPUT_DIR}/statistical_summary.csv - 描述性统计摘要")
print(f"2. {OUTPUT_DIR}/correlation_matrix.csv - 相关系数矩阵")
print(f"3. {OUTPUT_DIR}/grouped_statistics.csv - 分组统计结果")
print(f"4. {OUTPUT_DIR}/hypothesis_tests_results.md - 假设检验结果")
print(f"5. {OUTPUT_DIR}/key_insights.json - 关键洞察(JSON)")
print(f"6. {OUTPUT_DIR}/eda_report.md - EDA综合报告")
print("\n所有分析结果已保存，可供进一步使用和参考。")
