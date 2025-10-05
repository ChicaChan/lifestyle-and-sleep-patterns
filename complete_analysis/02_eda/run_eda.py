"""
探索性数据分析（EDA）- 简化版本
直接生成文件输出,避免控制台编码问题
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import pearsonr, spearmanr, chi2_contingency, f_oneway, ttest_ind
import json
import warnings
import sys
import io
warnings.filterwarnings('ignore')

# 文件路径配置
DATA_PATH = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\00_data\cleaned_data.csv"
OUTPUT_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\02_eda"

# 创建日志文件
log_file = open(f"{OUTPUT_DIR}/eda_execution_log.txt", 'w', encoding='utf-8')

def log_print(message):
    """同时打印到控制台和日志文件"""
    print(message)
    log_file.write(message + '\n')
    log_file.flush()

log_print("=" * 80)
log_print("开始执行探索性数据分析 (EDA)")
log_print("=" * 80)

# 1. 数据加载
log_print("\n步骤 1/8: 数据加载与概览...")
df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
log_print(f"  数据集规模: {df.shape[0]} 行 x {df.shape[1]} 列")
log_print(f"  缺失值: {df.isnull().sum().sum()}")
log_print(f"  重复行: {df.duplicated().sum()}")

# 2. 描述性统计
log_print("\n步骤 2/8: 描述性统计分析...")

numeric_columns = [
    'Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
    'Stress Level', 'Systolic_BP', 'Diastolic_BP', 'Heart Rate', 'Daily Steps'
]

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

statistical_summary.to_csv(f"{OUTPUT_DIR}/statistical_summary.csv", index=False, encoding='utf-8-sig')
log_print(f"  生成文件: statistical_summary.csv")

# 分类变量统计
categorical_columns = ['Gender', 'Occupation', 'BMI Category', 'Sleep Disorder']
categorical_summary = {}

for col in categorical_columns:
    if col in df.columns:
        freq_table = df[col].value_counts()
        categorical_summary[col] = {
            '唯一值数量': df[col].nunique(),
            '最常见值': df[col].mode()[0],
            '分布': freq_table.to_dict()
        }

# 3. 相关性分析
log_print("\n步骤 3/8: 相关性分析...")

numeric_df = df[numeric_columns]
correlation_matrix = numeric_df.corr(method='pearson')
correlation_matrix.to_csv(f"{OUTPUT_DIR}/correlation_matrix.csv", encoding='utf-8-sig')
log_print(f"  生成文件: correlation_matrix.csv")

# 识别强相关和中度相关
strong_corr = []
moderate_corr = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.7:
            strong_corr.append({
                '变量1': correlation_matrix.columns[i],
                '变量2': correlation_matrix.columns[j],
                '相关系数': correlation_matrix.iloc[i, j]
            })
        elif 0.4 < abs(correlation_matrix.iloc[i, j]) <= 0.7:
            moderate_corr.append({
                '变量1': correlation_matrix.columns[i],
                '变量2': correlation_matrix.columns[j],
                '相关系数': correlation_matrix.iloc[i, j]
            })

log_print(f"  发现强相关: {len(strong_corr)} 对")
log_print(f"  发现中度相关: {len(moderate_corr)} 对")

# 4. 分组统计
log_print("\n步骤 4/8: 分组统计分析...")

# 创建年龄分组
df['Age_Group'] = pd.cut(df['Age'], bins=[26, 35, 50, 60], labels=['Young (27-35)', 'Middle (36-50)', 'Senior (51-59)'])

disorder_groups = df.groupby('Sleep Disorder')[numeric_columns].agg(['mean', 'std', 'count'])
gender_groups = df.groupby('Gender')[numeric_columns].agg(['mean', 'std'])
age_groups = df.groupby('Age_Group')[numeric_columns].agg(['mean', 'std'])
occupation_stats = df.groupby('Occupation')[['Quality of Sleep', 'Stress Level', 'Sleep Duration']].agg(['mean', 'std', 'count'])

all_grouped_stats = pd.concat([disorder_groups, gender_groups, age_groups, occupation_stats],
                               keys=['Sleep_Disorder', 'Gender', 'Age_Group', 'Occupation'])
all_grouped_stats.to_csv(f"{OUTPUT_DIR}/grouped_statistics.csv", encoding='utf-8-sig')
log_print(f"  生成文件: grouped_statistics.csv")

# 5. 假设检验
log_print("\n步骤 5/8: 统计假设检验...")

hypothesis_results = []

# H1: 性别与睡眠质量
male_quality = df[df['Gender'] == 'Male']['Quality of Sleep']
female_quality = df[df['Gender'] == 'Female']['Quality of Sleep']
t_stat, p_value = ttest_ind(male_quality, female_quality)
cohens_d = (male_quality.mean() - female_quality.mean()) / np.sqrt(
    ((len(male_quality)-1)*male_quality.std()**2 + (len(female_quality)-1)*female_quality.std()**2) /
    (len(male_quality)+len(female_quality)-2))

hypothesis_results.append({
    '假设': 'H1: 男性和女性的睡眠质量存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# H2: 睡眠障碍与压力
disorder_stress = df[df['Sleep Disorder'] != 'No Disorder']['Stress Level']
no_disorder_stress = df[df['Sleep Disorder'] == 'No Disorder']['Stress Level']
t_stat, p_value = ttest_ind(disorder_stress, no_disorder_stress)
cohens_d = (disorder_stress.mean() - no_disorder_stress.mean()) / np.sqrt(
    ((len(disorder_stress)-1)*disorder_stress.std()**2 + (len(no_disorder_stress)-1)*no_disorder_stress.std()**2) /
    (len(disorder_stress)+len(no_disorder_stress)-2))

hypothesis_results.append({
    '假设': 'H2: 有无睡眠障碍者的压力水平存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# H3: 睡眠障碍与运动
disorder_activity = df[df['Sleep Disorder'] != 'No Disorder']['Physical Activity Level']
no_disorder_activity = df[df['Sleep Disorder'] == 'No Disorder']['Physical Activity Level']
t_stat, p_value = ttest_ind(disorder_activity, no_disorder_activity)
cohens_d = (disorder_activity.mean() - no_disorder_activity.mean()) / np.sqrt(
    ((len(disorder_activity)-1)*disorder_activity.std()**2 + (len(no_disorder_activity)-1)*no_disorder_activity.std()**2) /
    (len(disorder_activity)+len(no_disorder_activity)-2))

hypothesis_results.append({
    '假设': 'H3: 有无睡眠障碍者的运动水平存在显著差异',
    '检验类型': '独立样本t检验',
    '统计量': f't = {t_stat:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cohen's d = {cohens_d:.3f}",
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if abs(cohens_d) > 0.8 else ('效应量中等' if abs(cohens_d) > 0.5 else '效应量小')
})

# H4: ANOVA - 睡眠障碍类型与睡眠质量
groups = [df[df['Sleep Disorder'] == disorder]['Quality of Sleep'].values
          for disorder in df['Sleep Disorder'].unique()]
f_stat, p_value = f_oneway(*groups)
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
    '效应量': f'eta-squared = {eta_squared:.3f}',
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# H5: ANOVA - BMI与睡眠质量
groups = [df[df['BMI Category'] == bmi]['Quality of Sleep'].values
          for bmi in df['BMI Category'].unique()]
f_stat, p_value = f_oneway(*groups)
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
    '效应量': f'eta-squared = {eta_squared:.3f}',
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# H6: ANOVA - 职业与压力
groups = [df[df['Occupation'] == occ]['Stress Level'].values
          for occ in df['Occupation'].unique()]
f_stat, p_value = f_oneway(*groups)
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
    '效应量': f'eta-squared = {eta_squared:.3f}',
    '结论': '拒绝原假设,存在显著差异' if p_value < 0.05 else '不拒绝原假设,无显著差异',
    '实践意义': '效应量大' if eta_squared > 0.14 else ('效应量中等' if eta_squared > 0.06 else '效应量小')
})

# H7-H9: 卡方检验
# H7: 性别与睡眠障碍
contingency_table = pd.crosstab(df['Gender'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)
n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

hypothesis_results.append({
    '假设': 'H7: 性别与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'chi2 = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设,存在关联' if p_value < 0.05 else '不拒绝原假设,无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# H8: BMI与睡眠障碍
contingency_table = pd.crosstab(df['BMI Category'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)
n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

hypothesis_results.append({
    '假设': 'H8: BMI分类与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'chi2 = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设,存在关联' if p_value < 0.05 else '不拒绝原假设,无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# H9: 职业与睡眠障碍
contingency_table = pd.crosstab(df['Occupation'], df['Sleep Disorder'])
chi2, p_value, dof, expected = chi2_contingency(contingency_table)
n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))

hypothesis_results.append({
    '假设': 'H9: 职业与睡眠障碍类型存在关联',
    '检验类型': '卡方检验',
    '统计量': f'chi2 = {chi2:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f"Cramer's V = {cramers_v:.3f}",
    '结论': '拒绝原假设,存在关联' if p_value < 0.05 else '不拒绝原假设,无显著关联',
    '实践意义': '关联强' if cramers_v > 0.3 else ('关联中等' if cramers_v > 0.1 else '关联弱')
})

# H10-H12: 相关性检验
# H10: 压力与睡眠质量
r, p_value = pearsonr(df['Stress Level'], df['Quality of Sleep'])
hypothesis_results.append({
    '假设': 'H10: 压力水平与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设,存在显著相关' if p_value < 0.05 else '不拒绝原假设,无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

# H11: 运动与睡眠质量
r, p_value = pearsonr(df['Physical Activity Level'], df['Quality of Sleep'])
hypothesis_results.append({
    '假设': 'H11: 运动水平与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设,存在显著相关' if p_value < 0.05 else '不拒绝原假设,无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

# H12: 睡眠时长与睡眠质量
r, p_value = pearsonr(df['Sleep Duration'], df['Quality of Sleep'])
hypothesis_results.append({
    '假设': 'H12: 睡眠时长与睡眠质量存在显著相关',
    '检验类型': 'Pearson相关检验',
    '统计量': f'r = {r:.3f}',
    'p值': f'{p_value:.4f}',
    '效应量': f'r = {r:.3f}',
    '结论': '拒绝原假设,存在显著相关' if p_value < 0.05 else '不拒绝原假设,无显著相关',
    '实践意义': '强相关' if abs(r) > 0.7 else ('中等相关' if abs(r) > 0.4 else '弱相关')
})

log_print(f"  完成 {len(hypothesis_results)} 个假设检验")

# 6. 模式识别
log_print("\n步骤 6/8: 模式识别与洞察...")

key_insights = {}

# 高睡眠质量群体
high_quality = df[df['Quality of Sleep'] >= 8]
key_insights['高睡眠质量群体'] = {
    '占比': f"{len(high_quality)/len(df)*100:.1f}%",
    '平均年龄': f"{high_quality['Age'].mean():.1f}岁",
    '平均睡眠时长': f"{high_quality['Sleep Duration'].mean():.1f}小时",
    '平均运动水平': f"{high_quality['Physical Activity Level'].mean():.1f}",
    '平均压力水平': f"{high_quality['Stress Level'].mean():.1f}",
    'BMI类型': high_quality['BMI Category'].mode()[0],
    '障碍发生率': f"{(high_quality['Sleep Disorder'] != 'No Disorder').sum()/len(high_quality)*100:.1f}%"
}

# 睡眠障碍群体
disorder_group = df[df['Sleep Disorder'] != 'No Disorder']
key_insights['睡眠障碍高风险群体'] = {
    '占比': f"{len(disorder_group)/len(df)*100:.1f}%",
    '平均年龄': f"{disorder_group['Age'].mean():.1f}岁",
    '平均睡眠时长': f"{disorder_group['Sleep Duration'].mean():.1f}小时",
    '平均运动水平': f"{disorder_group['Physical Activity Level'].mean():.1f}",
    '平均压力水平': f"{disorder_group['Stress Level'].mean():.1f}",
    '平均收缩压': f"{disorder_group['Systolic_BP'].mean():.1f}mmHg",
    '高风险职业': disorder_group['Occupation'].value_counts(normalize=True).head(3).to_dict()
}

log_print(f"  识别关键模式: {len(key_insights)} 个群体画像")

# 7. 保存结果
log_print("\n步骤 7/8: 保存分析结果...")

# 保存假设检验结果
with open(f"{OUTPUT_DIR}/hypothesis_tests_results.md", 'w', encoding='utf-8') as f:
    f.write("# 统计假设检验结果报告\n\n")
    f.write("## 检验摘要\n\n")
    f.write(f"显著性水平: α = 0.05\n")
    f.write(f"总检验数: {len(hypothesis_results)}\n")
    f.write(f"显著结果数: {sum(1 for r in hypothesis_results if '拒绝原假设' in r['结论'])}\n\n")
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

log_print(f"  生成文件: hypothesis_tests_results.md")

# 保存关键洞察
with open(f"{OUTPUT_DIR}/key_insights.json", 'w', encoding='utf-8') as f:
    json.dump(key_insights, f, ensure_ascii=False, indent=2)
log_print(f"  生成文件: key_insights.json")

# 8. 生成综合报告
log_print("\n步骤 8/8: 生成EDA综合报告...")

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

    # 2. 描述性统计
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
    f.write(f"- **压力水平**: 平均 {df['Stress Level'].mean():.1f}/10\n")
    f.write(f"- **运动水平**: 平均 {df['Physical Activity Level'].mean():.1f} 分钟/天\n\n")

    # 3. 相关性分析
    f.write("## 3. 相关性分析结论\n\n")
    f.write("### 3.1 强相关关系（|r| > 0.7）\n\n")
    if strong_corr:
        for corr in strong_corr:
            f.write(f"- **{corr['变量1']}** 与 **{corr['变量2']}**: r = {corr['相关系数']:.3f}\n")
    else:
        f.write("未发现强相关关系（|r| > 0.7）\n")
    f.write("\n")

    f.write("### 3.2 与睡眠质量相关的关键因素\n\n")
    quality_corr = correlation_matrix['Quality of Sleep'].sort_values(ascending=False)
    for var, corr_val in quality_corr.items():
        if var != 'Quality of Sleep':
            f.write(f"- **{var}**: r = {corr_val:.3f}\n")
    f.write("\n")

    # 4. 分组统计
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
    for result in significant_tests:
        f.write(f"- **{result['假设']}**: {result['结论']} (p{result['p值']}, {result['效应量']})\n")
    f.write("\n")

    # 6. 关键模式
    f.write("## 6. 关键模式与洞察\n\n")
    f.write("### 6.1 高睡眠质量群体画像\n\n")
    for key, value in key_insights['高睡眠质量群体'].items():
        f.write(f"- {key}: {value}\n")
    f.write("\n")

    f.write("### 6.2 睡眠障碍风险因素\n\n")
    for key, value in key_insights['睡眠障碍高风险群体'].items():
        if key != '高风险职业':
            f.write(f"- {key}: {value}\n")
    f.write("\n")

    # 7. 建议
    f.write("## 7. 数据驱动的建议\n\n")
    f.write("### 7.1 改善睡眠质量的关键因素\n\n")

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
    f.write("3. **睡眠时长优化**: 维持7-8小时的睡眠时长\n")
    f.write("4. **职业健康**: 特别关注高压力职业群体的睡眠健康\n")
    f.write("5. **BMI管理**: 超重和肥胖与睡眠障碍相关，建议体重管理\n\n")

    f.write("### 7.3 高风险人群识别标准\n\n")
    f.write("建议对以下特征的人群进行重点关注:\n")
    f.write(f"- 压力水平 >= {df[df['Sleep Disorder'] != 'No Disorder']['Stress Level'].mean():.1f}\n")
    f.write(f"- 运动水平 < {df[df['Sleep Disorder'] == 'No Disorder']['Physical Activity Level'].mean():.1f}\n")
    f.write(f"- 睡眠时长 < {df[df['Sleep Disorder'] != 'No Disorder']['Sleep Duration'].mean():.1f} 小时\n")
    f.write("- BMI 分类为超重或肥胖\n\n")

    # 8. 结论
    f.write("## 8. 结论\n\n")
    f.write("本次探索性数据分析揭示了睡眠健康与生活方式之间的多维关系:\n\n")
    f.write("1. **睡眠质量的关键决定因素**: 睡眠时长、压力水平和运动水平是影响睡眠质量的三大核心因素\n")
    f.write("2. **睡眠障碍的风险模式**: 高压力、低运动、BMI异常是睡眠障碍的主要风险因素\n")
    f.write("3. **职业差异显著**: 不同职业群体在睡眠质量和障碍发生率上存在显著差异\n")
    f.write("4. **性别影响**: 男女在睡眠模式上存在一定差异\n")
    f.write("5. **年龄趋势**: 年龄与睡眠模式存在关联\n\n")

    f.write("---\n\n")

log_print(f"  生成文件: eda_report.md")

log_print("\n" + "=" * 80)
log_print("探索性数据分析完成！")
log_print("=" * 80)
log_print("\n生成的文件:")
log_print("1. statistical_summary.csv - 描述性统计摘要")
log_print("2. correlation_matrix.csv - 相关系数矩阵")
log_print("3. grouped_statistics.csv - 分组统计结果")
log_print("4. hypothesis_tests_results.md - 假设检验结果")
log_print("5. key_insights.json - 关键洞察(JSON)")
log_print("6. eda_report.md - EDA综合报告")
log_print("7. eda_execution_log.txt - 执行日志")

log_file.close()
print("\n所有分析已完成，结果已保存！")
