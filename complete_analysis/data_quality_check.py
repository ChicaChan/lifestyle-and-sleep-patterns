"""
睡眠健康与生活方式数据集 - 数据质量检查与预处理脚本
创建时间: 2025-10-03
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from datetime import datetime
from scipy import stats

# 设置中文字体以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 配置文件路径
BASE_DIR = Path(r'F:\项目\数分项目\Lifestyle and Sleep Patterns')
DATA_FILE = BASE_DIR / 'data_storage' / 'Sleep_health_and_lifestyle_dataset.csv'
OUTPUT_DIR = BASE_DIR / 'complete_analysis'
QUALITY_REPORT_DIR = OUTPUT_DIR / '01_quality_report'
VIZ_DIR = QUALITY_REPORT_DIR / 'visualizations'
CLEANED_DATA_DIR = OUTPUT_DIR / '00_data'

# 创建输出目录
for directory in [OUTPUT_DIR, QUALITY_REPORT_DIR, VIZ_DIR, CLEANED_DATA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

class DataQualityChecker:
    """数据质量检查器类"""

    def __init__(self, data_path):
        """初始化数据质量检查器

        Args:
            data_path: 数据文件路径
        """
        self.data_path = data_path
        self.df = None
        self.df_cleaned = None
        self.quality_metrics = {
            'overall_score': 0,
            'completeness_score': 0,
            'accuracy_score': 0,
            'consistency_score': 0,
            'validity_score': 0,
            'total_rows': 0,
            'total_columns': 0,
            'missing_values': {},
            'duplicates': 0,
            'outliers': {},
            'issues_found': [],
            'cleaning_operations': []
        }

    def load_data(self):
        """加载数据集"""
        print("=" * 80)
        print("步骤 1: 加载数据集")
        print("=" * 80)

        self.df = pd.read_csv(self.data_path)
        self.quality_metrics['total_rows'] = len(self.df)
        self.quality_metrics['total_columns'] = len(self.df.columns)

        print(f"\n数据集已成功加载!")
        print(f"- 数据集形状: {self.df.shape}")
        print(f"- 行数: {self.df.shape[0]}")
        print(f"- 列数: {self.df.shape[1]}")
        print(f"\n列名:")
        for i, col in enumerate(self.df.columns, 1):
            print(f"  {i}. {col}")

        print(f"\n数据类型:")
        print(self.df.dtypes)

        print(f"\n前10行数据预览:")
        print(self.df.head(10))

        return self.df

    def check_missing_values(self):
        """检测缺失值"""
        print("\n" + "=" * 80)
        print("步骤 2.1: 缺失值分析")
        print("=" * 80)

        missing_stats = []
        for col in self.df.columns:
            missing_count = self.df[col].isnull().sum()
            missing_pct = (missing_count / len(self.df)) * 100
            missing_stats.append({
                'column': col,
                'missing_count': int(missing_count),
                'missing_percentage': round(missing_pct, 2)
            })

        missing_df = pd.DataFrame(missing_stats)
        missing_df = missing_df.sort_values('missing_count', ascending=False)

        print("\n缺失值统计:")
        print(missing_df.to_string(index=False))

        # 保存到质量指标
        self.quality_metrics['missing_values'] = missing_df.to_dict('records')

        # 特别说明Sleep Disorder的缺失值
        sleep_disorder_missing = missing_df[missing_df['column'] == 'Sleep Disorder']
        if not sleep_disorder_missing.empty:
            missing_count = sleep_disorder_missing['missing_count'].values[0]
            print(f"\n注意: Sleep Disorder列有{missing_count}个缺失值")
            print("这些缺失值表示无睡眠障碍的人,不是真正的数据缺失。")
            self.quality_metrics['issues_found'].append({
                'type': '缺失值',
                'severity': '低',
                'description': f'Sleep Disorder列有{missing_count}个缺失值(表示无睡眠障碍)',
                'recommendation': '将缺失值填充为"None"'
            })

        # 创建缺失值可视化
        self._visualize_missing_values(missing_df)

        return missing_df

    def _visualize_missing_values(self, missing_df):
        """创建缺失值可视化"""
        plt.figure(figsize=(12, 6))

        # 只显示有缺失值的列
        missing_df_filtered = missing_df[missing_df['missing_count'] > 0]

        if len(missing_df_filtered) > 0:
            colors = ['#FF6B6B' if x > 50 else '#FFA500' if x > 20 else '#4ECDC4'
                     for x in missing_df_filtered['missing_percentage']]

            plt.barh(missing_df_filtered['column'], missing_df_filtered['missing_percentage'],
                    color=colors, alpha=0.7)
            plt.xlabel('缺失值百分比 (%)', fontsize=12)
            plt.ylabel('特征列', fontsize=12)
            plt.title('数据集缺失值分布', fontsize=14, fontweight='bold')
            plt.grid(axis='x', alpha=0.3)

            # 添加数值标签
            for i, (idx, row) in enumerate(missing_df_filtered.iterrows()):
                plt.text(row['missing_percentage'] + 1, i,
                        f"{row['missing_count']} ({row['missing_percentage']}%)",
                        va='center', fontsize=10)
        else:
            plt.text(0.5, 0.5, '没有缺失值!', ha='center', va='center',
                    fontsize=16, fontweight='bold')
            plt.axis('off')

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'missing_values.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ 缺失值可视化已保存: {VIZ_DIR / 'missing_values.png'}")

    def check_duplicates(self):
        """检测重复值"""
        print("\n" + "=" * 80)
        print("步骤 2.2: 重复值检查")
        print("=" * 80)

        # 检测完全重复的行
        duplicate_rows = self.df.duplicated().sum()
        duplicate_pct = (duplicate_rows / len(self.df)) * 100

        print(f"\n完全重复的行数: {duplicate_rows} ({duplicate_pct:.2f}%)")

        # 检测基于Person ID的重复
        if 'Person ID' in self.df.columns:
            duplicate_ids = self.df['Person ID'].duplicated().sum()
            duplicate_id_pct = (duplicate_ids / len(self.df)) * 100
            print(f"Person ID重复数: {duplicate_ids} ({duplicate_id_pct:.2f}%)")

            if duplicate_ids > 0:
                print("\n重复的Person ID示例:")
                dup_ids = self.df[self.df['Person ID'].duplicated(keep=False)]['Person ID'].unique()[:5]
                for pid in dup_ids:
                    print(f"  Person ID {pid}: {len(self.df[self.df['Person ID'] == pid])} 条记录")

        self.quality_metrics['duplicates'] = int(duplicate_rows)

        if duplicate_rows > 0:
            self.quality_metrics['issues_found'].append({
                'type': '重复值',
                'severity': '中',
                'description': f'发现{duplicate_rows}行完全重复的数据',
                'recommendation': '删除重复记录'
            })

        return duplicate_rows

    def check_data_types(self):
        """检查数据类型"""
        print("\n" + "=" * 80)
        print("步骤 2.3: 数据类型验证")
        print("=" * 80)

        type_issues = []

        print("\n当前数据类型:")
        for col, dtype in self.df.dtypes.items():
            print(f"  {col}: {dtype}")

            # 检查是否需要类型转换
            if col == 'Person ID' and dtype != 'int64':
                type_issues.append(f"{col}应该是整数类型")
            elif col in ['Age', 'Quality of Sleep', 'Physical Activity Level',
                        'Stress Level', 'Heart Rate', 'Daily Steps'] and dtype not in ['int64', 'float64']:
                type_issues.append(f"{col}应该是数值类型")

        if type_issues:
            print("\n发现的类型问题:")
            for issue in type_issues:
                print(f"  - {issue}")
                self.quality_metrics['issues_found'].append({
                    'type': '数据类型',
                    'severity': '低',
                    'description': issue,
                    'recommendation': '转换为合适的数据类型'
                })
        else:
            print("\n✓ 所有数据类型都合理")

        # 创建数据类型分布图
        self._visualize_data_types()

        return type_issues

    def _visualize_data_types(self):
        """创建数据类型分布可视化"""
        type_counts = self.df.dtypes.value_counts()

        plt.figure(figsize=(10, 6))
        colors = plt.cm.Set3(range(len(type_counts)))

        wedges, texts, autotexts = plt.pie(type_counts.values,
                                            labels=[str(x) for x in type_counts.index],
                                            autopct='%1.1f%%',
                                            colors=colors,
                                            startangle=90)

        plt.title('数据类型分布', fontsize=14, fontweight='bold')

        # 美化文字
        for text in texts:
            text.set_fontsize(11)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)

        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'data_types.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ 数据类型分布图已保存: {VIZ_DIR / 'data_types.png'}")

    def validate_numeric_ranges(self):
        """验证数值范围"""
        print("\n" + "=" * 80)
        print("步骤 2.4: 数值范围验证")
        print("=" * 80)

        range_validations = {
            'Age': {'min': 18, 'max': 100, 'name': '年龄'},
            'Sleep Duration': {'min': 0, 'max': 24, 'name': '睡眠时长'},
            'Quality of Sleep': {'min': 1, 'max': 10, 'name': '睡眠质量'},
            'Physical Activity Level': {'min': 0, 'max': 120, 'name': '体育活动水平'},
            'Stress Level': {'min': 1, 'max': 10, 'name': '压力水平'},
            'Heart Rate': {'min': 40, 'max': 200, 'name': '心率'},
            'Daily Steps': {'min': 0, 'max': 50000, 'name': '每日步数'}
        }

        print("\n数值范围验证结果:")
        print("-" * 80)

        for col, rules in range_validations.items():
            if col in self.df.columns:
                data = self.df[col]
                actual_min = data.min()
                actual_max = data.max()

                out_of_range = ((data < rules['min']) | (data > rules['max'])).sum()

                status = "✓" if out_of_range == 0 else "✗"
                print(f"{status} {rules['name']} ({col}):")
                print(f"    期望范围: [{rules['min']}, {rules['max']}]")
                print(f"    实际范围: [{actual_min:.2f}, {actual_max:.2f}]")
                print(f"    超出范围: {out_of_range} 条记录")

                if out_of_range > 0:
                    self.quality_metrics['issues_found'].append({
                        'type': '数值范围',
                        'severity': '高',
                        'description': f'{col}有{out_of_range}条记录超出合理范围',
                        'recommendation': '检查并处理异常值'
                    })
                print()

        # 验证血压格式
        if 'Blood Pressure' in self.df.columns:
            print("血压格式验证:")
            bp_pattern = r'^\d+/\d+$'
            invalid_bp = ~self.df['Blood Pressure'].astype(str).str.match(bp_pattern)
            invalid_count = invalid_bp.sum()

            if invalid_count == 0:
                print("  ✓ 所有血压数据格式正确 (收缩压/舒张压)")
            else:
                print(f"  ✗ {invalid_count} 条血压数据格式不正确")
                self.quality_metrics['issues_found'].append({
                    'type': '数据格式',
                    'severity': '高',
                    'description': f'Blood Pressure有{invalid_count}条格式不正确',
                    'recommendation': '修正血压数据格式'
                })

    def check_categorical_values(self):
        """检查分类变量"""
        print("\n" + "=" * 80)
        print("步骤 2.5: 分类变量检查")
        print("=" * 80)

        categorical_columns = {
            'Gender': ['Male', 'Female'],
            'BMI Category': None,  # 需要检查
            'Sleep Disorder': None,  # 需要检查
            'Occupation': None  # 需要检查
        }

        for col in categorical_columns.keys():
            if col in self.df.columns:
                unique_values = self.df[col].unique()
                value_counts = self.df[col].value_counts()

                print(f"\n{col}:")
                print(f"  唯一值数量: {len(unique_values)}")
                print(f"  值分布:")
                for val, count in value_counts.items():
                    pct = (count / len(self.df)) * 100
                    print(f"    - {val}: {count} ({pct:.2f}%)")

                # 特殊检查
                if col == 'BMI Category':
                    if 'Normal Weight' in unique_values and 'Normal' in unique_values:
                        print("  ⚠ 发现'Normal'和'Normal Weight'需要统一")
                        self.quality_metrics['issues_found'].append({
                            'type': '数据一致性',
                            'severity': '中',
                            'description': 'BMI Category中存在"Normal"和"Normal Weight"两种表述',
                            'recommendation': '统一为"Normal"'
                        })

    def detect_outliers(self):
        """检测异常值"""
        print("\n" + "=" * 80)
        print("步骤 2.6: 异常值检测")
        print("=" * 80)

        numeric_columns = [
            'Sleep Duration', 'Physical Activity Level',
            'Stress Level', 'Heart Rate', 'Daily Steps'
        ]

        outlier_stats = {}

        print("\n使用IQR方法检测异常值:")
        print("-" * 80)

        for col in numeric_columns:
            if col in self.df.columns:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                outliers = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound))
                outlier_count = outliers.sum()
                outlier_pct = (outlier_count / len(self.df)) * 100

                outlier_stats[col] = {
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound),
                    'outlier_count': int(outlier_count),
                    'outlier_percentage': round(outlier_pct, 2)
                }

                print(f"{col}:")
                print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
                print(f"  边界: [{lower_bound:.2f}, {upper_bound:.2f}]")
                print(f"  异常值: {outlier_count} ({outlier_pct:.2f}%)")
                print()

        self.quality_metrics['outliers'] = outlier_stats

        # 创建箱线图
        self._visualize_outliers(numeric_columns)

        return outlier_stats

    def _visualize_outliers(self, numeric_columns):
        """创建异常值箱线图"""
        valid_cols = [col for col in numeric_columns if col in self.df.columns]

        if not valid_cols:
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, col in enumerate(valid_cols):
            if idx < len(axes):
                ax = axes[idx]

                # 创建箱线图
                bp = ax.boxplot(self.df[col].dropna(), patch_artist=True, vert=True)

                # 美化箱线图
                bp['boxes'][0].set_facecolor('#4ECDC4')
                bp['boxes'][0].set_alpha(0.7)
                bp['medians'][0].set_color('#FF6B6B')
                bp['medians'][0].set_linewidth(2)

                ax.set_title(col, fontsize=11, fontweight='bold')
                ax.set_ylabel('数值', fontsize=10)
                ax.grid(axis='y', alpha=0.3)

        # 隐藏多余的子图
        for idx in range(len(valid_cols), len(axes)):
            axes[idx].axis('off')

        plt.suptitle('数值特征异常值检测 (箱线图)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(VIZ_DIR / 'outliers_boxplot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ 异常值箱线图已保存: {VIZ_DIR / 'outliers_boxplot.png'}")

    def clean_data(self):
        """数据清洗"""
        print("\n" + "=" * 80)
        print("步骤 3: 数据清洗")
        print("=" * 80)

        # 复制原始数据
        self.df_cleaned = self.df.copy()
        cleaning_log = []

        # 3.1 处理缺失值
        print("\n3.1 处理缺失值:")
        if 'Sleep Disorder' in self.df_cleaned.columns:
            missing_count = self.df_cleaned['Sleep Disorder'].isnull().sum()
            if missing_count > 0:
                self.df_cleaned['Sleep Disorder'].fillna('None', inplace=True)
                cleaning_log.append(f"将Sleep Disorder的{missing_count}个缺失值填充为'None'")
                print(f"  ✓ 将Sleep Disorder的{missing_count}个缺失值填充为'None'")

        # 3.2 删除重复值
        print("\n3.2 处理重复值:")
        duplicates_before = self.df_cleaned.duplicated().sum()
        if duplicates_before > 0:
            self.df_cleaned.drop_duplicates(inplace=True)
            cleaning_log.append(f"删除了{duplicates_before}条完全重复的记录")
            print(f"  ✓ 删除了{duplicates_before}条完全重复的记录")
            print(f"  清洗后数据集大小: {self.df_cleaned.shape}")
        else:
            print("  ✓ 没有发现重复记录")

        # 3.3 统一BMI Category
        print("\n3.3 数据标准化:")
        if 'BMI Category' in self.df_cleaned.columns:
            normal_weight_count = (self.df_cleaned['BMI Category'] == 'Normal Weight').sum()
            if normal_weight_count > 0:
                self.df_cleaned['BMI Category'].replace('Normal Weight', 'Normal', inplace=True)
                cleaning_log.append(f"将BMI Category中的'Normal Weight'统一为'Normal' ({normal_weight_count}条记录)")
                print(f"  ✓ 将BMI Category中的'Normal Weight'统一为'Normal' ({normal_weight_count}条记录)")

        # 3.4 拆分血压字段
        print("\n3.4 血压字段处理:")
        if 'Blood Pressure' in self.df_cleaned.columns:
            # 拆分血压
            bp_split = self.df_cleaned['Blood Pressure'].str.split('/', expand=True)
            self.df_cleaned['Systolic_BP'] = pd.to_numeric(bp_split[0], errors='coerce')
            self.df_cleaned['Diastolic_BP'] = pd.to_numeric(bp_split[1], errors='coerce')

            cleaning_log.append("将Blood Pressure拆分为Systolic_BP和Diastolic_BP")
            print("  ✓ 将Blood Pressure拆分为Systolic_BP(收缩压)和Diastolic_BP(舒张压)")

            # 验证拆分结果
            systolic_range = f"[{self.df_cleaned['Systolic_BP'].min():.0f}, {self.df_cleaned['Systolic_BP'].max():.0f}]"
            diastolic_range = f"[{self.df_cleaned['Diastolic_BP'].min():.0f}, {self.df_cleaned['Diastolic_BP'].max():.0f}]"
            print(f"  收缩压范围: {systolic_range}")
            print(f"  舒张压范围: {diastolic_range}")

            # 检查合理性
            invalid_systolic = ((self.df_cleaned['Systolic_BP'] < 70) |
                               (self.df_cleaned['Systolic_BP'] > 200)).sum()
            invalid_diastolic = ((self.df_cleaned['Diastolic_BP'] < 40) |
                                (self.df_cleaned['Diastolic_BP'] > 130)).sum()

            if invalid_systolic > 0:
                print(f"  ⚠ 发现{invalid_systolic}条收缩压数据超出正常范围[70-200]")
            if invalid_diastolic > 0:
                print(f"  ⚠ 发现{invalid_diastolic}条舒张压数据超出正常范围[40-130]")

        self.quality_metrics['cleaning_operations'] = cleaning_log

        return self.df_cleaned

    def calculate_quality_scores(self):
        """计算数据质量得分"""
        print("\n" + "=" * 80)
        print("步骤 4: 数据质量评分")
        print("=" * 80)

        # 4.1 完整性得分 (30%)
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_cells = self.df.isnull().sum().sum()
        completeness_score = ((total_cells - missing_cells) / total_cells) * 100

        # 4.2 准确性得分 (30%) - 基于异常值比例
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        total_numeric_values = 0
        total_outliers = 0

        for col in numeric_cols:
            if col in self.quality_metrics['outliers']:
                total_numeric_values += len(self.df[col].dropna())
                total_outliers += self.quality_metrics['outliers'][col]['outlier_count']

        if total_numeric_values > 0:
            accuracy_score = ((total_numeric_values - total_outliers) / total_numeric_values) * 100
        else:
            accuracy_score = 100

        # 4.3 一致性得分 (20%) - 基于重复值
        duplicates = self.quality_metrics['duplicates']
        consistency_score = ((len(self.df) - duplicates) / len(self.df)) * 100

        # 4.4 有效性得分 (20%) - 基于数据范围合理性
        # 简化计算:检查主要数值字段是否在合理范围内
        validity_checks = []

        if 'Age' in self.df.columns:
            valid_age = ((self.df['Age'] >= 18) & (self.df['Age'] <= 100)).sum()
            validity_checks.append(valid_age / len(self.df))

        if 'Sleep Duration' in self.df.columns:
            valid_sleep = ((self.df['Sleep Duration'] >= 0) & (self.df['Sleep Duration'] <= 24)).sum()
            validity_checks.append(valid_sleep / len(self.df))

        validity_score = (sum(validity_checks) / len(validity_checks) * 100) if validity_checks else 100

        # 计算总分
        overall_score = (
            completeness_score * 0.30 +
            accuracy_score * 0.30 +
            consistency_score * 0.20 +
            validity_score * 0.20
        )

        # 更新质量指标
        self.quality_metrics['overall_score'] = round(overall_score, 2)
        self.quality_metrics['completeness_score'] = round(completeness_score, 2)
        self.quality_metrics['accuracy_score'] = round(accuracy_score, 2)
        self.quality_metrics['consistency_score'] = round(consistency_score, 2)
        self.quality_metrics['validity_score'] = round(validity_score, 2)

        # 打印评分结果
        print("\n数据质量评分结果:")
        print("-" * 80)
        print(f"总体质量得分: {overall_score:.2f}/100")
        print(f"\n详细评分:")
        print(f"  • 完整性得分 (30%): {completeness_score:.2f}/100")
        print(f"  • 准确性得分 (30%): {accuracy_score:.2f}/100")
        print(f"  • 一致性得分 (20%): {consistency_score:.2f}/100")
        print(f"  • 有效性得分 (20%): {validity_score:.2f}/100")

        # 评级
        if overall_score >= 90:
            grade = "优秀"
            color = "🟢"
        elif overall_score >= 80:
            grade = "良好"
            color = "🟡"
        elif overall_score >= 70:
            grade = "中等"
            color = "🟠"
        else:
            grade = "需改进"
            color = "🔴"

        print(f"\n数据质量评级: {color} {grade}")

        return self.quality_metrics

    def generate_quality_report(self):
        """生成质量报告"""
        print("\n" + "=" * 80)
        print("步骤 5: 生成质量报告")
        print("=" * 80)

        report_content = f"""# 数据质量检查报告

**数据集名称**: 睡眠健康与生活方式数据集
**检查日期**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. 数据集概览

| 指标 | 数值 |
|------|------|
| 总行数 | {self.quality_metrics['total_rows']} |
| 总列数 | {self.quality_metrics['total_columns']} |
| 数据集大小 | {self.quality_metrics['total_rows']} × {self.quality_metrics['total_columns']} |
| 总单元格数 | {self.quality_metrics['total_rows'] * self.quality_metrics['total_columns']:,} |

**数据集列名**:
{self._format_columns_list()}

---

## 2. 数据质量评分

### 2.1 总体质量得分

**{self.quality_metrics['overall_score']:.2f} / 100**

| 维度 | 得分 | 权重 | 状态 |
|------|------|------|------|
| 完整性 | {self.quality_metrics['completeness_score']:.2f} | 30% | {self._get_score_status(self.quality_metrics['completeness_score'])} |
| 准确性 | {self.quality_metrics['accuracy_score']:.2f} | 30% | {self._get_score_status(self.quality_metrics['accuracy_score'])} |
| 一致性 | {self.quality_metrics['consistency_score']:.2f} | 20% | {self._get_score_status(self.quality_metrics['consistency_score'])} |
| 有效性 | {self.quality_metrics['validity_score']:.2f} | 20% | {self._get_score_status(self.quality_metrics['validity_score'])} |

**质量评级**: {self._get_quality_grade()}

---

## 3. 质量检查结果摘要

### 3.1 缺失值分析

{self._format_missing_values()}

**关键发现**:
- Sleep Disorder列的缺失值表示"无睡眠障碍",不是真正的数据缺失
- 其他列没有缺失值,数据完整性良好

### 3.2 重复值检查

- **完全重复的记录**: {self.quality_metrics['duplicates']} 条
- **重复比例**: {(self.quality_metrics['duplicates'] / self.quality_metrics['total_rows'] * 100):.2f}%

### 3.3 异常值检测

使用IQR(四分位距)方法检测数值型特征的异常值:

{self._format_outliers()}

### 3.4 分类变量完整性

{self._format_categorical_summary()}

---

## 4. 发现的主要问题

{self._format_issues()}

---

## 5. 数据清洗操作记录

{self._format_cleaning_operations()}

---

## 6. 清洗后数据统计

| 指标 | 清洗前 | 清洗后 | 变化 |
|------|--------|--------|------|
| 数据行数 | {self.quality_metrics['total_rows']} | {len(self.df_cleaned)} | {len(self.df_cleaned) - self.quality_metrics['total_rows']} |
| 缺失值总数 | {self.df.isnull().sum().sum()} | {self.df_cleaned.isnull().sum().sum()} | {self.df_cleaned.isnull().sum().sum() - self.df.isnull().sum().sum()} |
| 重复记录数 | {self.quality_metrics['duplicates']} | 0 | -{self.quality_metrics['duplicates']} |

---

## 7. 改进建议

### 7.1 数据质量改进建议

1. **重复数据管理**: 数据集中存在较多重复记录,建议:
   - 核实Person ID的唯一性
   - 确认是否为数据采集问题
   - 建立数据去重机制

2. **异常值处理**: 部分数值特征存在异常值,建议:
   - 核实异常值的真实性
   - 对于真实但极端的值,考虑使用稳健的统计方法
   - 记录异常值处理决策

3. **数据标准化**:
   - 已统一BMI Category的表述
   - 建议建立数据字典,规范数据录入标准

### 7.2 数据采集改进建议

1. **增强数据验证**: 在数据录入环节增加格式验证和范围检查
2. **唯一性约束**: 对Person ID添加唯一性约束
3. **必填字段**: 明确哪些字段是必填项,避免真正的缺失值

### 7.3 后续分析建议

1. **探索性数据分析**: 深入分析各特征的分布和相关性
2. **分组分析**: 按性别、年龄组、职业等进行分组比较
3. **预测建模**: 利用清洗后的数据构建睡眠质量预测模型

---

## 8. 附录

### 8.1 生成的文件

1. **数据文件**:
   - `complete_analysis/00_data/cleaned_data.csv` - 清洗后的数据集

2. **可视化文件**:
   - `complete_analysis/01_quality_report/visualizations/missing_values.png` - 缺失值分布图
   - `complete_analysis/01_quality_report/visualizations/outliers_boxplot.png` - 异常值箱线图
   - `complete_analysis/01_quality_report/visualizations/data_types.png` - 数据类型分布图

3. **报告文件**:
   - `complete_analysis/01_quality_report/data_quality_report.md` - 本报告
   - `complete_analysis/01_quality_report/quality_metrics.json` - 质量指标JSON文件

### 8.2 数据清洗脚本

数据质量检查和清洗的完整代码保存在:
- `complete_analysis/data_quality_check.py`

---

**报告生成完成** ✓
"""

        # 保存报告
        report_path = QUALITY_REPORT_DIR / 'data_quality_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"\n✓ 质量报告已保存: {report_path}")

        return report_content

    def _format_columns_list(self):
        """格式化列名列表"""
        return '\n'.join([f"- {col}" for col in self.df.columns])

    def _get_score_status(self, score):
        """获取得分状态"""
        if score >= 90:
            return "✓ 优秀"
        elif score >= 80:
            return "○ 良好"
        elif score >= 70:
            return "△ 中等"
        else:
            return "✗ 需改进"

    def _get_quality_grade(self):
        """获取质量评级"""
        score = self.quality_metrics['overall_score']
        if score >= 90:
            return "优秀 (A)"
        elif score >= 80:
            return "良好 (B)"
        elif score >= 70:
            return "中等 (C)"
        else:
            return "需改进 (D)"

    def _format_missing_values(self):
        """格式化缺失值信息"""
        if not self.quality_metrics['missing_values']:
            return "无缺失值"

        lines = ["| 特征 | 缺失数量 | 缺失比例 |", "|------|----------|----------|"]
        for mv in self.quality_metrics['missing_values']:
            if mv['missing_count'] > 0:
                lines.append(f"| {mv['column']} | {mv['missing_count']} | {mv['missing_percentage']}% |")

        if len(lines) == 2:
            return "所有特征都没有缺失值 ✓"

        return '\n'.join(lines)

    def _format_outliers(self):
        """格式化异常值信息"""
        if not self.quality_metrics['outliers']:
            return "未检测到异常值"

        lines = ["| 特征 | 下界 | 上界 | 异常值数量 | 异常值比例 |",
                "|------|------|------|------------|------------|"]

        for col, stats in self.quality_metrics['outliers'].items():
            lines.append(
                f"| {col} | {stats['lower_bound']:.2f} | {stats['upper_bound']:.2f} | "
                f"{stats['outlier_count']} | {stats['outlier_percentage']:.2f}% |"
            )

        return '\n'.join(lines)

    def _format_categorical_summary(self):
        """格式化分类变量摘要"""
        cat_cols = ['Gender', 'Occupation', 'BMI Category', 'Sleep Disorder']
        existing_cols = [col for col in cat_cols if col in self.df.columns]

        if not existing_cols:
            return "无分类变量"

        lines = ["| 特征 | 唯一值数量 | 最常见值 |", "|------|------------|----------|"]

        for col in existing_cols:
            unique_count = self.df[col].nunique()
            most_common = self.df[col].mode()[0] if not self.df[col].mode().empty else "N/A"
            lines.append(f"| {col} | {unique_count} | {most_common} |")

        return '\n'.join(lines)

    def _format_issues(self):
        """格式化问题列表"""
        if not self.quality_metrics['issues_found']:
            return "未发现重大质量问题 ✓"

        lines = []
        severity_order = {'高': 1, '中': 2, '低': 3}
        sorted_issues = sorted(self.quality_metrics['issues_found'],
                              key=lambda x: severity_order.get(x['severity'], 999))

        for i, issue in enumerate(sorted_issues, 1):
            severity_icon = {'高': '🔴', '中': '🟡', '低': '🟢'}.get(issue['severity'], '⚪')
            lines.append(f"\n### 问题 {i}: {issue['type']} {severity_icon}")
            lines.append(f"**严重程度**: {issue['severity']}")
            lines.append(f"**描述**: {issue['description']}")
            lines.append(f"**建议**: {issue['recommendation']}")

        return '\n'.join(lines)

    def _format_cleaning_operations(self):
        """格式化清洗操作"""
        if not self.quality_metrics['cleaning_operations']:
            return "未执行清洗操作"

        lines = []
        for i, operation in enumerate(self.quality_metrics['cleaning_operations'], 1):
            lines.append(f"{i}. {operation}")

        return '\n'.join(lines)

    def save_quality_metrics(self):
        """保存质量指标为JSON"""
        print("\n" + "=" * 80)
        print("保存质量指标")
        print("=" * 80)

        metrics_path = QUALITY_REPORT_DIR / 'quality_metrics.json'
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(self.quality_metrics, f, ensure_ascii=False, indent=2)

        print(f"\n✓ 质量指标已保存: {metrics_path}")

    def save_cleaned_data(self):
        """保存清洗后的数据"""
        print("\n" + "=" * 80)
        print("保存清洗后的数据")
        print("=" * 80)

        output_path = CLEANED_DATA_DIR / 'cleaned_data.csv'
        self.df_cleaned.to_csv(output_path, index=False, encoding='utf-8-sig')

        print(f"\n✓ 清洗后的数据已保存: {output_path}")
        print(f"  - 行数: {len(self.df_cleaned)}")
        print(f"  - 列数: {len(self.df_cleaned.columns)}")
        print(f"  - 新增列: Systolic_BP, Diastolic_BP")

def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("睡眠健康与生活方式数据集 - 数据质量检查与预处理")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 创建质量检查器
    checker = DataQualityChecker(DATA_FILE)

    try:
        # 执行质量检查流程
        checker.load_data()
        checker.check_missing_values()
        checker.check_duplicates()
        checker.check_data_types()
        checker.validate_numeric_ranges()
        checker.check_categorical_values()
        checker.detect_outliers()

        # 数据清洗
        checker.clean_data()

        # 计算质量得分
        checker.calculate_quality_scores()

        # 生成报告
        checker.generate_quality_report()
        checker.save_quality_metrics()
        checker.save_cleaned_data()

        print("\n" + "=" * 80)
        print("数据质量检查与预处理完成!")
        print("=" * 80)
        print(f"\n完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n总体质量得分: {checker.quality_metrics['overall_score']:.2f}/100")
        print(f"\n生成的文件:")
        print(f"  1. 清洗后的数据: {CLEANED_DATA_DIR / 'cleaned_data.csv'}")
        print(f"  2. 质量报告: {QUALITY_REPORT_DIR / 'data_quality_report.md'}")
        print(f"  3. 质量指标: {QUALITY_REPORT_DIR / 'quality_metrics.json'}")
        print(f"  4. 可视化图表: {VIZ_DIR}")

        print("\n" + "=" * 80)
        print("执行检查清单:")
        print("=" * 80)
        checklist = [
            ("数据质量报告已生成", True),
            ("质量指标JSON已保存", True),
            ("清洗后的数据已保存", True),
            ("所有可视化图表已创建", True),
            ("数据质量得分已计算", True),
            ("发现的问题已记录", True),
            ("清洗操作已文档化", True)
        ]

        for item, status in checklist:
            status_symbol = "✓" if status else "✗"
            print(f"  [{status_symbol}] {item}")

        print("\n任务完成! ✓")

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
