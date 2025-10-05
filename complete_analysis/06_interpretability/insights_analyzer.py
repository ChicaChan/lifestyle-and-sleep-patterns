"""
SHAP业务洞察分析器
========================================

本模块基于SHAP分析结果生成业务洞察、决策规则和干预建议。

主要功能：
1. 提取关键特征重要性
2. 生成决策规则
3. 特征重要性对比（SHAP vs 传统方法）
4. 个性化干预建议
5. 生成JSON格式的关键洞察

日期: 2025-10-03
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

import json
from datetime import datetime

# 路径配置
BASE_PATH = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
INTERPRETABILITY_PATH = os.path.join(BASE_PATH, "complete_analysis", "06_interpretability")
VIZ_PATH = os.path.join(INTERPRETABILITY_PATH, "visualizations")
CLASSIFICATION_PATH = os.path.join(BASE_PATH, "complete_analysis", "04_ml_classification")
REGRESSION_PATH = os.path.join(BASE_PATH, "complete_analysis", "05_ml_regression")

FIGURE_DPI = 300

class InsightsAnalyzer:
    """业务洞察分析器"""

    def __init__(self, data_loader, analyzer):
        self.data_loader = data_loader
        self.analyzer = analyzer
        self.insights = {
            'classification': {},
            'regression': {},
            'comparisons': {},
            'recommendations': {}
        }

    def extract_feature_importance_clf(self):
        """提取分类模型的特征重要性"""
        print("\n提取分类模型特征重要性...")

        # 处理SHAP值格式
        if len(self.analyzer.shap_values_clf.shape) == 3:
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        else:
            shap_values_list = self.analyzer.shap_values_clf

        # 计算每个类别的特征重要性
        feature_importance_by_class = {}
        for i, class_name in enumerate(self.data_loader.class_names):
            importance = np.abs(shap_values_list[i]).mean(0)
            feature_importance_by_class[class_name] = dict(
                zip(self.data_loader.feature_names_clf, importance)
            )

        # 总体特征重要性（所有类别平均）
        all_shap_values = np.concatenate([np.abs(shap_values_list[i])
                                         for i in range(len(shap_values_list))], axis=0)
        overall_importance = all_shap_values.mean(0)

        feature_importance_overall = dict(
            zip(self.data_loader.feature_names_clf, overall_importance)
        )

        self.insights['classification']['feature_importance_by_class'] = feature_importance_by_class
        self.insights['classification']['feature_importance_overall'] = feature_importance_overall

        # 获取Top特征
        top_features = sorted(feature_importance_overall.items(),
                             key=lambda x: x[1], reverse=True)[:10]
        self.insights['classification']['top_10_features'] = [
            {'feature': f, 'importance': float(imp)} for f, imp in top_features
        ]

        print(f"  ✓ 已提取 {len(self.data_loader.feature_names_clf)} 个特征的重要性")
        print(f"  ✓ Top 3 特征: {[f for f, _ in top_features[:3]]}")

        return self

    def extract_feature_importance_reg(self):
        """提取回归模型的特征重要性"""
        print("\n提取回归模型特征重要性...")

        importance = np.abs(self.analyzer.shap_values_reg).mean(0)
        feature_importance = dict(
            zip(self.data_loader.feature_names_reg, importance)
        )

        self.insights['regression']['feature_importance'] = feature_importance

        # 获取Top特征
        top_features = sorted(feature_importance.items(),
                             key=lambda x: x[1], reverse=True)[:10]
        self.insights['regression']['top_10_features'] = [
            {'feature': f, 'importance': float(imp)} for f, imp in top_features
        ]

        print(f"  ✓ 已提取 {len(self.data_loader.feature_names_reg)} 个特征的重要性")
        print(f"  ✓ Top 3 特征: {[f for f, _ in top_features[:3]]}")

        return self

    def generate_decision_rules_clf(self):
        """基于SHAP值生成分类决策规则"""
        print("\n生成分类决策规则...")

        # 处理SHAP值
        if len(self.analyzer.shap_values_clf.shape) == 3:
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        else:
            shap_values_list = self.analyzer.shap_values_clf

        rules = []

        # 为每个类别生成规则
        for class_idx, class_name in enumerate(self.data_loader.class_names):
            class_shap = shap_values_list[class_idx]

            # 找出对该类别贡献最大的特征
            feature_contributions = class_shap.mean(0)
            top_positive_idx = np.argsort(feature_contributions)[-3:][::-1]
            top_negative_idx = np.argsort(feature_contributions)[:3]

            # 获取这些特征的统计信息
            X_sample = self.analyzer.X_test_clf_sample

            positive_conditions = []
            for idx in top_positive_idx:
                feature_name = self.data_loader.feature_names_clf[idx]
                feature_values = X_sample.iloc[:, idx]

                # 计算促进该类别的样本的特征中位数
                high_shap_mask = class_shap[:, idx] > 0
                if high_shap_mask.sum() > 0:
                    median_val = feature_values[high_shap_mask].median()
                    positive_conditions.append({
                        'feature': feature_name,
                        'condition': f'>= {median_val:.2f}',
                        'contribution': float(feature_contributions[idx])
                    })

            rules.append({
                'class': class_name,
                'positive_indicators': positive_conditions,
                'rule_description': self._generate_rule_text(class_name, positive_conditions)
            })

        self.insights['classification']['decision_rules'] = rules
        print(f"  ✓ 已生成 {len(rules)} 条决策规则")

        return self

    def _generate_rule_text(self, class_name, conditions):
        """生成易读的规则文本"""
        if len(conditions) == 0:
            return f"无明确规则指向{class_name}"

        rule_parts = [f"{c['feature']} {c['condition']}" for c in conditions[:2]]
        return f"如果 {' 且 '.join(rule_parts)}，则更可能为{class_name}"

    def generate_decision_rules_reg(self):
        """基于SHAP值生成回归决策规则"""
        print("\n生成回归决策规则...")

        shap_values = self.analyzer.shap_values_reg
        feature_contributions = shap_values.mean(0)

        # Top正向影响特征
        top_positive_idx = np.argsort(feature_contributions)[-5:][::-1]
        # Top负向影响特征
        top_negative_idx = np.argsort(feature_contributions)[:5]

        positive_factors = []
        for idx in top_positive_idx:
            feature_name = self.data_loader.feature_names_reg[idx]
            contribution = float(feature_contributions[idx])
            positive_factors.append({
                'feature': feature_name,
                'avg_contribution': contribution,
                'effect': '正向'
            })

        negative_factors = []
        for idx in top_negative_idx:
            feature_name = self.data_loader.feature_names_reg[idx]
            contribution = float(feature_contributions[idx])
            negative_factors.append({
                'feature': feature_name,
                'avg_contribution': contribution,
                'effect': '负向'
            })

        self.insights['regression']['positive_factors'] = positive_factors
        self.insights['regression']['negative_factors'] = negative_factors

        print(f"  ✓ 识别出 {len(positive_factors)} 个正向因素")
        print(f"  ✓ 识别出 {len(negative_factors)} 个负向因素")

        return self

    def compare_importance_methods(self):
        """对比SHAP与传统特征重要性方法"""
        print("\n对比特征重要性方法...")

        comparisons = {}

        # 分类模型对比
        try:
            # SHAP重要性
            shap_importance_clf = self.insights['classification']['feature_importance_overall']

            # 模型内置重要性
            if hasattr(self.data_loader.classification_model, 'feature_importances_'):
                model_importance = dict(zip(
                    self.data_loader.feature_names_clf,
                    self.data_loader.classification_model.feature_importances_
                ))

                comparisons['classification'] = {
                    'shap': shap_importance_clf,
                    'model_builtin': model_importance
                }

                print("  ✓ 分类模型对比完成")
        except Exception as e:
            print(f"  ⚠ 分类模型对比失败: {e}")

        # 回归模型对比
        try:
            shap_importance_reg = self.insights['regression']['feature_importance']

            if hasattr(self.data_loader.regression_model, 'feature_importances_'):
                model_importance = dict(zip(
                    self.data_loader.feature_names_reg,
                    self.data_loader.regression_model.feature_importances_
                ))

                comparisons['regression'] = {
                    'shap': shap_importance_reg,
                    'model_builtin': model_importance
                }

                print("  ✓ 回归模型对比完成")
        except Exception as e:
            print(f"  ⚠ 回归模型对比失败: {e}")

        self.insights['comparisons'] = comparisons

        # 生成对比图
        self._plot_importance_comparison(comparisons)

        return self

    def _plot_importance_comparison(self, comparisons):
        """绘制特征重要性对比图"""
        if 'regression' in comparisons:
            shap_imp = comparisons['regression']['shap']
            model_imp = comparisons['regression']['model_builtin']

            # 获取共同特征
            common_features = list(shap_imp.keys())[:15]  # Top 15

            shap_values = [shap_imp[f] for f in common_features]
            model_values = [model_imp[f] for f in common_features]

            # 标准化到0-1
            shap_values = np.array(shap_values)
            shap_values = shap_values / shap_values.max() if shap_values.max() > 0 else shap_values

            model_values = np.array(model_values)
            model_values = model_values / model_values.max() if model_values.max() > 0 else model_values

            # 绘图
            fig, ax = plt.subplots(figsize=(12, 8))
            x = np.arange(len(common_features))
            width = 0.35

            ax.barh(x - width/2, shap_values, width, label='SHAP重要性', alpha=0.8)
            ax.barh(x + width/2, model_values, width, label='模型内置重要性', alpha=0.8)

            ax.set_yticks(x)
            ax.set_yticklabels(common_features, fontsize=10)
            ax.set_xlabel('标准化重要性', fontsize=12)
            ax.set_title('特征重要性对比 - SHAP vs 模型内置方法 (回归)', fontsize=14, pad=20)
            ax.legend(fontsize=11)
            ax.grid(axis='x', alpha=0.3)

            plt.tight_layout()
            plt.savefig(os.path.join(VIZ_PATH, 'feature_importance_comparison.png'),
                       dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close()

            print("  ✓ 对比图已保存: feature_importance_comparison.png")

    def generate_intervention_guide(self):
        """生成个性化干预建议"""
        print("\n生成干预建议...")

        recommendations = {
            'classification': {},
            'regression': {},
            'general': []
        }

        # 基于分类模型的建议
        clf_rules = self.insights['classification'].get('decision_rules', [])
        for rule in clf_rules:
            if rule['class'] in ['失眠', '睡眠呼吸暂停']:
                interventions = []
                for indicator in rule['positive_indicators']:
                    feature = indicator['feature']
                    intervention = self._get_intervention_for_feature(feature, 'reduce')
                    if intervention:
                        interventions.append(intervention)
                recommendations['classification'][rule['class']] = interventions

        # 基于回归模型的建议
        positive_factors = self.insights['regression'].get('positive_factors', [])
        negative_factors = self.insights['regression'].get('negative_factors', [])

        recommendations['regression']['improve_sleep_quality'] = []
        for factor in positive_factors[:5]:
            intervention = self._get_intervention_for_feature(factor['feature'], 'increase')
            if intervention:
                recommendations['regression']['improve_sleep_quality'].append(intervention)

        for factor in negative_factors[:3]:
            intervention = self._get_intervention_for_feature(factor['feature'], 'reduce')
            if intervention:
                recommendations['regression']['improve_sleep_quality'].append(intervention)

        # 通用建议
        recommendations['general'] = [
            "保持规律的睡眠时间表，每天在相同时间入睡和起床",
            "创造舒适的睡眠环境：黑暗、安静、凉爽",
            "睡前避免使用电子设备，减少蓝光暴露",
            "定期运动，但避免睡前3小时剧烈运动",
            "管理压力：尝试冥想、深呼吸或瑜伽",
            "限制咖啡因和酒精摄入，尤其是下午和晚上",
            "如果长期存在睡眠问题，请咨询医疗专业人士"
        ]

        self.insights['recommendations'] = recommendations
        print("  ✓ 干预建议已生成")

        return self

    def _get_intervention_for_feature(self, feature, action):
        """为特征生成具体干预建议"""
        interventions = {
            'Stress Level': {
                'reduce': "降低压力水平：练习放松技巧、寻求心理咨询、改善工作生活平衡",
                'increase': None
            },
            'Physical Activity Level': {
                'increase': "增加体育活动：每周至少150分钟中等强度运动，如快走、游泳或骑自行车",
                'reduce': None
            },
            'Sleep Duration': {
                'increase': "延长睡眠时间：成人建议每晚7-9小时，建立固定作息习惯",
                'reduce': "适度减少睡眠时间，但不低于7小时，提高睡眠效率"
            },
            'BMI_Category_Encoded': {
                'reduce': "管理体重：合理饮食、规律运动，必要时咨询营养师",
                'increase': None
            },
            'Daily Steps': {
                'increase': "增加日常步数：目标每天10000步，使用计步器监测",
                'reduce': None
            },
            'Heart Rate': {
                'reduce': "降低静息心率：规律有氧运动、减少咖啡因、管理压力",
                'increase': None
            },
            'Is_High_Pressure_Job': {
                'reduce': "工作压力管理：设置界限、学习时间管理、考虑职业咨询",
                'increase': None
            },
            'Optimal_Sleep_Duration': {
                'increase': "优化睡眠时长：调整作息以达到个人最佳睡眠时长",
                'reduce': None
            }
        }

        if feature in interventions and interventions[feature][action]:
            return interventions[feature][action]

        # 默认建议
        if action == 'reduce':
            return f"考虑降低{feature}的影响"
        else:
            return f"考虑增加{feature}以改善睡眠"

    def save_insights_json(self):
        """保存洞察为JSON格式"""
        output_path = os.path.join(INTERPRETABILITY_PATH, 'key_insights.json')

        # 确保所有值都可序列化
        insights_clean = self._clean_for_json(self.insights)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(insights_clean, f, ensure_ascii=False, indent=2)

        print(f"\n✓ 关键洞察已保存: {output_path}")

        return self

    def _clean_for_json(self, obj):
        """清理对象以便JSON序列化"""
        if isinstance(obj, dict):
            return {k: self._clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._clean_for_json(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    def analyze_all(self):
        """执行所有分析"""
        print("\n" + "="*80)
        print("开始业务洞察分析")
        print("="*80)

        self.extract_feature_importance_clf()
        self.extract_feature_importance_reg()
        self.generate_decision_rules_clf()
        self.generate_decision_rules_reg()
        self.compare_importance_methods()
        self.generate_intervention_guide()
        self.save_insights_json()

        print("\n" + "="*80)
        print("业务洞察分析完成!")
        print("="*80)

        return self

def main():
    """主函数：从shap_analysis.py加载结果"""
    print("="*80)
    print("SHAP业务洞察分析器")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 导入shap_analysis模块
    from shap_analysis import DataLoader, SHAPAnalyzer

    try:
        # 重新加载数据和模型
        print("加载数据和模型...")
        loader = DataLoader()
        loader.load_classification_model()
        loader.load_regression_model()
        loader.load_classification_data()
        loader.load_regression_data()

        # 创建SHAP分析器
        print("\n创建SHAP分析器...")
        analyzer = SHAPAnalyzer(loader)
        analyzer.create_classification_explainer(sample_size=150)
        analyzer.create_regression_explainer(sample_size=150)

        # 创建洞察分析器
        insights_analyzer = InsightsAnalyzer(loader, analyzer)
        insights_analyzer.analyze_all()

        print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)

        return insights_analyzer

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    insights_analyzer = main()
