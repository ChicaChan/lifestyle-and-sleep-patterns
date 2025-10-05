"""
SHAP模型可解释性分析主程序
========================================

本程序使用SHAP (SHapley Additive exPlanations) 对睡眠障碍分类和睡眠质量回归模型进行深度可解释性分析。

主要功能：
1. 加载训练好的模型和数据
2. 创建SHAP explainer
3. 生成全局和局部可解释性可视化
4. 特征交互分析
5. 业务洞察和决策规则提取
6. 生成综合分析报告

日期: 2025-10-03
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# 设置UTF-8编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 数据处理
import numpy as np
import pandas as pd

# 模型加载
import joblib

# 可视化
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-darkgrid')

# SHAP
import shap

# JSON处理
import json
from datetime import datetime

# 全局配置
BASE_PATH = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
CLASSIFICATION_PATH = os.path.join(BASE_PATH, "complete_analysis", "04_ml_classification")
REGRESSION_PATH = os.path.join(BASE_PATH, "complete_analysis", "05_ml_regression")
INTERPRETABILITY_PATH = os.path.join(BASE_PATH, "complete_analysis", "06_interpretability")
VIZ_PATH = os.path.join(INTERPRETABILITY_PATH, "visualizations")

# 确保输出目录存在
os.makedirs(VIZ_PATH, exist_ok=True)

# 图表保存配置
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'

print("="*80)
print("SHAP模型可解释性分析系统")
print("="*80)
print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"输出目录: {VIZ_PATH}")
print()

# ==================== 1. 数据加载模块 ====================

class DataLoader:
    """数据和模型加载类"""

    def __init__(self):
        self.classification_model = None
        self.classification_scaler = None
        self.regression_model = None
        self.regression_scaler = None
        self.X_test_clf = None
        self.y_test_clf = None
        self.X_test_reg = None
        self.y_test_reg = None
        self.feature_names_clf = None
        self.feature_names_reg = None
        self.class_names = None

    def load_classification_model(self):
        """加载分类模型"""
        print("[1/6] 加载分类模型...")

        # 加载模型
        model_path = os.path.join(CLASSIFICATION_PATH, "models", "best_model.pkl")
        self.classification_model = joblib.load(model_path)
        print(f"  ✓ 模型类型: {type(self.classification_model).__name__}")

        # 加载scaler
        scaler_path = os.path.join(CLASSIFICATION_PATH, "models", "scaler.pkl")
        self.classification_scaler = joblib.load(scaler_path)
        print(f"  ✓ Scaler加载完成")

        # 加载配置
        config_path = os.path.join(CLASSIFICATION_PATH, "models", "model_config.json")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        self.feature_names_clf = config['feature_names']
        self.class_names = config['class_names']
        print(f"  ✓ 特征数量: {len(self.feature_names_clf)}")
        print(f"  ✓ 类别: {', '.join(self.class_names)}")

        return self

    def load_regression_model(self):
        """加载回归模型"""
        print("\n[2/6] 加载回归模型...")

        # 加载模型
        model_path = os.path.join(REGRESSION_PATH, "best_model.pkl")
        self.regression_model = joblib.load(model_path)
        print(f"  ✓ 模型类型: {type(self.regression_model).__name__}")

        # 加载scaler
        scaler_path = os.path.join(REGRESSION_PATH, "scaler.pkl")
        self.regression_scaler = joblib.load(scaler_path)
        print(f"  ✓ Scaler加载完成")

        # 加载配置
        config_path = os.path.join(REGRESSION_PATH, "model_config.json")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        self.feature_names_reg = config['feature_names']
        print(f"  ✓ 特征数量: {len(self.feature_names_reg)}")

        return self

    def load_classification_data(self):
        """加载分类数据集"""
        print("\n[3/6] 加载分类数据集...")

        # 加载特征工程后的数据
        data_path = os.path.join(BASE_PATH, "complete_analysis", "03_feature_engineering",
                                 "ml_ready_classification.csv")
        df = pd.read_csv(data_path)
        print(f"  ✓ 数据形状: {df.shape}")

        # 分离特征和标签
        X = df[self.feature_names_clf]
        y = df['Sleep_Disorder_Type']  # 使用编码后的目标变量

        # 简单划分（使用最后20%作为测试集，与训练时一致）
        split_idx = int(len(X) * 0.8)
        self.X_test_clf = X.iloc[split_idx:]
        self.y_test_clf = y.iloc[split_idx:]

        print(f"  ✓ 测试集大小: {len(self.X_test_clf)}")
        print(f"  ✓ 类别分布: {dict(self.y_test_clf.value_counts())}")

        return self

    def load_regression_data(self):
        """加载回归数据集"""
        print("\n[4/6] 加载回归数据集...")

        # 加载特征工程后的数据
        data_path = os.path.join(BASE_PATH, "complete_analysis", "03_feature_engineering",
                                 "ml_ready_regression.csv")
        df = pd.read_csv(data_path)
        print(f"  ✓ 数据形状: {df.shape}")

        # 分离特征和标签
        X = df[self.feature_names_reg]
        y = df['Quality of Sleep']

        # 简单划分（使用最后20%作为测试集）
        split_idx = int(len(X) * 0.8)
        self.X_test_reg = X.iloc[split_idx:]
        self.y_test_reg = y.iloc[split_idx:]

        print(f"  ✓ 测试集大小: {len(self.X_test_reg)}")
        print(f"  ✓ 目标变量范围: [{self.y_test_reg.min():.2f}, {self.y_test_reg.max():.2f}]")
        print(f"  ✓ 目标变量均值: {self.y_test_reg.mean():.2f}")

        return self

# ==================== 2. SHAP计算模块 ====================

class SHAPAnalyzer:
    """SHAP分析器"""

    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.explainer_clf = None
        self.explainer_reg = None
        self.shap_values_clf = None
        self.shap_values_reg = None
        self.X_test_clf_sample = None
        self.X_test_reg_sample = None

    def create_classification_explainer(self, sample_size=200):
        """创建分类模型的SHAP explainer"""
        print("\n[5/6] 创建分类模型SHAP Explainer...")

        # 采样以加快计算（SHAP计算可能很慢）
        if len(self.data_loader.X_test_clf) > sample_size:
            sample_indices = np.random.choice(len(self.data_loader.X_test_clf),
                                            sample_size, replace=False)
            self.X_test_clf_sample = self.data_loader.X_test_clf.iloc[sample_indices]
        else:
            self.X_test_clf_sample = self.data_loader.X_test_clf

        print(f"  ✓ 使用样本数: {len(self.X_test_clf_sample)}")

        # 对于多分类GradientBoosting，使用KernelExplainer或者直接计算每个类别
        # 尝试使用predict_proba进行解释
        try:
            # 尝试TreeExplainer
            self.explainer_clf = shap.TreeExplainer(
                self.data_loader.classification_model,
                feature_perturbation="interventional",
                model_output="probability"
            )
            print(f"  ✓ Explainer类型: TreeExplainer (interventional)")
        except:
            # 如果失败，使用KernelExplainer (较慢但更通用)
            print("  ⚠ TreeExplainer不支持，使用KernelExplainer（可能较慢）...")
            # 使用训练集的一个小样本作为背景数据
            background_size = min(50, len(self.X_test_clf_sample))
            background = shap.sample(self.X_test_clf_sample, background_size)

            # 创建预测函数
            def predict_proba_fn(X):
                return self.data_loader.classification_model.predict_proba(X)

            self.explainer_clf = shap.KernelExplainer(predict_proba_fn, background)
            print(f"  ✓ Explainer类型: KernelExplainer (background_size={background_size})")

        # 计算SHAP值
        print("  ✓ 计算SHAP值中（可能需要几分钟）...")
        self.shap_values_clf = self.explainer_clf.shap_values(self.X_test_clf_sample)

        # 检查SHAP值的形状
        if isinstance(self.shap_values_clf, list):
            print(f"  ✓ SHAP值形状: {len(self.shap_values_clf)}个类别，每个形状为{self.shap_values_clf[0].shape}")
        else:
            print(f"  ✓ SHAP值形状: {self.shap_values_clf.shape}")

        return self

    def create_regression_explainer(self, sample_size=200):
        """创建回归模型的SHAP explainer"""
        print("\n[6/6] 创建回归模型SHAP Explainer...")

        # 采样
        if len(self.data_loader.X_test_reg) > sample_size:
            sample_indices = np.random.choice(len(self.data_loader.X_test_reg),
                                            sample_size, replace=False)
            self.X_test_reg_sample = self.data_loader.X_test_reg.iloc[sample_indices]
        else:
            self.X_test_reg_sample = self.data_loader.X_test_reg

        print(f"  ✓ 使用样本数: {len(self.X_test_reg_sample)}")

        # 创建TreeExplainer
        self.explainer_reg = shap.TreeExplainer(self.data_loader.regression_model)
        print(f"  ✓ Explainer类型: TreeExplainer")

        # 计算SHAP值
        print("  ✓ 计算SHAP值中...")
        self.shap_values_reg = self.explainer_reg.shap_values(self.X_test_reg_sample)
        print(f"  ✓ SHAP值形状: {self.shap_values_reg.shape}")

        return self

# ==================== 3. 可视化模块 ====================

class SHAPVisualizer:
    """SHAP可视化生成器"""

    def __init__(self, analyzer, data_loader):
        self.analyzer = analyzer
        self.data_loader = data_loader
        self.viz_count = 0

    def save_figure(self, filename):
        """保存图表"""
        filepath = os.path.join(VIZ_PATH, filename)
        plt.savefig(filepath, dpi=FIGURE_DPI, bbox_inches='tight', format=FIGURE_FORMAT)
        plt.close()
        self.viz_count += 1
        print(f"  [{self.viz_count}] 已保存: {filename}")

    # ========== 分类模型可视化 ==========

    def plot_classification_summary(self):
        """生成分类模型Summary Plot"""
        print("\n生成分类模型全局可解释性可视化...")

        # 处理SHAP值格式（KernelExplainer返回3D数组）
        if len(self.analyzer.shap_values_clf.shape) == 3:
            # 形状是 (n_samples, n_features, n_classes)
            # 需要转换为每个类别一个2D数组
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        elif isinstance(self.analyzer.shap_values_clf, list):
            shap_values_list = self.analyzer.shap_values_clf
        else:
            shap_values_list = [self.analyzer.shap_values_clf]

        # Summary plot for each class
        for i, class_name in enumerate(self.data_loader.class_names):
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values_list[i],
                self.analyzer.X_test_clf_sample,
                feature_names=self.data_loader.feature_names_clf,
                show=False,
                max_display=15
            )
            plt.title(f'SHAP Summary Plot - {class_name}', fontsize=14, pad=20)
            plt.tight_layout()
            self.save_figure(f'shap_summary_classification_{class_name}.png')

        # Combined summary plot
        plt.figure(figsize=(14, 10))
        shap.summary_plot(
            shap_values_list,
            self.analyzer.X_test_clf_sample,
            feature_names=self.data_loader.feature_names_clf,
            class_names=self.data_loader.class_names,
            show=False,
            max_display=15
        )
        plt.title('SHAP Summary Plot - 所有类别', fontsize=14, pad=20)
        plt.tight_layout()
        self.save_figure('shap_summary_classification_all.png')

    def plot_classification_bar(self):
        """生成分类模型Bar Plot（特征重要性）"""
        # 处理SHAP值格式
        if len(self.analyzer.shap_values_clf.shape) == 3:
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        elif isinstance(self.analyzer.shap_values_clf, list):
            shap_values_list = self.analyzer.shap_values_clf
        else:
            shap_values_list = [self.analyzer.shap_values_clf]

        # Bar plot for each class
        for i, class_name in enumerate(self.data_loader.class_names):
            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values_list[i],
                self.analyzer.X_test_clf_sample,
                feature_names=self.data_loader.feature_names_clf,
                plot_type="bar",
                show=False,
                max_display=15
            )
            plt.title(f'SHAP特征重要性 - {class_name}', fontsize=14, pad=20)
            plt.tight_layout()
            self.save_figure(f'shap_bar_classification_{class_name}.png')

    def plot_classification_dependence(self):
        """生成分类模型Dependence Plot"""
        # 处理SHAP值格式
        if len(self.analyzer.shap_values_clf.shape) == 3:
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        elif isinstance(self.analyzer.shap_values_clf, list):
            shap_values_list = self.analyzer.shap_values_clf
        else:
            shap_values_list = [self.analyzer.shap_values_clf]

        # Get top 5 features based on mean absolute SHAP values (使用失眠类，索引1)
        class_idx = min(1, len(shap_values_list) - 1)  # 确保索引有效
        shap_importance = np.abs(shap_values_list[class_idx]).mean(0)
        top_indices = np.argsort(shap_importance)[-5:][::-1]

        # Create dependence plots for top features
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for idx, feature_idx in enumerate(top_indices):
            feature_name = self.data_loader.feature_names_clf[feature_idx]
            plt.sca(axes[idx])
            shap.dependence_plot(
                feature_idx,
                shap_values_list[class_idx],  # 失眠类
                self.analyzer.X_test_clf_sample,
                feature_names=self.data_loader.feature_names_clf,
                show=False
            )
            axes[idx].set_title(f'Dependence: {feature_name}', fontsize=11)

        # Hide extra subplot
        axes[5].axis('off')

        plt.suptitle(f'SHAP Dependence Plots - Top 5 特征 ({self.data_loader.class_names[class_idx]})',
                    fontsize=14, y=1.00)
        plt.tight_layout()
        self.save_figure('shap_dependence_classification.png')

    def plot_classification_force_waterfall(self):
        """生成分类模型Force和Waterfall Plots"""
        # 处理SHAP值格式
        if len(self.analyzer.shap_values_clf.shape) == 3:
            shap_values_list = [self.analyzer.shap_values_clf[:, :, i]
                               for i in range(self.analyzer.shap_values_clf.shape[2])]
        elif isinstance(self.analyzer.shap_values_clf, list):
            shap_values_list = self.analyzer.shap_values_clf
        else:
            shap_values_list = [self.analyzer.shap_values_clf]

        # Select representative samples
        # 需要将样本索引映射回原始y_test
        sample_index_in_test = self.analyzer.X_test_clf_sample.index
        y_test_array = self.data_loader.y_test_clf.loc[sample_index_in_test].values

        samples_to_plot = {}
        for class_idx, class_name in enumerate(self.data_loader.class_names):
            class_indices = np.where(y_test_array == class_idx)[0]
            if len(class_indices) > 0:
                # Pick first sample of this class
                samples_to_plot[class_name] = (class_indices[0], class_idx)

        # Generate waterfall plots
        fig, axes = plt.subplots(len(samples_to_plot), 1, figsize=(14, 5*len(samples_to_plot)))
        if len(samples_to_plot) == 1:
            axes = [axes]

        for idx, (class_name, (sample_idx, class_idx)) in enumerate(samples_to_plot.items()):
            plt.sca(axes[idx])

            # Get expected value
            if hasattr(self.analyzer.explainer_clf, 'expected_value'):
                if isinstance(self.analyzer.explainer_clf.expected_value, (list, np.ndarray)):
                    base_value = self.analyzer.explainer_clf.expected_value[class_idx]
                else:
                    base_value = self.analyzer.explainer_clf.expected_value
            else:
                # For KernelExplainer, compute mean prediction
                base_value = 0.0

            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values_list[class_idx][sample_idx],
                    base_values=base_value,
                    data=self.analyzer.X_test_clf_sample.iloc[sample_idx].values,
                    feature_names=self.data_loader.feature_names_clf
                ),
                show=False,
                max_display=15
            )
            axes[idx].set_title(f'Waterfall Plot - 样本类别: {class_name}', fontsize=12)

        plt.tight_layout()
        self.save_figure('shap_waterfall_classification.png')

    # ========== 回归模型可视化 ==========

    def plot_regression_summary(self):
        """生成回归模型Summary Plot"""
        print("\n生成回归模型全局可解释性可视化...")

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            self.analyzer.shap_values_reg,
            self.analyzer.X_test_reg_sample,
            feature_names=self.data_loader.feature_names_reg,
            show=False,
            max_display=15
        )
        plt.title('SHAP Summary Plot - 睡眠质量回归', fontsize=14, pad=20)
        plt.tight_layout()
        self.save_figure('shap_summary_regression.png')

    def plot_regression_bar(self):
        """生成回归模型Bar Plot"""
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.analyzer.shap_values_reg,
            self.analyzer.X_test_reg_sample,
            feature_names=self.data_loader.feature_names_reg,
            plot_type="bar",
            show=False,
            max_display=15
        )
        plt.title('SHAP特征重要性 - 睡眠质量回归', fontsize=14, pad=20)
        plt.tight_layout()
        self.save_figure('shap_bar_regression.png')

    def plot_regression_dependence(self):
        """生成回归模型Dependence Plot"""
        # Get top 5 features
        shap_importance = np.abs(self.analyzer.shap_values_reg).mean(0)
        top_indices = np.argsort(shap_importance)[-5:][::-1]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for idx, feature_idx in enumerate(top_indices):
            feature_name = self.data_loader.feature_names_reg[feature_idx]
            plt.sca(axes[idx])
            shap.dependence_plot(
                feature_idx,
                self.analyzer.shap_values_reg,
                self.analyzer.X_test_reg_sample,
                feature_names=self.data_loader.feature_names_reg,
                show=False
            )
            axes[idx].set_title(f'Dependence: {feature_name}', fontsize=11)

        axes[5].axis('off')

        plt.suptitle('SHAP Dependence Plots - Top 5 特征 (睡眠质量)', fontsize=14, y=1.00)
        plt.tight_layout()
        self.save_figure('shap_dependence_regression.png')

    def plot_regression_waterfall(self):
        """生成回归模型Waterfall Plots"""
        # Select samples at different quality levels
        sample_index_in_test = self.analyzer.X_test_reg_sample.index
        y_test_array = self.data_loader.y_test_reg.loc[sample_index_in_test].values

        # Find samples at different quality levels
        high_quality_idx = np.where(y_test_array >= 8)[0]
        medium_quality_idx = np.where((y_test_array >= 6) & (y_test_array < 8))[0]
        low_quality_idx = np.where(y_test_array < 6)[0]

        samples_to_plot = {}
        if len(high_quality_idx) > 0:
            samples_to_plot['高质量 (≥8分)'] = high_quality_idx[0]
        if len(medium_quality_idx) > 0:
            samples_to_plot['中等质量 (6-8分)'] = medium_quality_idx[0]
        if len(low_quality_idx) > 0:
            samples_to_plot['低质量 (<6分)'] = low_quality_idx[0]

        # Generate waterfall plots
        fig, axes = plt.subplots(len(samples_to_plot), 1, figsize=(14, 5*len(samples_to_plot)))
        if len(samples_to_plot) == 1:
            axes = [axes]

        for idx, (quality_level, sample_idx) in enumerate(samples_to_plot.items()):
            plt.sca(axes[idx])
            actual_quality = y_test_array[sample_idx]
            shap.waterfall_plot(
                shap.Explanation(
                    values=self.analyzer.shap_values_reg[sample_idx],
                    base_values=self.analyzer.explainer_reg.expected_value,
                    data=self.analyzer.X_test_reg_sample.iloc[sample_idx].values,
                    feature_names=self.data_loader.feature_names_reg
                ),
                show=False,
                max_display=15
            )
            axes[idx].set_title(f'Waterfall Plot - {quality_level} (实际值: {actual_quality:.2f})',
                              fontsize=12)

        plt.tight_layout()
        self.save_figure('shap_waterfall_regression.png')

    def generate_all_visualizations(self):
        """生成所有可视化"""
        print("\n" + "="*80)
        print("开始生成SHAP可视化图表")
        print("="*80)

        # 分类模型
        self.plot_classification_summary()
        self.plot_classification_bar()
        self.plot_classification_dependence()
        self.plot_classification_force_waterfall()

        # 回归模型
        self.plot_regression_summary()
        self.plot_regression_bar()
        self.plot_regression_dependence()
        self.plot_regression_waterfall()

        print(f"\n✓ 共生成 {self.viz_count} 张可视化图表")
        print(f"✓ 保存位置: {VIZ_PATH}")

# ==================== 4. 主执行函数 ====================

def main():
    """主执行函数"""
    try:
        # 加载数据和模型
        print("\n" + "="*80)
        print("第一阶段: 数据和模型加载")
        print("="*80)

        loader = DataLoader()
        loader.load_classification_model()
        loader.load_regression_model()
        loader.load_classification_data()
        loader.load_regression_data()

        # 创建SHAP分析器
        print("\n" + "="*80)
        print("第二阶段: SHAP分析器初始化")
        print("="*80)

        analyzer = SHAPAnalyzer(loader)
        analyzer.create_classification_explainer(sample_size=150)
        analyzer.create_regression_explainer(sample_size=150)

        # 生成可视化
        print("\n" + "="*80)
        print("第三阶段: 生成SHAP可视化")
        print("="*80)

        visualizer = SHAPVisualizer(analyzer, loader)
        visualizer.generate_all_visualizations()

        print("\n" + "="*80)
        print("SHAP分析完成!")
        print("="*80)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"可视化文件位置: {VIZ_PATH}")
        print("="*80)

        return loader, analyzer, visualizer

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

if __name__ == "__main__":
    loader, analyzer, visualizer = main()
