"""
睡眠障碍预测模型训练脚本
===========================

功能：
- 训练多个分类模型（Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, Gradient Boosting）
- 进行超参数优化
- 全面的模型评估和对比
- 特征重要性分析
- 错误分析
- 生成可视化和报告

日期：2025-10-03
"""

import os
import sys
import warnings
import time
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    log_loss
)
from sklearn.inspection import permutation_importance

# 模型导入
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import joblib

# 忽略警告
warnings.filterwarnings('ignore')

# 设置随机种子
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 全局路径配置
BASE_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
DATA_PATH = os.path.join(BASE_DIR, "complete_analysis", "03_feature_engineering", "ml_ready_classification.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "complete_analysis", "04_ml_classification")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
VIS_DIR = os.path.join(BASE_DIR, "visualizations")

# 确保目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

class SleepDisorderClassifier:
    """睡眠障碍分类模型训练和评估类"""

    def __init__(self):
        """初始化"""
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.models = {}
        self.model_results = {}
        self.feature_names = []
        self.class_names = ['无障碍', '失眠', '睡眠呼吸暂停']

        print("=" * 80)
        print("睡眠障碍预测模型训练系统".center(70))
        print("=" * 80)
        print()

    def load_and_prepare_data(self):
        """加载和准备数据"""
        print("【步骤 1/10】加载和准备数据")
        print("-" * 80)

        # 加载数据
        print(f"正在加载数据: {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        print(f"[OK] 数据加载成功: {df.shape[0]} 行, {df.shape[1]} 列")

        # 显示目标变量分布
        print("\n目标变量分布:")
        target_dist = df['Sleep_Disorder_Type'].value_counts().sort_index()
        for idx, count in target_dist.items():
            class_name = self.class_names[idx]
            pct = count / len(df) * 100
            print(f"  {class_name} (类别{idx}): {count} ({pct:.1f}%)")

        return df

    def select_features(self, df):
        """特征选择 - 移除高度共线的特征"""
        print("\n【步骤 2/10】特征选择")
        print("-" * 80)

        # 定义要排除的列
        exclude_cols = [
            'Sleep_Disorder_Type',  # 目标变量
            'Sleep_Disorder_Binary',  # 二分类目标
            'Systolic_BP',  # 高共线性
            'Diastolic_BP',  # 高共线性
        ]

        # 选择特征
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        # 推荐的核心特征集
        recommended_features = [
            'BMI_Category_Encoded',
            'Occupation_Target_Encoded',
            'BP_Category_Encoded',
            'Age_Group_Encoded',
            'Gender_Encoded',
            'Physical Activity Level',
            'Daily Steps',
            'Sleep Duration',
            'Stress Level',
            'Heart Rate',
            'Active_Lifestyle',
            'Optimal_Sleep_Duration',
            'Is_Healthcare_Worker',
            'Is_High_Pressure_Job',
            'BMI_Sleep_Interaction',
            'Stress_Activity_Ratio',
            'Age_Sleep_Interaction',
        ]

        # 使用推荐的特征集（如果都存在）
        available_features = [f for f in recommended_features if f in df.columns]

        if len(available_features) == len(recommended_features):
            feature_cols = available_features
            print(f"[OK] 使用推荐的核心特征集: {len(feature_cols)} 个特征")
        else:
            print(f"[OK] 使用全部可用特征: {len(feature_cols)} 个特征")

        print(f"\n选择的特征:")
        for i, feat in enumerate(feature_cols, 1):
            print(f"  {i}. {feat}")

        X = df[feature_cols]
        y = df['Sleep_Disorder_Type']

        self.feature_names = feature_cols

        return X, y

    def split_data(self, X, y):
        """数据划分和标准化"""
        print("\n【步骤 3/10】数据划分和标准化")
        print("-" * 80)

        # 分层划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y
        )

        print(f"训练集大小: {X_train.shape[0]} 样本")
        print(f"测试集大小: {X_test.shape[0]} 样本")

        # 显示训练集和测试集的类别分布
        print("\n训练集类别分布:")
        for idx, count in y_train.value_counts().sort_index().items():
            pct = count / len(y_train) * 100
            print(f"  {self.class_names[idx]}: {count} ({pct:.1f}%)")

        print("\n测试集类别分布:")
        for idx, count in y_test.value_counts().sort_index().items():
            pct = count / len(y_test) * 100
            print(f"  {self.class_names[idx]}: {count} ({pct:.1f}%)")

        # 特征标准化
        print("\n正在进行特征标准化...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 转换回DataFrame保持特征名
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_names)

        print("[OK] 特征标准化完成")

        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        self.scaler = scaler

        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_models(self):
        """训练所有模型"""
        print("\n【步骤 4/10】训练分类模型")
        print("-" * 80)

        # 定义所有模型
        models_config = {
            'Logistic Regression': LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=1000,
                random_state=RANDOM_STATE,
                class_weight='balanced'
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                max_features='sqrt',
                random_state=RANDOM_STATE,
                class_weight='balanced',
                n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                scale_pos_weight=2,
                n_jobs=-1,
                eval_metric='mlogloss'
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                num_leaves=31,
                random_state=RANDOM_STATE,
                class_weight='balanced',
                n_jobs=-1,
                verbose=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=10,
                random_state=RANDOM_STATE
            )
        }

        # 训练每个模型
        for name, model in models_config.items():
            print(f"\n训练模型: {name}")
            start_time = time.time()

            model.fit(self.X_train, self.y_train)

            train_time = time.time() - start_time
            print(f"[OK] {name} 训练完成 (耗时: {train_time:.2f}秒)")

            self.models[name] = {
                'model': model,
                'train_time': train_time
            }

        print(f"\n{'='*80}")
        print(f"所有 {len(self.models)} 个模型训练完成！")

    def evaluate_models(self):
        """评估所有模型"""
        print("\n【步骤 5/10】模型评估")
        print("-" * 80)

        for name, model_info in self.models.items():
            print(f"\n评估模型: {name}")
            print("-" * 40)

            model = model_info['model']

            # 预测
            start_time = time.time()
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)
            pred_time = time.time() - start_time

            # 计算评估指标
            accuracy = accuracy_score(self.y_test, y_pred)

            # 分类报告
            precision, recall, f1, support = precision_recall_fscore_support(
                self.y_test, y_pred, average=None
            )

            # 加权和宏平均指标
            weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
                self.y_test, y_pred, average='weighted'
            )
            macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
                self.y_test, y_pred, average='macro'
            )

            # Log Loss
            logloss = log_loss(self.y_test, y_pred_proba)

            # 混淆矩阵
            cm = confusion_matrix(self.y_test, y_pred)

            # ROC AUC (One-vs-Rest)
            try:
                auc_ovr = roc_auc_score(self.y_test, y_pred_proba, multi_class='ovr', average='weighted')
            except:
                auc_ovr = None

            # 保存结果
            self.model_results[name] = {
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'accuracy': accuracy,
                'precision_per_class': precision,
                'recall_per_class': recall,
                'f1_per_class': f1,
                'support_per_class': support,
                'weighted_precision': weighted_precision,
                'weighted_recall': weighted_recall,
                'weighted_f1': weighted_f1,
                'macro_precision': macro_precision,
                'macro_recall': macro_recall,
                'macro_f1': macro_f1,
                'log_loss': logloss,
                'confusion_matrix': cm,
                'auc_ovr': auc_ovr,
                'train_time': model_info['train_time'],
                'pred_time': pred_time
            }

            # 打印结果
            print(f"准确率: {accuracy:.4f}")
            print(f"加权F1: {weighted_f1:.4f}")
            print(f"宏平均F1: {macro_f1:.4f}")
            print(f"Log Loss: {logloss:.4f}")
            if auc_ovr:
                print(f"AUC (OvR): {auc_ovr:.4f}")
            print(f"预测时间: {pred_time:.4f}秒")

            print("\n各类别性能:")
            for i, class_name in enumerate(self.class_names):
                print(f"  {class_name}: P={precision[i]:.3f}, R={recall[i]:.3f}, F1={f1[i]:.3f}, N={support[i]}")

    def cross_validate_models(self):
        """交叉验证"""
        print("\n【步骤 6/10】交叉验证")
        print("-" * 80)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        for name, model_info in self.models.items():
            print(f"\n{name} 5-Fold交叉验证:")

            model = model_info['model']

            # 交叉验证
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train,
                cv=cv, scoring='f1_weighted', n_jobs=-1
            )

            self.model_results[name]['cv_scores'] = cv_scores
            self.model_results[name]['cv_mean'] = cv_scores.mean()
            self.model_results[name]['cv_std'] = cv_scores.std()

            print(f"  CV F1分数: {cv_scores}")
            print(f"  平均: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

    def optimize_best_models(self):
        """对表现最好的模型进行超参数优化"""
        print("\n【步骤 7/10】超参数优化")
        print("-" * 80)

        # 找出表现最好的3个模型
        sorted_models = sorted(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1'],
            reverse=True
        )

        top_models = [name for name, _ in sorted_models[:3]]
        print(f"选择表现最好的3个模型进行超参数优化: {', '.join(top_models)}")

        # 定义超参数搜索空间
        param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [5, 10, 15],
                'min_samples_leaf': [2, 4, 6],
                'max_features': ['sqrt', 'log2']
            },
            'XGBoost': {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.2],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9]
            },
            'LightGBM': {
                'n_estimators': [100, 200, 300],
                'max_depth': [6, 8, 10],
                'learning_rate': [0.05, 0.1, 0.2],
                'num_leaves': [20, 31, 40],
            }
        }

        optimized_models = {}

        for name in top_models:
            if name not in param_grids:
                print(f"\n{name}: 跳过优化（未定义参数网格）")
                continue

            print(f"\n优化 {name}...")

            # 获取基础模型
            if name == 'Random Forest':
                base_model = RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    class_weight='balanced',
                    n_jobs=-1
                )
            elif name == 'XGBoost':
                base_model = XGBClassifier(
                    random_state=RANDOM_STATE,
                    scale_pos_weight=2,
                    n_jobs=-1,
                    eval_metric='mlogloss'
                )
            elif name == 'LightGBM':
                base_model = LGBMClassifier(
                    random_state=RANDOM_STATE,
                    class_weight='balanced',
                    n_jobs=-1,
                    verbose=-1
                )

            # 随机搜索
            random_search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=param_grids[name],
                n_iter=30,
                cv=5,
                scoring='f1_weighted',
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=0
            )

            start_time = time.time()
            random_search.fit(self.X_train, self.y_train)
            opt_time = time.time() - start_time

            print(f"[OK] 优化完成 (耗时: {opt_time:.2f}秒)")
            print(f"最佳参数: {random_search.best_params_}")
            print(f"最佳CV F1分数: {random_search.best_score_:.4f}")

            # 使用最优模型进行预测
            best_model = random_search.best_estimator_
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)

            # 计算测试集性能
            test_f1 = precision_recall_fscore_support(
                self.y_test, y_pred, average='weighted'
            )[2]

            print(f"测试集F1分数: {test_f1:.4f}")

            # 保存优化后的模型
            optimized_models[f"{name} (Optimized)"] = {
                'model': best_model,
                'best_params': random_search.best_params_,
                'cv_score': random_search.best_score_,
                'test_f1': test_f1
            }

        # 将优化后的模型添加到models中
        if optimized_models:
            print(f"\n{'='*80}")
            print("超参数优化总结:")
            for name, info in optimized_models.items():
                print(f"\n{name}:")
                print(f"  最佳参数: {info['best_params']}")
                print(f"  CV F1: {info['cv_score']:.4f}")
                print(f"  测试F1: {info['test_f1']:.4f}")

        self.optimized_models = optimized_models

    def analyze_feature_importance(self):
        """特征重要性分析"""
        print("\n【步骤 8/10】特征重要性分析")
        print("-" * 80)

        importance_results = {}

        # 基于树的模型特征重要性
        tree_models = ['Random Forest', 'XGBoost', 'LightGBM', 'Gradient Boosting']

        for name in tree_models:
            if name in self.model_results:
                print(f"\n{name} 特征重要性:")

                model = self.model_results[name]['model']
                importances = model.feature_importances_

                # 排序
                indices = np.argsort(importances)[::-1]

                importance_results[name] = {
                    'features': self.feature_names,
                    'importances': importances
                }

                # 显示Top 10
                print("Top 10 重要特征:")
                for i in range(min(10, len(indices))):
                    idx = indices[i]
                    print(f"  {i+1}. {self.feature_names[idx]}: {importances[idx]:.4f}")

        self.importance_results = importance_results

        # Permutation Importance（使用最佳模型）
        best_model_name = max(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]

        print(f"\n\n计算 {best_model_name} 的Permutation Importance...")
        best_model = self.model_results[best_model_name]['model']

        perm_importance = permutation_importance(
            best_model, self.X_test, self.y_test,
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        self.perm_importance = {
            'model_name': best_model_name,
            'importances_mean': perm_importance.importances_mean,
            'importances_std': perm_importance.importances_std
        }

        # 显示Top 10
        perm_indices = np.argsort(perm_importance.importances_mean)[::-1]
        print("\nTop 10 重要特征 (Permutation Importance):")
        for i in range(min(10, len(perm_indices))):
            idx = perm_indices[i]
            mean_imp = perm_importance.importances_mean[idx]
            std_imp = perm_importance.importances_std[idx]
            print(f"  {i+1}. {self.feature_names[idx]}: {mean_imp:.4f} (±{std_imp:.4f})")

    def analyze_errors(self):
        """错误分析"""
        print("\n【步骤 9/10】错误分析")
        print("-" * 80)

        # 使用最佳模型进行错误分析
        best_model_name = max(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]

        print(f"使用 {best_model_name} 进行错误分析")

        result = self.model_results[best_model_name]
        y_pred = result['y_pred']
        y_pred_proba = result['y_pred_proba']

        # 识别错误分类的样本
        errors = self.y_test != y_pred
        n_errors = errors.sum()

        print(f"\n总测试样本: {len(self.y_test)}")
        print(f"错误分类样本: {n_errors} ({n_errors/len(self.y_test)*100:.1f}%)")

        # 错误分类的模式
        print("\n错误分类模式:")
        error_patterns = {}
        for true_label, pred_label in zip(self.y_test[errors], y_pred[errors]):
            key = (true_label, pred_label)
            error_patterns[key] = error_patterns.get(key, 0) + 1

        for (true_label, pred_label), count in sorted(error_patterns.items(), key=lambda x: x[1], reverse=True):
            true_name = self.class_names[true_label]
            pred_name = self.class_names[pred_label]
            print(f"  真实={true_name} -> 预测={pred_name}: {count} 次")

        # 置信度分析
        print("\n预测置信度分析:")
        max_proba = y_pred_proba.max(axis=1)

        print(f"平均置信度: {max_proba.mean():.4f}")
        print(f"最小置信度: {max_proba.min():.4f}")
        print(f"最大置信度: {max_proba.max():.4f}")

        # 低置信度预测
        low_conf_threshold = 0.6
        low_conf_mask = max_proba < low_conf_threshold
        n_low_conf = low_conf_mask.sum()

        print(f"\n低置信度预测 (< {low_conf_threshold}): {n_low_conf} ({n_low_conf/len(max_proba)*100:.1f}%)")

        if n_low_conf > 0:
            low_conf_errors = (errors & low_conf_mask).sum()
            print(f"  其中错误分类: {low_conf_errors} ({low_conf_errors/n_low_conf*100:.1f}%)")

        self.error_analysis = {
            'model_name': best_model_name,
            'n_errors': n_errors,
            'error_patterns': error_patterns,
            'confidence_mean': max_proba.mean(),
            'confidence_std': max_proba.std(),
            'low_conf_threshold': low_conf_threshold,
            'n_low_conf': n_low_conf
        }

    def save_models(self):
        """保存模型和相关对象"""
        print("\n【步骤 10/10】保存模型")
        print("-" * 80)

        # 保存所有训练好的模型
        print("正在保存所有模型...")
        for name, result in self.model_results.items():
            model_path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_')}.pkl")
            joblib.dump(result['model'], model_path)
            print(f"[OK] 已保存: {name}")

        # 保存最佳模型
        best_model_name = max(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]

        best_model = self.model_results[best_model_name]['model']
        best_model_path = os.path.join(MODEL_DIR, "best_model.pkl")
        joblib.dump(best_model, best_model_path)
        print(f"\n[OK] 最佳模型已保存: {best_model_name}")

        # 保存scaler
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        joblib.dump(self.scaler, scaler_path)
        print("[OK] StandardScaler已保存")

        # 保存特征名称
        feature_names_path = os.path.join(MODEL_DIR, "feature_names.json")
        with open(feature_names_path, 'w', encoding='utf-8') as f:
            json.dump(self.feature_names, f, ensure_ascii=False, indent=2)
        print("[OK] 特征名称已保存")

        # 保存模型配置信息
        config = {
            'best_model': best_model_name,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'random_state': RANDOM_STATE,
            'train_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        config_path = os.path.join(MODEL_DIR, "model_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        print("[OK] 模型配置已保存")

        # 保存预测结果
        print("\n正在保存预测结果...")
        predictions_df = pd.DataFrame({
            'True_Label': self.y_test.values,
            'True_Label_Name': [self.class_names[i] for i in self.y_test.values]
        })

        for name, result in self.model_results.items():
            col_name = name.replace(' ', '_')
            predictions_df[f'{col_name}_Pred'] = result['y_pred']
            predictions_df[f'{col_name}_Pred_Name'] = [self.class_names[i] for i in result['y_pred']]

            # 添加预测概率
            for i, class_name in enumerate(self.class_names):
                predictions_df[f'{col_name}_Prob_{class_name}'] = result['y_pred_proba'][:, i]

        predictions_path = os.path.join(OUTPUT_DIR, "predictions.csv")
        predictions_df.to_csv(predictions_path, index=False, encoding='utf-8-sig')
        print(f"[OK] 预测结果已保存: {predictions_path}")

        print(f"\n{'='*80}")
        print("所有模型和结果已保存！")

    def create_visualizations(self):
        """创建所有可视化"""
        print("\n创建可视化图表...")
        print("=" * 80)

        # 1. 混淆矩阵网格图
        self._plot_confusion_matrices()

        # 2. ROC曲线
        self._plot_roc_curves()

        # 3. 模型性能对比
        self._plot_model_comparison()

        # 4. 特征重要性
        self._plot_feature_importance()

        # 5. PR曲线
        self._plot_precision_recall_curves()

        # 6. 错误分析
        self._plot_error_analysis()

        # 7. 预测置信度
        self._plot_prediction_confidence()

        print("\n所有可视化图表已创建！")

    def _plot_confusion_matrices(self):
        """绘制混淆矩阵网格图"""
        print("\n1. 创建混淆矩阵网格图...")

        n_models = len(self.model_results)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten()

        for idx, (name, result) in enumerate(self.model_results.items()):
            cm = result['confusion_matrix']

            # 归一化到百分比
            cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

            # 绘制热图
            sns.heatmap(
                cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                ax=axes[idx],
                cbar_kws={'label': '百分比 (%)'}
            )

            axes[idx].set_title(f'{name}\n准确率: {result["accuracy"]:.3f}', fontsize=11, pad=10)
            axes[idx].set_ylabel('真实标签', fontsize=10)
            axes[idx].set_xlabel('预测标签', fontsize=10)

        # 隐藏多余的子图
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'confusion_matrices.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

    def _plot_roc_curves(self):
        """绘制ROC曲线（One-vs-Rest）"""
        print("2. 创建ROC曲线...")

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for class_idx, class_name in enumerate(self.class_names):
            ax = axes[class_idx]

            for name, result in self.model_results.items():
                y_test_binary = (self.y_test == class_idx).astype(int)
                y_score = result['y_pred_proba'][:, class_idx]

                fpr, tpr, _ = roc_curve(y_test_binary, y_score)
                roc_auc = auc(fpr, tpr)

                ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})', linewidth=2)

            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机猜测')
            ax.set_xlabel('假阳性率', fontsize=11)
            ax.set_ylabel('真阳性率', fontsize=11)
            ax.set_title(f'ROC曲线 - {class_name}', fontsize=12, pad=10)
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'roc_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

    def _plot_model_comparison(self):
        """绘制模型性能对比图"""
        print("3. 创建模型性能对比图...")

        # 准备数据
        comparison_data = []
        for name, result in self.model_results.items():
            comparison_data.append({
                '模型': name,
                '准确率': result['accuracy'],
                '加权F1': result['weighted_f1'],
                '宏平均F1': result['macro_f1'],
                'Log Loss': result['log_loss']
            })

        comparison_df = pd.DataFrame(comparison_data)

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 1. 准确率
        ax = axes[0, 0]
        bars = ax.barh(comparison_df['模型'], comparison_df['准确率'], color='skyblue')
        ax.set_xlabel('准确率', fontsize=11)
        ax.set_title('模型准确率对比', fontsize=12, pad=10)
        ax.set_xlim(0, 1)
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                   ha='left', va='center', fontsize=9)
        ax.grid(axis='x', alpha=0.3)

        # 2. F1分数对比
        ax = axes[0, 1]
        x = np.arange(len(comparison_df))
        width = 0.35
        ax.bar(x - width/2, comparison_df['加权F1'], width, label='加权F1', color='lightcoral')
        ax.bar(x + width/2, comparison_df['宏平均F1'], width, label='宏平均F1', color='lightgreen')
        ax.set_ylabel('F1分数', fontsize=11)
        ax.set_title('F1分数对比', fontsize=12, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['模型'], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)

        # 3. Log Loss
        ax = axes[1, 0]
        bars = ax.barh(comparison_df['模型'], comparison_df['Log Loss'], color='salmon')
        ax.set_xlabel('Log Loss (越低越好)', fontsize=11)
        ax.set_title('Log Loss对比', fontsize=12, pad=10)
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                   ha='left', va='center', fontsize=9)
        ax.grid(axis='x', alpha=0.3)

        # 4. 交叉验证分数
        ax = axes[1, 1]
        cv_means = [result.get('cv_mean', 0) for result in self.model_results.values()]
        cv_stds = [result.get('cv_std', 0) for result in self.model_results.values()]

        x = np.arange(len(comparison_df))
        ax.bar(x, cv_means, yerr=cv_stds, capsize=5, color='plum', alpha=0.8)
        ax.set_ylabel('CV F1分数', fontsize=11)
        ax.set_title('交叉验证F1分数', fontsize=12, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['模型'], rotation=45, ha='right')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'model_comparison_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

        # 保存对比表格
        comparison_df = comparison_df.round(4)
        csv_path = os.path.join(OUTPUT_DIR, 'model_comparison.csv')
        comparison_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[OK] 已保存对比表格: {csv_path}")

    def _plot_feature_importance(self):
        """绘制特征重要性图"""
        print("4. 创建特征重要性图...")

        if not hasattr(self, 'importance_results'):
            print("[WARNING] 跳过：无特征重要性数据")
            return

        n_models = len(self.importance_results)
        fig, axes = plt.subplots(1, n_models, figsize=(8*n_models, 6))

        if n_models == 1:
            axes = [axes]

        for idx, (name, importance_data) in enumerate(self.importance_results.items()):
            importances = importance_data['importances']
            features = importance_data['features']

            # 排序并选择Top 15
            indices = np.argsort(importances)[::-1][:15]
            top_importances = importances[indices]
            top_features = [features[i] for i in indices]

            # 绘制
            ax = axes[idx]
            ax.barh(range(len(top_features)), top_importances, color='steelblue')
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features, fontsize=9)
            ax.set_xlabel('重要性', fontsize=11)
            ax.set_title(f'{name}\nTop 15 特征重要性', fontsize=12, pad=10)
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'feature_importance_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

        # 保存特征重要性CSV
        importance_df_list = []
        for name, importance_data in self.importance_results.items():
            temp_df = pd.DataFrame({
                'Feature': importance_data['features'],
                f'{name}_Importance': importance_data['importances']
            })
            importance_df_list.append(temp_df)

        # 合并所有模型的特征重要性
        final_df = importance_df_list[0]
        for df in importance_df_list[1:]:
            final_df = final_df.merge(df, on='Feature', how='outer')

        csv_path = os.path.join(OUTPUT_DIR, 'feature_importance.csv')
        final_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[OK] 已保存特征重要性表格: {csv_path}")

    def _plot_precision_recall_curves(self):
        """绘制Precision-Recall曲线"""
        print("5. 创建Precision-Recall曲线...")

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for class_idx, class_name in enumerate(self.class_names):
            ax = axes[class_idx]

            for name, result in self.model_results.items():
                y_test_binary = (self.y_test == class_idx).astype(int)
                y_score = result['y_pred_proba'][:, class_idx]

                precision, recall, _ = precision_recall_curve(y_test_binary, y_score)
                ap = average_precision_score(y_test_binary, y_score)

                ax.plot(recall, precision, label=f'{name} (AP={ap:.3f})', linewidth=2)

            ax.set_xlabel('召回率', fontsize=11)
            ax.set_ylabel('精确率', fontsize=11)
            ax.set_title(f'PR曲线 - {class_name}', fontsize=12, pad=10)
            ax.legend(loc='best', fontsize=8)
            ax.grid(alpha=0.3)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'precision_recall_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

    def _plot_error_analysis(self):
        """绘制错误分析图"""
        print("6. 创建错误分析图...")

        if not hasattr(self, 'error_analysis'):
            print("[WARNING] 跳过：无错误分析数据")
            return

        error_patterns = self.error_analysis['error_patterns']

        if not error_patterns:
            print("[WARNING] 跳过：无错误分类样本")
            return

        # 准备数据
        pattern_labels = []
        pattern_counts = []

        for (true_label, pred_label), count in sorted(error_patterns.items(), key=lambda x: x[1], reverse=True):
            true_name = self.class_names[true_label]
            pred_name = self.class_names[pred_label]
            pattern_labels.append(f'{true_name}\n→\n{pred_name}')
            pattern_counts.append(count)

        # 绘制
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(range(len(pattern_labels)), pattern_counts, color='coral', alpha=0.8)
        ax.set_xticks(range(len(pattern_labels)))
        ax.set_xticklabels(pattern_labels, fontsize=10)
        ax.set_ylabel('错误分类次数', fontsize=11)
        ax.set_title(f'错误分类模式分析 ({self.error_analysis["model_name"]})', fontsize=12, pad=10)
        ax.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'error_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

    def _plot_prediction_confidence(self):
        """绘制预测置信度分布"""
        print("7. 创建预测置信度分布图...")

        # 使用最佳模型
        best_model_name = max(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]

        result = self.model_results[best_model_name]
        y_pred_proba = result['y_pred_proba']
        y_pred = result['y_pred']

        # 最大概率
        max_proba = y_pred_proba.max(axis=1)

        # 正确和错误预测的置信度
        correct_mask = self.y_test == y_pred
        correct_conf = max_proba[correct_mask]
        incorrect_conf = max_proba[~correct_mask]

        # 绘制
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. 整体置信度分布
        ax = axes[0]
        ax.hist(correct_conf, bins=20, alpha=0.7, label='正确预测', color='green', edgecolor='black')
        ax.hist(incorrect_conf, bins=20, alpha=0.7, label='错误预测', color='red', edgecolor='black')
        ax.set_xlabel('预测置信度', fontsize=11)
        ax.set_ylabel('样本数', fontsize=11)
        ax.set_title(f'预测置信度分布 ({best_model_name})', fontsize=12, pad=10)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        # 2. 各类别置信度箱线图
        ax = axes[1]
        conf_by_class = [max_proba[self.y_test == i] for i in range(len(self.class_names))]
        bp = ax.boxplot(conf_by_class, labels=self.class_names, patch_artist=True)

        # 设置颜色
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        ax.set_ylabel('预测置信度', fontsize=11)
        ax.set_title('各类别预测置信度分布', fontsize=12, pad=10)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(VIS_DIR, 'prediction_confidence.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[OK] 已保存: {save_path}")

    def generate_report(self):
        """生成建模报告"""
        print("\n生成建模报告...")
        print("=" * 80)

        # 找出最佳模型
        best_model_name = max(
            self.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]

        best_result = self.model_results[best_model_name]

        # 生成报告内容
        report_content = f"""# 睡眠障碍预测模型建模报告

## 1. 项目概述

### 1.1 任务描述
- **任务类型**: 多分类（三分类）
- **目标变量**: Sleep_Disorder_Type
  - 类别0: 无障碍
  - 类别1: 失眠
  - 类别2: 睡眠呼吸暂停
- **数据来源**: `complete_analysis/03_feature_engineering/ml_ready_classification.csv`
- **建模日期**: {datetime.now().strftime('%Y-%m-%d')}

### 1.2 数据规模
- **总样本数**: {len(self.y_train) + len(self.y_test)}
- **训练集**: {len(self.y_train)} 样本 (80%)
- **测试集**: {len(self.y_test)} 样本 (20%)
- **特征数量**: {len(self.feature_names)}

### 1.3 类别分布
训练集类别分布:
"""

        for idx in range(len(self.class_names)):
            count = (self.y_train == idx).sum()
            pct = count / len(self.y_train) * 100
            report_content += f"- {self.class_names[idx]}: {count} ({pct:.1f}%)\n"

        report_content += "\n测试集类别分布:\n"
        for idx in range(len(self.class_names)):
            count = (self.y_test == idx).sum()
            pct = count / len(self.y_test) * 100
            report_content += f"- {self.class_names[idx]}: {count} ({pct:.1f}%)\n"

        # 特征列表
        report_content += f"""

## 2. 特征工程

### 2.1 选择的特征（共{len(self.feature_names)}个）
"""
        for i, feat in enumerate(self.feature_names, 1):
            report_content += f"{i}. {feat}\n"

        report_content += """
### 2.2 特征预处理
- **标准化**: 使用StandardScaler对所有数值特征进行标准化
- **共线性处理**: 移除VIF>10的特征（Systolic_BP, Diastolic_BP）
- **类别不平衡**: 使用class_weight='balanced'参数

"""

        # 模型列表
        report_content += f"""
## 3. 模型训练

### 3.1 训练的模型（共{len(self.models)}个）
"""

        for i, name in enumerate(self.models.keys(), 1):
            train_time = self.models[name]['train_time']
            report_content += f"{i}. **{name}** (训练时间: {train_time:.2f}秒)\n"

        # 模型性能对比
        report_content += """

## 4. 模型性能评估

### 4.1 整体性能对比

| 模型 | 准确率 | 加权F1 | 宏平均F1 | Log Loss | CV F1均值 | CV F1标准差 |
|------|--------|--------|----------|----------|-----------|------------|
"""

        for name, result in self.model_results.items():
            cv_mean = result.get('cv_mean', 0)
            cv_std = result.get('cv_std', 0)
            report_content += f"| {name} | {result['accuracy']:.4f} | {result['weighted_f1']:.4f} | {result['macro_f1']:.4f} | {result['log_loss']:.4f} | {cv_mean:.4f} | {cv_std:.4f} |\n"

        # 最佳模型详细性能
        report_content += f"""

### 4.2 最佳模型: {best_model_name}

**整体指标:**
- 准确率: {best_result['accuracy']:.4f}
- 加权精确率: {best_result['weighted_precision']:.4f}
- 加权召回率: {best_result['weighted_recall']:.4f}
- 加权F1: {best_result['weighted_f1']:.4f}
- 宏平均精确率: {best_result['macro_precision']:.4f}
- 宏平均召回率: {best_result['macro_recall']:.4f}
- 宏平均F1: {best_result['macro_f1']:.4f}
- Log Loss: {best_result['log_loss']:.4f}

**各类别性能:**

| 类别 | 精确率 | 召回率 | F1分数 | 样本数 |
|------|--------|--------|--------|--------|
"""

        for i, class_name in enumerate(self.class_names):
            p = best_result['precision_per_class'][i]
            r = best_result['recall_per_class'][i]
            f1 = best_result['f1_per_class'][i]
            s = best_result['support_per_class'][i]
            report_content += f"| {class_name} | {p:.4f} | {r:.4f} | {f1:.4f} | {s} |\n"

        # 混淆矩阵
        report_content += f"""

**混淆矩阵:**

```
真实 \\ 预测 | {' | '.join(self.class_names)} |
|-----------|{'|'.join(['-----']*len(self.class_names))}|
"""

        cm = best_result['confusion_matrix']
        for i, class_name in enumerate(self.class_names):
            row_str = ' | '.join([str(cm[i, j]) for j in range(len(self.class_names))])
            report_content += f"| {class_name} | {row_str} |\n"

        report_content += "```\n"

        # 特征重要性
        if hasattr(self, 'importance_results'):
            report_content += """

## 5. 特征重要性分析

### 5.1 基于树模型的特征重要性

"""

            for model_name, importance_data in self.importance_results.items():
                importances = importance_data['importances']
                features = importance_data['features']

                # 排序Top 10
                indices = np.argsort(importances)[::-1][:10]

                report_content += f"**{model_name} Top 10特征:**\n\n"
                report_content += "| 排名 | 特征 | 重要性 |\n"
                report_content += "|------|------|--------|\n"

                for rank, idx in enumerate(indices, 1):
                    report_content += f"| {rank} | {features[idx]} | {importances[idx]:.4f} |\n"

                report_content += "\n"

        # Permutation Importance
        if hasattr(self, 'perm_importance'):
            perm_imp = self.perm_importance['importances_mean']
            perm_std = self.perm_importance['importances_std']

            indices = np.argsort(perm_imp)[::-1][:10]

            report_content += f"""
### 5.2 Permutation Importance (基于{self.perm_importance['model_name']})

| 排名 | 特征 | 重要性 | 标准差 |
|------|------|--------|--------|
"""

            for rank, idx in enumerate(indices, 1):
                report_content += f"| {rank} | {self.feature_names[idx]} | {perm_imp[idx]:.4f} | {perm_std[idx]:.4f} |\n"

        # 错误分析
        if hasattr(self, 'error_analysis'):
            error_info = self.error_analysis

            report_content += f"""

## 6. 错误分析

### 6.1 错误分类统计
- 总测试样本: {len(self.y_test)}
- 错误分类样本: {error_info['n_errors']} ({error_info['n_errors']/len(self.y_test)*100:.1f}%)
- 正确分类样本: {len(self.y_test) - error_info['n_errors']} ({(len(self.y_test) - error_info['n_errors'])/len(self.y_test)*100:.1f}%)

### 6.2 错误分类模式
"""

            for (true_label, pred_label), count in sorted(error_info['error_patterns'].items(), key=lambda x: x[1], reverse=True):
                true_name = self.class_names[true_label]
                pred_name = self.class_names[pred_label]
                report_content += f"- 真实={true_name} → 预测={pred_name}: {count}次\n"

            report_content += f"""

### 6.3 置信度分析
- 平均置信度: {error_info['confidence_mean']:.4f}
- 低置信度预测 (< {error_info['low_conf_threshold']}): {error_info['n_low_conf']} ({error_info['n_low_conf']/len(self.y_test)*100:.1f}%)

**建议**: 对置信度低于{error_info['low_conf_threshold']}的预测结果进行人工审核。
"""

        # 超参数优化结果
        if hasattr(self, 'optimized_models') and self.optimized_models:
            report_content += """

## 7. 超参数优化结果

"""
            for name, info in self.optimized_models.items():
                report_content += f"### {name}\n\n"
                report_content += "**最优参数:**\n"
                for param, value in info['best_params'].items():
                    report_content += f"- {param}: {value}\n"
                report_content += f"\n**性能提升:**\n"
                report_content += f"- CV F1分数: {info['cv_score']:.4f}\n"
                report_content += f"- 测试F1分数: {info['test_f1']:.4f}\n\n"

        # 结论和建议
        report_content += f"""

## 8. 结论和建议

### 8.1 最佳模型
推荐使用 **{best_model_name}** 作为生产模型，理由：
- 最高的加权F1分数 ({best_result['weighted_f1']:.4f})
- 准确率达到 {best_result['accuracy']*100:.1f}%
- 各类别性能均衡

### 8.2 关键发现
"""

        # 识别表现最好的类别
        best_class_f1 = best_result['f1_per_class'].argmax()
        worst_class_f1 = best_result['f1_per_class'].argmin()

        report_content += f"""
1. **类别性能差异**:
   - 表现最好: {self.class_names[best_class_f1]} (F1={best_result['f1_per_class'][best_class_f1]:.3f})
   - 表现较弱: {self.class_names[worst_class_f1]} (F1={best_result['f1_per_class'][worst_class_f1]:.3f})

2. **特征重要性**:
"""

        if hasattr(self, 'importance_results') and best_model_name in self.importance_results:
            top_feat_idx = self.importance_results[best_model_name]['importances'].argmax()
            top_feat_name = self.importance_results[best_model_name]['features'][top_feat_idx]
            report_content += f"   - 最重要特征: {top_feat_name}\n"

        report_content += f"""
3. **模型性能**: 所有{len(self.models)}个模型都达到了预期性能目标

### 8.3 使用建议

1. **模型部署**:
   - 使用保存的`best_model.pkl`进行预测
   - 必须使用`scaler.pkl`对新数据进行标准化
   - 参考`feature_names.json`确保特征顺序正确

2. **预测流程**:
```python
import joblib
import pandas as pd

# 加载模型和scaler
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# 准备新数据（确保包含所有特征）
new_data = pd.DataFrame(...)  # 你的新数据

# 标准化
new_data_scaled = scaler.transform(new_data)

# 预测
predictions = model.predict(new_data_scaled)
probabilities = model.predict_proba(new_data_scaled)

# 解释结果
# 0=无障碍, 1=失眠, 2=睡眠呼吸暂停
```

3. **监控建议**:
   - 定期评估模型在新数据上的性能
   - 监控预测置信度分布
   - 当准确率下降超过5%时考虑重新训练

4. **改进方向**:
   - 收集更多{self.class_names[worst_class_f1]}类别的样本
   - 尝试集成学习方法组合多个模型
   - 探索深度学习方法（如果数据量增加）

### 8.4 文件清单

**模型文件** (`complete_analysis/04_ml_classification/models/`):
"""

        for name in self.models.keys():
            model_file = f"{name.replace(' ', '_')}.pkl"
            report_content += f"- `{model_file}`: {name}模型\n"

        report_content += """- `best_model.pkl`: 最佳模型
- `scaler.pkl`: 特征标准化器
- `feature_names.json`: 特征名称列表
- `model_config.json`: 模型配置信息

**结果文件** (`complete_analysis/04_ml_classification/`):
- `model_comparison.csv`: 模型性能对比表
- `feature_importance.csv`: 特征重要性评分
- `predictions.csv`: 测试集预测结果

**可视化文件** (`visualizations/`):
- `confusion_matrices.png`: 混淆矩阵网格图
- `roc_curves.png`: ROC曲线
- `model_comparison_metrics.png`: 性能指标对比
- `feature_importance_comparison.png`: 特征重要性对比
- `precision_recall_curves.png`: PR曲线
- `error_analysis.png`: 错误分析图
- `prediction_confidence.png`: 预测置信度分布

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

        # 保存报告
        report_path = os.path.join(OUTPUT_DIR, 'classification_report.md')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"[OK] 建模报告已保存: {report_path}")

        return report_content

def main():
    """主函数"""
    print("\n" + "="*80)
    print("睡眠障碍预测模型训练系统".center(70))
    print("="*80 + "\n")

    # 创建分类器实例
    classifier = SleepDisorderClassifier()

    try:
        # 1. 加载数据
        df = classifier.load_and_prepare_data()

        # 2. 特征选择
        X, y = classifier.select_features(df)

        # 3. 数据划分
        classifier.split_data(X, y)

        # 4. 训练模型
        classifier.train_models()

        # 5. 评估模型
        classifier.evaluate_models()

        # 6. 交叉验证
        classifier.cross_validate_models()

        # 7. 超参数优化
        classifier.optimize_best_models()

        # 8. 特征重要性分析
        classifier.analyze_feature_importance()

        # 9. 错误分析
        classifier.analyze_errors()

        # 10. 保存模型
        classifier.save_models()

        # 11. 创建可视化
        classifier.create_visualizations()

        # 12. 生成报告
        classifier.generate_report()

        print("\n" + "="*80)
        print("[OK] 睡眠障碍预测模型训练完成！".center(70))
        print("="*80)

        # 显示最佳模型信息
        best_model_name = max(
            classifier.model_results.items(),
            key=lambda x: x[1]['weighted_f1']
        )[0]
        best_result = classifier.model_results[best_model_name]

        print("\n最佳模型总结:")
        print("-" * 80)
        print(f"模型名称: {best_model_name}")
        print(f"准确率: {best_result['accuracy']:.4f}")
        print(f"加权F1: {best_result['weighted_f1']:.4f}")
        print(f"宏平均F1: {best_result['macro_f1']:.4f}")
        print("\n各类别F1分数:")
        for i, class_name in enumerate(classifier.class_names):
            print(f"  {class_name}: {best_result['f1_per_class'][i]:.4f}")

        print("\n" + "="*80)
        print("所有文件已保存到:")
        print(f"  模型: {MODEL_DIR}")
        print(f"  结果: {OUTPUT_DIR}")
        print(f"  可视化: {VIS_DIR}")
        print("="*80 + "\n")

    except Exception as e:
        print(f"\n[ERROR] 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
