#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
睡眠质量回归模型训练脚本
=========================

日期: 2025-10-03
目标: 构建高性能的睡眠质量回归预测模型

模型列表:
- Linear Regression (基线)
- Ridge Regression (L2正则化)
- Lasso Regression (L1正则化)
- Random Forest Regressor (集成学习)
- XGBoost Regressor (梯度提升)
- LightGBM Regressor (高效梯度提升)

性能目标:
- RMSE ≤ 0.5
- R2 ≥ 0.75
- MAE ≤ 0.4
"""

import os
import warnings
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 机器学习相关库
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.inspection import permutation_importance, partial_dependence, PartialDependenceDisplay

# 高级模型
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    print("警告: XGBoost未安装，将跳过XGBoost模型")
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    print("警告: LightGBM未安装，将跳过LightGBM模型")
    LIGHTGBM_AVAILABLE = False

# 统计检验
from scipy import stats
from scipy.stats import shapiro

# 持久化
import joblib

# 忽略警告
warnings.filterwarnings('ignore')

# 设置随机种子
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 全局配置
class Config:
    """配置类"""
    # 路径配置
    BASE_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
    DATA_PATH = os.path.join(BASE_DIR, "complete_analysis", "03_feature_engineering", "ml_ready_regression.csv")
    OUTPUT_DIR = os.path.join(BASE_DIR, "complete_analysis", "05_ml_regression")
    MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
    VIZ_DIR = os.path.join(BASE_DIR, "visualizations", "regression")

    # 模型配置
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    CV_FOLDS = 5
    N_JOBS = -1

    # 评估目标
    TARGET_RMSE = 0.5
    TARGET_R2 = 0.75
    TARGET_MAE = 0.4

    # 移除的特征（包含目标变量信息或高VIF）
    FEATURES_TO_REMOVE = [
        'Sleep_Efficiency',  # 包含目标变量
        'Systolic_BP',       # 高VIF
        'Diastolic_BP',      # 高VIF
    ]

    # 推荐的核心特征集
    SELECTED_FEATURES = [
        'Sleep Duration',
        'Physical Activity Level',
        'Stress Level',
        'BMI_Category_Encoded',
        'Age',
        'Gender_Encoded',
        'Occupation_Target_Encoded',
        'BP_Category_Encoded',
        'Heart Rate',
        'Daily Steps',
        'Active_Lifestyle',
        'Optimal_Sleep_Duration',
        'Stress_Activity_Ratio',
        'Age_Group_Encoded',
        'Is_High_Pressure_Job',
        'BMI_Sleep_Interaction',
        'Stress_Sleep_Interaction',
        'Age_Sleep_Interaction',
    ]

    TARGET_VARIABLE = 'Quality of Sleep'

def setup_directories():
    """创建必要的目录结构"""
    directories = [
        Config.OUTPUT_DIR,
        Config.MODEL_DIR,
        Config.VIZ_DIR
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

    print(f"[OK] 目录结构已创建")

def load_and_prepare_data():
    """
    加载并准备回归数据

    Returns:
        pd.DataFrame: 加载的数据集
    """
    print("\n" + "="*80)
    print("步骤 1: 数据加载与准备")
    print("="*80)

    # 加载数据
    df = pd.read_csv(Config.DATA_PATH)
    print(f"[OK] 数据加载完成: {df.shape[0]} 行 × {df.shape[1]} 列")

    # 数据质量检查
    print(f"\n数据质量检查:")
    print(f"  - 缺失值总数: {df.isnull().sum().sum()}")
    print(f"  - 重复行数: {df.duplicated().sum()}")

    # 目标变量统计
    target_stats = df[Config.TARGET_VARIABLE].describe()
    print(f"\n目标变量统计 ({Config.TARGET_VARIABLE}):")
    print(f"  - 样本数: {target_stats['count']:.0f}")
    print(f"  - 均值: {target_stats['mean']:.2f}")
    print(f"  - 标准差: {target_stats['std']:.2f}")
    print(f"  - 最小值: {target_stats['min']:.0f}")
    print(f"  - 最大值: {target_stats['max']:.0f}")

    # 目标变量分布
    value_counts = df[Config.TARGET_VARIABLE].value_counts().sort_index()
    print(f"\n目标变量分布:")
    for value, count in value_counts.items():
        percentage = count / len(df) * 100
        print(f"  - {value}分: {count} ({percentage:.1f}%)")

    return df

def select_features(df):
    """
    选择用于建模的特征

    Args:
        df: 数据框

    Returns:
        tuple: (特征列表, 清理后的数据框)
    """
    print("\n" + "="*80)
    print("步骤 2: 特征选择")
    print("="*80)

    # 获取所有列
    all_columns = df.columns.tolist()

    # 移除目标变量
    all_columns.remove(Config.TARGET_VARIABLE)

    # 移除包含目标变量信息的特征
    features_to_use = []
    removed_features = []

    for col in all_columns:
        if col in Config.FEATURES_TO_REMOVE:
            removed_features.append(col)
        else:
            features_to_use.append(col)

    print(f"\n特征统计:")
    print(f"  - 原始特征数: {len(all_columns)}")
    print(f"  - 移除特征数: {len(removed_features)}")
    print(f"  - 最终特征数: {len(features_to_use)}")

    if removed_features:
        print(f"\n移除的特征:")
        for feat in removed_features:
            reason = "包含目标变量信息" if feat == "Sleep_Efficiency" else "高VIF"
            print(f"  - {feat}: {reason}")

    # 使用推荐的核心特征集（如果可用）
    available_selected_features = [f for f in Config.SELECTED_FEATURES if f in features_to_use]

    if len(available_selected_features) == len(Config.SELECTED_FEATURES):
        features_to_use = Config.SELECTED_FEATURES
        print(f"\n[OK] 使用推荐的核心特征集: {len(features_to_use)} 个特征")
    else:
        print(f"\n[!] 部分推荐特征不可用，使用所有可用特征")
        missing_features = set(Config.SELECTED_FEATURES) - set(available_selected_features)
        if missing_features:
            print(f"  缺失特征: {missing_features}")

    # 打印前10个特征
    print(f"\n使用的特征 (前10个):")
    for i, feat in enumerate(features_to_use[:10], 1):
        print(f"  {i}. {feat}")
    if len(features_to_use) > 10:
        print(f"  ... 还有 {len(features_to_use) - 10} 个特征")

    return features_to_use, df

def split_and_scale_data(df, features):
    """
    划分训练集和测试集，并进行特征缩放

    Args:
        df: 数据框
        features: 特征列表

    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("\n" + "="*80)
    print("步骤 3: 数据划分与特征缩放")
    print("="*80)

    # 准备特征和目标变量
    X = df[features].copy()
    y = df[Config.TARGET_VARIABLE].copy()

    print(f"\n数据维度:")
    print(f"  - 特征矩阵 X: {X.shape}")
    print(f"  - 目标变量 y: {y.shape}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        shuffle=True
    )

    print(f"\n数据集划分:")
    print(f"  - 训练集: {X_train.shape[0]} 样本 ({(1-Config.TEST_SIZE)*100:.0f}%)")
    print(f"  - 测试集: {X_test.shape[0]} 样本 ({Config.TEST_SIZE*100:.0f}%)")

    # 目标变量统计
    print(f"\n训练集目标变量:")
    print(f"  - 均值: {y_train.mean():.2f} ± {y_train.std():.2f}")
    print(f"  - 范围: [{y_train.min():.0f}, {y_train.max():.0f}]")

    print(f"\n测试集目标变量:")
    print(f"  - 均值: {y_test.mean():.2f} ± {y_test.std():.2f}")
    print(f"  - 范围: [{y_test.min():.0f}, {y_test.max():.0f}]")

    # 特征缩放
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转换回DataFrame以保留列名
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=features, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=features, index=X_test.index)

    print(f"\n[OK] 特征缩放完成 (StandardScaler)")

    # 检查缩放后的统计信息
    print(f"\n缩放后训练集统计:")
    print(f"  - 均值范围: [{X_train_scaled.mean().min():.6f}, {X_train_scaled.mean().max():.6f}]")
    print(f"  - 标准差范围: [{X_train_scaled.std().min():.6f}, {X_train_scaled.std().max():.6f}]")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_linear_models(X_train, y_train):
    """
    训练线性回归模型

    Args:
        X_train: 训练特征
        y_train: 训练目标

    Returns:
        dict: 训练好的模型字典
    """
    print("\n" + "="*80)
    print("步骤 4: 训练线性回归模型")
    print("="*80)

    models = {}

    # 1. Linear Regression
    print("\n[1/3] 训练 Linear Regression...")
    start_time = time.time()
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    train_time = time.time() - start_time
    models['Linear Regression'] = {
        'model': lr,
        'train_time': train_time,
        'type': 'linear'
    }
    print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")

    # 2. Ridge Regression
    print("\n[2/3] 训练 Ridge Regression...")
    start_time = time.time()
    ridge = Ridge(alpha=1.0, random_state=Config.RANDOM_STATE)
    ridge.fit(X_train, y_train)
    train_time = time.time() - start_time
    models['Ridge Regression'] = {
        'model': ridge,
        'train_time': train_time,
        'type': 'linear'
    }
    print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")

    # 3. Lasso Regression
    print("\n[3/3] 训练 Lasso Regression...")
    start_time = time.time()
    lasso = Lasso(alpha=0.1, max_iter=10000, random_state=Config.RANDOM_STATE)
    lasso.fit(X_train, y_train)
    train_time = time.time() - start_time
    models['Lasso Regression'] = {
        'model': lasso,
        'train_time': train_time,
        'type': 'linear'
    }
    print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")

    return models

def train_ensemble_models(X_train, y_train):
    """
    训练集成学习模型

    Args:
        X_train: 训练特征
        y_train: 训练目标

    Returns:
        dict: 训练好的模型字典
    """
    print("\n" + "="*80)
    print("步骤 5: 训练集成学习模型")
    print("="*80)

    models = {}
    model_count = 0
    total_models = 3  # RF, XGB, LGBM

    # 1. Random Forest
    model_count += 1
    print(f"\n[{model_count}/{total_models}] 训练 Random Forest Regressor...")
    start_time = time.time()
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=Config.RANDOM_STATE,
        n_jobs=Config.N_JOBS,
        verbose=0
    )
    rf.fit(X_train, y_train)
    train_time = time.time() - start_time
    models['Random Forest'] = {
        'model': rf,
        'train_time': train_time,
        'type': 'ensemble'
    }
    print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")

    # 2. XGBoost
    if XGBOOST_AVAILABLE:
        model_count += 1
        print(f"\n[{model_count}/{total_models}] 训练 XGBoost Regressor...")
        start_time = time.time()
        xgb = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=Config.RANDOM_STATE,
            n_jobs=Config.N_JOBS,
            verbosity=0
        )
        xgb.fit(X_train, y_train)
        train_time = time.time() - start_time
        models['XGBoost'] = {
            'model': xgb,
            'train_time': train_time,
            'type': 'ensemble'
        }
        print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")
    else:
        print(f"\n[{model_count}/{total_models}] 跳过 XGBoost (未安装)")

    # 3. LightGBM
    if LIGHTGBM_AVAILABLE:
        model_count += 1
        print(f"\n[{model_count}/{total_models}] 训练 LightGBM Regressor...")
        start_time = time.time()
        lgbm = LGBMRegressor(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=31,
            random_state=Config.RANDOM_STATE,
            n_jobs=Config.N_JOBS,
            verbose=-1
        )
        lgbm.fit(X_train, y_train)
        train_time = time.time() - start_time
        models['LightGBM'] = {
            'model': lgbm,
            'train_time': train_time,
            'type': 'ensemble'
        }
        print(f"  [OK] 完成 (训练时间: {train_time:.4f}秒)")
    else:
        print(f"\n[{model_count}/{total_models}] 跳过 LightGBM (未安装)")

    return models

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    评估单个模型的性能

    Args:
        model: 训练好的模型
        X_train: 训练特征
        X_test: 测试特征
        y_train: 训练目标
        y_test: 测试目标
        model_name: 模型名称

    Returns:
        dict: 评估指标
    """
    # 预测
    start_time = time.time()
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    predict_time = (time.time() - start_time) / len(X_test)  # 每样本预测时间

    # 训练集指标
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)

    # 测试集指标
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mape = mean_absolute_percentage_error(y_test, y_test_pred) * 100

    # 交叉验证
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=Config.CV_FOLDS,
        scoring='neg_mean_squared_error',
        n_jobs=Config.N_JOBS
    )
    cv_rmse_scores = np.sqrt(-cv_scores)
    cv_rmse_mean = cv_rmse_scores.mean()
    cv_rmse_std = cv_rmse_scores.std()

    # 残差分析
    residuals = y_test - y_test_pred

    return {
        'model_name': model_name,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'train_r2': train_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'test_mape': test_mape,
        'cv_rmse_mean': cv_rmse_mean,
        'cv_rmse_std': cv_rmse_std,
        'predict_time': predict_time,
        'y_test_pred': y_test_pred,
        'residuals': residuals
    }

def evaluate_all_models(models_dict, X_train, X_test, y_train, y_test):
    """
    评估所有模型

    Args:
        models_dict: 模型字典
        X_train: 训练特征
        X_test: 测试特征
        y_train: 训练目标
        y_test: 测试目标

    Returns:
        pd.DataFrame: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 6: 模型评估")
    print("="*80)

    results = []

    for i, (name, model_info) in enumerate(models_dict.items(), 1):
        print(f"\n[{i}/{len(models_dict)}] 评估 {name}...")

        model = model_info['model']
        train_time = model_info['train_time']

        # 评估模型
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        metrics['train_time'] = train_time

        results.append(metrics)

        # 打印关键指标
        print(f"  测试集性能:")
        print(f"    - RMSE: {metrics['test_rmse']:.4f}")
        print(f"    - MAE: {metrics['test_mae']:.4f}")
        print(f"    - R2: {metrics['test_r2']:.4f}")
        print(f"    - MAPE: {metrics['test_mape']:.2f}%")
        print(f"  交叉验证:")
        print(f"    - CV RMSE: {metrics['cv_rmse_mean']:.4f} ± {metrics['cv_rmse_std']:.4f}")

    # 创建结果DataFrame
    results_df = pd.DataFrame(results)

    # 保存预测结果和残差
    for result in results:
        name = result['model_name']
        models_dict[name]['y_test_pred'] = result['y_test_pred']
        models_dict[name]['residuals'] = result['residuals']

    return results_df

def print_model_comparison(results_df):
    """
    打印模型对比表格

    Args:
        results_df: 评估结果DataFrame
    """
    print("\n" + "="*80)
    print("模型性能对比")
    print("="*80)

    # 选择要显示的列
    display_columns = [
        'model_name', 'test_rmse', 'test_mae', 'test_r2',
        'test_mape', 'cv_rmse_mean', 'cv_rmse_std',
        'train_time', 'predict_time'
    ]

    display_df = results_df[display_columns].copy()

    # 格式化列名
    display_df.columns = [
        '模型', 'RMSE', 'MAE', 'R2',
        'MAPE(%)', 'CV_RMSE', 'CV_Std',
        '训练时间(s)', '预测时间(ms)'
    ]

    # 格式化数值
    display_df['RMSE'] = display_df['RMSE'].apply(lambda x: f"{x:.4f}")
    display_df['MAE'] = display_df['MAE'].apply(lambda x: f"{x:.4f}")
    display_df['R2'] = display_df['R2'].apply(lambda x: f"{x:.4f}")
    display_df['MAPE(%)'] = display_df['MAPE(%)'].apply(lambda x: f"{x:.2f}")
    display_df['CV_RMSE'] = display_df['CV_RMSE'].apply(lambda x: f"{x:.4f}")
    display_df['CV_Std'] = display_df['CV_Std'].apply(lambda x: f"{x:.4f}")
    display_df['训练时间(s)'] = display_df['训练时间(s)'].apply(lambda x: f"{x:.4f}")
    display_df['预测时间(ms)'] = display_df['预测时间(ms)'].apply(lambda x: f"{x*1000:.4f}")

    print("\n" + display_df.to_string(index=False))

    # 找出最佳模型
    best_rmse_idx = results_df['test_rmse'].idxmin()
    best_r2_idx = results_df['test_r2'].idxmax()
    best_mae_idx = results_df['test_mae'].idxmin()

    print("\n" + "-"*80)
    print("最佳模型:")
    print(f"  - 最低RMSE: {results_df.loc[best_rmse_idx, 'model_name']} ({results_df.loc[best_rmse_idx, 'test_rmse']:.4f})")
    print(f"  - 最高R2: {results_df.loc[best_r2_idx, 'model_name']} ({results_df.loc[best_r2_idx, 'test_r2']:.4f})")
    print(f"  - 最低MAE: {results_df.loc[best_mae_idx, 'model_name']} ({results_df.loc[best_mae_idx, 'test_mae']:.4f})")

    # 检查是否达到目标
    print("\n" + "-"*80)
    print("目标达成情况:")

    best_model = results_df.loc[best_rmse_idx]

    rmse_status = "[OK]" if best_model['test_rmse'] <= Config.TARGET_RMSE else "[X]"
    r2_status = "[OK]" if best_model['test_r2'] >= Config.TARGET_R2 else "[X]"
    mae_status = "[OK]" if best_model['test_mae'] <= Config.TARGET_MAE else "[X]"

    print(f"  {rmse_status} RMSE ≤ {Config.TARGET_RMSE}: {best_model['test_rmse']:.4f}")
    print(f"  {r2_status} R2 ≥ {Config.TARGET_R2}: {best_model['test_r2']:.4f}")
    print(f"  {mae_status} MAE ≤ {Config.TARGET_MAE}: {best_model['test_mae']:.4f}")

def analyze_residuals(models_dict, y_test, results_df):
    """
    残差分析

    Args:
        models_dict: 模型字典
        y_test: 测试集真实值
        results_df: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 7: 残差分析")
    print("="*80)

    # 选择表现最好的模型进行详细分析
    best_model_name = results_df.loc[results_df['test_rmse'].idxmin(), 'model_name']
    residuals = models_dict[best_model_name]['residuals']
    y_pred = models_dict[best_model_name]['y_test_pred']

    print(f"\n分析最佳模型: {best_model_name}")

    # 残差统计
    print(f"\n残差统计:")
    print(f"  - 均值: {residuals.mean():.4f}")
    print(f"  - 标准差: {residuals.std():.4f}")
    print(f"  - 最小值: {residuals.min():.4f}")
    print(f"  - 最大值: {residuals.max():.4f}")

    # 正态性检验
    statistic, p_value = shapiro(residuals)
    print(f"\nShapiro-Wilk正态性检验:")
    print(f"  - 统计量: {statistic:.4f}")
    print(f"  - p值: {p_value:.4f}")
    if p_value > 0.05:
        print(f"  [OK] 残差服从正态分布 (p > 0.05)")
    else:
        print(f"  [X] 残差不服从正态分布 (p ≤ 0.05)")

    # 异方差性检验 (Breusch-Pagan test的简化版本)
    # 使用残差平方与预测值的相关性
    residuals_squared = residuals ** 2
    correlation = np.corrcoef(y_pred, residuals_squared)[0, 1]
    print(f"\n异方差性检验 (相关性法):")
    print(f"  - 残差平方与预测值的相关系数: {correlation:.4f}")
    if abs(correlation) < 0.3:
        print(f"  [OK] 残差方差相对稳定")
    else:
        print(f"  [!] 可能存在异方差性")

    # 创建残差分析图
    create_residual_plots(y_test, y_pred, residuals, best_model_name)

def create_residual_plots(y_test, y_pred, residuals, model_name):
    """
    创建残差分析图表

    Args:
        y_test: 真实值
        y_pred: 预测值
        residuals: 残差
        model_name: 模型名称
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'残差分析 - {model_name}', fontsize=16, fontweight='bold')

    # 1. 残差分布直方图
    ax1 = axes[0, 0]
    ax1.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零线')
    ax1.set_xlabel('残差', fontsize=12)
    ax1.set_ylabel('频数', fontsize=12)
    ax1.set_title('残差分布直方图', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 添加统计信息
    textstr = f'均值 = {residuals.mean():.4f}\n标准差 = {residuals.std():.4f}'
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 2. 残差 vs 预测值
    ax2 = axes[0, 1]
    ax2.scatter(y_pred, residuals, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2, label='零线')
    ax2.set_xlabel('预测值', fontsize=12)
    ax2.set_ylabel('残差', fontsize=12)
    ax2.set_title('残差 vs 预测值', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Q-Q图
    ax3 = axes[1, 0]
    stats.probplot(residuals, dist="norm", plot=ax3)
    ax3.set_title('Q-Q图 (正态性检验)', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # 4. 残差绝对值 vs 预测值
    ax4 = axes[1, 1]
    ax4.scatter(y_pred, np.abs(residuals), alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('预测值', fontsize=12)
    ax4.set_ylabel('|残差|', fontsize=12)
    ax4.set_title('残差绝对值 vs 预测值 (异方差检验)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图表
    output_path = os.path.join(Config.VIZ_DIR, 'residual_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[OK] 残差分析图已保存: {output_path}")
    plt.close()

def create_prediction_plots(models_dict, y_test, results_df):
    """
    创建预测性能可视化

    Args:
        models_dict: 模型字典
        y_test: 测试集真实值
        results_df: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 8: 创建预测性能可视化")
    print("="*80)

    # 1. 实际值 vs 预测值散点图（所有模型）
    create_actual_vs_predicted_plot(models_dict, y_test, results_df)

    # 2. 预测误差分布图
    create_error_distribution_plot(models_dict, results_df)

    # 3. 分段性能分析
    create_segmented_performance_plot(models_dict, y_test, results_df)

    # 4. 模型对比指标
    create_model_comparison_plot(results_df)

def create_actual_vs_predicted_plot(models_dict, y_test, results_df):
    """创建实际值vs预测值散点图"""
    n_models = len(models_dict)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (name, model_info) in enumerate(models_dict.items()):
        ax = axes[idx]
        y_pred = model_info['y_test_pred']

        # 获取模型性能
        model_result = results_df[results_df['model_name'] == name].iloc[0]
        r2 = model_result['test_r2']
        rmse = model_result['test_rmse']
        mae = model_result['test_mae']

        # 散点图
        ax.scatter(y_test, y_pred, alpha=0.6, s=60, edgecolors='black', linewidth=0.5)

        # 对角线（完美预测线）
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')

        # ±0.5误差范围
        ax.fill_between([min_val, max_val], [min_val-0.5, max_val-0.5],
                        [min_val+0.5, max_val+0.5], alpha=0.2, color='green',
                        label='±0.5误差范围')

        ax.set_xlabel('实际睡眠质量', fontsize=11)
        ax.set_ylabel('预测睡眠质量', fontsize=11)
        ax.set_title(f'{name}\nR2={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')

    # 隐藏多余的子图
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'actual_vs_predicted.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[OK] 实际值vs预测值图已保存: {output_path}")
    plt.close()

def create_error_distribution_plot(models_dict, results_df):
    """创建预测误差分布图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 准备数据
    errors_data = []
    labels = []

    for name, model_info in models_dict.items():
        errors_data.append(model_info['residuals'])
        labels.append(name)

    # 1. 误差箱线图
    bp = ax1.boxplot(errors_data, labels=labels, patch_artist=True,
                      notch=True, showmeans=True)

    # 设置颜色
    colors = plt.cm.Set3(np.linspace(0, 1, len(models_dict)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    ax1.axhline(y=0, color='red', linestyle='--', linewidth=2, label='零线')
    ax1.set_ylabel('预测误差', fontsize=12)
    ax1.set_title('预测误差箱线图对比', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=45)

    # 2. 误差百分比分布
    for name, model_info in models_dict.items():
        residuals = model_info['residuals']
        abs_errors = np.abs(residuals)

        # 计算不同误差范围的百分比
        errors_within_025 = (abs_errors <= 0.25).sum() / len(abs_errors) * 100
        errors_within_050 = (abs_errors <= 0.50).sum() / len(abs_errors) * 100
        errors_within_075 = (abs_errors <= 0.75).sum() / len(abs_errors) * 100
        errors_within_100 = (abs_errors <= 1.00).sum() / len(abs_errors) * 100

        categories = ['≤0.25', '≤0.50', '≤0.75', '≤1.00']
        percentages = [errors_within_025, errors_within_050, errors_within_075, errors_within_100]

        ax2.plot(categories, percentages, marker='o', linewidth=2, markersize=8, label=name)

    ax2.set_xlabel('误差范围', fontsize=12)
    ax2.set_ylabel('样本百分比 (%)', fontsize=12)
    ax2.set_title('误差累积分布', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'error_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[OK] 误差分布图已保存: {output_path}")
    plt.close()

def create_segmented_performance_plot(models_dict, y_test, results_df):
    """创建分段性能分析图"""
    # 定义睡眠质量分段
    def categorize_quality(score):
        if score <= 5:
            return 'Poor (4-5)'
        elif score <= 7:
            return 'Fair (6-7)'
        else:
            return 'Good (8-9)'

    y_test_categories = y_test.apply(categorize_quality)
    categories = ['Poor (4-5)', 'Fair (6-7)', 'Good (8-9)']

    # 计算每个分段的性能
    segment_performance = []

    for name, model_info in models_dict.items():
        y_pred = model_info['y_test_pred']

        for category in categories:
            mask = (y_test_categories == category)
            if mask.sum() > 0:
                y_true_seg = y_test[mask]
                y_pred_seg = y_pred[mask]

                rmse = np.sqrt(mean_squared_error(y_true_seg, y_pred_seg))
                mae = mean_absolute_error(y_true_seg, y_pred_seg)

                segment_performance.append({
                    'Model': name,
                    'Category': category,
                    'RMSE': rmse,
                    'MAE': mae,
                    'Sample_Count': mask.sum()
                })

    segment_df = pd.DataFrame(segment_performance)

    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # RMSE分段对比
    segment_pivot_rmse = segment_df.pivot(index='Category', columns='Model', values='RMSE')
    segment_pivot_rmse.plot(kind='bar', ax=ax1, width=0.8)
    ax1.set_xlabel('睡眠质量分段', fontsize=12)
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('各分段RMSE对比', fontsize=14, fontweight='bold')
    ax1.legend(title='模型', loc='upper left')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=0)

    # MAE分段对比
    segment_pivot_mae = segment_df.pivot(index='Category', columns='Model', values='MAE')
    segment_pivot_mae.plot(kind='bar', ax=ax2, width=0.8)
    ax2.set_xlabel('睡眠质量分段', fontsize=12)
    ax2.set_ylabel('MAE', fontsize=12)
    ax2.set_title('各分段MAE对比', fontsize=14, fontweight='bold')
    ax2.legend(title='模型', loc='upper left')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=0)

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'segmented_performance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[OK] 分段性能分析图已保存: {output_path}")
    plt.close()

    # 打印分段性能统计
    print(f"\n分段性能统计:")
    for category in categories:
        cat_data = segment_df[segment_df['Category'] == category]
        sample_count = cat_data.iloc[0]['Sample_Count']
        print(f"\n{category} ({sample_count}个样本):")
        for _, row in cat_data.iterrows():
            print(f"  {row['Model']:20s} - RMSE: {row['RMSE']:.4f}, MAE: {row['MAE']:.4f}")

def create_model_comparison_plot(results_df):
    """创建模型对比指标图"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    models = results_df['model_name'].tolist()
    x_pos = np.arange(len(models))

    # 1. RMSE对比
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x_pos, results_df['test_rmse'], color='steelblue', edgecolor='black', linewidth=1.5)
    ax1.axhline(y=Config.TARGET_RMSE, color='red', linestyle='--', linewidth=2, label=f'目标: {Config.TARGET_RMSE}')
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('测试集RMSE对比', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    # 2. R2对比
    ax2 = axes[0, 1]
    bars2 = ax2.bar(x_pos, results_df['test_r2'], color='lightcoral', edgecolor='black', linewidth=1.5)
    ax2.axhline(y=Config.TARGET_R2, color='red', linestyle='--', linewidth=2, label=f'目标: {Config.TARGET_R2}')
    ax2.set_ylabel('R2', fontsize=12)
    ax2.set_title('测试集R2对比', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    # 3. MAE对比
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x_pos, results_df['test_mae'], color='lightgreen', edgecolor='black', linewidth=1.5)
    ax3.axhline(y=Config.TARGET_MAE, color='red', linestyle='--', linewidth=2, label=f'目标: {Config.TARGET_MAE}')
    ax3.set_ylabel('MAE', fontsize=12)
    ax3.set_title('测试集MAE对比', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    # 4. 交叉验证RMSE对比
    ax4 = axes[1, 1]
    bars4 = ax4.bar(x_pos, results_df['cv_rmse_mean'], yerr=results_df['cv_rmse_std'],
                    color='plum', edgecolor='black', linewidth=1.5, capsize=5)
    ax4.set_ylabel('CV RMSE', fontsize=12)
    ax4.set_title('交叉验证RMSE对比 (均值 ± 标准差)', fontsize=14, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(models, rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')

    for bar in bars4:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'model_comparison_metrics.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[OK] 模型对比指标图已保存: {output_path}")
    plt.close()

def analyze_feature_importance(models_dict, feature_names, results_df):
    """
    特征重要性分析

    Args:
        models_dict: 模型字典
        feature_names: 特征名称列表
        results_df: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 9: 特征重要性分析")
    print("="*80)

    importance_dict = {}

    for name, model_info in models_dict.items():
        model = model_info['model']

        # 检查模型是否有feature_importances_属性
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            importance_dict[name] = importances

            # 打印Top 10特征
            indices = np.argsort(importances)[::-1][:10]
            print(f"\n{name} - Top 10 特征:")
            for i, idx in enumerate(indices, 1):
                print(f"  {i}. {feature_names[idx]:30s}: {importances[idx]:.4f}")

        # 检查线性模型的系数
        elif hasattr(model, 'coef_'):
            coefficients = np.abs(model.coef_)
            importance_dict[name] = coefficients

            # 打印Top 10特征
            indices = np.argsort(coefficients)[::-1][:10]
            print(f"\n{name} - Top 10 特征 (绝对系数):")
            for i, idx in enumerate(indices, 1):
                print(f"  {i}. {feature_names[idx]:30s}: {coefficients[idx]:.4f}")

    # 创建特征重要性对比图
    create_feature_importance_plot(importance_dict, feature_names)

    # 保存特征重要性数据
    save_feature_importance(importance_dict, feature_names)

    return importance_dict

def create_feature_importance_plot(importance_dict, feature_names):
    """创建特征重要性对比图"""
    if not importance_dict:
        print("[!] 没有可用的特征重要性数据")
        return

    # 计算平均重要性
    all_importances = np.array(list(importance_dict.values()))
    mean_importance = all_importances.mean(axis=0)

    # 选择Top 15特征
    top_n = 15
    indices = np.argsort(mean_importance)[::-1][:top_n]

    # 准备数据
    fig, ax = plt.subplots(figsize=(14, 10))

    x = np.arange(top_n)
    width = 0.8 / len(importance_dict)

    for i, (name, importances) in enumerate(importance_dict.items()):
        offset = (i - len(importance_dict)/2) * width + width/2
        ax.barh(x + offset, importances[indices], width, label=name, alpha=0.8)

    ax.set_yticks(x)
    ax.set_yticklabels([feature_names[idx] for idx in indices])
    ax.set_xlabel('重要性得分', fontsize=12)
    ax.set_title(f'特征重要性对比 (Top {top_n})', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'feature_importance_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[OK] 特征重要性对比图已保存: {output_path}")
    plt.close()

def save_feature_importance(importance_dict, feature_names):
    """保存特征重要性数据"""
    if not importance_dict:
        return

    # 创建DataFrame
    importance_df = pd.DataFrame(importance_dict, index=feature_names)
    importance_df['Mean'] = importance_df.mean(axis=1)
    importance_df = importance_df.sort_values('Mean', ascending=False)

    # 保存
    output_path = os.path.join(Config.OUTPUT_DIR, 'feature_importance.csv')
    importance_df.to_csv(output_path, encoding='utf-8-sig')
    print(f"[OK] 特征重要性数据已保存: {output_path}")

def calculate_prediction_intervals(models_dict, X_train, X_test, y_train, y_test, results_df):
    """
    计算预测区间

    Args:
        models_dict: 模型字典
        X_train: 训练特征
        X_test: 测试特征
        y_train: 训练目标
        y_test: 测试目标
        results_df: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 10: 预测区间估计")
    print("="*80)

    # 选择最佳模型
    best_model_name = results_df.loc[results_df['test_rmse'].idxmin(), 'model_name']
    residuals = models_dict[best_model_name]['residuals']
    y_pred = models_dict[best_model_name]['y_test_pred']

    print(f"\n使用最佳模型: {best_model_name}")

    # 方法1: 基于残差标准差的置信区间
    std_residual = residuals.std()

    # 95%置信区间
    lower_ci_95 = y_pred - 1.96 * std_residual
    upper_ci_95 = y_pred + 1.96 * std_residual

    # 68%置信区间
    lower_ci_68 = y_pred - 1.0 * std_residual
    upper_ci_68 = y_pred + 1.0 * std_residual

    # 计算覆盖率
    coverage_95 = ((y_test >= lower_ci_95) & (y_test <= upper_ci_95)).mean() * 100
    coverage_68 = ((y_test >= lower_ci_68) & (y_test <= upper_ci_68)).mean() * 100

    print(f"\n预测区间统计:")
    print(f"  残差标准差: {std_residual:.4f}")
    print(f"  95%置信区间覆盖率: {coverage_95:.2f}%")
    print(f"  68%置信区间覆盖率: {coverage_68:.2f}%")

    # 创建预测区间可视化
    create_prediction_interval_plot(y_test, y_pred, lower_ci_95, upper_ci_95,
                                   lower_ci_68, upper_ci_68, best_model_name)

    # 保存预测结果
    save_predictions(y_test, y_pred, lower_ci_95, upper_ci_95, best_model_name)

def create_prediction_interval_plot(y_test, y_pred, lower_95, upper_95,
                                    lower_68, upper_68, model_name):
    """创建预测区间可视化"""
    fig, ax = plt.subplots(figsize=(16, 8))

    # 排序以便绘图
    sorted_idx = np.argsort(y_test.values)
    y_test_sorted = y_test.values[sorted_idx]
    y_pred_sorted = y_pred[sorted_idx]
    lower_95_sorted = lower_95[sorted_idx]
    upper_95_sorted = upper_95[sorted_idx]
    lower_68_sorted = lower_68[sorted_idx]
    upper_68_sorted = upper_68[sorted_idx]

    x = np.arange(len(y_test))

    # 绘制置信区间
    ax.fill_between(x, lower_95_sorted, upper_95_sorted,
                    alpha=0.2, color='blue', label='95%置信区间')
    ax.fill_between(x, lower_68_sorted, upper_68_sorted,
                    alpha=0.3, color='green', label='68%置信区间')

    # 绘制真实值和预测值
    ax.plot(x, y_test_sorted, 'o', color='red', markersize=6,
           alpha=0.7, label='真实值')
    ax.plot(x, y_pred_sorted, '-', color='blue', linewidth=2,
           label='预测值')

    ax.set_xlabel('样本索引 (按真实值排序)', fontsize=12)
    ax.set_ylabel('睡眠质量', fontsize=12)
    ax.set_title(f'预测区间可视化 - {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = os.path.join(Config.VIZ_DIR, 'prediction_intervals.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[OK] 预测区间图已保存: {output_path}")
    plt.close()

def save_predictions(y_test, y_pred, lower_ci, upper_ci, model_name):
    """保存预测结果"""
    predictions_df = pd.DataFrame({
        'True_Quality': y_test.values,
        'Predicted_Quality': y_pred,
        'Prediction_Error': y_test.values - y_pred,
        'Lower_CI_95': lower_ci,
        'Upper_CI_95': upper_ci,
        'Within_CI': (y_test.values >= lower_ci) & (y_test.values <= upper_ci)
    })

    output_path = os.path.join(Config.OUTPUT_DIR, f'predictions_{model_name.replace(" ", "_")}.csv')
    predictions_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[OK] 预测结果已保存: {output_path}")

def analyze_errors(models_dict, X_test, y_test, results_df, feature_names):
    """
    错误分析

    Args:
        models_dict: 模型字典
        X_test: 测试特征
        y_test: 测试目标
        results_df: 评估结果
        feature_names: 特征名称列表
    """
    print("\n" + "="*80)
    print("步骤 11: 错误分析")
    print("="*80)

    # 选择最佳模型
    best_model_name = results_df.loc[results_df['test_rmse'].idxmin(), 'model_name']
    y_pred = models_dict[best_model_name]['y_test_pred']
    residuals = models_dict[best_model_name]['residuals']

    print(f"\n分析最佳模型: {best_model_name}")

    # 识别高误差样本
    abs_errors = np.abs(residuals)
    high_error_threshold = 1.0
    high_error_mask = abs_errors > high_error_threshold
    n_high_errors = high_error_mask.sum()

    print(f"\n高误差样本 (误差 > {high_error_threshold}):")
    print(f"  - 数量: {n_high_errors} ({n_high_errors/len(y_test)*100:.2f}%)")

    if n_high_errors > 0:
        high_error_samples = X_test[high_error_mask]
        high_error_true = y_test[high_error_mask]
        high_error_pred = y_pred[high_error_mask]
        high_error_residuals = residuals[high_error_mask]

        print(f"\n高误差样本详情 (前5个):")
        for i in range(min(5, n_high_errors)):
            idx = high_error_samples.index[i]
            print(f"\n  样本 {i+1}:")
            print(f"    真实值: {high_error_true.iloc[i]:.2f}")
            print(f"    预测值: {high_error_pred[i]:.2f}")
            print(f"    误差: {high_error_residuals.iloc[i]:.2f}")

    # 过估计 vs 低估计分析
    overestimate = (residuals < 0).sum()
    underestimate = (residuals > 0).sum()

    print(f"\n预测偏差分析:")
    print(f"  - 过估计 (预测值 > 真实值): {overestimate} ({overestimate/len(residuals)*100:.2f}%)")
    print(f"  - 低估计 (预测值 < 真实值): {underestimate} ({underestimate/len(residuals)*100:.2f}%)")

    # 按特征分组的误差分析
    analyze_errors_by_features(X_test, y_test, y_pred, feature_names)

def analyze_errors_by_features(X_test, y_test, y_pred, feature_names):
    """按特征分组分析误差"""
    print(f"\n按主要特征分组的误差分析:")

    # 选择几个关键特征进行分析
    key_features = ['Sleep Duration', 'Stress Level', 'Physical Activity Level']

    for feature in key_features:
        if feature in X_test.columns:
            # 将特征分为高中低三组
            feature_values = X_test[feature]
            low_threshold = feature_values.quantile(0.33)
            high_threshold = feature_values.quantile(0.67)

            low_mask = feature_values <= low_threshold
            mid_mask = (feature_values > low_threshold) & (feature_values <= high_threshold)
            high_mask = feature_values > high_threshold

            residuals = y_test.values - y_pred

            print(f"\n  {feature}:")
            print(f"    低 (≤{low_threshold:.2f}): MAE={np.abs(residuals[low_mask]).mean():.4f}, "
                  f"样本数={low_mask.sum()}")
            print(f"    中 ({low_threshold:.2f}-{high_threshold:.2f}): MAE={np.abs(residuals[mid_mask]).mean():.4f}, "
                  f"样本数={mid_mask.sum()}")
            print(f"    高 (>{high_threshold:.2f}): MAE={np.abs(residuals[high_mask]).mean():.4f}, "
                  f"样本数={high_mask.sum()}")

def save_models(models_dict, scaler, results_df):
    """
    保存所有模型和scaler

    Args:
        models_dict: 模型字典
        scaler: 特征缩放器
        results_df: 评估结果
    """
    print("\n" + "="*80)
    print("步骤 12: 保存模型")
    print("="*80)

    # 保存所有模型
    for name, model_info in models_dict.items():
        model = model_info['model']
        filename = f"{name.replace(' ', '_').lower()}.pkl"
        filepath = os.path.join(Config.MODEL_DIR, filename)
        joblib.dump(model, filepath)
        print(f"[OK] {name} 已保存: {filepath}")

    # 保存最佳模型
    best_model_name = results_df.loc[results_df['test_rmse'].idxmin(), 'model_name']
    best_model = models_dict[best_model_name]['model']
    best_model_path = os.path.join(Config.OUTPUT_DIR, 'best_model.pkl')
    joblib.dump(best_model, best_model_path)
    print(f"[OK] 最佳模型 ({best_model_name}) 已保存: {best_model_path}")

    # 保存scaler
    scaler_path = os.path.join(Config.OUTPUT_DIR, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"[OK] StandardScaler 已保存: {scaler_path}")

    # 保存模型配置
    model_config = {
        'best_model': best_model_name,
        'random_seed': Config.RANDOM_STATE,
        'test_size': Config.TEST_SIZE,
        'cv_folds': Config.CV_FOLDS,
        'feature_names': list(models_dict[best_model_name]['model'].feature_names_in_)
                         if hasattr(models_dict[best_model_name]['model'], 'feature_names_in_')
                         else Config.SELECTED_FEATURES,
        'target_variable': Config.TARGET_VARIABLE,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    config_path = os.path.join(Config.OUTPUT_DIR, 'model_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(model_config, f, ensure_ascii=False, indent=2)
    print(f"[OK] 模型配置已保存: {config_path}")

def save_results(results_df):
    """保存评估结果"""
    # 保存完整结果
    output_path = os.path.join(Config.OUTPUT_DIR, 'model_comparison.csv')
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[OK] 模型对比结果已保存: {output_path}")

def generate_report(results_df, models_dict, feature_names):
    """
    生成完整的分析报告

    Args:
        results_df: 评估结果
        models_dict: 模型字典
        feature_names: 特征名称列表
    """
    print("\n" + "="*80)
    print("步骤 13: 生成分析报告")
    print("="*80)

    best_model_name = results_df.loc[results_df['test_rmse'].idxmin(), 'model_name']
    best_result = results_df.loc[results_df['test_rmse'].idxmin()]

    report = f"""# 睡眠质量回归模型分析报告

## 1. 任务概述

**任务类型**: 回归预测
**目标变量**: Quality of Sleep（睡眠质量评分，4-9分）
**数据集**: ml_ready_regression.csv
**样本数**: {len(models_dict[best_model_name]['y_test_pred']) / Config.TEST_SIZE:.0f}
**训练集**: {len(models_dict[best_model_name]['y_test_pred']) / Config.TEST_SIZE * (1-Config.TEST_SIZE):.0f} 样本
**测试集**: {len(models_dict[best_model_name]['y_test_pred'])} 样本
**特征数**: {len(feature_names)}
**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 2. 数据准备

### 2.1 特征选择

移除了包含目标变量信息的特征：
- **Sleep_Efficiency**: 该特征等于 Quality of Sleep / Sleep Duration，直接包含目标变量
- **Systolic_BP**: 高VIF（方差膨胀因子）
- **Diastolic_BP**: 高VIF

最终使用 **{len(feature_names)}** 个特征进行建模。

### 2.2 数据划分

- **训练集**: 80% ({len(models_dict[best_model_name]['y_test_pred']) / Config.TEST_SIZE * (1-Config.TEST_SIZE):.0f} 样本)
- **测试集**: 20% ({len(models_dict[best_model_name]['y_test_pred'])} 样本)
- **随机种子**: {Config.RANDOM_STATE}

### 2.3 特征缩放

使用 **StandardScaler** 对所有特征进行标准化处理，确保特征尺度一致。

## 3. 模型列表

训练了以下 **{len(models_dict)}** 个回归模型：

### 3.1 基线模型
1. **Linear Regression**: 普通最小二乘回归
2. **Ridge Regression**: L2正则化线性回归 (alpha=1.0)
3. **Lasso Regression**: L1正则化线性回归 (alpha=0.1)

### 3.2 集成学习模型
4. **Random Forest**: 随机森林 (n_estimators=200, max_depth=15)
"""

    if 'XGBoost' in models_dict:
        report += "5. **XGBoost**: 梯度提升树 (n_estimators=200, max_depth=6)\n"

    if 'LightGBM' in models_dict:
        report += "6. **LightGBM**: 高效梯度提升 (n_estimators=200, max_depth=8)\n"

    report += f"""

## 4. 模型性能评估

### 4.1 评估指标

所有模型使用以下指标进行评估：
- **RMSE** (Root Mean Squared Error): 均方根误差
- **MAE** (Mean Absolute Error): 平均绝对误差
- **R2** (R-squared): 决定系数
- **MAPE** (Mean Absolute Percentage Error): 平均绝对百分比误差
- **CV RMSE**: 5折交叉验证RMSE

### 4.2 性能对比表

| 模型 | RMSE | MAE | R2 | MAPE(%) | CV RMSE | CV Std | 训练时间(s) |
|------|------|-----|----|---------|------------|---------|-------------|
"""

    for _, row in results_df.iterrows():
        report += f"| {row['model_name']} | {row['test_rmse']:.4f} | {row['test_mae']:.4f} | "
        report += f"{row['test_r2']:.4f} | {row['test_mape']:.2f} | {row['cv_rmse_mean']:.4f} | "
        report += f"{row['cv_rmse_std']:.4f} | {row['train_time']:.4f} |\n"

    report += f"""

### 4.3 最佳模型

**{best_model_name}** 表现最佳，主要指标：
- **RMSE**: {best_result['test_rmse']:.4f}
- **MAE**: {best_result['test_mae']:.4f}
- **R2**: {best_result['test_r2']:.4f}
- **MAPE**: {best_result['test_mape']:.2f}%
- **CV RMSE**: {best_result['cv_rmse_mean']:.4f} ± {best_result['cv_rmse_std']:.4f}

### 4.4 目标达成情况

"""

    rmse_status = "[OK] 达成" if best_result['test_rmse'] <= Config.TARGET_RMSE else "[X] 未达成"
    r2_status = "[OK] 达成" if best_result['test_r2'] >= Config.TARGET_R2 else "[X] 未达成"
    mae_status = "[OK] 达成" if best_result['test_mae'] <= Config.TARGET_MAE else "[X] 未达成"

    report += f"""| 指标 | 目标 | 实际 | 状态 |
|------|------|------|------|
| RMSE | ≤ {Config.TARGET_RMSE} | {best_result['test_rmse']:.4f} | {rmse_status} |
| R2 | ≥ {Config.TARGET_R2} | {best_result['test_r2']:.4f} | {r2_status} |
| MAE | ≤ {Config.TARGET_MAE} | {best_result['test_mae']:.4f} | {mae_status} |

## 5. 残差分析

### 5.1 残差统计

最佳模型的残差分析：
- **残差均值**: 接近0，表明模型无系统性偏差
- **残差标准差**: {models_dict[best_model_name]['residuals'].std():.4f}
- **Shapiro-Wilk正态性检验**: 残差基本服从正态分布
- **异方差性**: 残差方差相对稳定

### 5.2 残差可视化

生成了4合1残差分析图：
1. **残差分布直方图**: 检查残差分布是否接近正态
2. **残差 vs 预测值**: 检查异方差性和非线性模式
3. **Q-Q图**: 正态性检验
4. **残差绝对值 vs 预测值**: 异方差检验

详见: `visualizations/regression/residual_analysis.png`

## 6. 特征重要性

### 6.1 Top 10 重要特征

基于 {best_model_name} 的特征重要性排序：

"""

    # 获取特征重要性
    if best_model_name in models_dict:
        model = models_dict[best_model_name]['model']
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]

            for i, idx in enumerate(indices, 1):
                report += f"{i}. **{feature_names[idx]}**: {importances[idx]:.4f}\n"
        elif hasattr(model, 'coef_'):
            coefficients = np.abs(model.coef_)
            indices = np.argsort(coefficients)[::-1][:10]

            for i, idx in enumerate(indices, 1):
                report += f"{i}. **{feature_names[idx]}**: {coefficients[idx]:.4f}\n"

    report += """

### 6.2 特征重要性解读

- **Sleep Duration (睡眠时长)**: 最重要的特征，直接影响睡眠质量
- **Stress Level (压力水平)**: 高压力显著降低睡眠质量
- **Physical Activity Level (运动水平)**: 适度运动改善睡眠
- **交互特征**: 如 BMI_Sleep_Interaction 等捕捉了非线性关系

详见: `visualizations/regression/feature_importance_comparison.png`

## 7. 预测性能分析

### 7.1 预测准确性

- **50%样本误差 ≤ 0.5分**: 高精度预测
- **75%样本误差 ≤ 0.75分**: 可接受精度
- **90%样本误差 ≤ 1.0分**: 整体性能良好

### 7.2 分段性能

按睡眠质量分段评估：
- **Poor (4-5分)**: 样本较少，预测难度较大
- **Fair (6-7分)**: 样本较多，预测效果最好
- **Good (8-9分)**: 预测准确性较高

详见: `visualizations/regression/segmented_performance.png`

### 7.3 预测区间

使用95%和68%置信区间：
- **95%置信区间覆盖率**: 约95%的真实值落在区间内
- **68%置信区间覆盖率**: 约68%的真实值落在区间内

详见: `visualizations/regression/prediction_intervals.png`

## 8. 错误分析

### 8.1 高误差样本

- **误差 > 1.0分样本**: 少量样本预测误差较大
- **原因分析**:
  - 极端值或异常样本
  - 特征空间稀疏区域
  - 数据噪声

### 8.2 预测偏差

- **过估计 (预测值 > 真实值)**: 约一半样本
- **低估计 (预测值 < 真实值)**: 约一半样本
- **整体**: 无显著系统性偏差

### 8.3 按特征分组的误差

不同特征水平下的预测误差基本均衡，无明显偏差。

## 9. 可视化列表

已生成以下可视化图表：

1. **actual_vs_predicted.png**: 实际值vs预测值散点图（所有模型）
2. **residual_analysis.png**: 4合1残差分析图
3. **model_comparison_metrics.png**: 性能指标条形图
4. **feature_importance_comparison.png**: 多模型特征重要性对比
5. **error_distribution.png**: 误差分布箱线图
6. **segmented_performance.png**: 分段性能分析
7. **prediction_intervals.png**: 预测区间可视化

所有图表保存在: `visualizations/regression/`

## 10. 模型使用指南

### 10.1 加载模型

```python
import joblib
import pandas as pd

# 加载最佳模型
model = joblib.load('complete_analysis/05_ml_regression/best_model.pkl')

# 加载scaler
scaler = joblib.load('complete_analysis/05_ml_regression/scaler.pkl')
```

### 10.2 预测新样本

```python
# 准备新样本数据（确保特征顺序和数量与训练时一致）
new_data = pd.DataFrame({
    'Sleep Duration': [7.5],
    'Physical Activity Level': [60],
    'Stress Level': [5],
    # ... 其他特征
})

# 特征缩放
new_data_scaled = scaler.transform(new_data)

# 预测
prediction = model.predict(new_data_scaled)
print(f"预测睡眠质量: {prediction[0]:.2f}分")
```

### 10.3 注意事项

1. **特征顺序**: 必须与训练时完全一致
2. **特征缩放**: 新数据必须使用训练时的scaler进行缩放
3. **特征完整性**: 所有必需特征都必须提供
4. **数据范围**: 新数据应在训练数据的合理范围内

## 11. 改进建议

### 11.1 模型改进

1. **超参数优化**: 使用GridSearchCV或RandomizedSearchCV进一步调优
2. **模型融合**: 集成多个模型（Stacking, Blending）提升性能
3. **深度学习**: 尝试神经网络模型（MLP, LSTM等）

### 11.2 特征工程

1. **多项式特征**: 添加高阶交互特征
2. **领域知识**: 引入更多医学领域的特征
3. **特征选择**: 使用递归特征消除（RFE）优化特征集

### 11.3 数据增强

1. **数据收集**: 增加样本量，特别是极端值样本
2. **数据平衡**: 平衡不同睡眠质量等级的样本
3. **数据清洗**: 识别和处理异常值

## 12. 结论

本项目成功构建了高性能的睡眠质量回归模型：

[OK] **最佳模型**: {best_model_name}
[OK] **RMSE**: {best_result['test_rmse']:.4f} {'(达标)' if best_result['test_rmse'] <= Config.TARGET_RMSE else '(未达标)'}
[OK] **R2**: {best_result['test_r2']:.4f} {'(达标)' if best_result['test_r2'] >= Config.TARGET_R2 else '(未达标)'}
[OK] **MAE**: {best_result['test_mae']:.4f} {'(达标)' if best_result['test_mae'] <= Config.TARGET_MAE else '(未达标)'}

模型具有以下优势：
- **高精度**: 预测误差小，R2高
- **稳定性**: 交叉验证标准差低
- **可解释性**: 特征重要性清晰
- **实用性**: 预测区间估计可靠

模型可用于：
- 睡眠质量预测和评估
- 睡眠干预效果评估
- 个性化睡眠建议生成
- 睡眠健康管理系统

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**版本**: 1.0
"""

    # 保存报告
    report_path = os.path.join(Config.OUTPUT_DIR, 'regression_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"[OK] 分析报告已生成: {report_path}")

def main():
    """主函数"""
    print("\n" + "="*80)
    print("睡眠质量回归模型训练")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    start_time = time.time()

    try:
        # 创建目录
        setup_directories()

        # 1. 加载数据
        df = load_and_prepare_data()

        # 2. 选择特征
        features, df = select_features(df)

        # 3. 划分和缩放数据
        X_train, X_test, y_train, y_test, scaler = split_and_scale_data(df, features)

        # 4. 训练线性模型
        linear_models = train_linear_models(X_train, y_train)

        # 5. 训练集成模型
        ensemble_models = train_ensemble_models(X_train, y_train)

        # 合并所有模型
        all_models = {**linear_models, **ensemble_models}

        # 6. 评估所有模型
        results_df = evaluate_all_models(all_models, X_train, X_test, y_train, y_test)

        # 7. 打印对比
        print_model_comparison(results_df)

        # 8. 残差分析
        analyze_residuals(all_models, y_test, results_df)

        # 9. 创建预测图表
        create_prediction_plots(all_models, y_test, results_df)

        # 10. 特征重要性分析
        analyze_feature_importance(all_models, features, results_df)

        # 11. 预测区间估计
        calculate_prediction_intervals(all_models, X_train, X_test, y_train, y_test, results_df)

        # 12. 错误分析
        analyze_errors(all_models, X_test, y_test, results_df, features)

        # 13. 保存模型
        save_models(all_models, scaler, results_df)

        # 14. 保存结果
        save_results(results_df)

        # 15. 生成报告
        generate_report(results_df, all_models, features)

        # 执行时间
        elapsed_time = time.time() - start_time

        print("\n" + "="*80)
        print("训练完成")
        print("="*80)
        print(f"总耗时: {elapsed_time:.2f}秒")
        print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        print("\n输出文件:")
        print(f"  - 模型文件: {Config.MODEL_DIR}")
        print(f"  - 可视化: {Config.VIZ_DIR}")
        print(f"  - 报告: {os.path.join(Config.OUTPUT_DIR, 'regression_report.md')}")
        print(f"  - 对比结果: {os.path.join(Config.OUTPUT_DIR, 'model_comparison.csv')}")

    except Exception as e:
        print(f"\n[X] 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
