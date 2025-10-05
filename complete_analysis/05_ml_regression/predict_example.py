#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
睡眠质量预测示例脚本
====================

演示如何使用训练好的模型进行睡眠质量预测

日期: 2025-10-03
"""

import os
import joblib
import pandas as pd
import numpy as np

# 模型路径
BASE_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
MODEL_PATH = os.path.join(BASE_DIR, "complete_analysis", "05_ml_regression", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "complete_analysis", "05_ml_regression", "scaler.pkl")

# 残差标准差（用于置信区间计算）
STD_RESIDUAL = 0.0559

def load_model():
    """加载训练好的模型和缩放器"""
    print("加载模型...")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"[OK] 模型加载成功: XGBoost")
    return model, scaler

def create_sample_data():
    """创建示例数据"""
    # 18个特征，顺序必须与训练时一致
    samples = [
        {
            'name': '健康成年人 - 理想睡眠',
            'Sleep Duration': 8.0,
            'Physical Activity Level': 70,
            'Stress Level': 3,
            'BMI_Category_Encoded': 0,  # 正常体重
            'Age': 28,
            'Gender_Encoded': 1,  # 男性
            'Occupation_Target_Encoded': 0.5,
            'BP_Category_Encoded': 2,  # 正常血压
            'Heart Rate': 70,
            'Daily Steps': 10000,
            'Active_Lifestyle': 1,  # 活跃
            'Optimal_Sleep_Duration': 1,  # 达到最优睡眠
            'Stress_Activity_Ratio': 0.043,  # 3/70
            'Age_Group_Encoded': 0,  # 青年
            'Is_High_Pressure_Job': 0,
            'BMI_Sleep_Interaction': 0.0,  # 正常体重 * 睡眠时长
            'Stress_Sleep_Interaction': 24.0,  # 3 * 8
            'Age_Sleep_Interaction': 224.0  # 28 * 8
        },
        {
            'name': '高压力工作者 - 睡眠不足',
            'Sleep Duration': 5.5,
            'Physical Activity Level': 30,
            'Stress Level': 8,
            'BMI_Category_Encoded': 2,  # 肥胖
            'Age': 35,
            'Gender_Encoded': 0,  # 女性
            'Occupation_Target_Encoded': 0.8,
            'BP_Category_Encoded': 2,  # 正常血压
            'Heart Rate': 85,
            'Daily Steps': 3000,
            'Active_Lifestyle': 0,  # 不活跃
            'Optimal_Sleep_Duration': 0,  # 未达到最优睡眠
            'Stress_Activity_Ratio': 0.267,  # 8/30
            'Age_Group_Encoded': 1,  # 中年
            'Is_High_Pressure_Job': 1,
            'BMI_Sleep_Interaction': 11.0,  # 肥胖 * 睡眠时长
            'Stress_Sleep_Interaction': 44.0,  # 8 * 5.5
            'Age_Sleep_Interaction': 192.5  # 35 * 5.5
        },
        {
            'name': '退休人员 - 良好习惯',
            'Sleep Duration': 7.5,
            'Physical Activity Level': 50,
            'Stress Level': 4,
            'BMI_Category_Encoded': 0,  # 正常体重
            'Age': 65,
            'Gender_Encoded': 1,  # 男性
            'Occupation_Target_Encoded': 0.2,
            'BP_Category_Encoded': 2,  # 正常血压
            'Heart Rate': 72,
            'Daily Steps': 6000,
            'Active_Lifestyle': 1,  # 活跃
            'Optimal_Sleep_Duration': 1,  # 达到最优睡眠
            'Stress_Activity_Ratio': 0.08,  # 4/50
            'Age_Group_Encoded': 2,  # 老年
            'Is_High_Pressure_Job': 0,
            'BMI_Sleep_Interaction': 0.0,
            'Stress_Sleep_Interaction': 30.0,  # 4 * 7.5
            'Age_Sleep_Interaction': 487.5  # 65 * 7.5
        },
        {
            'name': '学生 - 备考期',
            'Sleep Duration': 6.0,
            'Physical Activity Level': 40,
            'Stress Level': 7,
            'BMI_Category_Encoded': 1,  # 超重
            'Age': 22,
            'Gender_Encoded': 0,  # 女性
            'Occupation_Target_Encoded': 0.4,
            'BP_Category_Encoded': 2,  # 正常血压
            'Heart Rate': 78,
            'Daily Steps': 5000,
            'Active_Lifestyle': 0,  # 不活跃
            'Optimal_Sleep_Duration': 0,  # 未达到最优睡眠
            'Stress_Activity_Ratio': 0.175,  # 7/40
            'Age_Group_Encoded': 0,  # 青年
            'Is_High_Pressure_Job': 0,
            'BMI_Sleep_Interaction': 6.0,
            'Stress_Sleep_Interaction': 42.0,  # 7 * 6
            'Age_Sleep_Interaction': 132.0  # 22 * 6
        }
    ]

    return samples

def predict_sleep_quality(model, scaler, sample_data):
    """预测睡眠质量"""
    # 提取样本名称
    sample_name = sample_data.pop('name')

    # 创建DataFrame
    df = pd.DataFrame([sample_data])

    # 特征缩放
    df_scaled = scaler.transform(df)

    # 预测
    prediction = model.predict(df_scaled)[0]

    # 计算置信区间
    lower_95 = prediction - 1.96 * STD_RESIDUAL
    upper_95 = prediction + 1.96 * STD_RESIDUAL

    lower_68 = prediction - 1.0 * STD_RESIDUAL
    upper_68 = prediction + 1.0 * STD_RESIDUAL

    return {
        'name': sample_name,
        'prediction': prediction,
        'lower_95': lower_95,
        'upper_95': upper_95,
        'lower_68': lower_68,
        'upper_68': upper_68
    }

def interpret_quality(score):
    """解释睡眠质量"""
    if score < 5:
        return "差 (Poor)"
    elif score < 7:
        return "一般 (Fair)"
    elif score < 8:
        return "良好 (Good)"
    else:
        return "优秀 (Excellent)"

def main():
    """主函数"""
    print("\n" + "="*80)
    print("睡眠质量预测示例")
    print("="*80)

    # 加载模型
    model, scaler = load_model()

    # 创建示例数据
    print("\n创建示例数据...")
    samples = create_sample_data()
    print(f"[OK] 创建了 {len(samples)} 个示例样本")

    # 预测每个样本
    print("\n" + "="*80)
    print("预测结果")
    print("="*80)

    for i, sample in enumerate(samples, 1):
        # 预测
        result = predict_sleep_quality(model, scaler, sample.copy())

        print(f"\n样本 {i}: {result['name']}")
        print("-" * 80)
        print(f"  预测睡眠质量: {result['prediction']:.2f}分")
        print(f"  质量等级: {interpret_quality(result['prediction'])}")
        print(f"  95%置信区间: [{result['lower_95']:.2f}, {result['upper_95']:.2f}]")
        print(f"  68%置信区间: [{result['lower_68']:.2f}, {result['upper_68']:.2f}]")

        # 输入特征摘要
        print(f"\n  关键输入特征:")
        print(f"    - 睡眠时长: {sample['Sleep Duration']}小时")
        print(f"    - 压力水平: {sample['Stress Level']}/10")
        print(f"    - 运动水平: {sample['Physical Activity Level']}分钟/天")
        print(f"    - 年龄: {sample['Age']}岁")
        print(f"    - 每日步数: {sample['Daily Steps']}步")
        print(f"    - 达到最优睡眠: {'是' if sample['Optimal_Sleep_Duration'] else '否'}")

    print("\n" + "="*80)
    print("预测完成")
    print("="*80)

    # 总结
    print("\n说明:")
    print("- 睡眠质量评分范围: 4-9分")
    print("- 评分越高，睡眠质量越好")
    print("- 置信区间表示预测的不确定性范围")
    print("- 95%置信区间: 有95%的概率真实值在此区间内")
    print("- 68%置信区间: 有68%的概率真实值在此区间内")

if __name__ == "__main__":
    main()
