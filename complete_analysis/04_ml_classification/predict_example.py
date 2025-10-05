"""
睡眠障碍预测模型使用示例
========================

本脚本展示如何使用训练好的模型进行睡眠障碍预测

日期：2025-10-03
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

# 路径配置
BASE_DIR = r"F:\项目\数分项目\Lifestyle and Sleep Patterns"
MODEL_DIR = os.path.join(BASE_DIR, "complete_analysis", "04_ml_classification", "models")

def load_model_components():
    """加载模型和相关组件"""
    print("正在加载模型组件...")

    # 加载最佳模型
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    model = joblib.load(model_path)
    print(f"[OK] 模型加载成功: {model.__class__.__name__}")

    # 加载标准化器
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    scaler = joblib.load(scaler_path)
    print("[OK] StandardScaler加载成功")

    # 加载特征名称
    feature_names_path = os.path.join(MODEL_DIR, "feature_names.json")
    with open(feature_names_path, 'r', encoding='utf-8') as f:
        feature_names = json.load(f)
    print(f"[OK] 特征名称加载成功: {len(feature_names)}个特征")

    # 加载模型配置
    config_path = os.path.join(MODEL_DIR, "model_config.json")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    class_names = config['class_names']
    print(f"[OK] 类别名称: {', '.join(class_names)}")

    print()

    return model, scaler, feature_names, class_names

def prepare_input_data(feature_names):
    """
    准备输入数据示例

    在实际使用中，你应该根据实际情况填充这些特征值
    """
    # 示例1: 健康个体
    example_1 = {
        'BMI_Category_Encoded': 0,  # 正常BMI
        'Occupation_Target_Encoded': 0.1,  # 低压力职业
        'BP_Category_Encoded': 2,  # 正常血压
        'Age_Group_Encoded': 0,  # 年轻
        'Gender_Encoded': 0,  # 女性
        'Physical Activity Level': 60,  # 高活动水平
        'Daily Steps': 8000,  # 较多步数
        'Sleep Duration': 7.5,  # 良好睡眠时长
        'Stress Level': 4,  # 低压力
        'Heart Rate': 70,  # 正常心率
        'Active_Lifestyle': 1,  # 积极生活方式
        'Optimal_Sleep_Duration': 1,  # 最佳睡眠时长
        'Is_Healthcare_Worker': 0,  # 非医护人员
        'Is_High_Pressure_Job': 0,  # 非高压职业
        'BMI_Sleep_Interaction': 0.0,  # BMI*睡眠时长
        'Stress_Activity_Ratio': 0.067,  # 压力/活动比率
        'Age_Sleep_Interaction': 210.0,  # 年龄*睡眠时长
    }

    # 示例2: 失眠风险个体
    example_2 = {
        'BMI_Category_Encoded': 1,  # 超重
        'Occupation_Target_Encoded': 0.8,  # 高压力职业
        'BP_Category_Encoded': 2,  # 正常血压
        'Age_Group_Encoded': 1,  # 中年
        'Gender_Encoded': 0,
        'Physical Activity Level': 30,  # 低活动水平
        'Daily Steps': 3000,  # 较少步数
        'Sleep Duration': 5.5,  # 睡眠不足
        'Stress Level': 8,  # 高压力
        'Heart Rate': 85,  # 偏高心率
        'Active_Lifestyle': 0,  # 不活跃
        'Optimal_Sleep_Duration': 0,  # 非最佳睡眠
        'Is_Healthcare_Worker': 1,  # 医护人员
        'Is_High_Pressure_Job': 1,  # 高压职业
        'BMI_Sleep_Interaction': 5.5,
        'Stress_Activity_Ratio': 0.267,
        'Age_Sleep_Interaction': 220.0,
    }

    # 示例3: 睡眠呼吸暂停风险个体
    example_3 = {
        'BMI_Category_Encoded': 2,  # 肥胖
        'Occupation_Target_Encoded': 0.5,
        'BP_Category_Encoded': 2,  # 高血压
        'Age_Group_Encoded': 2,  # 老年
        'Gender_Encoded': 1,  # 男性
        'Physical Activity Level': 20,  # 很低活动
        'Daily Steps': 2000,
        'Sleep Duration': 6.0,
        'Stress Level': 7,
        'Heart Rate': 90,
        'Active_Lifestyle': 0,
        'Optimal_Sleep_Duration': 0,
        'Is_Healthcare_Worker': 0,
        'Is_High_Pressure_Job': 0,
        'BMI_Sleep_Interaction': 12.0,
        'Stress_Activity_Ratio': 0.35,
        'Age_Sleep_Interaction': 300.0,
    }

    # 转换为DataFrame
    examples = pd.DataFrame([example_1, example_2, example_3])

    # 确保特征顺序正确
    examples = examples[feature_names]

    return examples

def predict(model, scaler, data, class_names):
    """
    使用模型进行预测

    参数:
        model: 训练好的模型
        scaler: StandardScaler对象
        data: 输入数据 (DataFrame)
        class_names: 类别名称列表

    返回:
        predictions: 预测的类别
        probabilities: 预测概率
    """
    # 1. 标准化输入数据
    data_scaled = scaler.transform(data)

    # 2. 进行预测
    predictions = model.predict(data_scaled)
    probabilities = model.predict_proba(data_scaled)

    return predictions, probabilities

def display_predictions(predictions, probabilities, class_names):
    """显示预测结果"""
    print("=" * 80)
    print("预测结果".center(70))
    print("=" * 80)

    for i, (pred, proba) in enumerate(zip(predictions, probabilities), 1):
        print(f"\n样本 {i}:")
        print(f"  预测类别: {class_names[pred]} (类别 {pred})")
        print(f"  预测置信度: {proba[pred]:.2%}")
        print(f"  各类别概率:")
        for j, class_name in enumerate(class_names):
            print(f"    {class_name}: {proba[j]:.2%}")

        # 风险提示
        if pred == 0:
            print(f"  [状态] 睡眠状况良好，无明显障碍")
        elif pred == 1:
            print(f"  [提示] 存在失眠风险，建议改善睡眠卫生习惯")
        elif pred == 2:
            print(f"  [警告] 存在睡眠呼吸暂停风险，建议就医检查")

def predict_from_file(model, scaler, feature_names, class_names, input_file, output_file=None):
    """
    从CSV文件读取数据并进行批量预测

    参数:
        model: 训练好的模型
        scaler: StandardScaler对象
        feature_names: 特征名称列表
        class_names: 类别名称列表
        input_file: 输入CSV文件路径
        output_file: 输出CSV文件路径（可选）
    """
    print(f"\n从文件读取数据: {input_file}")

    # 读取数据
    df = pd.read_csv(input_file)
    print(f"读取了 {len(df)} 条记录")

    # 确保包含所有必需的特征
    missing_features = set(feature_names) - set(df.columns)
    if missing_features:
        print(f"[错误] 缺少特征: {missing_features}")
        return

    # 选择特征
    X = df[feature_names]

    # 预测
    predictions, probabilities = predict(model, scaler, X, class_names)

    # 添加预测结果到原始数据
    df['Predicted_Class'] = predictions
    df['Predicted_Class_Name'] = [class_names[p] for p in predictions]
    df['Prediction_Confidence'] = probabilities.max(axis=1)

    # 添加各类别概率
    for i, class_name in enumerate(class_names):
        df[f'Prob_{class_name}'] = probabilities[:, i]

    # 保存结果
    if output_file:
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存到: {output_file}")

    # 显示统计
    print(f"\n预测结果统计:")
    for class_id, class_name in enumerate(class_names):
        count = (predictions == class_id).sum()
        pct = count / len(predictions) * 100
        print(f"  {class_name}: {count} ({pct:.1f}%)")

    return df

def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("睡眠障碍预测模型 - 使用示例".center(70))
    print("=" * 80 + "\n")

    # 1. 加载模型
    model, scaler, feature_names, class_names = load_model_components()

    # 2. 准备示例数据
    print("准备示例数据...")
    examples = prepare_input_data(feature_names)
    print(f"[OK] 准备了 {len(examples)} 个示例\n")

    # 3. 进行预测
    print("正在进行预测...")
    predictions, probabilities = predict(model, scaler, examples, class_names)

    # 4. 显示结果
    display_predictions(predictions, probabilities, class_names)

    print("\n" + "=" * 80)
    print("\n使用说明:")
    print("-" * 80)
    print("1. 修改 prepare_input_data() 函数中的特征值来预测你的数据")
    print("2. 或者使用 predict_from_file() 函数从CSV文件批量预测")
    print("3. 确保输入数据包含所有17个必需的特征")
    print("4. 特征值必须经过相同的特征工程处理")
    print()
    print("必需的特征:")
    for i, feat in enumerate(feature_names, 1):
        print(f"  {i}. {feat}")
    print("\n" + "=" * 80 + "\n")

if __name__ == "__main__":
    main()
