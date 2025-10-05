"""
特征工程模块
============

该模块负责从清洗后的数据创建衍生特征、编码分类变量，并为机器学习建模准备数据集。

主要功能:
---------
1. 创建健康指标衍生特征（睡眠效率、压力运动比等）
2. 创建年龄和职业相关特征
3. 分类变量编码（Label、Ordinal、Target、One-Hot）
4. 特征缩放与标准化
5. 特征重要性评估（相关性、VIF分析）
6. 生成多个机器学习就绪数据集

日期: 2025-10-03
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# 可视化库
import matplotlib.pyplot as plt
import seaborn as sns

# 机器学习库
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OrdinalEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    特征工程类

    负责创建衍生特征、编码分类变量、缩放特征，并为机器学习准备数据集。

    Attributes:
        data_path (str): 输入数据路径
        output_dir (str): 输出目录路径
        df (pd.DataFrame): 原始数据
        df_features (pd.DataFrame): 特征工程后的数据
        feature_metadata (Dict): 特征元数据
        encoding_mappings (Dict): 编码映射字典
    """

    def __init__(self, data_path: str, output_dir: str):
        """
        初始化特征工程类

        Args:
            data_path: 清洗后的数据文件路径
            output_dir: 输出目录路径
        """
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.df = None
        self.df_features = None
        self.feature_metadata = {
            'original_features': [],
            'derived_features': [],
            'encoded_features': [],
            'scaled_features': [],
            'feature_descriptions': {},
            'feature_types': {},
            'feature_groups': {}
        }
        self.encoding_mappings = {}

        logger.info(f"特征工程类初始化完成: {self.data_path}")

    def load_data(self) -> pd.DataFrame:
        """
        加载清洗后的数据

        Returns:
            加载的DataFrame
        """
        try:
            self.df = pd.read_csv(self.data_path)
            # 创建数据副本用于特征工程
            self.df_features = self.df.copy()

            logger.info(f"数据加载成功: {self.df.shape}")
            logger.info(f"列名: {list(self.df.columns)}")

            # 记录原始特征
            self.feature_metadata['original_features'] = list(self.df.columns)

            return self.df

        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise

    def create_age_groups(self) -> pd.DataFrame:
        """
        创建年龄分组特征

        Returns:
            包含年龄分组的DataFrame
        """
        logger.info("创建年龄分组特征...")

        # Age_Group: 粗分组（Young, Middle, Senior）
        self.df_features['Age_Group'] = pd.cut(
            self.df_features['Age'],
            bins=[26, 35, 50, 60],
            labels=['Young', 'Middle', 'Senior'],
            include_lowest=True
        )

        # Age_Category_Fine: 细分组（5年一档）
        self.df_features['Age_Category_Fine'] = pd.cut(
            self.df_features['Age'],
            bins=[24, 29, 34, 39, 44, 49, 54, 60],
            labels=['25-29', '30-34', '35-39', '40-44', '45-49', '50-54', '55-59'],
            include_lowest=True
        )

        # 记录特征元数据
        self.feature_metadata['derived_features'].extend(['Age_Group', 'Age_Category_Fine'])
        self.feature_metadata['feature_descriptions']['Age_Group'] = '年龄粗分组：Young(27-35), Middle(36-50), Senior(51-59)'
        self.feature_metadata['feature_descriptions']['Age_Category_Fine'] = '年龄细分组：5年为一档'
        self.feature_metadata['feature_types']['Age_Group'] = 'categorical'
        self.feature_metadata['feature_types']['Age_Category_Fine'] = 'categorical'

        logger.info("年龄分组特征创建完成")
        return self.df_features

    def create_bp_category(self) -> pd.DataFrame:
        """
        创建血压分类特征

        Returns:
            包含血压分类的DataFrame
        """
        logger.info("创建血压分类特征...")

        def categorize_bp(row):
            """血压分类函数"""
            systolic = row['Systolic_BP']
            diastolic = row['Diastolic_BP']

            if systolic >= 130 or diastolic >= 80:
                return 'High'
            elif systolic >= 120 and diastolic < 80:
                return 'Elevated'
            else:
                return 'Normal'

        # BP_Category: 血压分类
        self.df_features['BP_Category'] = self.df_features.apply(categorize_bp, axis=1)

        # High_Risk_BP: 高血压风险标记
        self.df_features['High_Risk_BP'] = (
            (self.df_features['Systolic_BP'] >= 140) |
            (self.df_features['Diastolic_BP'] >= 90)
        ).astype(int)

        # 记录特征元数据
        self.feature_metadata['derived_features'].extend(['BP_Category', 'High_Risk_BP'])
        self.feature_metadata['feature_descriptions']['BP_Category'] = '血压分类：Normal(<120/80), Elevated(120-129/<80), High(≥130/≥80)'
        self.feature_metadata['feature_descriptions']['High_Risk_BP'] = '高血压风险标记：Systolic≥140 或 Diastolic≥90'
        self.feature_metadata['feature_types']['BP_Category'] = 'categorical'
        self.feature_metadata['feature_types']['High_Risk_BP'] = 'binary'

        logger.info("血压分类特征创建完成")
        return self.df_features

    def create_heart_rate_category(self) -> pd.DataFrame:
        """
        创建心率分类特征

        Returns:
            包含心率分类的DataFrame
        """
        logger.info("创建心率分类特征...")

        # Heart_Rate_Category: 心率分类
        self.df_features['Heart_Rate_Category'] = pd.cut(
            self.df_features['Heart Rate'],
            bins=[0, 60, 80, 100, 150],
            labels=['Low', 'Normal', 'Elevated', 'High'],
            include_lowest=True
        )

        # 记录特征元数据
        self.feature_metadata['derived_features'].append('Heart_Rate_Category')
        self.feature_metadata['feature_descriptions']['Heart_Rate_Category'] = '心率分类：Low(<60), Normal(60-80), Elevated(80-100), High(>100)'
        self.feature_metadata['feature_types']['Heart_Rate_Category'] = 'categorical'

        logger.info("心率分类特征创建完成")
        return self.df_features

    def create_occupation_features(self) -> pd.DataFrame:
        """
        创建职业相关特征

        Returns:
            包含职业特征的DataFrame
        """
        logger.info("创建职业相关特征...")

        # 基于EDA的职业压力等级分类
        high_stress_jobs = ['Sales Representative', 'Salesperson', 'Scientist']
        medium_stress_jobs = ['Nurse', 'Teacher', 'Lawyer']
        low_stress_jobs = ['Doctor', 'Engineer', 'Accountant', 'Software Engineer', 'Manager']

        def occupation_stress_level(occupation):
            """职业压力等级"""
            if occupation in high_stress_jobs:
                return 'High'
            elif occupation in medium_stress_jobs:
                return 'Medium'
            else:
                return 'Low'

        # Occupation_Stress_Level: 职业压力等级
        self.df_features['Occupation_Stress_Level'] = self.df_features['Occupation'].apply(
            occupation_stress_level
        )

        # Is_Healthcare_Worker: 医疗工作者标记
        self.df_features['Is_Healthcare_Worker'] = (
            self.df_features['Occupation'].isin(['Doctor', 'Nurse'])
        ).astype(int)

        # Is_High_Pressure_Job: 高压职业标记
        self.df_features['Is_High_Pressure_Job'] = (
            self.df_features['Occupation'].isin(['Sales Representative', 'Salesperson', 'Scientist', 'Lawyer'])
        ).astype(int)

        # 记录特征元数据
        new_features = ['Occupation_Stress_Level', 'Is_Healthcare_Worker', 'Is_High_Pressure_Job']
        self.feature_metadata['derived_features'].extend(new_features)
        self.feature_metadata['feature_descriptions']['Occupation_Stress_Level'] = '职业压力等级：High/Medium/Low'
        self.feature_metadata['feature_descriptions']['Is_Healthcare_Worker'] = '是否为医疗工作者（Doctor/Nurse）'
        self.feature_metadata['feature_descriptions']['Is_High_Pressure_Job'] = '是否为高压职业'
        self.feature_metadata['feature_types']['Occupation_Stress_Level'] = 'categorical'
        self.feature_metadata['feature_types']['Is_Healthcare_Worker'] = 'binary'
        self.feature_metadata['feature_types']['Is_High_Pressure_Job'] = 'binary'

        logger.info("职业相关特征创建完成")
        return self.df_features

    def create_health_indicators(self) -> pd.DataFrame:
        """
        创建健康指标衍生特征

        Returns:
            包含健康指标的DataFrame
        """
        logger.info("创建健康指标衍生特征...")

        # Sleep_Efficiency: 睡眠效率 = 睡眠质量 / 睡眠时长
        self.df_features['Sleep_Efficiency'] = (
            self.df_features['Quality of Sleep'] / self.df_features['Sleep Duration']
        ).round(4)

        # Stress_Activity_Ratio: 压力运动比 = 压力水平 / 运动水平
        # 防止除零
        self.df_features['Stress_Activity_Ratio'] = (
            self.df_features['Stress Level'] /
            (self.df_features['Physical Activity Level'] + 1)
        ).round(4)

        # Active_Lifestyle: 活跃生活方式标记
        self.df_features['Active_Lifestyle'] = (
            (self.df_features['Physical Activity Level'] >= 60) &
            (self.df_features['Daily Steps'] >= 7000)
        ).astype(int)

        # Optimal_Sleep_Duration: 最优睡眠时长标记
        self.df_features['Optimal_Sleep_Duration'] = (
            (self.df_features['Sleep Duration'] >= 7.0) &
            (self.df_features['Sleep Duration'] <= 8.5)
        ).astype(int)

        # 记录特征元数据
        new_features = ['Sleep_Efficiency', 'Stress_Activity_Ratio', 'Active_Lifestyle', 'Optimal_Sleep_Duration']
        self.feature_metadata['derived_features'].extend(new_features)
        self.feature_metadata['feature_descriptions']['Sleep_Efficiency'] = '睡眠效率 = 睡眠质量 / 睡眠时长'
        self.feature_metadata['feature_descriptions']['Stress_Activity_Ratio'] = '压力运动比 = 压力水平 / 运动水平'
        self.feature_metadata['feature_descriptions']['Active_Lifestyle'] = '活跃生活方式标记：运动≥60 且 步数≥7000'
        self.feature_metadata['feature_descriptions']['Optimal_Sleep_Duration'] = '最优睡眠时长标记：7.0-8.5小时'

        for feature in new_features[:2]:
            self.feature_metadata['feature_types'][feature] = 'numerical'
        for feature in new_features[2:]:
            self.feature_metadata['feature_types'][feature] = 'binary'

        logger.info("健康指标特征创建完成")
        return self.df_features

    def create_interaction_features(self) -> pd.DataFrame:
        """
        创建交互特征

        Returns:
            包含交互特征的DataFrame
        """
        logger.info("创建交互特征...")

        # BMI_Sleep_Interaction: BMI与睡眠时长的交互
        # 创建BMI的数值映射
        bmi_mapping = {'Normal': 0, 'Overweight': 1, 'Obese': 2}
        bmi_numeric = self.df_features['BMI Category'].map(bmi_mapping)
        self.df_features['BMI_Sleep_Interaction'] = (
            bmi_numeric * self.df_features['Sleep Duration']
        ).round(4)

        # Stress_Sleep_Interaction: 压力与睡眠的交互
        self.df_features['Stress_Sleep_Interaction'] = (
            self.df_features['Stress Level'] * self.df_features['Sleep Duration']
        ).round(4)

        # Age_Sleep_Interaction: 年龄与睡眠的交互
        self.df_features['Age_Sleep_Interaction'] = (
            self.df_features['Age'] * self.df_features['Sleep Duration']
        ).round(4)

        # 记录特征元数据
        new_features = ['BMI_Sleep_Interaction', 'Stress_Sleep_Interaction', 'Age_Sleep_Interaction']
        self.feature_metadata['derived_features'].extend(new_features)
        self.feature_metadata['feature_descriptions']['BMI_Sleep_Interaction'] = 'BMI类别与睡眠时长的交互效应'
        self.feature_metadata['feature_descriptions']['Stress_Sleep_Interaction'] = '压力水平与睡眠时长的交互效应'
        self.feature_metadata['feature_descriptions']['Age_Sleep_Interaction'] = '年龄与睡眠时长的交互效应'

        for feature in new_features:
            self.feature_metadata['feature_types'][feature] = 'interaction'

        logger.info("交互特征创建完成")
        return self.df_features

    def create_target_variables(self) -> pd.DataFrame:
        """
        创建目标变量

        Returns:
            包含目标变量的DataFrame
        """
        logger.info("创建目标变量...")

        # Sleep_Disorder_Binary: 二分类目标（有/无睡眠障碍）
        self.df_features['Sleep_Disorder_Binary'] = (
            self.df_features['Sleep Disorder'] != 'No Disorder'
        ).astype(int)

        # Sleep_Disorder_Type: 三分类目标（0=无障碍, 1=失眠, 2=睡眠呼吸暂停）
        disorder_type_mapping = {
            'No Disorder': 0,
            'Insomnia': 1,
            'Sleep Apnea': 2
        }
        self.df_features['Sleep_Disorder_Type'] = self.df_features['Sleep Disorder'].map(
            disorder_type_mapping
        )

        # Sleep_Quality_Category: 睡眠质量分类（用于分类任务）
        self.df_features['Sleep_Quality_Category'] = pd.cut(
            self.df_features['Quality of Sleep'],
            bins=[3, 5, 7, 10],
            labels=['Poor', 'Fair', 'Good'],
            include_lowest=True
        )

        # 记录编码映射
        self.encoding_mappings['Sleep_Disorder_Binary'] = {
            0: 'No Disorder',
            1: 'Has Disorder'
        }
        self.encoding_mappings['Sleep_Disorder_Type'] = disorder_type_mapping

        # 记录特征元数据
        new_features = ['Sleep_Disorder_Binary', 'Sleep_Disorder_Type', 'Sleep_Quality_Category']
        self.feature_metadata['derived_features'].extend(new_features)
        self.feature_metadata['feature_descriptions']['Sleep_Disorder_Binary'] = '二分类目标：0=无障碍, 1=有障碍'
        self.feature_metadata['feature_descriptions']['Sleep_Disorder_Type'] = '三分类目标：0=无障碍, 1=失眠, 2=睡眠呼吸暂停'
        self.feature_metadata['feature_descriptions']['Sleep_Quality_Category'] = '睡眠质量分类：Poor(4-5), Fair(6-7), Good(8-9)'

        logger.info("目标变量创建完成")
        return self.df_features

    def encode_categorical_features(self) -> pd.DataFrame:
        """
        编码分类变量

        Returns:
            包含编码特征的DataFrame
        """
        logger.info("编码分类变量...")

        # 1. Gender编码：Label Encoding
        gender_mapping = {'Male': 0, 'Female': 1}
        self.df_features['Gender_Encoded'] = self.df_features['Gender'].map(gender_mapping)
        self.encoding_mappings['Gender'] = gender_mapping

        # 2. BMI Category编码：Ordinal Encoding
        bmi_mapping = {'Normal': 0, 'Overweight': 1, 'Obese': 2}
        self.df_features['BMI_Category_Encoded'] = self.df_features['BMI Category'].map(bmi_mapping)
        self.encoding_mappings['BMI_Category'] = bmi_mapping

        # 3. BP_Category编码：Ordinal Encoding
        bp_mapping = {'Normal': 0, 'Elevated': 1, 'High': 2}
        self.df_features['BP_Category_Encoded'] = self.df_features['BP_Category'].map(bp_mapping)
        self.encoding_mappings['BP_Category'] = bp_mapping

        # 4. Heart_Rate_Category编码：Ordinal Encoding
        hr_mapping = {'Low': 0, 'Normal': 1, 'Elevated': 2, 'High': 3}
        self.df_features['Heart_Rate_Category_Encoded'] = self.df_features['Heart_Rate_Category'].astype(str).map(hr_mapping)
        self.encoding_mappings['Heart_Rate_Category'] = hr_mapping

        # 5. Age_Group编码：Ordinal Encoding
        age_group_mapping = {'Young': 0, 'Middle': 1, 'Senior': 2}
        self.df_features['Age_Group_Encoded'] = self.df_features['Age_Group'].astype(str).map(age_group_mapping)
        self.encoding_mappings['Age_Group'] = age_group_mapping

        # 6. Occupation_Stress_Level编码：Ordinal Encoding
        stress_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        self.df_features['Occupation_Stress_Encoded'] = self.df_features['Occupation_Stress_Level'].map(stress_mapping)
        self.encoding_mappings['Occupation_Stress_Level'] = stress_mapping

        # 7. Occupation编码：Label Encoding
        occupation_le = LabelEncoder()
        self.df_features['Occupation_Encoded'] = occupation_le.fit_transform(self.df_features['Occupation'])
        self.encoding_mappings['Occupation_Label'] = dict(
            zip(occupation_le.classes_, occupation_le.transform(occupation_le.classes_))
        )

        # 8. Occupation编码：Target Encoding（基于睡眠障碍率）
        occupation_disorder_rate = self.df_features.groupby('Occupation')['Sleep_Disorder_Binary'].mean()
        self.df_features['Occupation_Target_Encoded'] = self.df_features['Occupation'].map(
            occupation_disorder_rate
        ).round(4)
        self.encoding_mappings['Occupation_Target'] = occupation_disorder_rate.to_dict()

        # 9. Sleep_Quality_Category编码
        quality_mapping = {'Poor': 0, 'Fair': 1, 'Good': 2}
        self.df_features['Sleep_Quality_Category_Encoded'] = self.df_features['Sleep_Quality_Category'].astype(str).map(quality_mapping)
        self.encoding_mappings['Sleep_Quality_Category'] = quality_mapping

        # 记录编码特征
        encoded_features = [
            'Gender_Encoded', 'BMI_Category_Encoded', 'BP_Category_Encoded',
            'Heart_Rate_Category_Encoded', 'Age_Group_Encoded', 'Occupation_Stress_Encoded',
            'Occupation_Encoded', 'Occupation_Target_Encoded', 'Sleep_Quality_Category_Encoded'
        ]
        self.feature_metadata['encoded_features'].extend(encoded_features)

        logger.info(f"分类变量编码完成，共编码 {len(encoded_features)} 个特征")
        return self.df_features

    def create_onehot_encoding(self) -> pd.DataFrame:
        """
        创建One-Hot编码（用于某些模型）

        Returns:
            包含One-Hot编码的DataFrame
        """
        logger.info("创建One-Hot编码...")

        # Occupation的One-Hot编码
        occupation_dummies = pd.get_dummies(
            self.df_features['Occupation'],
            prefix='Occupation',
            drop_first=False
        )
        self.df_features = pd.concat([self.df_features, occupation_dummies], axis=1)

        # 记录One-Hot特征
        onehot_features = list(occupation_dummies.columns)
        self.feature_metadata['encoded_features'].extend(onehot_features)

        logger.info(f"One-Hot编码完成，创建 {len(onehot_features)} 个特征")
        return self.df_features

    def scale_features(self) -> pd.DataFrame:
        """
        特征缩放与标准化

        Returns:
            包含缩放特征的DataFrame
        """
        logger.info("执行特征缩放与标准化...")

        # 需要标准化的连续特征
        numeric_features = [
            'Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
            'Stress Level', 'Heart Rate', 'Daily Steps', 'Systolic_BP', 'Diastolic_BP',
            'Sleep_Efficiency', 'Stress_Activity_Ratio', 'BMI_Sleep_Interaction',
            'Stress_Sleep_Interaction', 'Age_Sleep_Interaction'
        ]

        # StandardScaler标准化
        scaler_std = StandardScaler()
        scaled_features = scaler_std.fit_transform(self.df_features[numeric_features])
        scaled_df = pd.DataFrame(
            scaled_features,
            columns=[f"{col}_scaled" for col in numeric_features],
            index=self.df_features.index
        )
        self.df_features = pd.concat([self.df_features, scaled_df], axis=1)

        # MinMaxScaler归一化（0-1范围）
        scaler_minmax = MinMaxScaler()
        normalized_features = scaler_minmax.fit_transform(self.df_features[numeric_features])
        normalized_df = pd.DataFrame(
            normalized_features,
            columns=[f"{col}_normalized" for col in numeric_features],
            index=self.df_features.index
        )
        self.df_features = pd.concat([self.df_features, normalized_df], axis=1)

        # 记录缩放特征
        scaled_feature_names = list(scaled_df.columns) + list(normalized_df.columns)
        self.feature_metadata['scaled_features'].extend(scaled_feature_names)

        logger.info(f"特征缩放完成，创建 {len(scaled_feature_names)} 个缩放特征")
        return self.df_features

    def calculate_vif(self, features: List[str]) -> pd.DataFrame:
        """
        计算方差膨胀因子（VIF）识别多重共线性

        Args:
            features: 特征列表

        Returns:
            VIF结果DataFrame
        """
        logger.info("计算VIF（方差膨胀因子）...")

        try:
            # 准备数据：只使用数值型特征
            X = self.df_features[features].select_dtypes(include=[np.number]).dropna()

            # 计算VIF
            vif_data = pd.DataFrame()
            vif_data["Feature"] = X.columns
            vif_data["VIF"] = [
                variance_inflation_factor(X.values, i) for i in range(X.shape[1])
            ]

            vif_data = vif_data.sort_values('VIF', ascending=False).reset_index(drop=True)

            logger.info(f"VIF计算完成，共分析 {len(vif_data)} 个特征")
            logger.info(f"高VIF特征（>10）: {len(vif_data[vif_data['VIF'] > 10])}")

            return vif_data

        except Exception as e:
            logger.warning(f"VIF计算失败: {e}")
            return pd.DataFrame()

    def calculate_feature_importance(self) -> pd.DataFrame:
        """
        计算特征与目标变量的相关性（初步特征重要性）

        Returns:
            特征重要性DataFrame
        """
        logger.info("计算特征重要性（相关性分析）...")

        # 获取所有数值型特征
        numeric_features = self.df_features.select_dtypes(include=[np.number]).columns.tolist()

        # 移除目标变量和ID列
        exclude_cols = ['Person ID', 'Sleep_Disorder_Binary', 'Sleep_Disorder_Type',
                        'Sleep_Quality_Category_Encoded', 'Quality of Sleep']
        numeric_features = [f for f in numeric_features if f not in exclude_cols]

        # 计算与二分类目标的相关性
        correlations_binary = []
        for feature in numeric_features:
            corr = self.df_features[feature].corr(self.df_features['Sleep_Disorder_Binary'])
            correlations_binary.append({
                'Feature': feature,
                'Correlation_Binary': abs(corr),
                'Correlation_Binary_Raw': corr
            })

        # 计算与三分类目标的相关性
        correlations_type = []
        for feature in numeric_features:
            corr = self.df_features[feature].corr(self.df_features['Sleep_Disorder_Type'])
            correlations_type.append({
                'Feature': feature,
                'Correlation_Type': abs(corr),
                'Correlation_Type_Raw': corr
            })

        # 合并结果
        df_corr_binary = pd.DataFrame(correlations_binary)
        df_corr_type = pd.DataFrame(correlations_type)

        feature_importance = df_corr_binary.merge(df_corr_type, on='Feature')
        feature_importance = feature_importance.sort_values(
            'Correlation_Binary', ascending=False
        ).reset_index(drop=True)

        logger.info(f"特征重要性计算完成，共分析 {len(feature_importance)} 个特征")

        return feature_importance

    def prepare_ml_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        准备机器学习就绪的数据集

        Returns:
            分类数据集和回归数据集的元组
        """
        logger.info("准备机器学习数据集...")

        # === 分类数据集 ===
        # 选择用于分类的特征（只保留数值型）
        classification_features = [
            # 原始数值特征
            'Age', 'Sleep Duration', 'Physical Activity Level', 'Stress Level',
            'Heart Rate', 'Daily Steps', 'Systolic_BP', 'Diastolic_BP',

            # 编码的分类特征
            'Gender_Encoded', 'BMI_Category_Encoded', 'BP_Category_Encoded',
            'Heart_Rate_Category_Encoded', 'Age_Group_Encoded', 'Occupation_Stress_Encoded',
            'Occupation_Encoded', 'Occupation_Target_Encoded',

            # 衍生特征
            'Sleep_Efficiency', 'Stress_Activity_Ratio', 'Active_Lifestyle',
            'Optimal_Sleep_Duration', 'High_Risk_BP', 'Is_Healthcare_Worker',
            'Is_High_Pressure_Job',

            # 交互特征
            'BMI_Sleep_Interaction', 'Stress_Sleep_Interaction', 'Age_Sleep_Interaction',

            # 目标变量
            'Sleep_Disorder_Binary', 'Sleep_Disorder_Type'
        ]

        ml_classification = self.df_features[classification_features].copy()

        # === 回归数据集 ===
        # 选择用于回归的特征（预测睡眠质量）
        regression_features = [
            # 原始数值特征（排除Quality of Sleep）
            'Age', 'Sleep Duration', 'Physical Activity Level', 'Stress Level',
            'Heart Rate', 'Daily Steps', 'Systolic_BP', 'Diastolic_BP',

            # 编码的分类特征
            'Gender_Encoded', 'BMI_Category_Encoded', 'BP_Category_Encoded',
            'Heart_Rate_Category_Encoded', 'Age_Group_Encoded', 'Occupation_Stress_Encoded',
            'Occupation_Encoded', 'Occupation_Target_Encoded',

            # 衍生特征（排除Sleep_Efficiency，因为包含目标变量）
            'Stress_Activity_Ratio', 'Active_Lifestyle', 'Optimal_Sleep_Duration',
            'High_Risk_BP', 'Is_Healthcare_Worker', 'Is_High_Pressure_Job',

            # 交互特征
            'BMI_Sleep_Interaction', 'Stress_Sleep_Interaction', 'Age_Sleep_Interaction',

            # 目标变量
            'Quality of Sleep'
        ]

        ml_regression = self.df_features[regression_features].copy()

        logger.info(f"分类数据集形状: {ml_classification.shape}")
        logger.info(f"回归数据集形状: {ml_regression.shape}")

        return ml_classification, ml_regression

    def save_datasets(self):
        """
        保存所有数据集和元数据
        """
        logger.info("保存数据集和元数据...")

        # 1. 保存完整特征工程数据集
        output_path = self.output_dir / 'feature_engineered_data.csv'
        self.df_features.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"完整特征工程数据已保存: {output_path}")

        # 2. 准备并保存ML数据集
        ml_classification, ml_regression = self.prepare_ml_datasets()

        classification_path = self.output_dir / 'ml_ready_classification.csv'
        ml_classification.to_csv(classification_path, index=False, encoding='utf-8-sig')
        logger.info(f"分类数据集已保存: {classification_path}")

        regression_path = self.output_dir / 'ml_ready_regression.csv'
        ml_regression.to_csv(regression_path, index=False, encoding='utf-8-sig')
        logger.info(f"回归数据集已保存: {regression_path}")

        # 3. 保存特征元数据
        self.feature_metadata['total_features'] = len(self.df_features.columns)
        self.feature_metadata['original_feature_count'] = len(self.feature_metadata['original_features'])
        self.feature_metadata['derived_feature_count'] = len(self.feature_metadata['derived_features'])
        self.feature_metadata['encoded_feature_count'] = len(self.feature_metadata['encoded_features'])
        self.feature_metadata['scaled_feature_count'] = len(self.feature_metadata['scaled_features'])

        metadata_path = self.output_dir / 'feature_metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.feature_metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"特征元数据已保存: {metadata_path}")

        # 4. 保存编码映射
        encoding_path = self.output_dir / 'encoding_mappings.json'
        # 转换为可JSON序列化的格式
        serializable_mappings = {}
        for key, value in self.encoding_mappings.items():
            if isinstance(value, dict):
                serializable_mappings[key] = {str(k): float(v) if isinstance(v, (np.integer, np.floating)) else v
                                             for k, v in value.items()}
            else:
                serializable_mappings[key] = value

        with open(encoding_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_mappings, f, indent=2, ensure_ascii=False)
        logger.info(f"编码映射已保存: {encoding_path}")

    def create_visualizations(self, feature_importance: pd.DataFrame, vif_data: pd.DataFrame):
        """
        创建可视化图表

        Args:
            feature_importance: 特征重要性DataFrame
            vif_data: VIF分析DataFrame
        """
        logger.info("创建可视化图表...")

        viz_dir = self.output_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)

        # 设置样式
        sns.set_style("whitegrid")

        # === 1. 特征相关性条形图 ===
        plt.figure(figsize=(14, 10))

        # 取前30个最相关的特征
        top_features = feature_importance.head(30).copy()

        plt.barh(range(len(top_features)), top_features['Correlation_Binary'],
                 color='steelblue', alpha=0.7, label='与睡眠障碍(二分类)相关性')
        plt.yticks(range(len(top_features)), top_features['Feature'], fontsize=9)
        plt.xlabel('绝对相关系数', fontsize=12)
        plt.title('特征与睡眠障碍的相关性分析 (Top 30)', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        plt.savefig(viz_dir / 'feature_correlations.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("特征相关性图表已保存")

        # === 2. 关键衍生特征分布图 ===
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        key_features = [
            'Sleep_Efficiency', 'Stress_Activity_Ratio', 'BMI_Sleep_Interaction',
            'Stress_Sleep_Interaction', 'Age_Sleep_Interaction', 'Occupation_Target_Encoded'
        ]

        for idx, feature in enumerate(key_features):
            if feature in self.df_features.columns:
                # 根据睡眠障碍分组绘制分布
                for disorder_type in self.df_features['Sleep Disorder'].unique():
                    data = self.df_features[self.df_features['Sleep Disorder'] == disorder_type][feature]
                    axes[idx].hist(data, alpha=0.5, bins=20, label=disorder_type, density=True)

                axes[idx].set_xlabel(feature, fontsize=10)
                axes[idx].set_ylabel('密度', fontsize=10)
                axes[idx].set_title(f'{feature} 分布', fontsize=11, fontweight='bold')
                axes[idx].legend(fontsize=8)
                axes[idx].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(viz_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("特征分布图表已保存")

        # === 3. VIF分析图 ===
        if not vif_data.empty:
            plt.figure(figsize=(14, 10))

            # 取VIF值最高的30个特征
            top_vif = vif_data.head(30).copy()

            # 根据VIF值设置颜色
            colors = ['red' if x > 10 else 'orange' if x > 5 else 'green'
                     for x in top_vif['VIF']]

            plt.barh(range(len(top_vif)), top_vif['VIF'], color=colors, alpha=0.7)
            plt.yticks(range(len(top_vif)), top_vif['Feature'], fontsize=9)
            plt.xlabel('VIF值', fontsize=12)
            plt.title('方差膨胀因子（VIF）分析 - 多重共线性检测', fontsize=14, fontweight='bold')
            plt.axvline(x=5, color='orange', linestyle='--', linewidth=2, label='中等共线性(VIF=5)')
            plt.axvline(x=10, color='red', linestyle='--', linewidth=2, label='高度共线性(VIF=10)')
            plt.legend()
            plt.gca().invert_yaxis()
            plt.tight_layout()

            plt.savefig(viz_dir / 'vif_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("VIF分析图表已保存")

        # === 4. 特征重要性对比图（二分类 vs 三分类）===
        plt.figure(figsize=(14, 10))

        top_20 = feature_importance.head(20).copy()

        x = np.arange(len(top_20))
        width = 0.35

        plt.barh(x - width/2, top_20['Correlation_Binary'], width,
                label='二分类相关性', color='steelblue', alpha=0.7)
        plt.barh(x + width/2, top_20['Correlation_Type'], width,
                label='三分类相关性', color='coral', alpha=0.7)

        plt.yticks(x, top_20['Feature'], fontsize=9)
        plt.xlabel('绝对相关系数', fontsize=12)
        plt.title('特征重要性对比：二分类 vs 三分类目标', fontsize=14, fontweight='bold')
        plt.legend()
        plt.gca().invert_yaxis()
        plt.tight_layout()

        plt.savefig(viz_dir / 'feature_importance_initial.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("特征重要性对比图已保存")

        logger.info("所有可视化图表创建完成")

    def generate_report(self, feature_importance: pd.DataFrame, vif_data: pd.DataFrame):
        """
        生成特征工程报告

        Args:
            feature_importance: 特征重要性DataFrame
            vif_data: VIF分析DataFrame
        """
        logger.info("生成特征工程报告...")

        report_path = self.output_dir / 'feature_engineering_report.md'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 特征工程报告\n\n")
            f.write(f"**生成日期**: 2025-10-03\n\n")
            f.write("---\n\n")

            # 1. 执行总结
            f.write("## 1. 执行总结\n\n")
            f.write(f"- **原始数据**: {self.df.shape[0]} 行 × {self.df.shape[1]} 列\n")
            f.write(f"- **特征工程后**: {self.df_features.shape[0]} 行 × {self.df_features.shape[1]} 列\n")
            f.write(f"- **原始特征数**: {len(self.feature_metadata['original_features'])}\n")
            f.write(f"- **衍生特征数**: {len(self.feature_metadata['derived_features'])}\n")
            f.write(f"- **编码特征数**: {len(self.feature_metadata['encoded_features'])}\n")
            f.write(f"- **缩放特征数**: {len(self.feature_metadata['scaled_features'])}\n")
            f.write(f"- **总特征数**: {self.df_features.shape[1]}\n\n")

            # 2. 特征创建详情
            f.write("## 2. 特征创建详情\n\n")

            f.write("### 2.1 健康指标衍生特征\n\n")
            health_features = {
                'Sleep_Efficiency': '睡眠效率 = 睡眠质量 / 睡眠时长',
                'Stress_Activity_Ratio': '压力运动比 = 压力水平 / (运动水平 + 1)',
                'Active_Lifestyle': '活跃生活方式标记（运动≥60 且 步数≥7000）',
                'Optimal_Sleep_Duration': '最优睡眠时长标记（7.0-8.5小时）',
            }
            for feature, desc in health_features.items():
                f.write(f"- **{feature}**: {desc}\n")
            f.write("\n")

            f.write("### 2.2 血压相关特征\n\n")
            bp_features = {
                'BP_Category': '血压分类（Normal/Elevated/High）',
                'High_Risk_BP': '高血压风险标记（收缩压≥140 或 舒张压≥90）',
            }
            for feature, desc in bp_features.items():
                f.write(f"- **{feature}**: {desc}\n")
            f.write("\n")

            f.write("### 2.3 心率分类特征\n\n")
            f.write("- **Heart_Rate_Category**: 心率分类（Low/Normal/Elevated/High）\n")
            f.write("  - Low: <60\n")
            f.write("  - Normal: 60-80\n")
            f.write("  - Elevated: 80-100\n")
            f.write("  - High: >100\n\n")

            f.write("### 2.4 年龄分组特征\n\n")
            f.write("- **Age_Group**: 年龄粗分组\n")
            f.write("  - Young: 27-35岁\n")
            f.write("  - Middle: 36-50岁\n")
            f.write("  - Senior: 51-59岁\n")
            f.write("- **Age_Category_Fine**: 年龄细分组（5年一档）\n\n")

            f.write("### 2.5 职业相关特征\n\n")
            f.write("- **Occupation_Stress_Level**: 职业压力等级（High/Medium/Low）\n")
            f.write("  - High Stress: Sales Representative, Salesperson, Scientist\n")
            f.write("  - Medium Stress: Nurse, Teacher, Lawyer\n")
            f.write("  - Low Stress: Doctor, Engineer, Accountant, Software Engineer, Manager\n")
            f.write("- **Is_Healthcare_Worker**: 医疗工作者标记（Doctor/Nurse）\n")
            f.write("- **Is_High_Pressure_Job**: 高压职业标记\n\n")

            f.write("### 2.6 交互特征\n\n")
            interaction_features = {
                'BMI_Sleep_Interaction': 'BMI类别 × 睡眠时长',
                'Stress_Sleep_Interaction': '压力水平 × 睡眠时长',
                'Age_Sleep_Interaction': '年龄 × 睡眠时长',
            }
            for feature, desc in interaction_features.items():
                f.write(f"- **{feature}**: {desc}\n")
            f.write("\n")

            f.write("### 2.7 目标变量\n\n")
            f.write("- **Sleep_Disorder_Binary**: 二分类目标（0=无障碍, 1=有障碍）\n")
            f.write("- **Sleep_Disorder_Type**: 三分类目标（0=无障碍, 1=失眠, 2=睡眠呼吸暂停）\n")
            f.write("- **Sleep_Quality_Category**: 睡眠质量分类（Poor/Fair/Good）\n\n")

            # 3. 编码策略
            f.write("## 3. 编码策略\n\n")

            f.write("### 3.1 Label Encoding（标签编码）\n\n")
            f.write("**Gender（性别）**:\n")
            f.write("- Male → 0\n")
            f.write("- Female → 1\n\n")

            f.write("**Occupation（职业）**: 各职业映射为唯一数值\n\n")

            f.write("### 3.2 Ordinal Encoding（有序编码）\n\n")
            f.write("**BMI Category（BMI分类）**:\n")
            f.write("- Normal → 0\n")
            f.write("- Overweight → 1\n")
            f.write("- Obese → 2\n\n")

            f.write("**BP_Category（血压分类）**:\n")
            f.write("- Normal → 0\n")
            f.write("- Elevated → 1\n")
            f.write("- High → 2\n\n")

            f.write("**Heart_Rate_Category（心率分类）**:\n")
            f.write("- Low → 0\n")
            f.write("- Normal → 1\n")
            f.write("- Elevated → 2\n")
            f.write("- High → 3\n\n")

            f.write("**Age_Group（年龄组）**:\n")
            f.write("- Young → 0\n")
            f.write("- Middle → 1\n")
            f.write("- Senior → 2\n\n")

            f.write("**Occupation_Stress_Level（职业压力等级）**:\n")
            f.write("- Low → 0\n")
            f.write("- Medium → 1\n")
            f.write("- High → 2\n\n")

            f.write("### 3.3 Target Encoding（目标编码）\n\n")
            f.write("**Occupation_Target_Encoded**: 基于各职业的睡眠障碍发生率编码\n\n")
            if 'Occupation_Target' in self.encoding_mappings:
                f.write("| 职业 | 睡眠障碍率 |\n")
                f.write("|------|----------|\n")
                for occ, rate in sorted(self.encoding_mappings['Occupation_Target'].items(),
                                       key=lambda x: x[1], reverse=True):
                    f.write(f"| {occ} | {rate:.4f} |\n")
                f.write("\n")

            f.write("### 3.4 One-Hot Encoding（独热编码）\n\n")
            f.write("为Occupation创建了独热编码，共生成 11 个二进制特征列。\n\n")

            # 4. 特征缩放
            f.write("## 4. 特征缩放\n\n")
            f.write("对所有连续数值特征应用了两种缩放方法：\n\n")
            f.write("1. **StandardScaler（标准化）**: 转换为均值为0、标准差为1的分布（后缀_scaled）\n")
            f.write("2. **MinMaxScaler（归一化）**: 缩放到[0, 1]范围（后缀_normalized）\n\n")
            f.write("缩放的特征包括：Age, Sleep Duration, Physical Activity Level, Stress Level, Heart Rate, Daily Steps, Systolic_BP, Diastolic_BP, 以及所有衍生数值特征。\n\n")

            # 5. 特征相关性分析
            f.write("## 5. 特征相关性分析\n\n")
            f.write("### 5.1 与睡眠障碍（二分类）最相关的前20个特征\n\n")
            f.write("| 排名 | 特征名称 | 相关系数 |\n")
            f.write("|------|----------|----------|\n")
            for idx, row in feature_importance.head(20).iterrows():
                f.write(f"| {idx+1} | {row['Feature']} | {row['Correlation_Binary']:.4f} |\n")
            f.write("\n")

            f.write("### 5.2 与睡眠障碍类型（三分类）最相关的前20个特征\n\n")
            top_20_type = feature_importance.nsmallest(20, 'Correlation_Type', keep='first')
            top_20_type = feature_importance.sort_values('Correlation_Type', ascending=False).head(20)
            f.write("| 排名 | 特征名称 | 相关系数 |\n")
            f.write("|------|----------|----------|\n")
            for idx, row in top_20_type.iterrows():
                f.write(f"| {idx+1} | {row['Feature']} | {row['Correlation_Type']:.4f} |\n")
            f.write("\n")

            # 6. VIF分析
            if not vif_data.empty:
                f.write("## 6. 多重共线性分析（VIF）\n\n")
                f.write("**VIF解读**:\n")
                f.write("- VIF < 5: 无共线性问题\n")
                f.write("- 5 ≤ VIF < 10: 中等共线性\n")
                f.write("- VIF ≥ 10: 高度共线性（建议移除或合并）\n\n")

                high_vif = vif_data[vif_data['VIF'] > 10]
                medium_vif = vif_data[(vif_data['VIF'] >= 5) & (vif_data['VIF'] < 10)]

                f.write(f"### 6.1 高度共线性特征（VIF≥10）: {len(high_vif)} 个\n\n")
                if len(high_vif) > 0:
                    f.write("| 特征名称 | VIF值 |\n")
                    f.write("|----------|-------|\n")
                    for _, row in high_vif.iterrows():
                        f.write(f"| {row['Feature']} | {row['VIF']:.2f} |\n")
                    f.write("\n")
                else:
                    f.write("无高度共线性特征。\n\n")

                f.write(f"### 6.2 中等共线性特征（5≤VIF<10）: {len(medium_vif)} 个\n\n")
                if len(medium_vif) > 0:
                    f.write("| 特征名称 | VIF值 |\n")
                    f.write("|----------|-------|\n")
                    for _, row in medium_vif.iterrows():
                        f.write(f"| {row['Feature']} | {row['VIF']:.2f} |\n")
                    f.write("\n")
                else:
                    f.write("无中等共线性特征。\n\n")

            # 7. 数据集概览
            f.write("## 7. 生成的数据集\n\n")
            f.write("### 7.1 feature_engineered_data.csv\n")
            f.write(f"- **用途**: 包含所有原始和衍生特征的完整数据集\n")
            f.write(f"- **形状**: {self.df_features.shape[0]} 行 × {self.df_features.shape[1]} 列\n")
            f.write(f"- **特征类型**: 原始、衍生、编码、缩放\n\n")

            f.write("### 7.2 ml_ready_classification.csv\n")
            f.write(f"- **用途**: 用于睡眠障碍分类任务\n")
            f.write(f"- **目标变量**: Sleep_Disorder_Binary（二分类）, Sleep_Disorder_Type（三分类）\n")
            f.write(f"- **特征数**: 包含所有数值型特征（已编码）\n")
            f.write(f"- **数据类型**: 仅数值型\n\n")

            f.write("### 7.3 ml_ready_regression.csv\n")
            f.write(f"- **用途**: 用于睡眠质量回归任务\n")
            f.write(f"- **目标变量**: Quality of Sleep\n")
            f.write(f"- **特征数**: 包含所有数值型特征（已编码，排除Sleep_Efficiency）\n")
            f.write(f"- **数据类型**: 仅数值型\n\n")

            f.write("### 7.4 feature_metadata.json\n")
            f.write(f"- **用途**: 特征元数据和描述\n")
            f.write(f"- **内容**: 特征列表、类型、描述、分组信息\n\n")

            f.write("### 7.5 encoding_mappings.json\n")
            f.write(f"- **用途**: 分类变量编码映射\n")
            f.write(f"- **内容**: 所有编码方法的映射字典\n\n")

            # 8. 建模建议
            f.write("## 8. 建模建议\n\n")

            f.write("### 8.1 分类任务建议\n\n")
            f.write("**推荐特征子集（基于相关性分析）**:\n\n")
            top_classification_features = feature_importance.head(15)['Feature'].tolist()
            for i, feature in enumerate(top_classification_features, 1):
                f.write(f"{i}. {feature}\n")
            f.write("\n")

            f.write("**推荐模型**:\n")
            f.write("- Random Forest（对共线性不敏感）\n")
            f.write("- XGBoost / LightGBM（处理非线性关系）\n")
            f.write("- Logistic Regression（需先处理共线性）\n")
            f.write("- SVM（使用标准化特征）\n\n")

            f.write("### 8.2 回归任务建议\n\n")
            f.write("**注意事项**:\n")
            f.write("- 避免使用Sleep_Efficiency（包含目标变量）\n")
            f.write("- 考虑使用交互特征捕捉非线性关系\n")
            f.write("- 可能需要特征选择以减少共线性\n\n")

            f.write("**推荐模型**:\n")
            f.write("- Ridge/Lasso Regression（处理共线性）\n")
            f.write("- Random Forest Regressor\n")
            f.write("- Gradient Boosting Regressor\n\n")

            f.write("### 8.3 特征选择建议\n\n")
            f.write("**方法1: 基于相关性**\n")
            f.write("- 选择与目标变量相关性>0.1的特征\n")
            f.write("- 移除相互之间高度相关（>0.9）的特征\n\n")

            f.write("**方法2: 基于VIF**\n")
            f.write("- 迭代移除VIF>10的特征\n")
            f.write("- 保留业务重要性高的特征\n\n")

            f.write("**方法3: 基于模型**\n")
            f.write("- 使用Random Forest的feature_importances_\n")
            f.write("- 使用Lasso的系数进行特征选择\n")
            f.write("- 递归特征消除（RFE）\n\n")

            # 9. 数据质量验证
            f.write("## 9. 数据质量验证\n\n")

            # 检查缺失值
            missing_counts = self.df_features.isnull().sum()
            total_missing = missing_counts.sum()

            f.write(f"### 9.1 缺失值检查\n\n")
            f.write(f"- **总缺失值**: {total_missing}\n")
            if total_missing > 0:
                f.write(f"- **含缺失值的列**: {len(missing_counts[missing_counts > 0])}\n\n")
                f.write("| 列名 | 缺失数量 | 缺失比例 |\n")
                f.write("|------|----------|----------|\n")
                for col, count in missing_counts[missing_counts > 0].items():
                    ratio = count / len(self.df_features) * 100
                    f.write(f"| {col} | {count} | {ratio:.2f}% |\n")
                f.write("\n")
            else:
                f.write("- **结果**: ✓ 无缺失值\n\n")

            # 数据类型检查
            f.write(f"### 9.2 数据类型分布\n\n")
            dtype_counts = self.df_features.dtypes.value_counts()
            f.write("| 数据类型 | 列数 |\n")
            f.write("|----------|------|\n")
            for dtype, count in dtype_counts.items():
                f.write(f"| {dtype} | {count} |\n")
            f.write("\n")

            # 10. 总结与下一步
            f.write("## 10. 总结与下一步\n\n")
            f.write("### 10.1 完成的工作\n\n")
            f.write("✓ 创建了全面的衍生特征（健康指标、年龄分组、职业特征等）\n")
            f.write("✓ 实现了多种编码策略（Label、Ordinal、Target、One-Hot）\n")
            f.write("✓ 应用了特征缩放（StandardScaler、MinMaxScaler）\n")
            f.write("✓ 生成了交互特征捕捉非线性关系\n")
            f.write("✓ 创建了多个目标变量（二分类、三分类、质量分类）\n")
            f.write("✓ 执行了特征重要性初步评估\n")
            f.write("✓ 进行了VIF分析识别共线性\n")
            f.write("✓ 生成了ML就绪的数据集\n\n")

            f.write("### 10.2 下一步工作\n\n")
            f.write("1. **特征选择**: 基于VIF和相关性分析选择最优特征子集\n")
            f.write("2. **模型训练**: 使用多种算法训练分类和回归模型\n")
            f.write("3. **模型评估**: 交叉验证、超参数调优、性能评估\n")
            f.write("4. **特征重要性分析**: 使用训练好的模型分析特征贡献\n")
            f.write("5. **模型解释**: SHAP值分析、部分依赖图等\n\n")

            f.write("---\n\n")
            f.write("**日期**: 2025-10-03\n")

        logger.info(f"特征工程报告已生成: {report_path}")

    def run_pipeline(self):
        """
        执行完整的特征工程流程
        """
        logger.info("=" * 60)
        logger.info("开始特征工程流程")
        logger.info("=" * 60)

        try:
            # 1. 加载数据
            self.load_data()

            # 2. 创建年龄分组特征
            self.create_age_groups()

            # 3. 创建血压分类特征
            self.create_bp_category()

            # 4. 创建心率分类特征
            self.create_heart_rate_category()

            # 5. 创建职业相关特征
            self.create_occupation_features()

            # 6. 创建健康指标特征
            self.create_health_indicators()

            # 7. 创建交互特征
            self.create_interaction_features()

            # 8. 创建目标变量
            self.create_target_variables()

            # 9. 编码分类变量
            self.encode_categorical_features()

            # 10. 创建One-Hot编码
            self.create_onehot_encoding()

            # 11. 特征缩放
            self.scale_features()

            # 12. 计算特征重要性
            feature_importance = self.calculate_feature_importance()

            # 13. VIF分析
            # 选择用于VIF分析的特征（排除高度相关的缩放特征）
            vif_features = [
                'Age', 'Sleep Duration', 'Physical Activity Level', 'Stress Level',
                'Heart Rate', 'Daily Steps', 'Systolic_BP', 'Diastolic_BP',
                'Sleep_Efficiency', 'Stress_Activity_Ratio',
                'BMI_Sleep_Interaction', 'Stress_Sleep_Interaction', 'Age_Sleep_Interaction',
                'Gender_Encoded', 'BMI_Category_Encoded', 'BP_Category_Encoded',
                'Occupation_Encoded'
            ]
            vif_data = self.calculate_vif(vif_features)

            # 14. 保存数据集和元数据
            self.save_datasets()

            # 15. 保存特征重要性和VIF结果
            feature_importance.to_csv(
                self.output_dir / 'feature_importance.csv',
                index=False,
                encoding='utf-8-sig'
            )
            if not vif_data.empty:
                vif_data.to_csv(
                    self.output_dir / 'vif_analysis.csv',
                    index=False,
                    encoding='utf-8-sig'
                )

            # 16. 创建可视化
            self.create_visualizations(feature_importance, vif_data)

            # 17. 生成报告
            self.generate_report(feature_importance, vif_data)

            logger.info("=" * 60)
            logger.info("特征工程流程完成！")
            logger.info("=" * 60)
            logger.info(f"最终特征数: {self.df_features.shape[1]}")
            logger.info(f"原始特征: {len(self.feature_metadata['original_features'])}")
            logger.info(f"衍生特征: {len(self.feature_metadata['derived_features'])}")
            logger.info(f"编码特征: {len(self.feature_metadata['encoded_features'])}")
            logger.info(f"缩放特征: {len(self.feature_metadata['scaled_features'])}")

            return True

        except Exception as e:
            logger.error(f"特征工程流程失败: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """
    主函数
    """
    # 配置路径
    data_path = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\00_data\cleaned_data.csv"
    output_dir = r"F:\项目\数分项目\Lifestyle and Sleep Patterns\complete_analysis\03_feature_engineering"

    # 创建特征工程实例
    fe = FeatureEngineer(data_path, output_dir)

    # 运行完整流程
    success = fe.run_pipeline()

    if success:
        print("\n✓ 特征工程成功完成！")
        print(f"\n输出文件位置: {output_dir}")
        print("\n生成的文件:")
        print("  1. feature_engineered_data.csv - 完整特征工程数据")
        print("  2. ml_ready_classification.csv - 分类任务数据集")
        print("  3. ml_ready_regression.csv - 回归任务数据集")
        print("  4. feature_metadata.json - 特征元数据")
        print("  5. encoding_mappings.json - 编码映射")
        print("  6. feature_importance.csv - 特征重要性分析")
        print("  7. vif_analysis.csv - VIF分析结果")
        print("  8. feature_engineering_report.md - 详细报告")
        print("  9. visualizations/ - 可视化图表")
        return 0
    else:
        print("\n✗ 特征工程失败！")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
