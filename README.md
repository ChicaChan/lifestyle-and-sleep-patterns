# Lifestyle and Sleep Patterns Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Data Analysis](https://img.shields.io/badge/analysis-comprehensive-green.svg)]()

A comprehensive data analysis project exploring the relationship between lifestyle factors and sleep health patterns using machine learning and statistical methods.

## 📊 Project Overview

This project performs an end-to-end data analysis on sleep health and lifestyle patterns, including:

- 🔍 **Data Quality Assessment** - Comprehensive quality checks and data cleaning
- 📈 **Exploratory Data Analysis** - Statistical analysis and visualization
- 🔧 **Feature Engineering** - Advanced feature creation and selection
- 🤖 **Machine Learning** - Classification and regression modeling
- 🧠 **Model Interpretability** - SHAP analysis and feature importance
- 🎯 **Clustering Analysis** - Pattern discovery and segmentation

## 📁 Project Structure

```
lifestyle-and-sleep-patterns/
├── data_storage/                      # Dataset files
│   ├── Sleep_health_and_lifestyle_dataset.csv
│   └── lifestyle-and-sleep-patterns-metadata.json
│
├── visualizations/                    # Generated charts and plots
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance_comparison.png
│   └── regression/
│
├── complete_analysis/                 # Complete analysis pipeline
│   ├── 00_data/                      # Cleaned data
│   ├── 01_quality_report/            # Data quality reports
│   ├── 02_eda/                       # Exploratory data analysis
│   ├── 03_feature_engineering/       # Feature engineering
│   ├── 04_ml_classification/         # Classification models
│   ├── 05_ml_regression/             # Regression models
│   ├── 06_interpretability/          # Model interpretability
│   ├── 07_clustering/                # Clustering analysis
│   ├── README.md                     # Detailed analysis documentation
│   ├── 综合分析报告.md                # Comprehensive report (Chinese)
│   └── Sleep_Health_Analysis_Kaggle.ipynb
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
└── LICENSE                            # MIT License

```

## 📦 Dataset Information

**Dataset**: Sleep Health and Lifestyle Dataset
**Source**: [Kaggle](https://www.kaggle.com/datasets/minahilfatima12328/lifestyle-and-sleep-patterns)
**Size**: 374 records × 13 features

### Features

- **Demographic**: Person ID, Gender, Age, Occupation
- **Sleep Metrics**: Sleep Duration, Quality of Sleep, Sleep Disorder
- **Lifestyle**: Physical Activity Level, Daily Steps
- **Health Indicators**: Stress Level, BMI Category, Blood Pressure, Heart Rate

### Data Quality Score: 98.41/100 (Grade A - Excellent)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository
```bash
git clone https://github.com/ChicaChan/lifestyle-and-sleep-patterns.git
cd lifestyle-and-sleep-patterns
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Explore the analysis
```bash
# View the main analysis notebook
jupyter notebook complete_analysis/Sleep_Health_Analysis_Kaggle.ipynb

# Or run individual analysis scripts
python complete_analysis/data_quality_check.py
```

## 🔬 Analysis Pipeline

### 1. Data Quality Assessment
- **Completeness Check**: 95.50/100
- **Accuracy Validation**: 99.20/100
- **Consistency Analysis**: 100.00/100
- **Data Cleaning**: Missing value imputation, outlier detection

### 2. Exploratory Data Analysis
- Statistical summaries and distributions
- Correlation analysis
- Hypothesis testing (t-test, chi-square, ANOVA)
- Group comparisons

### 3. Feature Engineering
- Blood pressure decomposition (Systolic/Diastolic)
- Feature scaling and normalization
- Categorical encoding
- Multicollinearity analysis (VIF)

### 4. Machine Learning Models

#### Classification (Sleep Disorder Prediction)
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- Gradient Boosting

**Best Model**: XGBoost (Accuracy: ~85%)

#### Regression (Sleep Quality Prediction)
- Linear Regression
- Ridge/Lasso Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor

**Best Model**: XGBoost (R² Score: ~0.85)

### 5. Model Interpretability
- SHAP (SHapley Additive exPlanations) analysis
- Feature importance ranking
- Partial dependence plots
- Decision path analysis

### 6. Clustering Analysis
- K-Means clustering
- Optimal cluster determination
- Pattern segmentation
- Cluster profiling

## 📊 Key Findings

### Sleep Disorder Distribution
- **No Disorder**: 58.56%
- **Sleep Apnea**: 20.86%
- **Insomnia**: 20.59%

### Top Contributing Factors
1. **Sleep Duration** - Most significant predictor
2. **Stress Level** - Strong correlation with sleep quality
3. **BMI Category** - Associated with sleep disorders
4. **Physical Activity** - Positive impact on sleep health
5. **Occupation** - Different sleep patterns across professions

### Health Insights
- Optimal sleep duration: 7-8 hours
- High stress correlates with poor sleep quality
- Regular physical activity improves sleep
- BMI and blood pressure affect sleep patterns

## 🛠️ Technology Stack

### Core Libraries
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Statistical Analysis**: scipy, statsmodels
- **Machine Learning**: scikit-learn, xgboost, lightgbm
- **Model Persistence**: joblib
- **Interpretability**: shap (if available)

### Development Tools
- Jupyter Notebook
- Python 3.8+
- Git version control

## 📈 Results & Visualizations

The project includes comprehensive visualizations:

- **Quality Reports**: Missing values, outliers, data distributions
- **EDA Charts**: Correlation matrices, distribution plots, box plots
- **Model Performance**: Confusion matrices, ROC curves, residual plots
- **Feature Analysis**: Importance ranking, SHAP plots, VIF analysis
- **Clustering**: Silhouette analysis, cluster profiles

## 📝 Documentation

- [`complete_analysis/README.md`](complete_analysis/README.md) - Detailed analysis documentation
- [`complete_analysis/综合分析报告.md`](complete_analysis/综合分析报告.md) - Comprehensive report (Chinese)
- Quality reports in `complete_analysis/01_quality_report/`
- Model documentation in respective model directories

## 🔄 Reproducibility

All analysis steps are reproducible:

1. Data quality check and cleaning scripts
2. Feature engineering pipeline
3. Model training with fixed random seeds
4. Comprehensive logging and metrics tracking

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset source: [Kaggle - Lifestyle and Sleep Patterns](https://www.kaggle.com/datasets/minahilfatima12328/lifestyle-and-sleep-patterns)
- Original dataset creator: Minahil Fatima

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This project is for educational and research purposes. The analysis provides insights into sleep health patterns but should not be used as medical advice.
