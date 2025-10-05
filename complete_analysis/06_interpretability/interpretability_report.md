# 模型可解释性分析报告

## 📋 执行摘要

本报告基于XGBoost模型的内置特征重要性分析睡眠健康预测模型。

**分析模型:**
- 分类模型: XGBoost (睡眠障碍预测) - 17 个特征
- 回归模型: XGBoost (睡眠质量预测) - 18 个特征

---

## 🔍 分类模型分析 (睡眠障碍预测)

### Top 10 最重要特征

1. **BMI_Category_Encoded** - 重要性: 0.3712
2. **BMI_Sleep_Interaction** - 重要性: 0.0902
3. **Occupation_Target_Encoded** - 重要性: 0.0868
4. **Physical Activity Level** - 重要性: 0.0569
5. **Heart Rate** - 重要性: 0.0541
6. **Stress_Activity_Ratio** - 重要性: 0.0436
7. **Daily Steps** - 重要性: 0.0424
8. **Optimal_Sleep_Duration** - 重要性: 0.0419
9. **Is_Healthcare_Worker** - 重要性: 0.0354
10. **Gender_Encoded** - 重要性: 0.0288


### 关键洞察

1. **BMI_Category_Encoded** 是最关键的预测因子
   - 重要性得分: 0.3712 (远超其他特征)
   - 在睡眠障碍分类中起决定性作用

2. **Top 3 特征**:
   - BMI_Category_Encoded (0.3712)
   - BMI_Sleep_Interaction (0.0902)  
   - Occupation_Target_Encoded (0.0868)

---

## 📊 回归模型分析 (睡眠质量预测)

### Top 10 最重要特征

1. **Optimal_Sleep_Duration** - 重要性: 0.6038
2. **Sleep Duration** - 重要性: 0.2475
3. **Stress Level** - 重要性: 0.0479
4. **Stress_Sleep_Interaction** - 重要性: 0.0253
5. **Heart Rate** - 重要性: 0.0249
6. **BP_Category_Encoded** - 重要性: 0.0095
7. **Age** - 重要性: 0.0085
8. **BMI_Category_Encoded** - 重要性: 0.0068
9. **Age_Sleep_Interaction** - 重要性: 0.0067
10. **Daily Steps** - 重要性: 0.0042


### 关键洞察

1. **Optimal_Sleep_Duration** 是睡眠质量的主要决定因素
   - 重要性得分: 0.6038
   - 远超其他特征，对睡眠质量预测至关重要

2. **Top 3 特征**:
   - Optimal_Sleep_Duration (0.6038)
   - Sleep Duration (0.2475)
   - Stress Level (0.0479)

---

## 💡 模型对比分析

### 共同的重要特征

两个模型都重视：
- **睡眠时长相关特征** (Sleep Duration, Optimal_Sleep_Duration)
- **压力水平** (Stress Level, 交互项)
- **BMI类别** 和相关健康指标
- **心率** 等生理指标

### 模型特异性

**分类模型特点:**
- BMI类别编码是最重要特征 (0.3712)
- 职业编码权重较高
- 更关注社会经济因素

**回归模型特点:**
- 最优睡眠时长是主导因素 (0.6038)
- 睡眠时长本身次之 (0.2475)
- 更关注睡眠模式本身

---

## 🎯 基于分析的干预建议

### 高优先级 (最关键)

1. **体重管理** (分类模型最重要)
   - 维持健康BMI范围 (18.5-24.9)
   - 定期监测体重变化
   - 结合饮食和运动

2. **睡眠时长优化** (回归模型最重要)
   - 目标: 每晚7-9小时
   - 建立固定睡眠时间表
   - 改善睡眠环境

3. **压力管理**
   - 正念冥想、瑜伽
   - 专业心理支持
   - 工作生活平衡

### 中优先级

4. **职业健康** (分类模型权重高)
   - 识别职业压力源
   - 改善工作环境
   - 必要时考虑职业调整

5. **身体活动**
   - 增加日常步数
   - 规律有氧运动
   - 避免久坐

6. **心血管健康**
   - 监测心率和血压
   - 健康饮食
   - 适度运动

---

## 📊 可视化文件

1. `visualizations/clf_importance.png` - 分类模型特征重要性
2. `visualizations/reg_importance.png` - 回归模型特征重要性
3. `classification_feature_importance.csv` - 分类模型完整数据
4. `regression_feature_importance.csv` - 回归模型完整数据

---

## 📌 结论

1. **个性化策略**: 分类和回归模型关注点不同，需要针对性干预
2. **综合管理**: 体重、睡眠、压力三大支柱缺一不可
3. **可测量性**: 所有Top特征都可测量和干预
4. **优先次序**: BMI和睡眠时长是最优先改善目标

**生成时间**: 2025-10-04 16:01:45
