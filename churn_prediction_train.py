# -*- coding: utf-8 -*-
"""
====================================================
流失预测模型 - 训练模块
====================================================
模型: XGBoost
用途: 训练流失预测模型
调用方式: python churn_prediction_train.py
====================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import xgboost as xgb
import pickle
import os
from pathlib import Path

# 导入项目模块
from feature_engineering import extract_all_features, add_derived_features
from data_loader import load_config


def create_churn_label(df, ref_date=None, churn_days=30):
    """
    创建流失标签
    
    流失定义: 最后一次充值距离参考日期超过churn_days天
    """
    if ref_date is None:
        ref_date = pd.Timestamp.now()
    
    # 计算流失标签: 30天无充值 = 流失
    df['is_churn'] = (df['days_since_last_recharge'] > churn_days).astype(int)
    
    return df


def prepare_features(df):
    """准备模型特征"""
    # 排除非特征列
    exclude_cols = ['customer_id', 'is_churn']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # 处理缺失值
    X = df[feature_cols].fillna(0)
    
    # 处理无穷值
    X = X.replace([np.inf, -np.inf], 0)
    
    return X, feature_cols


def train_model(X, y, model_path=None):
    """训练XGBoost模型"""
    print("\n开始训练模型...")
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 计算类别权重
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    
    # XGBoost模型
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    # 训练
    model.fit(X_train, y_train)
    
    # 评估
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n===== 模型评估结果 =====")
    print(classification_report(y_test, y_pred))
    print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print(f"混淆矩阵:\n{cm}")
    
    # 交叉验证
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    print(f"5折交叉验证 AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n===== 特征重要性 Top 10 =====")
    print(feature_importance.head(10).to_string(index=False))
    
    # 保存模型
    if model_path is None:
        model_path = Path(__file__).parent / "models" / "churn_model.pkl"
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'feature_cols': X.columns.tolist(),
            'scaler': None
        }, f)
    
    print(f"\n模型已保存到: {model_path}")
    
    return model, feature_importance


def main():
    """主训练流程"""
    config = load_config()
    churn_config = config['churn']
    
    print("===== 流失预测模型训练 =====")
    
    # 1. 提取特征
    print("\n步骤1: 提取特征")
    df = extract_all_features()
    df = add_derived_features(df)
    
    # 2. 创建标签
    print("\n步骤2: 创建流失标签")
    df = create_churn_label(df, churn_days=churn_config['churn_days'])
    
    print(f"流失率: {df['is_churn'].mean()*100:.2f}%")
    
    # 3. 准备数据
    print("\n步骤3: 准备训练数据")
    X, feature_cols = prepare_features(df)
    y = df['is_churn']
    
    # 4. 训练模型
    print("\n步骤4: 训练模型")
    model, feature_importance = train_model(X, y)
    
    print("\n===== 训练完成 =====")
    
    return model, df, feature_importance


if __name__ == "__main__":
    main()
