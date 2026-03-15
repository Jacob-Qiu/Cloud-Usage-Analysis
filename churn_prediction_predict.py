# -*- coding: utf-8 -*-
"""
====================================================
流失预测模型 - 使用/预测模块
====================================================
用途: 使用训练好的模型进行流失预测
调用方式: python churn_prediction_predict.py
输出: 未来三个月流失率预测值 + 分层清单
====================================================
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

from feature_engineering import extract_all_features, add_derived_features
from data_loader import load_config, load_all_data


def load_trained_model(model_path=None):
    """加载训练好的模型"""
    if model_path is None:
        model_path = Path(__file__).parent / "models" / "churn_model.pkl"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['feature_cols']


def prepare_prediction_features(df, feature_cols):
    """准备预测特征"""
    X = df[feature_cols].fillna(0)
    X = X.replace([np.inf, -np.inf], 0)
    return X


def predict_churn(df, model_path=None):
    """
    预测流失概率
    
    返回: 每个客户的流失概率
    """
    # 加载模型
    model, feature_cols = load_trained_model(model_path)
    
    # 准备特征
    X = prepare_prediction_features(df, feature_cols)
    
    # 预测概率
    churn_proba = model.predict_proba(X)[:, 1]
    
    return churn_proba


def calculate_churn_rate(churn_proba, threshold=0.5):
    """
    计算流失率
    
    参数:
        churn_proba: 每个客户的流失概率数组
        threshold: 流失判定阈值
    返回:
        流失率百分比
    """
    predicted_churn = (churn_proba >= threshold).astype(int)
    churn_rate = predicted_churn.mean() * 100
    return churn_rate


def generate_churn_report(df, churn_proba, config):
    """
    生成流失预测报告
    """
    threshold = config['churn']
    
    # 添加预测结果
    result_df = df.copy()
    result_df['churn_probability'] = churn_proba
    
    # 分层
    result_df['risk_level'] = pd.cut(
        churn_proba,
        bins=[0, threshold['medium_risk_threshold'], threshold['high_risk_threshold'], 1.0],
        labels=['低风险', '中风险', '高风险']
    )
    
    # 计算流失率
    overall_churn_rate = calculate_churn_rate(churn_proba, threshold['medium_risk_threshold'])
    
    # 按风险分层统计
    risk_stats = result_df.groupby('risk_level').agg({
        'customer_id': 'count',
        'churn_probability': 'mean'
    }).rename(columns={'customer_id': '客户数量', 'churn_probability': '平均流失概率'})
    
    report = {
        'overall_churn_rate': overall_churn_rate,
        'total_customers': len(churn_proba),
        'high_risk_count': (churn_proba >= threshold['high_risk_threshold']).sum(),
        'medium_risk_count': ((churn_proba >= threshold['medium_risk_threshold']) & 
                              (churn_proba < threshold['high_risk_threshold'])).sum(),
        'low_risk_count': (churn_proba < threshold['medium_risk_threshold']).sum(),
        'risk_stats': risk_stats,
        'high_risk_customers': result_df[result_df['risk_level'] == '高风险'][
            ['customer_id', 'churn_probability', 'days_since_last_recharge', 'total_recharge']
        ].sort_values('churn_probability', ascending=False)
    }
    
    return report, result_df


def predict_future_churn():
    """
    预测未来三个月流失率
    这是主要入口函数
    """
    config = load_config()
    
    print("=" * 50)
    print("预测未来三个月流失率")
    print("=" * 50)
    
    # 1. 提取当前特征
    print("\n步骤1: 提取客户特征...")
    df = extract_all_features()
    df = add_derived_features(df)
    
    # 2. 预测流失概率
    print("步骤2: 预测流失概率...")
    try:
        churn_proba = predict_churn(df)
    except FileNotFoundError:
        print("模型未训练，请先运行: python churn_prediction_train.py")
        return None
    
    # 3. 生成报告
    print("步骤3: 生成流失预测报告...")
    report, result_df = generate_churn_report(df, churn_proba, config)
    
    # 4. 打印报告
    print("\n" + "=" * 50)
    print("📊 未来三个月流失率预测结果")
    print("=" * 50)
    
    print(f"\n整体预测:")
    print(f"  • 预计流失率: {report['overall_churn_rate']:.2f}%")
    print(f"  • 客户总数: {report['total_customers']}")
    print(f"  • 高风险客户: {report['high_risk_count']}人")
    print(f"  • 中风险客户: {report['medium_risk_count']}人")
    print(f"  • 低风险客户: {report['low_risk_count']}人")
    
    print("\n按风险分层:")
    print(report['risk_stats'].to_string())
    
    print("\n高风险客户清单 (Top 10):")
    print(report['high_risk_customers'].head(10).to_string(index=False))
    
    # 保存结果
    output_dir = Path(__file__).parent / config['data']['output_dir']
    result_df.to_csv(output_dir / "流失预测结果.csv", index=False, encoding='utf-8-sig')
    print(f"\n详细结果已保存到: {output_dir / '流失预测结果.csv'}")
    
    return report, result_df


if __name__ == "__main__":
    predict_future_churn()
