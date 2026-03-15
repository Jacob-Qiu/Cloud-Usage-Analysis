# -*- coding: utf-8 -*-
"""
====================================================
综合健康度评分模块
====================================================
用途: 计算每个客户的综合健康度评分
融合: 结构化特征 + 大模型情感分析结果
调用方式: python health_score.py
====================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

from data_loader import load_all_data, load_config
from feature_engineering import extract_all_features, add_derived_features


def calculate_health_score_from_features(df):
    """
    从特征数据计算健康度评分
    
    评分维度:
    - 消费活跃度 (40%): 充值频率、最近充值时间
    - 使用深度 (30%): 消耗金额、产品数量
    - 服务满意度 (30%): 工单解决率、评价
    
    返回: 0-100的健康度得分
    """
    scores = pd.DataFrame(index=df.index)
    
    # 1. 消费活跃度得分 (0-100)
    # 最近充值时间得分
    days_score = 100 - (df['days_since_last_recharge'].clip(upper=90) / 90 * 100)
    # 充值频率得分
    freq_score = df['recharge_count'].clip(upper=10) / 10 * 100
    # 充值金额得分
    amount_score = df['total_recharge'].clip(upper=df['total_recharge'].quantile(0.9)) / df['total_recharge'].quantile(0.9) * 100
    
    scores['consumption_score'] = days_score * 0.4 + freq_score * 0.3 + amount_score * 0.3
    
    # 2. 使用深度得分 (0-100)
    # 消耗金额得分
    consumption_score = df['total_consumption'].clip(upper=df['total_consumption'].quantile(0.9)) / df['total_consumption'].quantile(0.9) * 100
    # 产品数量得分
    product_score = df['product_count'].clip(upper=5) / 5 * 100
    # 资源数量得分
    resource_score = df['resource_count'].clip(upper=20) / 20 * 100
    
    scores['usage_score'] = consumption_score * 0.5 + product_score * 0.3 + resource_score * 0.2
    
    # 3. 服务满意度得分 (0-100)
    # 工单解决率
    ticket_score = df['ticket_solved_ratio'] * 100
    # 售后解决率
    aftersales_score = df['aftersales_solved_ratio'] * 100
    # 售前解决率
    presales_score = df['presales_solved_ratio'] * 100
    
    # 正面评价比例
    if 'presales_positive_ratio' in df.columns:
        positive_score = (df['presales_positive_ratio'] + df.get('aftersales_positive_ratio', 0)) / 2 * 100
    else:
        positive_score = 50
    
    scores['service_score'] = ticket_score * 0.3 + aftersales_score * 0.3 + presales_score * 0.2 + positive_score * 0.2
    
    # 4. 综合健康度 (加权平均)
    df['health_score'] = (
        scores['consumption_score'] * 0.4 +
        scores['usage_score'] * 0.3 +
        scores['service_score'] * 0.3
    )
    
    # 限制在0-100范围
    df['health_score'] = df['health_score'].clip(0, 100)
    
    # 添加各维度得分
    df['consumption_score'] = scores['consumption_score']
    df['usage_score'] = scores['usage_score']
    df['service_score'] = scores['service_score']
    
    return df


def integrate_sentiment_score(df, sentiment_data):
    """
    整合大模型情感分析结果到健康度评分
    
    参数:
        df: 特征数据
        sentiment_data: 情感分析数据字典
    返回: 融合后的健康度评分
    """
    # 计算每个客户的平均情感得分
    customer_sentiment = {}
    
    # 从工单计算
    if 'ticket' in sentiment_data and 'sentiment_score' in sentiment_data['ticket'].columns:
        ticket_sentiment = sentiment_data['ticket'].groupby('客户UIN')['sentiment_score'].mean()
        for customer, score in ticket_sentiment.items():
            if customer in customer_sentiment:
                customer_sentiment[customer] = (customer_sentiment[customer] + score) / 2
            else:
                customer_sentiment[customer] = score
    
    # 从售前咨询计算
    if 'presales' in sentiment_data and 'sentiment_score' in sentiment_data['presales'].columns:
        presales_sentiment = sentiment_data['presales'].groupby('客户UIN')['sentiment_score'].mean()
        for customer, score in presales_sentiment.items():
            if customer in customer_sentiment:
                customer_sentiment[customer] = (customer_sentiment[customer] + score) / 2
            else:
                customer_sentiment[customer] = score
    
    # 从售后支持计算
    if 'aftersales' in sentiment_data and 'sentiment_score' in sentiment_data['aftersales'].columns:
        aftersales_sentiment = sentiment_data['aftersales'].groupby('客户UIN')['sentiment_score'].mean()
        for customer, score in aftersales_sentiment.items():
            if customer in customer_sentiment:
                customer_sentiment[customer] = (customer_sentiment[customer] + score) / 2
            else:
                customer_sentiment[customer] = score
    
    # 映射到客户
    df['sentiment_score'] = df['customer_id'].map(customer_sentiment).fillna(0.5)
    
    # 融合健康度: 原有健康度 * 0.7 + 情感得分 * 30
    # 情感得分转换为0-100
    df['sentiment_score_100'] = df['sentiment_score'] * 100
    
    df['health_score_with_sentiment'] = (
        df['health_score'] * 0.7 + 
        df['sentiment_score_100'] * 0.3
    )
    
    return df


def get_health_level(health_score):
    """根据健康度得分划分等级"""
    if health_score >= 80:
        return '很健康'
    elif health_score >= 60:
        return '健康'
    elif health_score >= 40:
        return '一般'
    elif health_score >= 20:
        return '预警'
    else:
        return '危险'


def calculate_all_health_scores(sentiment_data=None):
    """
    计算所有客户的综合健康度评分
    
    参数:
        sentiment_data: 情感分析数据（可选）
    返回: 带健康度评分的DataFrame
    """
    print("=" * 50)
    print("计算综合健康度评分")
    print("=" * 50)
    
    # 1. 提取特征
    print("\n步骤1: 提取客户特征...")
    df = extract_all_features()
    df = add_derived_features(df)
    
    # 2. 计算基础健康度
    print("步骤2: 计算健康度评分...")
    df = calculate_health_score_from_features(df)
    
    # 3. 整合情感分析（如果提供）
    if sentiment_data is not None:
        print("步骤3: 整合情感分析...")
        df = integrate_sentiment_score(df, sentiment_data)
    else:
        df['health_score_with_sentiment'] = df['health_score']
        df['sentiment_score'] = 0.5
        df['sentiment_score_100'] = 50
    
    # 4. 添加健康等级
    df['health_level'] = df['health_score_with_sentiment'].apply(get_health_level)
    
    # 5. 打印统计
    print("\n===== 健康度评分统计 =====")
    print(f"平均健康度: {df['health_score_with_sentiment'].mean():.2f}")
    print(f"健康度分布:")
    print(df['health_level'].value_counts())
    
    # 各维度平均分
    print(f"\n各维度平均分:")
    print(f"  消费活跃度: {df['consumption_score'].mean():.2f}")
    print(f"  使用深度: {df['usage_score'].mean():.2f}")
    print(f"  服务满意度: {df['service_score'].mean():.2f}")
    print(f"  情感倾向: {df['sentiment_score_100'].mean():.2f}")
    
    # 保存结果
    config = load_config()
    output_dir = Path(__file__).parent / config['data']['output_dir']
    
    df.to_csv(output_dir / "客户健康度评分.csv", index=False, encoding='utf-8-sig')
    print(f"\n结果已保存到: {output_dir / '客户健康度评分.csv'}")
    
    return df


if __name__ == "__main__":
    calculate_all_health_scores()
