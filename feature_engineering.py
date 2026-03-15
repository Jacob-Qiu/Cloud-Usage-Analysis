# -*- coding: utf-8 -*-
"""
特征工程模块
从5张表中提取特征，用于流失预测、增量分析等
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from data_loader import load_all_data, load_config


def extract_time_features(df, date_col, ref_date=None):
    """提取时间相关特征"""
    if ref_date is None:
        ref_date = pd.Timestamp.now()
    
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    
    days_since = (ref_date - df[date_col]).dt.days
    months_ago = (ref_date.year - df[date_col].dt.year) * 12 + (ref_date.month - df[date_col].dt.month)
    
    return days_since, months_ago


def extract_bill_features(bill_df, customer_id, ref_date=None):
    """从费用账单提取消费行为特征"""
    if ref_date is None:
        ref_date = pd.Timestamp.now()
    
    # 筛选客户数据
    customer_bill = bill_df[bill_df['支付者UIN'] == customer_id].copy()
    
    if len(customer_bill) == 0:
        return {
            'customer_id': customer_id,
            'total_recharge': 0,
            'recharge_count': 0,
            'avg_recharge': 0,
            'max_recharge': 0,
            'min_recharge': 0,
            'recharge_std': 0,
            'days_since_last_recharge': 999,
            'recharge_trend': 0,
            'recent_1m_recharge': 0,
            'recent_3m_recharge': 0,
            'recent_6m_recharge': 0,
            'product_count': 0,
        }
    
    # 检查是否有时间列，如果没有则创建模拟时间
    if '时间' not in customer_bill.columns:
        # 创建模拟时间：假设数据是最近180天内的随机时间
        import random
        from datetime import timedelta
        days_ago = [random.randint(0, 180) for _ in range(len(customer_bill))]
        customer_bill['时间'] = [ref_date - timedelta(days=d) for d in days_ago]
        customer_bill = customer_bill.sort_values('时间')
    
    # 时间特征
    customer_bill['天数'], customer_bill['月数'] = extract_time_features(customer_bill, '时间', ref_date)
    
    # 充值金额
    recharge_col = '优惠后总价(元)'
    if recharge_col not in customer_bill.columns:
        recharge_col = '原价(元)'
    
    customer_bill['充值金额'] = pd.to_numeric(customer_bill[recharge_col], errors='coerce').fillna(0)
    
    features = {
        'customer_id': customer_id,
        'total_recharge': customer_bill['充值金额'].sum(),
        'recharge_count': len(customer_bill),
        'avg_recharge': customer_bill['充值金额'].mean(),
        'max_recharge': customer_bill['充值金额'].max(),
        'min_recharge': customer_bill['充值金额'].min(),
        'recharge_std': customer_bill['充值金额'].std() if len(customer_bill) > 1 else 0,
        'days_since_last_recharge': customer_bill['天数'].min() if len(customer_bill) > 0 else 999,
        'recent_1m_recharge': customer_bill[customer_bill['月数'] <= 1]['充值金额'].sum(),
        'recent_3m_recharge': customer_bill[customer_bill['月数'] <= 3]['充值金额'].sum(),
        'recent_6m_recharge': customer_bill[customer_bill['月数'] <= 6]['充值金额'].sum(),
        'product_count': customer_bill['产品名称'].nunique() if '产品名称' in customer_bill.columns else 0,
    }
    
    # 计算充值趋势（最近3个月 vs 之前3个月）
    recent = customer_bill[customer_bill['月数'] <= 3]['充值金额'].sum()
    older = customer_bill[(customer_bill['月数'] > 3) & (customer_bill['月数'] <= 6)]['充值金额'].sum()
    if older > 0:
        features['recharge_trend'] = (recent - older) / older
    else:
        features['recharge_trend'] = 0
    
    return features


def extract_consumption_features(consumption_df, customer_id, ref_date=None):
    """从消耗账单提取使用情况特征"""
    if ref_date is None:
        ref_date = pd.Timestamp.now()
    
    customer_consumption = consumption_df[consumption_df['使用者UIN'] == customer_id].copy()
    
    if len(customer_consumption) == 0:
        return {
            'total_consumption': 0,
            'consumption_count': 0,
            'avg_consumption': 0,
            'days_since_last_consumption': 999,
            'consumption_trend': 0,
            'recent_1m_consumption': 0,
            'recent_3m_consumption': 0,
            'product_types_used': 0,
            'resource_count': 0,
        }
    
    # 检查是否有时间列，如果没有则创建模拟时间
    if '扣费时间' not in customer_consumption.columns:
        # 创建模拟时间：假设数据是最近180天内的随机时间
        import random
        from datetime import timedelta
        days_ago = [random.randint(0, 180) for _ in range(len(customer_consumption))]
        customer_consumption['扣费时间'] = [ref_date - timedelta(days=d) for d in days_ago]
        customer_consumption = customer_consumption.sort_values('扣费时间')
    
    # 时间特征
    customer_consumption['天数'], customer_consumption['月数'] = extract_time_features(
        customer_consumption, '扣费时间', ref_date
    )
    
    # 消耗金额
    consumption_col = '优惠后总价'
    if consumption_col not in customer_consumption.columns:
        consumption_col = '原价(元)'
    
    customer_consumption['消耗金额'] = pd.to_numeric(customer_consumption[consumption_col], errors='coerce').fillna(0)
    
    features = {
        'total_consumption': customer_consumption['消耗金额'].sum(),
        'consumption_count': len(customer_consumption),
        'avg_consumption': customer_consumption['消耗金额'].mean(),
        'days_since_last_consumption': customer_consumption['天数'].min() if len(customer_consumption) > 0 else 999,
        'recent_1m_consumption': customer_consumption[customer_consumption['月数'] <= 1]['消耗金额'].sum(),
        'recent_3m_consumption': customer_consumption[customer_consumption['月数'] <= 3]['消耗金额'].sum(),
        'product_types_used': customer_consumption['产品名称'].nunique() if '产品名称' in customer_consumption.columns else 0,
        'resource_count': customer_consumption['资源ID'].nunique() if '资源ID' in customer_consumption.columns else 0,
    }
    
    # 消耗趋势
    recent = customer_consumption[customer_consumption['月数'] <= 3]['消耗金额'].sum()
    older = customer_consumption[(customer_consumption['月数'] > 3) & (customer_consumption['月数'] <= 6)]['消耗金额'].sum()
    if older > 0:
        features['consumption_trend'] = (recent - older) / older
    else:
        features['consumption_trend'] = 0
    
    return features


def extract_service_features(presales_df, aftersales_df, ticket_df, customer_id):
    """从工单和售后支持提取服务行为特征"""
    # 售前咨询
    customer_presales = presales_df[presales_df['客户UIN'] == customer_id]
    
    # 售后支持
    customer_aftersales = aftersales_df[aftersales_df['客户UIN'] == customer_id]
    
    # 工单
    customer_tickets = ticket_df[ticket_df['客户UIN'] == customer_id]
    
    features = {
        # 售前咨询特征
        'presales_count': len(customer_presales),
        'presales_solved_ratio': len(customer_presales[customer_presales['状态'] == '已解决']) / max(len(customer_presales), 1),
        
        # 售后支持特征
        'aftersales_count': len(customer_aftersales),
        'aftersales_solved_ratio': len(customer_aftersales[customer_aftersales['状态'] == '已解决']) / max(len(customer_aftersales), 1),
        
        # 工单特征
        'ticket_count': len(customer_tickets),
        'ticket_solved_ratio': len(customer_tickets[customer_tickets['状态'] == '已解决']) / max(len(customer_tickets), 1),
        'open_ticket_count': len(customer_tickets[customer_tickets['状态'] == '未解决']),
    }
    
    # 满意度分析
    for source, col in [('presales', '评价'), ('aftersales', '评价')]:
        if source == 'presales':
            df = customer_presales
        else:
            df = customer_aftersales
        
        if col in df.columns:
            positive = len(df[df[col].astype(str).str.contains('满意|好|赞', na=False)])
            negative = len(df[df[col].astype(str).str.contains('不满意|差|失望', na=False)])
            total = len(df)
            features[f'{source}_positive_ratio'] = positive / max(total, 1)
            features[f'{source}_negative_ratio'] = negative / max(total, 1)
        else:
            features[f'{source}_positive_ratio'] = 0.5
            features[f'{source}_negative_ratio'] = 0
    
    return features


def extract_all_features(ref_date=None):
    """提取所有客户的完整特征"""
    if ref_date is None:
        ref_date = pd.Timestamp.now()
    
    print("正在加载数据...")
    data = load_all_data()
    
    from data_loader import get_customer_list
    customers = get_customer_list()
    
    print(f"共 {len(customers)} 个客户，开始提取特征...")
    
    all_features = []
    for i, customer_id in enumerate(customers):
        if (i + 1) % 10 == 0:
            print(f"  处理进度: {i+1}/{len(customers)}")
        
        # 费用账单特征
        bill_features = extract_bill_features(data['bill'], customer_id, ref_date)
        
        # 消耗账单特征
        consumption_features = extract_consumption_features(data['consumption'], customer_id, ref_date)
        
        # 服务特征
        service_features = extract_service_features(
            data['presales'], data['aftersales'], data['ticket'], customer_id
        )
        
        # 合并特征
        customer_features = {**bill_features, **consumption_features, **service_features}
        all_features.append(customer_features)
    
    df = pd.DataFrame(all_features)
    print("特征提取完成!")
    
    return df


def add_derived_features(df):
    """添加衍生特征"""
    # 充值消耗比
    df['recharge_consumption_ratio'] = df['total_recharge'] / (df['total_consumption'] + 1)
    
    # 活跃度得分
    df['activity_score'] = (
        (30 - df['days_since_last_recharge'].clip(upper=30)) / 30 * 0.4 +
        (30 - df['days_since_last_consumption'].clip(upper=30)) / 30 * 0.3 +
        df['recharge_count'].clip(upper=10) / 10 * 0.3
    )
    
    # 风险评分
    df['risk_score'] = (
        df['days_since_last_recharge'].clip(upper=90) / 90 * 0.4 +
        df['days_since_last_consumption'].clip(upper=90) / 90 * 0.2 +
        (1 - df['ticket_solved_ratio']) * 0.2 +
        (1 - df['aftersales_solved_ratio']) * 0.2
    )
    
    return df


if __name__ == "__main__":
    # 测试特征提取
    df = extract_all_features()
    df = add_derived_features(df)
    print(f"\n特征维度: {df.shape}")
    print(f"特征列: {list(df.columns)}")
    print(df.head())
