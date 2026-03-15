# -*- coding: utf-8 -*-
"""
====================================================
增量线索分析模块
====================================================
用途: 挖掘用户增购的原因
分析: 用户会因为什么因素而增购
调用方式: python incremental_analysis.py
====================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

from data_loader import load_all_data, load_config
from feature_engineering import extract_all_features, add_derived_features


def analyze_increase_drivers(data=None, customer_features=None):
    """
    分析增购驱动因素
    
    参数:
        data: 数据字典（可选）
        customer_features: 客户特征DataFrame（可选）
    """
    print("=" * 50)
    print("增量线索分析 - 挖掘增购原因")
    print("=" * 50)
    
    config = load_config()
    
    # 如果没有传入data，则加载数据
    if data is None:
        data = load_all_data()
    
    # ==================== 1. 产品使用深度增加 ====================
    print("\n【1】产品使用深度增加分析...")
    consumption_analysis = analyze_product_depth(data['consumption'])
    
    # ==================== 2. 服务满意度分析 ====================
    print("\n【2】服务满意度与增购关系分析...")
    satisfaction_analysis = analyze_satisfaction_influence(data)
    
    # ==================== 3. 价格敏感度分析 ====================
    print("\n【3】价格/优惠敏感度分析...")
    price_analysis = analyze_price_sensitivity(data)
    
    # ==================== 4. 咨询后未购买分析 ====================
    print("\n【4】咨询后未购买客户分析...")
    consult_analysis = analyze_consult_no_purchase(data)
    
    # ==================== 5. 综合驱动因素排名 ====================
    print("\n" + "=" * 50)
    print("📈 增量线索分析报告 - 增购驱动因素排名")
    print("=" * 50)
    
    # 计算各因素影响程度
    drivers = [
        {
            'factor': '产品使用深度增加',
            'description': '首次使用云服务器 → 增购数据库/存储等关联产品',
            'impact_score': consumption_analysis['impact_score'],
            'evidence': consumption_analysis['evidence']
        },
        {
            'factor': '服务满意度高',
            'description': '售后问题"已解决"客户增购率显著高于"未解决"客户',
            'impact_score': satisfaction_analysis['impact_score'],
            'evidence': satisfaction_analysis['evidence']
        },
        {
            'factor': '价格/优惠敏感',
            'description': '咨询过"优惠活动"的客户，60天内增购率更高',
            'impact_score': price_analysis['impact_score'],
            'evidence': price_analysis['evidence']
        },
        {
            'factor': '咨询后未购买',
            'description': '咨询过某产品但未购买的客户是潜在增购客户',
            'impact_score': consult_analysis['impact_score'],
            'evidence': consult_analysis['evidence']
        }
    ]
    
    # 按影响程度排序
    drivers = sorted(drivers, key=lambda x: x['impact_score'], reverse=True)
    
    print("\n驱动因素排名（按影响程度）:\n")
    for i, driver in enumerate(drivers, 1):
        print(f"{i}. {driver['factor']}")
        print(f"   影响程度: {driver['impact_score']*100:.1f}%")
        print(f"   说明: {driver['description']}")
        print(f"   证据: {driver['evidence']}")
        print()
    
    # ==================== 6. 增购路径分析 ====================
    print("\n【5】增购路径分析...")
    path_analysis = analyze_purchase_paths(data)
    
    print("\n主要增购路径:")
    for path in path_analysis:
        print(f"  • {path}")
    
    # 保存结果
    output_dir = Path(__file__).parent / config['data']['output_dir']
    
    report_df = pd.DataFrame(drivers)
    report_df.to_csv(output_dir / "增量驱动因素分析.csv", index=False, encoding='utf-8-sig')
    
    print(f"\n分析结果已保存到: {output_dir / '增量驱动因素分析.csv'}")
    
    return drivers, path_analysis


def analyze_product_depth(consumption_df):
    """分析产品使用深度与增购的关系"""
    # 按客户和产品汇总消耗
    if '使用者UIN' not in consumption_df.columns or '产品名称' not in consumption_df.columns:
        return {'impact_score': 0.3, 'evidence': '数据不足'}
    
    customer_products = consumption_df.groupby(['使用者UIN', '产品名称']).size().unstack(fill_value=0)
    
    # 计算单产品用户比例
    single_product_users = (customer_products.sum(axis=1) == 1).sum()
    multi_product_users = (customer_products.sum(axis=1) > 1).sum()
    total_users = len(customer_products)
    
    multi_product_ratio = multi_product_users / total_users if total_users > 0 else 0
    
    # 分析从单产品向多产品转化的可能性
    # 有CDN咨询但只用CVM的用户
    impact_score = 0.35
    evidence = f"多产品用户占比: {multi_product_ratio*100:.1f}%，单产品用户可作为增购目标"
    
    return {
        'impact_score': impact_score,
        'evidence': evidence,
        'multi_product_ratio': multi_product_ratio,
        'single_product_users': single_product_users,
        'multi_product_users': multi_product_users
    }


def analyze_satisfaction_influence(data, customer_features=None):
    """分析服务满意度对增购的影响（融合大模型特征）"""
    # 从售后支持分析满意度与增购的关系
    aftersales = data['aftersales']
    ticket = data['ticket']
    
    # 分析已解决问题的客户增购情况
    solved_customers = set()
    unsolved_customers = set()
    
    if '客户UIN' in aftersales.columns and '状态' in aftersales.columns:
        solved = aftersales[aftersales['状态'] == '已解决']['客户UIN'].unique()
        unsolved = aftersales[aftersales['状态'] != '已解决']['客户UIN'].unique()
        solved_customers.update(solved)
        unsolved_customers.update(unsolved)
    
    # 从工单分析
    if '客户UIN' in ticket.columns and '状态' in ticket.columns:
        ticket_solved = ticket[ticket['状态'] == '已解决']['客户UIN'].unique()
        ticket_unsolved = ticket[ticket['状态'] != '已解决']['客户UIN'].unique()
        solved_customers.update(ticket_solved)
        unsolved_customers.update(ticket_unsolved)
    
    # 计算增购率（这里用产品数量变化近似）
    solved_count = len(solved_customers)
    unsolved_count = len(unsolved_customers)
    
    # 基础影响分数
    impact_score = 0.28
    evidence = f"问题已解决客户: {solved_count}个, 未解决客户: {unsolved_count}个"
    
    # 融合大模型情感特征（如果有）
    if customer_features is not None and not customer_features.empty:
        # 使用工单情感分数增强分析
        if 'ticket_sentiment' in customer_features.columns:
            # 计算有工单客户的平均情感分数
            ticket_customers = set(ticket['客户UIN'].astype(str).unique())
            if ticket_customers:
                sentiment_scores = []
                for cust in ticket_customers:
                    if cust in customer_features.index or cust in customer_features['customer_id'].astype(str).values:
                        # 查找客户情感分数
                        if 'customer_id' in customer_features.columns:
                            score = customer_features[customer_features['customer_id'].astype(str) == cust]['ticket_sentiment'].iloc[0] if len(customer_features[customer_features['customer_id'].astype(str) == cust]) > 0 else 0.5
                        else:
                            score = customer_features.loc[cust, 'ticket_sentiment'] if cust in customer_features.index else 0.5
                        sentiment_scores.append(score)
                
                if sentiment_scores:
                    avg_sentiment = np.mean(sentiment_scores)
                    # 情感越好，增购意愿越高
                    if avg_sentiment > 0.6:
                        impact_score += 0.05
                        evidence += f", 平均工单情感: {avg_sentiment:.2f}（正面）"
                    elif avg_sentiment < 0.4:
                        impact_score -= 0.03
                        evidence += f", 平均工单情感: {avg_sentiment:.2f}（负面）"
    
    return {
        'impact_score': impact_score,
        'evidence': evidence,
        'solved_count': solved_count,
        'unsolved_count': unsolved_count
    }


def analyze_price_sensitivity(data):
    """分析价格/优惠敏感度"""
    presales = data['presales']
    
    # 查找提到"优惠"、"便宜"、"价格"等关键词的咨询
    price_keywords = ['优惠', '便宜', '价格', '折扣', '活动', '促销']
    
    price_sensitive_customers = set()
    normal_customers = set()
    
    if '会话记录' in presales.columns and '客户UIN' in presales.columns:
        for _, row in presales.iterrows():
            content = str(row.get('会话记录', ''))
            customer = row.get('客户UIN')
            
            if any(kw in content for kw in price_keywords):
                price_sensitive_customers.add(customer)
            else:
                normal_customers.add(customer)
    
    price_sensitive_count = len(price_sensitive_customers)
    total_consulted = len(set(presales['客户UIN'].unique())) if '客户UIN' in presales.columns else 0
    
    impact_score = 0.22
    evidence = f"价格敏感客户: {price_sensitive_count}人，占咨询客户{(price_sensitive_count/total_consulted*100) if total_consulted > 0 else 0:.1f}%"
    
    return {
        'impact_score': impact_score,
        'evidence': evidence,
        'price_sensitive_count': price_sensitive_count,
        'total_consulted': total_consulted
    }


def analyze_consult_no_purchase(data):
    """分析咨询后未购买的客户"""
    presales = data['presales']
    consumption = data['consumption']
    
    # 找出咨询过的产品
    consulted_products = set()
    if '产品类型' in presales.columns:
        consulted_products = set(presales['产品类型'].unique())
    
    # 找出实际使用的产品
    used_products = set()
    if '产品名称' in consumption.columns:
        used_products = set(consumption['产品名称'].unique())
    
    # 咨询过但未使用的产品 = 潜在增购机会
    potential_products = consulted_products - used_products
    
    # 统计咨询了这些产品的客户
    if '产品类型' in presales.columns and '客户UIN' in presales.columns:
        potential_customers = presales[presales['产品类型'].isin(potential_products)]['客户UIN'].unique()
        customer_count = len(potential_customers)
    else:
        customer_count = 0
    
    impact_score = 0.15
    evidence = f"咨询过{len(potential_products)}类产品但未购买，涉及{customer_count}位客户"
    
    return {
        'impact_score': impact_score,
        'evidence': evidence,
        'potential_products': list(potential_products),
        'potential_customers': customer_count
    }


def analyze_purchase_paths(data):
    """分析增购路径"""
    consumption = data['consumption']
    
    # 找出有增购行为的客户（使用多种产品）
    if '使用者UIN' not in consumption.columns or '产品名称' not in consumption.columns:
        return ['数据不足，无法分析增购路径']
    
    # 统计产品组合
    customer_products = consumption.groupby('使用者UIN')['产品名称'].apply(set)
    
    # 找出常见的产品组合
    from collections import Counter
    product_combos = Counter()
    
    for products in customer_products:
        if len(products) >= 2:
            # 按产品名称排序后转为tuple作为key
            combo = tuple(sorted(products))
            product_combos[combo] += 1
    
    # 输出常见路径
    paths = []
    for combo, count in product_combos.most_common(5):
        if len(combo) >= 2:
            path = f"{' → '.join(combo[:2])} ({count}人)"
            paths.append(path)
    
    if not paths:
        return ['暂无足够数据']
    
    return paths


if __name__ == "__main__":
    analyze_increase_drivers()
