# -*- coding: utf-8 -*-
"""
====================================================
波动归因分析模块（大模型增强版）
====================================================
用途: 分析客户用云数量同环比波动归因，结合大模型分析文本数据
调用方式: python attribution_analysis.py
====================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import requests
import time

from data_loader import load_all_data, load_config
from feature_engineering import extract_time_features


def call_ollama_for_attribution(prompt, timeout=60):
    """
    调用Ollama大模型进行归因分析
    
    参数:
        prompt: 分析提示
        timeout: 超时时间（秒）
    返回:
        模型回复文本
    """
    config = load_config()
    llm_config = config.get('llm', {})
    
    url = llm_config.get('base_url', 'http://localhost:11434/api/chat')
    model = llm_config.get('model', 'qwen2.5:14b')
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 800,
        "stream": False
    }
    
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        result = response.json()
        
        if 'message' in result and 'content' in result['message']:
            return result['message']['content']
        elif 'choices' in result and len(result['choices']) > 0:
            return result['choices'][0]['message']['content']
        else:
            print(f"  ⚠️  大模型响应格式异常")
            return None
    except requests.exceptions.Timeout:
        print(f"  ⚠️  大模型调用超时")
        return None
    except Exception as e:
        print(f"  ⚠️  大模型调用失败: {e}")
        return None


def analyze_attribution_with_llm(dimension, factor, data_context, text_context):
    """
    使用大模型分析归因原因
    
    参数:
        dimension: 维度（产品/地域/客户）
        factor: 因素名称
        data_context: 数值数据上下文
        text_context: 文本数据上下文
    返回:
        dict: 包含原因分析、置信度、建议措施
    """
    prompt = f"""你是一位专业的云业务分析师，请分析以下数据波动的原因。

【分析对象】
维度：{dimension}
因素：{factor}

【数值数据】
{data_context}

【客户反馈文本】
{text_context if text_context else '暂无相关文本反馈'}

请从以下角度分析原因：
1. 产品层面（产品问题、功能缺陷、价格调整、新功能发布）
2. 客户层面（大客户流失、业务调整、预算削减、业务扩张）
3. 竞争层面（竞品替代、市场变化）
4. 服务层面（服务中断、网络问题、服务质量）
5. 其他因素（季节性、节假日、行业趋势）

请严格按照以下JSON格式输出：
{{
    "主要原因": "具体原因描述，2-3句话",
    "原因类别": "产品/客户/竞争/服务/其他",
    "置信度": "高/中/低",
    "关键证据": "基于哪些文本证据得出的结论",
    "建议措施": "针对该原因的具体建议措施"
}}

注意：
- 如果文本证据不足，请明确说明
- 原因描述要具体，不要泛泛而谈
- 建议措施要可操作"""

    response = call_ollama_for_attribution(prompt)
    
    if response:
        try:
            # 尝试解析JSON
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                result = json.loads(json_str)
                return {
                    '主要原因': result.get('主要原因', '分析失败'),
                    '原因类别': result.get('原因类别', '未知'),
                    '置信度': result.get('置信度', '低'),
                    '关键证据': result.get('关键证据', '无'),
                    '建议措施': result.get('建议措施', '暂无建议')
                }
        except json.JSONDecodeError:
            pass
        
        # 如果JSON解析失败，返回原始文本
        return {
            '主要原因': response[:200],
            '原因类别': '未知',
            '置信度': '低',
            '关键证据': '解析失败',
            '建议措施': '请人工分析'
        }
    
    return {
        '主要原因': '大模型分析失败',
        '原因类别': '未知',
        '置信度': '低',
        '关键证据': '调用失败',
        '建议措施': '请检查大模型服务或人工分析'
    }


def extract_text_context(dimension, factor, data, consumption_df):
    """
    提取与归因因素相关的文本上下文
    
    参数:
        dimension: 维度（产品/地域/客户）
        factor: 因素名称
        data: 包含ticket、presales、aftersales的数据字典
        consumption_df: 消耗数据
    返回:
        str: 相关文本上下文
    """
    texts = []
    
    # 获取相关客户列表
    if dimension == '产品':
        # 找到该产品相关的客户
        relevant_customers = consumption_df[
            consumption_df['产品名称'] == factor
        ]['使用者UIN'].unique()
    elif dimension == '地域':
        # 找到该地域相关的客户
        relevant_customers = consumption_df[
            consumption_df['地域'] == factor
        ]['使用者UIN'].unique()
    elif dimension == '客户':
        relevant_customers = [factor]
    else:
        relevant_customers = []
    
    if len(relevant_customers) == 0:
        return ""
    
    # 限制客户数量，避免文本过多
    relevant_customers = relevant_customers[:20]
    
    # 提取工单文本
    if 'ticket' in data and '客户UIN' in data['ticket'].columns:
        ticket_df = data['ticket']
        relevant_tickets = ticket_df[
            ticket_df['客户UIN'].isin(relevant_customers)
        ]
        if '问题描述' in relevant_tickets.columns:
            for _, row in relevant_tickets.head(5).iterrows():
                texts.append(f"工单[{row.get('工单编号', 'N/A')}]: {row['问题描述']}")
    
    # 提取售前咨询文本
    if 'presales' in data and '客户UIN' in data['presales'].columns:
        presales_df = data['presales']
        relevant_presales = presales_df[
            presales_df['客户UIN'].isin(relevant_customers)
        ]
        if '咨询内容' in relevant_presales.columns:
            for _, row in relevant_presales.head(3).iterrows():
                texts.append(f"售前咨询: {row['咨询内容']}")
    
    # 提取售后支持文本
    if 'aftersales' in data and '客户UIN' in data['aftersales'].columns:
        aftersales_df = data['aftersales']
        relevant_aftersales = aftersales_df[
            aftersales_df['客户UIN'].isin(relevant_customers)
        ]
        if '支持内容' in relevant_aftersales.columns:
            for _, row in relevant_aftersales.head(3).iterrows():
                texts.append(f"售后支持: {row['支持内容']}")
    
    return "\n".join(texts) if texts else "暂无相关文本反馈"


def analyze_consumption_change(data=None, customer_features=None, use_llm=True):
    """
    分析消耗变化并进行归因（大模型增强版）
    
    参数:
        data: 数据字典（可选）
        customer_features: 客户特征DataFrame（可选）
        use_llm: 是否使用大模型分析
    """
    print("=" * 50)
    print("客户用云数量同环比波动归因分析（大模型增强版）")
    print("=" * 50)
    
    config = load_config()
    output_dir = Path(__file__).parent / config['data']['output_dir']
    
    if data is None:
        data = load_all_data()
    
    consumption_df = data['consumption']
    
    print("\n【1】时间维度变化分析...")
    time_analysis = analyze_by_time(consumption_df)
    
    print("\n【2】产品维度变化分析...")
    product_analysis = analyze_by_product(consumption_df, time_analysis)
    
    print("\n【3】地域维度变化分析...")
    region_analysis = analyze_by_region(consumption_df, time_analysis)
    
    print("\n【4】客户维度变化分析...")
    customer_analysis = analyze_by_customer(consumption_df, time_analysis)
    
    print("\n【5】工单关联分析...")
    ticket_analysis = analyze_with_tickets(consumption_df, data['ticket'])
    
    print("\n【6】综合归因分析...")
    attribution_result = generate_attribution_report(
        time_analysis, product_analysis, region_analysis, customer_analysis
    )
    
    # 大模型深度归因分析
    if use_llm:
        print("\n【7】大模型深度归因分析...")
        print("  正在调用大模型分析异常原因（可能需要一些时间）...")
        attribution_result = enhance_attribution_with_llm(
            attribution_result, data, consumption_df, product_analysis, region_analysis
        )
    
    print("\n" + "=" * 50)
    print("📊 归因分析报告")
    print("=" * 50)
    
    print(f"\n【时间维度分析】")
    print(f"  当前月份: {time_analysis.get('current_month', 'N/A')}")
    print(f"  当前消耗: {time_analysis.get('current_consumption', 0):,.2f} 元")
    print(f"\n  环比变化 ({time_analysis.get('last_month', 'N/A')} → {time_analysis.get('current_month', 'N/A')}):")
    print(f"    消耗: {time_analysis.get('last_month_consumption', 0):,.2f} → {time_analysis.get('current_consumption', 0):,.2f}")
    print(f"    变化: {time_analysis.get('mom_change', 0):+,.2f} 元 ({time_analysis.get('mom_change_pct', 0):+.2f}%)")
    print(f"\n  同比变化 ({time_analysis.get('same_month_last_year', 'N/A')} → {time_analysis.get('current_month', 'N/A')}):")
    print(f"    消耗: {time_analysis.get('same_month_last_year_consumption', 0):,.2f} → {time_analysis.get('current_consumption', 0):,.2f}")
    print(f"    变化: {time_analysis.get('yoy_change', 0):+,.2f} 元 ({time_analysis.get('yoy_change_pct', 0):+.2f}%)")
    
    save_time_analysis_csv(time_analysis, output_dir)
    
    print("\n【产品维度详情】")
    product_df = product_analysis.get('details', pd.DataFrame())
    if not product_df.empty:
        print(product_df.head(10).to_string(index=False))
    
    print("\n【地域维度详情】")
    region_df = region_analysis.get('details', pd.DataFrame())
    if not region_df.empty:
        print(region_df.to_string(index=False))
    
    print("\n【异常客户分析】")
    abnormal = customer_analysis.get('abnormal', [])
    if abnormal:
        for customer, change in abnormal[:10]:
            print(f"  客户 {customer}: {change:+.2f}")
    else:
        print("  无明显异常客户")
    
    print("\n【归因分析结论】")
    for insight in attribution_result.get('insights', []):
        print(f"  • {insight}")
    
    if use_llm and attribution_result.get('llm_analysis'):
        print("\n【大模型深度分析】")
        for item in attribution_result.get('llm_analysis', []):
            print(f"\n  ▶ {item['维度']} - {item['因素']}")
            print(f"    原因: {item['主要原因']}")
            print(f"    类别: {item['原因类别']} | 置信度: {item['置信度']}")
            print(f"    建议: {item['建议措施']}")
    
    save_product_analysis_csv(product_analysis, output_dir)
    save_region_analysis_csv(region_analysis, output_dir)
    save_attribution_csv(attribution_result, output_dir, use_llm)
    
    print(f"\n归因分析结果已保存到: {output_dir}")
    
    return {
        'time': time_analysis,
        'product': product_analysis,
        'region': region_analysis,
        'customer': customer_analysis,
        'ticket': ticket_analysis,
        'attribution': attribution_result
    }


def enhance_attribution_with_llm(attribution_result, data, consumption_df, product_analysis, region_analysis):
    """
    使用大模型增强归因分析
    """
    llm_analysis = []
    
    # 分析下降最严重的产品（前3个）
    product_df = product_analysis.get('details', pd.DataFrame())
    if not product_df.empty:
        decline_products = product_df[product_df['环比变化'] < 0].head(3)
        for _, row in decline_products.iterrows():
            product_name = row['产品名称']
            print(f"\n  正在分析产品 [{product_name}] 的下降原因...")
            
            data_context = f"""产品名称: {product_name}
本月消耗: {row['本月消耗']:,.2f}元（{row['本月订单数']}单）
上月消耗: {row['上月消耗']:,.2f}元（{row['上月订单数']}单）
环比变化: {row['环比变化']:,.2f}元（{row['环比变化%']}%）
贡献度: {row['贡献度%']}%"""
            
            text_context = extract_text_context('产品', product_name, data, consumption_df)
            
            result = analyze_attribution_with_llm('产品', product_name, data_context, text_context)
            llm_analysis.append({
                '维度': '产品',
                '因素': product_name,
                '变化金额': row['环比变化'],
                '变化百分比': row['环比变化%'],
                '贡献度': row['贡献度%'],
                **result
            })
            
            time.sleep(0.5)  # 避免请求过快
    
    # 分析下降最严重的地域（前2个）
    region_df = region_analysis.get('details', pd.DataFrame())
    if not region_df.empty:
        decline_regions = region_df[region_df['环比变化'] < 0].head(2)
        for _, row in decline_regions.iterrows():
            region_name = row['地域']
            print(f"\n  正在分析地域 [{region_name}] 的下降原因...")
            
            data_context = f"""地域: {region_name}
本月消耗: {row['本月消耗']:,.2f}元（{row['本月订单数']}单）
上月消耗: {row['上月消耗']:,.2f}元（{row['上月订单数']}单）
环比变化: {row['环比变化']:,.2f}元（{row['环比变化%']}%）
贡献度: {row['贡献度%']}%"""
            
            text_context = extract_text_context('地域', region_name, data, consumption_df)
            
            result = analyze_attribution_with_llm('地域', region_name, data_context, text_context)
            llm_analysis.append({
                '维度': '地域',
                '因素': region_name,
                '变化金额': row['环比变化'],
                '变化百分比': row['环比变化%'],
                '贡献度': row['贡献度%'],
                **result
            })
            
            time.sleep(0.5)
    
    attribution_result['llm_analysis'] = llm_analysis
    return attribution_result


def analyze_by_time(consumption_df):
    """按时间维度分析消耗变化（包含同比和环比）"""
    if '扣费时间' not in consumption_df.columns:
        return {'total_change': 0}
    
    consumption_df = consumption_df.copy()
    consumption_df['扣费时间'] = pd.to_datetime(consumption_df['扣费时间'], errors='coerce')
    
    max_month = consumption_df['扣费时间'].max()
    if pd.isna(max_month):
        return {'total_change': 0}
    
    current_month = max_month
    last_month = current_month - pd.DateOffset(months=1)
    same_month_last_year = current_month - pd.DateOffset(years=1)
    
    consumption_col = '优惠后总价'
    if consumption_col not in consumption_df.columns:
        consumption_col = '原价(元)'
    
    consumption_df['消耗金额'] = pd.to_numeric(consumption_df[consumption_col], errors='coerce').fillna(0)
    
    current = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == current_month.to_period('M')]['消耗金额'].sum()
    last_month_consumption = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == last_month.to_period('M')]['消耗金额'].sum()
    same_month_last_year_consumption = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == same_month_last_year.to_period('M')]['消耗金额'].sum()
    
    mom_change = current - last_month_consumption
    mom_change_pct = (mom_change / last_month_consumption * 100) if last_month_consumption > 0 else 0
    
    yoy_change = current - same_month_last_year_consumption
    yoy_change_pct = (yoy_change / same_month_last_year_consumption * 100) if same_month_last_year_consumption > 0 else 0
    
    month_3 = current_month - pd.DateOffset(months=2)
    month_2 = current_month - pd.DateOffset(months=1)
    trend_data = []
    
    prev_consumption = None
    for m in [month_3, month_2, current_month]:
        m_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == m.to_period('M')]['消耗金额'].sum()
        
        if prev_consumption is not None and prev_consumption > 0:
            mom = m_data - prev_consumption
            mom_pct = mom / prev_consumption * 100
        else:
            mom = 0
            mom_pct = 0
        
        trend_data.append({
            'month': m.strftime('%Y-%m'),
            'consumption': m_data,
            'mom_change': mom,
            'mom_change_pct': round(mom_pct, 2)
        })
        prev_consumption = m_data
    
    return {
        'current_month': current_month.strftime('%Y-%m'),
        'current_consumption': current,
        'last_month': last_month.strftime('%Y-%m'),
        'last_month_consumption': last_month_consumption,
        'same_month_last_year': same_month_last_year.strftime('%Y-%m'),
        'same_month_last_year_consumption': same_month_last_year_consumption,
        'mom_change': mom_change,
        'mom_change_pct': round(mom_change_pct, 2),
        'yoy_change': yoy_change,
        'yoy_change_pct': round(yoy_change_pct, 2),
        'total_change': mom_change,
        'change_pct': mom_change_pct,
        'trend': trend_data
    }


def analyze_by_product(consumption_df, time_analysis):
    """按产品维度分析消耗变化，包含环比和贡献度"""
    if '产品名称' not in consumption_df.columns:
        return {'change': 0}
    
    consumption_df = consumption_df.copy()
    
    consumption_col = '优惠后总价'
    if consumption_col not in consumption_df.columns:
        consumption_col = '原价(元)'
    
    consumption_df['消耗金额'] = pd.to_numeric(consumption_df[consumption_col], errors='coerce').fillna(0)
    consumption_df['扣费时间'] = pd.to_datetime(consumption_df['扣费时间'], errors='coerce')
    
    current_month = pd.to_datetime(time_analysis['current_month'])
    last_month = current_month - pd.DateOffset(months=1)
    
    current_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == current_month.to_period('M')]
    last_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == last_month.to_period('M')]
    
    current_summary = current_month_data.groupby('产品名称')['消耗金额'].agg(['sum', 'count']).reset_index()
    current_summary.columns = ['产品名称', '本月消耗', '本月订单数']
    
    last_summary = last_month_data.groupby('产品名称')['消耗金额'].agg(['sum', 'count']).reset_index()
    last_summary.columns = ['产品名称', '上月消耗', '上月订单数']
    
    product_summary = current_summary.merge(last_summary, on='产品名称', how='outer').fillna(0)
    
    product_summary['环比变化'] = product_summary['本月消耗'] - product_summary['上月消耗']
    product_summary['环比变化%'] = product_summary.apply(
        lambda x: round((x['环比变化'] / x['上月消耗'] * 100), 2) if x['上月消耗'] > 0 else 0, axis=1
    )
    
    total_mom_change = time_analysis.get('mom_change', 0)
    if abs(total_mom_change) > 0:
        product_summary['贡献度%'] = product_summary['环比变化'].apply(
            lambda x: round((x / total_mom_change * 100), 2) if total_mom_change != 0 else 0
        )
    else:
        product_summary['贡献度%'] = 0
    
    product_summary = product_summary.sort_values('环比变化', ascending=True)
    product_summary['归因排名'] = range(1, len(product_summary) + 1)
    
    product_summary = product_summary[['产品名称', '本月消耗', '上月消耗', '环比变化', '环比变化%', '贡献度%', '本月订单数', '上月订单数', '归因排名']]
    
    return {
        'change': product_summary['本月消耗'].sum(),
        'details': product_summary
    }


def analyze_by_region(consumption_df, time_analysis):
    """按地域维度分析消耗变化，包含环比和贡献度"""
    if '地域' not in consumption_df.columns:
        return {'change': 0}
    
    consumption_df = consumption_df.copy()
    
    consumption_col = '优惠后总价'
    if consumption_col not in consumption_df.columns:
        consumption_col = '原价(元)'
    
    consumption_df['消耗金额'] = pd.to_numeric(consumption_df[consumption_col], errors='coerce').fillna(0)
    consumption_df['扣费时间'] = pd.to_datetime(consumption_df['扣费时间'], errors='coerce')
    
    current_month = pd.to_datetime(time_analysis['current_month'])
    last_month = current_month - pd.DateOffset(months=1)
    
    current_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == current_month.to_period('M')]
    last_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == last_month.to_period('M')]
    
    current_summary = current_month_data.groupby('地域')['消耗金额'].agg(['sum', 'count']).reset_index()
    current_summary.columns = ['地域', '本月消耗', '本月订单数']
    
    last_summary = last_month_data.groupby('地域')['消耗金额'].agg(['sum', 'count']).reset_index()
    last_summary.columns = ['地域', '上月消耗', '上月订单数']
    
    region_summary = current_summary.merge(last_summary, on='地域', how='outer').fillna(0)
    
    region_summary['环比变化'] = region_summary['本月消耗'] - region_summary['上月消耗']
    region_summary['环比变化%'] = region_summary.apply(
        lambda x: round((x['环比变化'] / x['上月消耗'] * 100), 2) if x['上月消耗'] > 0 else 0, axis=1
    )
    
    total_mom_change = time_analysis.get('mom_change', 0)
    if abs(total_mom_change) > 0:
        region_summary['贡献度%'] = region_summary['环比变化'].apply(
            lambda x: round((x / total_mom_change * 100), 2) if total_mom_change != 0 else 0
        )
    else:
        region_summary['贡献度%'] = 0
    
    region_summary = region_summary.sort_values('环比变化', ascending=True)
    region_summary['归因排名'] = range(1, len(region_summary) + 1)
    
    region_summary = region_summary[['地域', '本月消耗', '上月消耗', '环比变化', '环比变化%', '贡献度%', '本月订单数', '上月订单数', '归因排名']]
    
    return {
        'change': region_summary['本月消耗'].sum(),
        'details': region_summary
    }


def analyze_by_customer(consumption_df, time_analysis):
    """按客户维度分析，识别异常波动"""
    if '使用者UIN' not in consumption_df.columns:
        return {'change': 0}
    
    consumption_df = consumption_df.copy()
    
    consumption_col = '优惠后总价'
    if consumption_col not in consumption_df.columns:
        consumption_col = '原价(元)'
    
    consumption_df['消耗金额'] = pd.to_numeric(consumption_df[consumption_col], errors='coerce').fillna(0)
    consumption_df['扣费时间'] = pd.to_datetime(consumption_df['扣费时间'], errors='coerce')
    
    current_month = pd.to_datetime(time_analysis['current_month'])
    last_month = current_month - pd.DateOffset(months=1)
    
    current_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == current_month.to_period('M')]
    last_month_data = consumption_df[consumption_df['扣费时间'].dt.to_period('M') == last_month.to_period('M')]
    
    current_summary = current_month_data.groupby('使用者UIN')['消耗金额'].sum().reset_index()
    current_summary.columns = ['客户UIN', '本月消耗']
    
    last_summary = last_month_data.groupby('使用者UIN')['消耗金额'].sum().reset_index()
    last_summary.columns = ['客户UIN', '上月消耗']
    
    customer_summary = current_summary.merge(last_summary, on='客户UIN', how='outer').fillna(0)
    customer_summary['环比变化'] = customer_summary['本月消耗'] - customer_summary['上月消耗']
    
    mean = customer_summary['环比变化'].mean()
    std = customer_summary['环比变化'].std()
    threshold = 2 * std
    
    abnormal = customer_summary[
        abs(customer_summary['环比变化'] - mean) > threshold
    ].sort_values('环比变化', ascending=True)[['客户UIN', '环比变化']].values.tolist()
    
    return {
        'change': customer_summary['本月消耗'].sum(),
        'abnormal': abnormal,
        'details': customer_summary
    }


def analyze_with_tickets(consumption_df, ticket_df):
    """关联工单分析，解释消耗下降"""
    if '使用者UIN' not in consumption_df.columns or '客户UIN' not in ticket_df.columns:
        return {'summary': '无足够数据'}
    
    ticket_customers = set(ticket_df['客户UIN'].unique())
    
    consumption_col = '优惠后总价'
    if consumption_col not in consumption_df.columns:
        consumption_col = '原价(元)'
    
    consumption_df = consumption_df.copy()
    consumption_df['消耗金额'] = pd.to_numeric(consumption_df[consumption_col], errors='coerce').fillna(0)
    
    customer_total = consumption_df.groupby('使用者UIN')['消耗金额'].sum()
    low_consumption_customers = set(customer_total[customer_total < customer_total.quantile(0.2)].index)
    
    problem_customers = ticket_customers & low_consumption_customers
    
    if '问题描述' in ticket_df.columns:
        ticket_problems = ticket_df[ticket_df['客户UIN'].isin(problem_customers)]['问题描述'].value_counts().head(5)
        problem_summary = "低消耗客户常见问题:\n" + "\n".join([f"  • {k}: {v}次" for k, v in ticket_problems.items()])
    else:
        problem_summary = f"发现{len(problem_customers)}个低消耗客户有提交工单"
    
    return {
        'summary': problem_summary,
        'problem_customers_count': len(problem_customers)
    }


def generate_attribution_report(time_analysis, product_analysis, region_analysis, customer_analysis):
    """生成综合归因分析报告"""
    insights = []
    attribution_items = []
    
    mom_change = time_analysis.get('mom_change', 0)
    mom_change_pct = time_analysis.get('mom_change_pct', 0)
    yoy_change = time_analysis.get('yoy_change', 0)
    yoy_change_pct = time_analysis.get('yoy_change_pct', 0)
    
    if mom_change < 0:
        insights.append(f"环比下降 {abs(mom_change):,.2f} 元（{abs(mom_change_pct):.2f}%），需关注下降原因")
    elif mom_change > 0:
        insights.append(f"环比增长 {mom_change:,.2f} 元（{mom_change_pct:.2f}%），业务呈上升趋势")
    else:
        insights.append("环比持平，消耗稳定")
    
    if yoy_change < 0:
        insights.append(f"同比下降 {abs(yoy_change):,.2f} 元（{abs(yoy_change_pct):.2f}%）")
    elif yoy_change > 0:
        insights.append(f"同比增长 {yoy_change:,.2f} 元（{yoy_change_pct:.2f}%）")
    
    product_df = product_analysis.get('details', pd.DataFrame())
    if not product_df.empty:
        top_decline = product_df.head(3)
        for _, row in top_decline.iterrows():
            if row['环比变化'] < 0:
                insights.append(f"产品【{row['产品名称']}】下降最多：{row['环比变化']:,.2f} 元，贡献度 {row['贡献度%']:.1f}%")
                attribution_items.append({
                    '维度': '产品',
                    '因素': row['产品名称'],
                    '变化金额': row['环比变化'],
                    '变化百分比': row['环比变化%'],
                    '贡献度': row['贡献度%'],
                    '归因说明': f"消耗下降{abs(row['环比变化']):,.2f}元，是主要下降产品"
                })
        
        top_growth = product_df.tail(3).iloc[::-1]
        for _, row in top_growth.iterrows():
            if row['环比变化'] > 0:
                insights.append(f"产品【{row['产品名称']}】增长最多：+{row['环比变化']:,.2f} 元，贡献度 {row['贡献度%']:.1f}%")
                attribution_items.append({
                    '维度': '产品',
                    '因素': row['产品名称'],
                    '变化金额': row['环比变化'],
                    '变化百分比': row['环比变化%'],
                    '贡献度': row['贡献度%'],
                    '归因说明': f"消耗增长{row['环比变化']:,.2f}元，是主要增长产品"
                })
    
    region_df = region_analysis.get('details', pd.DataFrame())
    if not region_df.empty:
        top_region = region_df.head(1)
        if not top_region.empty and top_region.iloc[0]['环比变化'] < 0:
            row = top_region.iloc[0]
            insights.append(f"地域【{row['地域']}】下降最多：{row['环比变化']:,.2f} 元")
            attribution_items.append({
                '维度': '地域',
                '因素': row['地域'],
                '变化金额': row['环比变化'],
                '变化百分比': row['环比变化%'],
                '贡献度': row['贡献度%'],
                '归因说明': f"该地域消耗下降{abs(row['环比变化']):,.2f}元"
            })
    
    abnormal = customer_analysis.get('abnormal', [])
    if abnormal:
        decline_count = sum(1 for _, change in abnormal if change < 0)
        if decline_count > 0:
            insights.append(f"发现 {decline_count} 个客户消耗异常下降，需重点关注")
            for customer, change in abnormal[:3]:
                attribution_items.append({
                    '维度': '客户',
                    '因素': str(customer),
                    '变化金额': change,
                    '变化百分比': 0,
                    '贡献度': 0,
                    '归因说明': f"客户消耗异常变化{change:,.2f}元"
                })
    
    return {
        'insights': insights,
        'attribution_items': attribution_items,
        'mom_change': mom_change,
        'mom_change_pct': mom_change_pct,
        'yoy_change': yoy_change,
        'yoy_change_pct': yoy_change_pct
    }


def save_time_analysis_csv(time_analysis, output_dir):
    """保存时间维度分析CSV"""
    trend_data = time_analysis.get('trend', [])
    if trend_data:
        time_df = pd.DataFrame(trend_data)
        time_df.columns = ['月份', '消耗金额', '环比变化', '环比变化%']
        time_df.to_csv(output_dir / "归因_时间维度.csv", index=False, encoding='utf-8-sig')
        print(f"  ✓ 时间维度分析已保存")


def save_product_analysis_csv(product_analysis, output_dir):
    """保存产品维度分析CSV"""
    product_df = product_analysis.get('details', pd.DataFrame())
    if not product_df.empty:
        product_df.to_csv(output_dir / "归因_产品维度.csv", index=False, encoding='utf-8-sig')
        print(f"  ✓ 产品维度分析已保存")


def save_region_analysis_csv(region_analysis, output_dir):
    """保存地域维度分析CSV"""
    region_df = region_analysis.get('details', pd.DataFrame())
    if not region_df.empty:
        region_df.to_csv(output_dir / "归因_地域维度.csv", index=False, encoding='utf-8-sig')
        print(f"  ✓ 地域维度分析已保存")


def save_attribution_csv(attribution_result, output_dir, use_llm=True):
    """保存归因分析CSV"""
    # 保存基础归因
    items = attribution_result.get('attribution_items', [])
    if items:
        base_df = pd.DataFrame(items)
        base_df.to_csv(output_dir / "归因_基础分析.csv", index=False, encoding='utf-8-sig')
        print(f"  ✓ 基础归因分析已保存")
    
    # 保存大模型深度分析
    if use_llm and attribution_result.get('llm_analysis'):
        llm_df = pd.DataFrame(attribution_result['llm_analysis'])
        llm_df.to_csv(output_dir / "归因_综合分析.csv", index=False, encoding='utf-8-sig')
        print(f"  ✓ 大模型深度归因分析已保存")


if __name__ == "__main__":
    analyze_consumption_change(use_llm=True)
