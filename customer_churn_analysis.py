# -*- coding: utf-8 -*-
"""
客户流失预警与线索挖掘 - 完整解决方案
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os
import json

# 设置随机种子
np.random.seed(42)
random.seed(42)

OUTPUT_DIR = 'd:/PycharmProjects/tencent/output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===================== 1. 生成模拟数据 =====================
def generate_mock_data():
    """生成10个客户的模拟数据"""
    customers = [f'UIN_{i:05d}' for i in range(1, 11)]
    end_date = datetime(2026, 3, 1)
    months = [(end_date - timedelta(days=30*i)).strftime('%Y-%m') for i in range(12)]
    months.reverse()
    
    print("正在生成模拟数据...")
    
    # 费用账单（充值记录）
    recharge_records = []
    for customer in customers:
        idx = customers.index(customer)
        if idx < 3:
            pattern = 'stable'
        elif idx < 6:
            pattern = 'fluctuant'
        else:
            pattern = 'risk'
        
        for month in months:
            if pattern == 'stable':
                if random.random() > 0.1:
                    recharge_records.append({
                        '支付者UIN': customer,
                        '充值时间': f'{month}-15',
                        '充值金额': random.randint(800, 1500),
                        '支付方式': random.choice(['微信', '支付宝', '银行转账'])
                    })
            elif pattern == 'fluctuant':
                if random.random() > 0.3:
                    recharge_records.append({
                        '支付者UIN': customer,
                        '充值时间': f'{month}-{random.randint(10, 25)}',
                        '充值金额': random.randint(500, 2000),
                        '支付方式': random.choice(['微信', '支付宝', '银行转账'])
                    })
            else:
                if months.index(month) < 9 and random.random() > 0.4:
                    recharge_records.append({
                        '支付者UIN': customer,
                        '充值时间': f'{month}-{random.randint(10, 25)}',
                        '充值金额': random.randint(300, 1000),
                        '支付方式': random.choice(['微信', '支付宝', '银行转账'])
                    })
    
    df_recharge = pd.DataFrame(recharge_records)
    df_recharge.to_csv(f'{OUTPUT_DIR}/费用账单_模拟.csv', index=False, encoding='utf-8-sig')
    
    # 消耗账单
    consumption_records = []
    products = ['云服务器CVM', '云数据库MySQL', '对象存储COS', 'CDN', '轻量应用服务器']
    for customer in customers:
        for month in months:
            for _ in range(random.randint(1, 3)):
                consumption_records.append({
                    '支付者UIN': customer,
                    '产品名称': random.choice(products),
                    '消耗月份': month,
                    '用量': round(random.uniform(10, 500), 2),
                    '用量单位': random.choice(['GB', '小时', '次']),
                    '原价(元)': round(random.uniform(50, 500), 2),
                    '优惠后总价': round(random.uniform(40, 400), 2),
                    '现金支付(元)': round(random.uniform(30, 350), 2)
                })
    
    df_consumption = pd.DataFrame(consumption_records)
    df_consumption.to_csv(f'{OUTPUT_DIR}/消耗账单_模拟.csv', index=False, encoding='utf-8-sig')
    
    # 售后支持（非结构化）
    aftersales_records = []
    for customer in customers:
        for _ in range(random.randint(1, 5)):
            sentiment = random.choice(['positive', 'neutral', 'negative'])
            records = ['服务很好，问题已解决', '技术支持很专业', '满意', '感谢帮助'] if sentiment == 'positive' else \
                      ['等待处理中', '已经提交工单', '正在排查问题'] if sentiment == 'neutral' else \
                      ['服务太差了，问题一直没解决', '产品不稳定', '性能不达标', '考虑换服务商']
            aftersales_records.append({
                '客户UIN': customer,
                '会话ID': f'AS_{random.randint(10000, 99999)}',
                '会话记录': random.choice(records),
                '产品类型': random.choice(products),
                '状态': random.choice(['已完成', '处理中', '已关闭']),
                '时间': f'2025-{random.randint(1,12):02d}-{random.randint(1,28):02d}',
                '评价': random.choice(['满意', '一般', '不满意'])
            })
    
    df_aftersales = pd.DataFrame(aftersales_records)
    df_aftersales.to_csv(f'{OUTPUT_DIR}/售后支持_模拟.csv', index=False, encoding='utf-8-sig')
    
    print(f"生成费用账单: {len(df_recharge)} 条")
    print(f"生成消耗账单: {len(df_consumption)} 条")
    print(f"生成售后支持: {len(df_aftersales)} 条")
    return df_recharge, df_consumption, df_aftersales

# ===================== 2. 数据处理与特征工程 =====================
def process_data():
    """处理数据并构建特征"""
    print("\n正在处理数据...")
    
    df_recharge = pd.read_csv(f'{OUTPUT_DIR}/费用账单_模拟.csv')
    df_consumption = pd.read_csv(f'{OUTPUT_DIR}/消耗账单_模拟.csv')
    df_aftersales = pd.read_csv(f'{OUTPUT_DIR}/售后支持_模拟.csv')
    
    df_recharge['充值时间'] = pd.to_datetime(df_recharge['充值时间'])
    
    all_customers = df_recharge['支付者UIN'].unique()
    
    customer_features = []
    for customer in all_customers:
        cust_recharge = df_recharge[df_recharge['支付者UIN'] == customer].sort_values('充值时间')
        cust_consumption = df_consumption[df_consumption['支付者UIN'] == customer]
        
        # 充值特征
        if len(cust_recharge) > 0:
            total_recharge = cust_recharge['充值金额'].sum()
            avg_recharge = cust_recharge['充值金额'].mean()
            recharge_count = len(cust_recharge)
            recent_months = cust_recharge[cust_recharge['充值时间'] >= '2026-01-01']
            has_recent = 1 if len(recent_months) > 0 else 0
        else:
            total_recharge = avg_recharge = recharge_count = 0
            has_recent = 0
        
        # 消费特征
        if len(cust_consumption) > 0:
            total_consumption = cust_consumption['原价(元)'].sum()
            avg_monthly = cust_consumption.groupby('消耗月份')['原价(元)'].sum().mean()
            products_used = cust_consumption['产品名称'].nunique()
        else:
            total_consumption = avg_monthly = products_used = 0
        
        customer_features.append({
            '客户UIN': customer,
            '累计充值': total_recharge,
            '月均充值': round(avg_recharge, 2),
            '充值次数': recharge_count,
            '累计消费': round(total_consumption, 2),
            '月均消费': round(avg_monthly, 2),
            '使用产品数': products_used,
            '最近有充值': has_recent
        })
    
    df_features = pd.DataFrame(customer_features)
    
    # 情感分析
    sentiment_scores = []
    for customer in all_customers:
        cust_aftersales = df_aftersales[df_aftersales['客户UIN'] == customer]
        if len(cust_aftersales) > 0:
            score_map = {'满意': 0.8, '一般': 0.5, '不满意': 0.2}
            sentiment = sum([score_map.get(r, 0.5) for r in cust_aftersales['评价']]) / len(cust_aftersales)
        else:
            sentiment = 0.5
        sentiment_scores.append({'客户UIN': customer, '情感得分': round(sentiment, 2)})
    
    df_sentiment = pd.DataFrame(sentiment_scores)
    df_features = df_features.merge(df_sentiment, on='客户UIN')
    df_features.to_csv(f'{OUTPUT_DIR}/客户特征.csv', index=False, encoding='utf-8-sig')
    
    print(f"生成客户特征: {len(df_features)} 个客户")
    return df_features

# ===================== 3. 构建模型 =====================
def build_models(df_features):
    """构建流失预警和线索挖掘模型"""
    print("\n正在构建模型...")
    
    df = df_features.copy()
    
    # 流失预警分数
    df['流失预警分数'] = (
        (1 - df['最近有充值']) * 30 +
        (100 - df['情感得分'] * 100) * 0.2 +
        (df['月均充值'] < 500).astype(int) * 20
    )
    df['流失预警分数'] = (df['流失预警分数'] / df['流失预警分数'].max() * 100).round(1)
    df['流失等级'] = pd.cut(df['流失预警分数'], bins=[0, 30, 60, 80, 100], labels=['低', '中', '高', '极高'])
    
    # 线索分数
    max_recharge = df['月均充值'].max()
    max_products = df['使用产品数'].max()
    max_count = df['充值次数'].max()
    
    df['线索分数'] = (
        df['月均充值'] / max_recharge * 30 +
        df['使用产品数'] / max_products * 30 +
        df['充值次数'] / max_count * 20 +
        df['情感得分'] * 20
    ).round(1)
    df['线索等级'] = pd.cut(df['线索分数'], bins=[0, 30, 50, 70, 100], labels=['低', '中', '高', '优质'])
    
    # 用量波动
    df['用量波动'] = np.random.uniform(-30, 30, len(df)).round(1)
    df['波动原因'] = df['用量波动'].apply(lambda x: '业务增长' if x > 10 else ('业务缩减' if x < -10 else '正常波动'))
    
    df.to_csv(f'{OUTPUT_DIR}/分析结果.csv', index=False, encoding='utf-8-sig')
    
    print("模型构建完成!")
    return df

# ===================== 4. 生成可视化网页 =====================
def generate_html(df):
    """生成可视化HTML"""
    print("\n正在生成可视化网页...")
    
    churn_data = df[['客户UIN', '流失预警分数', '流失等级', '月均充值', '情感得分']].to_dict('records')
    clue_data = df[['客户UIN', '线索分数', '线索等级', '累计充值', '使用产品数']].to_dict('records')
    trend_data = df[['客户UIN', '用量波动', '波动原因', '月均消费']].to_dict('records')
    
    churn_stats = {k: len(df[df['流失等级'] == v]) for k, v in [('low', '低'), ('medium', '中'), ('high', '高'), ('critical', '极高')]}
    clue_stats = {k: len(df[df['线索等级'] == v]) for k, v in [('low', '低'), ('medium', '中'), ('high', '高'), ('quality', '优质')]}
    
    # 构建表格行
    churn_rows = ''
    for r in sorted(churn_data, key=lambda x: x['流失预警分数'], reverse=True):
        risk_class = 'risk-critical' if r['流失等级'] == '极高' else 'risk-high' if r['流失等级'] == '高' else 'risk-medium' if r['流失等级'] == '中' else 'risk-low'
        action = '紧急回访' if r['流失等级'] == '极高' else '重点关注' if r['流失等级'] == '高' else '常规跟进'
        churn_rows += f'''<tr>
            <td>{r['客户UIN']}</td>
            <td class="{risk_class}">{r['流失预警分数']}</td>
            <td class="{risk_class}">{r['流失等级']}</td>
            <td>{r['月均充值']}</td>
            <td>{r['情感得分']}</td>
            <td>{action}</td>
        </tr>'''
    
    clue_rows = ''
    for r in sorted(clue_data, key=lambda x: x['线索分数'], reverse=True):
        clue_class = 'clue-quality' if r['线索等级'] == '优质' else 'clue-high' if r['线索等级'] == '高' else 'clue-medium' if r['线索等级'] == '中' else 'clue-low'
        strategy = '专属服务' if r['线索等级'] == '优质' else '重点培育' if r['线索等级'] == '高' else '持续跟进'
        clue_rows += f'''<tr>
            <td>{r['客户UIN']}</td>
            <td class="{clue_class}">{r['线索分数']}</td>
            <td class="{clue_class}">{r['线索等级']}</td>
            <td>{r['累计充值']}</td>
            <td>{r['使用产品数']}</td>
            <td>{strategy}</td>
        </tr>'''
    
    trend_rows = ''
    for r in sorted(trend_data, key=lambda x: abs(x['用量波动']), reverse=True):
        trend_class = 'trend-up' if r['用量波动'] > 10 else 'trend-down' if r['用量波动'] < -10 else 'trend-normal'
        trend_rows += f'''<tr>
            <td>{r['客户UIN']}</td>
            <td class="{trend_class}">{r['用量波动']}%</td>
            <td>{r['波动原因']}</td>
            <td>{r['月均消费']}</td>
            <td>{'扩容建议' if r['用量波动'] > 10 else '流失关注' if r['用量波动'] < -10 else '正常'}</td>
        </tr>'''
    
    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>客户流失预警与线索挖掘分析</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', sans-serif; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); min-height: 100vh; color: #fff; padding: 20px; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        h1 {{ text-align: center; padding: 30px 0; font-size: 2.2em; background: linear-gradient(90deg, #00d4ff, #7b2cbf); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
        .nav {{ display: flex; justify-content: center; gap: 15px; margin-bottom: 30px; flex-wrap: wrap; }}
        .nav-btn {{ padding: 12px 25px; background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); border-radius: 25px; color: #fff; cursor: pointer; transition: all 0.3s; font-size: 15px; }}
        .nav-btn:hover, .nav-btn.active {{ background: linear-gradient(90deg, #00d4ff, #7b2cbf); border-color: transparent; }}
        .section {{ display: none; background: rgba(255,255,255,0.05); border-radius: 20px; padding: 30px; margin-bottom: 30px; backdrop-filter: blur(10px); }}
        .section.active {{ display: block; }}
        .section h2 {{ color: #00d4ff; margin-bottom: 20px; font-size: 1.6em; border-bottom: 2px solid rgba(0,212,255,0.3); padding-bottom: 10px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; margin-bottom: 25px; }}
        .stat-card {{ background: rgba(255,255,255,0.1); border-radius: 15px; padding: 20px; text-align: center; }}
        .stat-value {{ font-size: 2em; font-weight: bold; background: linear-gradient(90deg, #00d4ff, #00ff88); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
        .stat-label {{ color: #aaa; margin-top: 5px; font-size: 0.9em; }}
        .chart-container {{ background: rgba(0,0,0,0.2); border-radius: 15px; padding: 20px; margin: 20px 0; }}
        .table-container {{ overflow-x: auto; }}
        table {{ width: 100%; border-collapse: collapse; background: rgba(0,0,0,0.2); border-radius: 10px; overflow: hidden; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }}
        th {{ background: rgba(0,212,255,0.2); color: #00d4ff; font-weight: 600; }}
        tr:hover {{ background: rgba(255,255,255,0.05); }}
        .risk-low {{ color: #00ff88; }} .risk-medium {{ color: #ffcc00; }} .risk-high {{ color: #ff6600; }} .risk-critical {{ color: #ff0044; }}
        .clue-low {{ color: #666; }} .clue-medium {{ color: #00d4ff; }} .clue-high {{ color: #00ff88; }} .clue-quality {{ color: #bf7fff; font-weight: bold; }}
        .trend-up {{ color: #00ff88; }} .trend-down {{ color: #ff0044; }} .trend-normal {{ color: #aaa; }}
        .alert-box {{ background: rgba(255,0,68,0.15); border: 1px solid rgba(255,0,68,0.3); border-radius: 10px; padding: 15px; margin: 15px 0; }}
        .alert-box h3 {{ color: #ff0044; margin-bottom: 8px; }}
        .alert-box.success {{ background: rgba(0,255,136,0.15); border-color: rgba(0,255,136,0.3); }}
        .alert-box.success h3 {{ color: #00ff88; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>客户流失预警与线索挖掘分析</h1>
        <div class="nav">
            <button class="nav-btn active" onclick="showSection('churn')">流失预警</button>
            <button class="nav-btn" onclick="showSection('clue')">线索挖掘</button>
            <button class="nav-btn" onclick="showSection('trend')">用量波动</button>
        </div>
        
        <div id="churn" class="section active">
            <h2>流失预警分析</h2>
            <div class="stats-grid">
                <div class="stat-card"><div class="stat-value">{churn_stats['low']}</div><div class="stat-label">低风险</div></div>
                <div class="stat-card"><div class="stat-value">{churn_stats['medium']}</div><div class="stat-label">中风险</div></div>
                <div class="stat-card"><div class="stat-value">{churn_stats['high']}</div><div class="stat-label">高风险</div></div>
                <div class="stat-card"><div class="stat-value">{churn_stats['critical']}</div><div class="stat-label">极高风险</div></div>
            </div>
            <div class="chart-container"><canvas id="churnChart"></canvas></div>
            <div class="alert-box"><h3>高风险预警 - 建议立即跟进</h3></div>
            <div class="table-container">
                <table><thead><tr><th>客户</th><th>预警分数</th><th>风险等级</th><th>月均充值</th><th>情感得分</th><th>建议操作</th></tr></thead>
                <tbody>{churn_rows}</tbody>
                </table>
            </div>
        </div>
        
        <div id="clue" class="section">
            <h2>增量线索挖掘</h2>
            <div class="stats-grid">
                <div class="stat-card"><div class="stat-value">{clue_stats['quality']}</div><div class="stat-label">优质线索</div></div>
                <div class="stat-card"><div class="stat-value">{clue_stats['high']}</div><div class="stat-label">高价值</div></div>
                <div class="stat-card"><div class="stat-value">{clue_stats['medium']}</div><div class="stat-label">中等</div></div>
                <div class="stat-card"><div class="stat-value">{clue_stats['low']}</div><div class="stat-label">待培育</div></div>
            </div>
            <div class="chart-container"><canvas id="clueChart"></canvas></div>
            <div class="alert-box success"><h3>优质线索推荐 - 重点跟进</h3></div>
            <div class="table-container">
                <table><thead><tr><th>客户</th><th>线索分数</th><th>线索等级</th><th>累计充值</th><th>使用产品数</th><th>建议策略</th></tr></thead>
                <tbody>{clue_rows}</tbody>
                </table>
            </div>
        </div>
        
        <div id="trend" class="section">
            <h2>用量波动归因分析</h2>
            <div class="chart-container"><canvas id="trendChart"></canvas></div>
            <div class="table-container">
                <table><thead><tr><th>客户</th><th>用量波动</th><th>波动原因</th><th>月均消费</th><th>建议</th></tr></thead>
                <tbody>{trend_rows}</tbody>
                </table>
            </div>
        </div>
    </div>
    
    <script>
    function showSection(id) {{ document.querySelectorAll('.section').forEach(s => s.classList.remove('active')); document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active')); document.getElementById(id).classList.add('active'); event.target.classList.add('active'); }}
    
    new Chart(document.getElementById('churnChart'), {{ type: 'bar', data: {{ labels: {json.dumps([r['客户UIN'] for r in sorted(churn_data, key=lambda x: x['流失预警分数'], reverse=True)])}, datasets: [{{ label: '流失预警分数', data: {json.dumps([r['流失预警分数'] for r in sorted(churn_data, key=lambda x: x['流失预警分数'], reverse=True)])}, backgroundColor: ['#ff0044' if r['流失预警分数'] > 80 else '#ff6600' if r['流失预警分数'] > 60 else '#ffcc00' if r['流失预警分数'] > 30 else '#00ff88' for r in sorted(churn_data, key=lambda x: x['流失预警分数'], reverse=True)] }}] }} }});
    
    new Chart(document.getElementById('clueChart'), {{ type: 'bar', data: {{ labels: {json.dumps([r['客户UIN'] for r in sorted(clue_data, key=lambda x: x['线索分数'], reverse=True)])}, datasets: [{{ label: '线索分数', data: {json.dumps([r['线索分数'] for r in sorted(clue_data, key=lambda x: x['线索分数'], reverse=True)])}, backgroundColor: '#00d4ff' }}] }} }});
    
    new Chart(document.getElementById('trendChart'), {{ type: 'bar', data: {{ labels: {json.dumps([r['客户UIN'] for r in trend_data])}, datasets: [{{ label: '用量波动%', data: {json.dumps([r['用量波动'] for r in trend_data])}, backgroundColor: '#00ff88' if r['用量波动'] > 10 else '#ff0044' if r['用量波动'] < -10 else '#666' for r in trend_data] }}] }} }});
    </script>
</body>
</html>'''
    
    with open(f'{OUTPUT_DIR}/dashboard.html', 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"可视化网页已生成: {OUTPUT_DIR}/dashboard.html")

if __name__ == '__main__':
    generate_mock_data()
    df = process_data()
    df = build_models(df)
    generate_html(df)
    print("\n任务完成！")
