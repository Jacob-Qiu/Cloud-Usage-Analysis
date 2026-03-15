import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# 设置随机种子
np.random.seed(42)
random.seed(42)

# 基础配置
NUM_USERS = 100  # 用户数量
PRODUCTS = ['云服务器CVM', '云数据库CDB', '对象存储COS', 'CDN内容分发', '负载均衡CLB', 
            '云缓存Redis', '私有网络VPC', '容器服务TKE', '消息队列CMQ', '小程序云开发']
REGIONS = ['华北(北京)', '华东(上海)', '华南(广州)', '西南(成都)', '东南亚(新加坡)']
BILLING_MODES = ['包年包月', '按量付费', '预留实例']
PAYMENT_METHODS = ['微信支付', '支付宝', '银行卡', '企业转账']

# 生成用户UIN列表
USER_UINS = [f'1000{i:06d}' for i in range(1, NUM_USERS + 1)]

def generate_fee_bill():
    """费用账单 - 用户充值记录"""
    records = []
    for uin in USER_UINS:
        # 每个用户1-5条充值记录
        num_records = random.randint(1, 5)
        for _ in range(num_records):
            days_ago = random.randint(0, 180)
            record = {
                '支付者UIN': uin,
                '地域': random.choice(REGIONS),
                '产品名称': random.choice(PRODUCTS),
                '项目名称': f'项目-{random.randint(1, 20)}',
                '计费模式': random.choice(BILLING_MODES),
                '国内国际': '国内' if random.random() > 0.2 else '国际',
                '原价(元)': round(random.uniform(100, 10000), 2),
                '优惠后总价(元)': round(random.uniform(80, 8000), 2),
                '优惠券支付(元)': round(random.uniform(0, 500), 2),
                '赠送金支付(元)': round(random.uniform(0, 1000), 2),
                '分成金支付(元)': round(random.uniform(0, 200), 2),
                '现金支付(元)': round(random.uniform(50, 5000), 2)
            }
            records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv('output/费用账单_模拟.csv', index=False, encoding='utf-8-sig')
    return df

def generate_consumption_bill():
    """消耗账单 - 用户使用资源后的消耗明细"""
    records = []
    for uin in USER_UINS:
        # 每个用户2-8条消耗记录
        num_records = random.randint(2, 8)
        for _ in range(num_records):
            days_ago = random.randint(0, 180)
            unit_price = round(random.uniform(0.1, 100), 4)
            usage = round(random.uniform(1, 1000), 2)
            original_price = round(unit_price * usage, 2)
            final_price = round(original_price * random.uniform(0.7, 1.0), 2)
            
            record = {
                '支付者UIN': uin,
                '使用者UIN': uin,
                '操作者UIN': f'1000{random.randint(1, NUM_USERS):06d}',
                '产品名称': random.choice(PRODUCTS),
                '计费模式': random.choice(BILLING_MODES),
                '项目名称': f'项目-{random.randint(1, 20)}',
                '地域': random.choice(REGIONS),
                '可用区': f'可用区{random.randint(1, 3)}',
                '国内国际': '国内' if random.random() > 0.2 else '国际',
                '资源ID': f'ins-{random.randint(100000, 999999)}',
                '实例名称': f'instance-{random.randint(1000, 9999)}',
                '实例类型': random.choice(['标准型', '计算型', '内存型', 'GPU型']),
                '子产品名称': random.choice(PRODUCTS),
                '消耗类型': random.choice(['按量计费', '包年包月', '阶梯计费']),
                '交易ID': f'txn-{random.randint(10000000, 99999999)}',
                '订单ID': f'order-{random.randint(100000, 999999)}',
                '消耗月份': f'2025-{random.randint(1, 12):02d}',
                '扣费时间': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S'),
                '开始使用时间': (datetime.now() - timedelta(days=days_ago+30)).strftime('%Y-%m-%d %H:%M:%S'),
                '结束使用时间': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S'),
                '组件类型': random.choice(['CPU', '内存', '存储', '带宽', 'GPU']),
                '组件名称': random.choice(['核心', '高速缓存', 'SSD云盘', '公网带宽', 'Tesla V100']),
                '刊例价': unit_price,
                '优惠后单价': round(unit_price * random.uniform(0.7, 1.0), 4),
                '价格单位': '元/小时',
                '用量': usage,
                '用量单位': random.choice(['GB', '小时', '次', 'GB*小时']),
                '使用时长': round(random.uniform(1, 720), 2),
                '时长单位': '小时',
                '备注属性': '',
                '原价(元)': original_price,
                '预留实例抵扣原价(元)': round(original_price * random.uniform(0, 0.3), 2),
                '预留实例抵扣时长': round(random.uniform(0, 200), 2),
                '节省计划抵扣原价(元)': round(original_price * random.uniform(0, 0.1), 2),
                '折扣率': round(random.uniform(0.7, 1.0), 2),
                '混合折扣率': round(random.uniform(0.7, 1.0), 2),
                '优惠后总价': final_price,
                '优惠券支付(元)': round(final_price * random.uniform(0, 0.1), 2),
                '分成金支付(元)': round(final_price * random.uniform(0, 0.05), 2),
                '赠送金支付(元)': round(final_price * random.uniform(0, 0.1), 2),
                '现金支付(元)': round(final_price * random.uniform(0.8, 1.0), 2),
                '配置描述': f'2核4G配置',
                '原始用量/时长': usage,
                '抵扣用量/时长(含资源包)': round(usage * random.uniform(0.9, 1.0), 2),
                '价格属性': '原价',
                '关联单据ID': f'doc-{random.randint(100000, 999999)}'
            }
            records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv('output/消耗账单_模拟.csv', index=False, encoding='utf-8-sig')
    return df

def generate_pre_sales_consult():
    """售前咨询 - 客户购买前的咨询记录"""
    咨询内容 = [
        '想了解云服务器的价格和配置',
        '请问如何选择适合企业使用的数据库？',
        '对象存储COS的容量和费用怎么计算？',
        'CDN加速效果如何？国内覆盖哪些地区？',
        '想了解私有网络VPC的使用场景',
        '云服务器CVM和轻量应用服务器的区别？',
        '预留实例和按量付费哪个更划算？',
        '如何评估业务需要多少带宽？',
        '云缓存Redis的性能和价格是多少？',
        '容器服务TKE如何收费？支持哪些编排？'
    ]
    评价选项 = ['满意', '一般', '不满意', '未评价']
    
    records = []
    for uin in USER_UINS:
        # 约60%用户有售前咨询
        if random.random() < 0.6:
            num_records = random.randint(1, 3)
            for _ in range(num_records):
                days_ago = random.randint(30, 365)
                record = {
                    '客户UIN': uin,
                    '会话ID/问题': f'PRE-{random.randint(100000, 999999)}',
                    '会话记录': random.choice(咨询内容),
                    '产品类型': random.choice(PRODUCTS),
                    '状态': random.choice(['已解决', '未解决', '处理中']),
                    '时间': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S'),
                    '评价': random.choice(评价选项)
                }
                records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv('output/售前咨询_模拟.csv', index=False, encoding='utf-8-sig')
    return df

def generate_after_sales_support():
    """售后支持 - 客户使用过程中的技术支持记录"""
    支持内容 = [
        '服务器无法远程连接，请求协助排查',
        '数据库连接超时，如何解决？',
        'CDN缓存刷新不生效',
        '云硬盘扩容操作流程咨询',
        'SSL证书配置失败',
        '流量费用异常，帮忙核对账单',
        'API调用频率限制如何调整？',
        '防火墙规则配置问题',
        '数据备份和恢复操作',
        '性能监控告警如何设置？'
    ]
    评价选项 = ['满意', '一般', '不满意', '未评价']
    
    records = []
    for uin in USER_UINS:
        # 每个用户0-4条售后记录
        num_records = random.randint(0, 4)
        for _ in range(num_records):
            days_ago = random.randint(0, 180)
            record = {
                '客户UIN': uin,
                '会话ID/问题': f'POST-{random.randint(100000, 999999)}',
                '会话记录': random.choice(支持内容),
                '产品类型': random.choice(PRODUCTS),
                '状态': random.choice(['已解决', '未解决', '处理中']),
                '时间': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S'),
                '评价': random.choice(评价选项)
            }
            records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv('output/售后支持_模拟.csv', index=False, encoding='utf-8-sig')
    return df

def generate_work_orders():
    """工单列表 - 正式的问题提单记录"""
    问题描述 = [
        '服务器遭受DDoS攻击，请求协助防护',
        '业务系统崩溃，需要紧急恢复',
        '账号欠费导致服务停用',
        '误删重要数据，请求恢复',
        '网络访问异常，影响业务',
        'SSL证书即将过期，需要续费',
        '域名解析生效问题',
        '跨区域数据传输速度慢',
        '云资源配额不足，需要扩容',
        '账号权限配置错误'
    ]
    
    records = []
    for uin in USER_UINS:
        # 约40%用户有工单
        if random.random() < 0.4:
            num_records = random.randint(1, 2)
            for _ in range(num_records):
                days_ago = random.randint(0, 365)
                record = {
                    '客户UIN': uin,
                    '工单编号': f'WO-{random.randint(100000, 999999)}',
                    '相关产品与服务': random.choice(PRODUCTS),
                    '问题描述': random.choice(问题描述),
                    '状态': random.choice(['已关闭', '处理中', '待处理', '已转接']),
                    '提交账户': uin,
                    '提交时间': (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d %H:%M:%S'),
                    '操作': random.choice(['查看详情', '添加备注', '关闭工单', '转接处理'])
                }
                records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv('output/工单列表_模拟.csv', index=False, encoding='utf-8-sig')
    return df

if __name__ == '__main__':
    print("开始生成5张模拟数据表...")
    
    print("1. 生成费用账单...")
    df1 = generate_fee_bill()
    print(f"   费用账单: {len(df1)} 条记录")
    
    print("2. 生成消耗账单...")
    df2 = generate_consumption_bill()
    print(f"   消耗账单: {len(df2)} 条记录")
    
    print("3. 生成售前咨询...")
    df3 = generate_pre_sales_consult()
    print(f"   售前咨询: {len(df3)} 条记录")
    
    print("4. 生成售后支持...")
    df4 = generate_after_sales_support()
    print(f"   售后支持: {len(df4)} 条记录")
    
    print("5. 生成工单列表...")
    df5 = generate_work_orders()
    print(f"   工单列表: {len(df5)} 条记录")
    
    print("\n所有数据已保存到 output/ 目录")
