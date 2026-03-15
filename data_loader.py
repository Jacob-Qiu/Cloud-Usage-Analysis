# -*- coding: utf-8 -*-
"""
数据加载模块
负责加载5张CSV模拟数据
"""

import pandas as pd
import os
from pathlib import Path
import yaml


def load_config():
    """加载配置文件"""
    config_path = Path(__file__).parent / "config.yml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_data_path():
    """获取数据路径"""
    config = load_config()
    base_dir = Path(__file__).parent
    input_dir = base_dir / config['data']['input_dir']
    return input_dir


def load_all_data():
    """加载所有数据表"""
    data_path = get_data_path()
    
    # 结构化数据
    bill_df = pd.read_csv(data_path / "费用账单_模拟.csv")
    consumption_df = pd.read_csv(data_path / "消耗账单_模拟.csv")
    
    # 非结构化数据
    presales_df = pd.read_csv(data_path / "售前咨询_模拟.csv")
    aftersales_df = pd.read_csv(data_path / "售后支持_模拟.csv")
    ticket_df = pd.read_csv(data_path / "工单列表_模拟.csv")
    
    return {
        'bill': bill_df,
        'consumption': consumption_df,
        'presales': presales_df,
        'aftersales': aftersales_df,
        'ticket': ticket_df
    }


def load_bill_data():
    """加载费用账单"""
    data_path = get_data_path()
    return pd.read_csv(data_path / "费用账单_模拟.csv")


def load_consumption_data():
    """加载消耗账单"""
    data_path = get_data_path()
    return pd.read_csv(data_path / "消耗账单_模拟.csv")


def load_presales_data():
    """加载售前咨询"""
    data_path = get_data_path()
    return pd.read_csv(data_path / "售前咨询_模拟.csv")


def load_aftersales_data():
    """加载售后支持"""
    data_path = get_data_path()
    return pd.read_csv(data_path / "售后支持_模拟.csv")


def load_ticket_data():
    """加载工单列表"""
    data_path = get_data_path()
    return pd.read_csv(data_path / "工单列表_模拟.csv")


def get_customer_list():
    """获取所有客户列表"""
    data = load_all_data()
    
    # 从各表获取唯一客户ID
    # 费用账单使用"支付者UIN"
    bill_customers = set(data['bill']['支付者UIN'].unique())
    # 消耗账单使用"使用者UIN"
    consumption_customers = set(data['consumption']['使用者UIN'].unique())
    # 非结构化数据使用"客户UIN"
    presales_customers = set(data['presales']['客户UIN'].unique())
    aftersales_customers = set(data['aftersales']['客户UIN'].unique())
    ticket_customers = set(data['ticket']['客户UIN'].unique())
    
    # 合并所有客户
    all_customers = bill_customers | consumption_customers | presales_customers | aftersales_customers | ticket_customers
    
    return list(all_customers)


if __name__ == "__main__":
    # 测试数据加载
    data = load_all_data()
    print("数据加载成功!")
    print(f"费用账单: {len(data['bill'])} 条")
    print(f"消耗账单: {len(data['consumption'])} 条")
    print(f"售前咨询: {len(data['presales'])} 条")
    print(f"售后支持: {len(data['aftersales'])} 条")
    print(f"工单列表: {len(data['ticket'])} 条")
    print(f"客户总数: {len(get_customer_list())}")
