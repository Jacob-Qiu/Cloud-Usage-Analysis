# -*- coding: utf-8 -*-
"""
====================================================
大模型情感分析模块
====================================================
用途: 分析非结构化文本数据的情感倾向
支持: Ollama本地大模型
调用方式: python sentiment_analysis.py
====================================================
"""

import json
import requests
import pandas as pd
import numpy as np
from pathlib import Path
import time
import yaml

from data_loader import load_all_data, load_config


def load_llm_config():
    """加载大模型配置"""
    config = load_config()
    return config['llm']


def call_ollama(prompt, system_prompt=None):
    """
    调用Ollama大模型
    
    参数:
        prompt: 用户提示
        system_prompt: 系统提示
    返回:
        模型回复文本
    """
    config = load_llm_config()
    
    url = f"{config['base_url']}"
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": config['model'],
        "messages": messages,
        "temperature": config.get('temperature', 0.1),
        "max_tokens": config.get('max_tokens', 500),
        "stream": False  # 禁用流式响应
    }
    
    try:
        # 使用json参数而不是data，确保正确序列化
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        print(f"{response}")
        # 直接解析JSON响应
        result = response.json()
        
        # Ollama格式
        if 'message' in result and 'content' in result['message']:
            return result['message']['content']
        # 兼容格式
        elif 'choices' in result and len(result['choices']) > 0:
            return result['choices'][0]['message']['content']
        else:
            print(f"Unexpected response format: {str(result)[:200]}")
            return None
    
    except requests.exceptions.RequestException as e:
        print(f"Ollama调用失败: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"响应JSON解析失败: {e}")
        print(f"响应文本: {response.text[:500]}")
        return None


def analyze_sentiment(text):
    """
    分析单条文本的情感倾向
    
    返回:
        情感标签: positive(正面), neutral(中性), negative(负面)
        情感得分: 0-1, 1为最正面
    """
    if not text or pd.isna(text) or str(text).strip() == '':
        return {'label': 'neutral', 'score': 0.5, 'reason': '无文本内容'}
    
    # 限制文本长度，避免token超限
    text = str(text)[:2000]
    
    system_prompt = """你是一个客户情感分析专家。根据客户对话内容，判断客户的情感倾向。
    
请严格按照以下JSON格式输出，不要输出其他内容:
{"label": "positive/neutral/negative", "score": 0.0, "reason": "简要原因"}"""
    
    user_prompt = f"""请分析以下客户对话的情感倾向：

对话内容：
{text}

判断标准：
- positive: 客户表达满意、感谢、积极意向、愿意续费
- neutral: 客户只是普通咨询，无明显情感倾向
- negative: 客户表达不满、抱怨、批评、明确表示不续费或产品不好

请输出JSON格式的分析结果。"""
    
    result = call_ollama(user_prompt, system_prompt)
    
    if result is None:
        return {'label': 'neutral', 'score': 0.5, 'reason': '调用失败'}
    
    # 清理响应文本
    result = result.strip()
    
    try:
        # 尝试直接解析JSON（如果响应是纯JSON）
        if result.startswith('{') and result.endswith('}'):
            parsed = json.loads(result)
            return parsed
        
        # 查找JSON块（如果响应包含其他文本）
        json_start = result.find('{')
        json_end = result.rfind('}') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = result[json_start:json_end]
            parsed = json.loads(json_str)
            return parsed
        else:
            # 无法解析，返回默认
            print(f"无法从响应中提取JSON: {result[:200]}")
            return {'label': 'neutral', 'score': 0.5, 'reason': '解析失败'}
    
    except json.JSONDecodeError as e:
        print(f"JSON解析失败: {e}")
        print(f"响应内容: {result[:500]}")
        return {'label': 'neutral', 'score': 0.5, 'reason': '解析失败'}


def analyze_ticket_sentiment(ticket_df):
    """
    分析工单列表中的问题描述情感
    
    参数:
        ticket_df: 工单数据
    返回:
        添加了情感分析的DataFrame
    """
    print("开始分析工单情感...")
    
    # 获取需要分析的文本列
    if '问题描述' not in ticket_df.columns:
        print("工单表无'问题描述'列，跳过情感分析")
        return ticket_df
    
    results = []
    total = len(ticket_df)
    
    for idx, row in ticket_df.iterrows():
        if (idx + 1) % 5 == 0:
            print(f"  进度: {idx+1}/{total}")
        
        text = row.get('问题描述', '')
        result = analyze_sentiment(text)
        results.append(result)
        
        # 避免请求过快
        time.sleep(0.1)
    
    # 添加到DataFrame
    ticket_df['sentiment_label'] = [r['label'] for r in results]
    ticket_df['sentiment_score'] = [r['score'] for r in results]
    ticket_df['sentiment_reason'] = [r['reason'] for r in results]
    
    return ticket_df


def analyze_presales_sentiment(presales_df):
    """分析售前咨询情感"""
    print("开始分析售前咨询情感...")
    
    if '会话记录' not in presales_df.columns:
        print("售前咨询表无'会话记录'列，跳过情感分析")
        return presales_df
    
    results = []
    total = len(presales_df)
    
    for idx, row in presales_df.iterrows():
        if (idx + 1) % 5 == 0:
            print(f"  进度: {idx+1}/{total}")
        
        text = row.get('会话记录', '')
        result = analyze_sentiment(text)
        results.append(result)
        
        time.sleep(0.1)
    
    presales_df['sentiment_label'] = [r['label'] for r in results]
    presales_df['sentiment_score'] = [r['score'] for r in results]
    presales_df['sentiment_reason'] = [r['reason'] for r in results]
    
    return presales_df


def analyze_aftersales_sentiment(aftersales_df):
    """分析售后支持情感"""
    print("开始分析售后支持情感...")
    
    if '会话记录' not in aftersales_df.columns:
        print("售后支持表无'会话记录'列，跳过情感分析")
        return aftersales_df
    
    results = []
    total = len(aftersales_df)
    
    for idx, row in aftersales_df.iterrows():
        if (idx + 1) % 5 == 0:
            print(f"  进度: {idx+1}/{total}")
        
        text = row.get('会话记录', '')
        result = analyze_sentiment(text)
        results.append(result)
        
        time.sleep(0.1)
    
    aftersales_df['sentiment_label'] = [r['label'] for r in results]
    aftersales_df['sentiment_score'] = [r['score'] for r in results]
    aftersales_df['sentiment_reason'] = [r['reason'] for r in results]
    
    return aftersales_df


def run_sentiment_analysis():
    """
    运行完整的情感分析流程
    """
    print("=" * 50)
    print("大模型情感分析")
    print("=" * 50)
    
    # 检查Ollama是否可用
    try:
        config = load_llm_config()
        test_url = config['base_url'].replace('/api/chat', '/api/tags')
        response = requests.get(test_url, timeout=5)
        print(f"Ollama已连接: {config['model']}")
    except Exception as e:
        print(f"警告: Ollama可能未运行 - {e}")
        print("请确保已启动Ollama: ollama serve")
    
    # 加载数据
    print("\n加载数据...")
    data = load_all_data()
    
    # 分析各表情感
    data['ticket'] = analyze_ticket_sentiment(data['ticket'])
    data['presales'] = analyze_presales_sentiment(data['presales'])
    data['aftersales'] = analyze_aftersales_sentiment(data['aftersales'])
    
    # 汇总情感统计
    print("\n===== 情感分析统计 =====")
    
    for name, df in [('工单', data['ticket']), ('售前咨询', data['presales']), ('售后支持', data['aftersales'])]:
        if 'sentiment_label' in df.columns:
            print(f"\n{name}:")
            print(df['sentiment_label'].value_counts())
            print(f"平均情感得分: {df['sentiment_score'].mean():.3f}")
    
    # 保存结果
    config = load_config()
    output_dir = Path(__file__).parent / config['data']['output_dir']
    
    data['ticket'].to_csv(output_dir / "工单情感分析.csv", index=False, encoding='utf-8-sig')
    data['presales'].to_csv(output_dir / "售前咨询情感分析.csv", index=False, encoding='utf-8-sig')
    data['aftersales'].to_csv(output_dir / "售后支持情感分析.csv", index=False, encoding='utf-8-sig')
    
    print(f"\n情感分析结果已保存到: {output_dir}")
    
    return data


def analyze_sentiment_batch(texts):
    """
    批量分析多条文本的情感倾向（一次LLM调用）
    
    参数:
        texts: list of dict，每个元素包含{'id': 唯一标识, 'text': 文本内容}
    返回:
        dict: {id: {'label': 情感标签, 'score': 情感得分, 'reason': 原因}}
    """
    if not texts:
        return {}
    
    # 限制批量大小（避免token超限）
    MAX_BATCH_SIZE = 20
    results = {}
    
    for i in range(0, len(texts), MAX_BATCH_SIZE):
        batch = texts[i:i + MAX_BATCH_SIZE]
        batch_results = _analyze_sentiment_batch_chunk(batch)
        results.update(batch_results)
    
    return results


def _analyze_sentiment_batch_chunk(batch_texts):
    """
    分析一批文本（单次LLM调用）
    
    参数:
        batch_texts: list of dict，最多20条
    返回:
        dict: 分析结果
    """
    if not batch_texts:
        return {}
    
    # 构建批量prompt
    text_entries = []
    for idx, item in enumerate(batch_texts):
        text = str(item['text'])[:500]  # 限制每条文本长度
        text_entries.append(f"{idx}. {text}")
    
    all_texts = "\n\n".join(text_entries)
    
    system_prompt = """你是一个客户情感分析专家。根据客户对话内容，批量分析多条文本的情感倾向。
    
请严格按照以下JSON格式输出数组，不要输出其他内容:
[
  {"id": "id1", "label": "positive/neutral/negative", "score": 0.0, "reason": "简要原因"},
  {"id": "id2", "label": "positive/neutral/negative", "score": 0.0, "reason": "简要原因"}
]"""
    
    user_prompt = f"""请分析以下客户对话的情感倾向（共{len(batch_texts)}条）：

对话内容：
{all_texts}

判断标准：
- positive: 客户表达满意、感谢、积极意向、愿意续费
- neutral: 客户只是普通咨询，无明显情感倾向  
- negative: 客户表达不满、抱怨、批评、明确表示不续费或产品不好

请输出JSON数组格式的分析结果，每条对应输入的顺序。"""
    
    result = call_ollama(user_prompt, system_prompt)
    
    if result is None:
        # 调用失败，返回默认结果
        return {item['id']: {'label': 'neutral', 'score': 0.5, 'reason': '调用失败'} for item in batch_texts}
    
    # 解析批量结果
    try:
        result = result.strip()
        json_start = result.find('[')
        json_end = result.rfind(']') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = result[json_start:json_end]
            parsed_list = json.loads(json_str)
            
            # 转换为字典格式
            results = {}
            for idx, item in enumerate(batch_texts):
                # 按顺序匹配结果
                if idx < len(parsed_list):
                    parsed = parsed_list[idx]
                    results[item['id']] = {
                        'label': parsed.get('label', 'neutral'),
                        'score': parsed.get('score', 0.5),
                        'reason': parsed.get('reason', '分析完成')
                    }
                else:
                    # 结果缺失
                    results[item['id']] = {'label': 'neutral', 'score': 0.5, 'reason': '结果缺失'}
            
            return results
        else:
            print(f"无法从响应中提取JSON数组: {result[:200]}")
            return {item['id']: {'label': 'neutral', 'score': 0.5, 'reason': '解析失败'} for item in batch_texts}
    
    except json.JSONDecodeError as e:
        print(f"JSON解析失败: {e}")
        print(f"响应内容: {result[:500]}")
        return {item['id']: {'label': 'neutral', 'score': 0.5, 'reason': '解析失败'} for item in batch_texts}


def extract_sentiment_features(df, text_column, customer_id_column):
    """
    提取情感特征（按客户聚合）- 批量优化版
    
    参数:
        df: DataFrame，包含文本数据
        text_column: 文本列名
        customer_id_column: 客户ID列名
    
    返回:
        dict: {customer_id: sentiment_score}
    """
    # 自动检测文本列名（支持多种可能的列名）
    possible_text_columns = [text_column, '会话记录', '问题描述', '内容', '文本']
    actual_text_column = None
    
    for col in possible_text_columns:
        if col in df.columns:
            actual_text_column = col
            break
    
    if actual_text_column is None:
        print(f"  ⚠️  找不到文本列，可用列: {list(df.columns)}")
        return {}
    
    if customer_id_column not in df.columns:
        print(f"  ⚠️  客户ID列不存在: {customer_id_column}")
        return {}
    
    print(f"  使用列: {actual_text_column} (文本), {customer_id_column} (客户ID)")
    print(f"  共 {len(df)} 条记录，准备批量分析...")
    
    # 收集所有需要分析的文本
    all_texts = []
    for idx, row in df.iterrows():
        text = row.get(actual_text_column, '')
        if pd.notna(text) and str(text).strip():
            all_texts.append({
                'id': f"{row[customer_id_column]}_{idx}",
                'customer_id': str(row[customer_id_column]),
                'text': str(text)
            })
    
    if not all_texts:
        print(f"  ⚠️  没有有效文本内容可分析")
        return {}
    
    print(f"  批量分析 {len(all_texts)} 条文本...")
    
    # 批量分析所有文本
    batch_results = analyze_sentiment_batch(all_texts)
    
    # 按客户聚合情感
    customer_sentiment = {}
    
    for item in all_texts:
        customer_id = item['customer_id']
        result = batch_results.get(item['id'], {'label': 'neutral', 'score': 0.5})
        
        # 将情感标签转换为分数
        if result['label'] == 'positive':
            score = result['score']
        elif result['label'] == 'negative':
            score = 1 - result['score']
        else:
            score = 0.5
        
        if customer_id not in customer_sentiment:
            customer_sentiment[customer_id] = []
        customer_sentiment[customer_id].append(score)
    
    # 计算每个客户的平均情感分数
    final_results = {}
    for customer_id, scores in customer_sentiment.items():
        if scores:
            final_results[customer_id] = np.mean(scores)
        else:
            final_results[customer_id] = 0.5  # 中性
    
    print(f"  ✓ 批量分析完成，共 {len(final_results)} 个客户")
    
    return final_results


def analyze_intent_batch(texts):
    """
    批量分析多条文本的购买意向（一次LLM调用）
    
    参数:
        texts: list of dict，每个元素包含{'id': 唯一标识, 'text': 文本内容}
    返回:
        dict: {id: {'intent': 意向级别, 'score': 意向得分, 'reason': 原因}}
    """
    if not texts:
        return {}
    
    MAX_BATCH_SIZE = 15  # 意图分析可能更复杂，批次小一点
    results = {}
    
    for i in range(0, len(texts), MAX_BATCH_SIZE):
        batch = texts[i:i + MAX_BATCH_SIZE]
        batch_results = _analyze_intent_batch_chunk(batch)
        results.update(batch_results)
    
    return results


def _analyze_intent_batch_chunk(batch_texts):
    """
    分析一批文本的购买意向（单次LLM调用）
    
    参数:
        batch_texts: list of dict，最多15条
    返回:
        dict: 分析结果
    """
    if not batch_texts:
        return {}
    
    # 构建批量prompt
    text_entries = []
    for idx, item in enumerate(batch_texts):
        text = str(item['text'])[:400]  # 限制长度
        text_entries.append(f"{idx}. {text}")
    
    all_texts = "\n\n".join(text_entries)
    
    system_prompt = """你是一个客户意图识别专家。请分析客户的咨询内容，批量判断购买意向强度。

请严格按照以下JSON格式输出数组，不要输出其他内容:
[
  {"id": "id1", "intent": "high/medium/low", "score": 0.0, "reason": "简要原因"},
  {"id": "id2", "intent": "high/medium/low", "score": 0.0, "reason": "简要原因"}
]"""
    
    user_prompt = f"""请分析以下客户咨询的购买意向（共{len(batch_texts)}条）：

咨询内容：
{all_texts}

判断标准：
- high: 客户明确询问价格、优惠、配置，有强烈购买意向
- medium: 客户了解产品功能，有一定兴趣
- low: 客户只是泛泛了解，无明显购买意向

请输出JSON数组格式的分析结果，每条对应输入的顺序。"""
    
    result = call_ollama(user_prompt, system_prompt)
    
    if result is None:
        return {item['id']: {'intent': 'low', 'score': 0.3, 'reason': '调用失败'} for item in batch_texts}
    
    # 解析批量结果
    try:
        result = result.strip()
        json_start = result.find('[')
        json_end = result.rfind(']') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = result[json_start:json_end]
            parsed_list = json.loads(json_str)
            
            results = {}
            for idx, item in enumerate(batch_texts):
                if idx < len(parsed_list):
                    parsed = parsed_list[idx]
                    results[item['id']] = {
                        'intent': parsed.get('intent', 'low'),
                        'score': parsed.get('score', 0.3),
                        'reason': parsed.get('reason', '分析完成')
                    }
                else:
                    results[item['id']] = {'intent': 'low', 'score': 0.3, 'reason': '结果缺失'}
            
            return results
        else:
            print(f"无法解析响应: {result[:200]}")
            return {item['id']: {'intent': 'low', 'score': 0.3, 'reason': '解析失败'} for item in batch_texts}
    
    except json.JSONDecodeError as e:
        print(f"JSON解析失败: {e}")
        print(f"响应内容: {result[:500]}")
        return {item['id']: {'intent': 'low', 'score': 0.3, 'reason': '解析失败'} for item in batch_texts}


def extract_consult_intent_features(df, text_column, customer_id_column):
    """
    提取售前咨询意图特征 - 批量优化版
    
    返回:
        dict: {customer_id: intent_score}
        intent_score: 0-1，表示购买意向强度
    """
    # 自动检测文本列名
    possible_text_columns = [text_column, '会话记录', '问题描述', '内容', '文本']
    actual_text_column = None
    
    for col in possible_text_columns:
        if col in df.columns:
            actual_text_column = col
            break
    
    if actual_text_column is None:
        print(f"  ⚠️  找不到文本列，可用列: {list(df.columns)}")
        return {}
    
    if customer_id_column not in df.columns:
        print(f"  ⚠️  客户ID列不存在: {customer_id_column}")
        return {}
    
    print(f"  使用列: {actual_text_column} (文本), {customer_id_column} (客户ID)")
    print(f"  共 {len(df)} 条记录，准备批量分析...")
    
    # 收集所有需要分析的文本
    all_texts = []
    for idx, row in df.iterrows():
        text = row.get(actual_text_column, '')
        if pd.notna(text) and str(text).strip():
            all_texts.append({
                'id': f"{row[customer_id_column]}_{idx}",
                'customer_id': str(row[customer_id_column]),
                'text': str(text)
            })
    
    if not all_texts:
        print(f"  ⚠️  没有有效文本内容可分析")
        return {}
    
    print(f"  批量分析 {len(all_texts)} 条文本...")
    
    # 批量分析所有文本
    batch_results = analyze_intent_batch(all_texts)
    
    # 按客户聚合意向（取最强意向）
    customer_intent = {}
    
    for item in all_texts:
        customer_id = item['customer_id']
        result = batch_results.get(item['id'], {'intent': 'low', 'score': 0.3})
        
        # 将意图转换为分数
        if result['intent'] == 'high':
            score = result['score']
        elif result['intent'] == 'medium':
            score = result['score']
        else:
            score = result['score']
        
        # 取该客户的最大意向分数
        if customer_id not in customer_intent or score > customer_intent[customer_id]:
            customer_intent[customer_id] = score
    
    # 为所有客户设置默认值
    all_customers = df[customer_id_column].astype(str).unique()
    final_results = {}
    for customer_id in all_customers:
        final_results[customer_id] = customer_intent.get(customer_id, 0.3)
    
    print(f"  ✓ 批量分析完成，共 {len(final_results)} 个客户")
    
    return final_results


def analyze_problem_batch(texts):
    """
    批量分析多条文本的问题分类和严重性（一次LLM调用）
    
    参数:
        texts: list of dict，每个元素包含{'id': 唯一标识, 'text': 文本内容}
    返回:
        dict: {id: {'category': 问题类型, 'severity': 严重性, 'score': 得分, 'reason': 原因}}
    """
    if not texts:
        return {}
    
    MAX_BATCH_SIZE = 12  # 问题分类最复杂，批次最小
    results = {}
    
    for i in range(0, len(texts), MAX_BATCH_SIZE):
        batch = texts[i:i + MAX_BATCH_SIZE]
        batch_results = _analyze_problem_batch_chunk(batch)
        results.update(batch_results)
    
    return results


def _analyze_problem_batch_chunk(batch_texts):
    """
    分析一批文本的问题分类（单次LLM调用）
    
    参数:
        batch_texts: list of dict，最多12条
    返回:
        dict: 分析结果
    """
    if not batch_texts:
        return {}
    
    # 构建批量prompt
    text_entries = []
    for idx, item in enumerate(batch_texts):
        text = str(item['text'])[:300]  # 限制长度
        text_entries.append(f"{idx}. {text}")
    
    all_texts = "\n\n".join(text_entries)
    
    system_prompt = """你是一个问题分类专家。请分析客户工单的问题描述，批量判断问题类型和严重性。

请严格按照以下JSON格式输出数组，不要输出其他内容:
[
  {"id": "id1", "category": "technical/billing/performance/service", "severity": "high/medium/low", "score": 0.0, "reason": "简要原因"},
  {"id": "id2", "category": "technical/billing/performance/service", "severity": "high/medium/low", "score": 0.0, "reason": "简要原因"}
]"""
    
    user_prompt = f"""请分析以下工单问题（共{len(batch_texts)}条）：

问题描述：
{all_texts}

问题类型：
- technical: 技术问题（系统故障、兼容性问题等）
- billing: 计费问题（费用争议、账单错误等）
- performance: 性能问题（速度慢、不稳定等）
- service: 服务问题（支持响应慢、服务态度等）

严重性：
- high: 严重影响业务，可能导致流失
- medium: 一定影响，但可以解决
- low: 轻微影响或咨询类问题

请输出JSON数组格式的分析结果，每条对应输入的顺序。"""
    
    result = call_ollama(user_prompt, system_prompt)
    
    if result is None:
        return {item['id']: {'category': 'technical', 'severity': 'low', 'score': 0.3, 'reason': '调用失败'} for item in batch_texts}
    
    # 解析批量结果
    try:
        result = result.strip()
        json_start = result.find('[')
        json_end = result.rfind(']') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = result[json_start:json_end]
            parsed_list = json.loads(json_str)
            
            results = {}
            for idx, item in enumerate(batch_texts):
                if idx < len(parsed_list):
                    parsed = parsed_list[idx]
                    results[item['id']] = {
                        'category': parsed.get('category', 'technical'),
                        'severity': parsed.get('severity', 'low'),
                        'score': parsed.get('score', 0.3),
                        'reason': parsed.get('reason', '分析完成')
                    }
                else:
                    results[item['id']] = {'category': 'technical', 'severity': 'low', 'score': 0.3, 'reason': '结果缺失'}
            
            return results
        else:
            print(f"无法解析响应: {result[:200]}")
            return {item['id']: {'category': 'technical', 'severity': 'low', 'score': 0.3, 'reason': '解析失败'} for item in batch_texts}
    
    except json.JSONDecodeError as e:
        print(f"JSON解析失败: {e}")
        print(f"响应内容: {result[:500]}")
        return {item['id']: {'category': 'technical', 'severity': 'low', 'score': 0.3, 'reason': '解析失败'} for item in batch_texts}


def extract_problem_category_features(df, text_column, customer_id_column):
    """
    提取工单问题分类特征 - 批量优化版
    
    返回:
        dict: {customer_id: problem_score}
        problem_score: 0-1，表示问题严重性（0=无问题，1=严重问题）
    """
    # 自动检测文本列名
    possible_text_columns = [text_column, '会话记录', '问题描述', '内容', '文本']
    actual_text_column = None
    
    for col in possible_text_columns:
        if col in df.columns:
            actual_text_column = col
            break
    
    if actual_text_column is None:
        print(f"  ⚠️  找不到文本列，可用列: {list(df.columns)}")
        return {}
    
    if customer_id_column not in df.columns:
        print(f"  ⚠️  客户ID列不存在: {customer_id_column}")
        return {}
    
    print(f"  使用列: {actual_text_column} (文本), {customer_id_column} (客户ID)")
    print(f"  共 {len(df)} 条记录，准备批量分析...")
    
    # 收集所有需要分析的文本
    all_texts = []
    for idx, row in df.iterrows():
        text = row.get(actual_text_column, '')
        if pd.notna(text) and str(text).strip():
            all_texts.append({
                'id': f"{row[customer_id_column]}_{idx}",
                'customer_id': str(row[customer_id_column]),
                'text': str(text)
            })
    
    if not all_texts:
        print(f"  ⚠️  没有有效文本内容可分析")
        return {}
    
    print(f"  批量分析 {len(all_texts)} 条文本...")
    
    # 批量分析所有文本
    batch_results = analyze_problem_batch(all_texts)
    
    # 按客户聚合问题严重性（取最严重问题）
    customer_problems = {}
    
    for item in all_texts:
        customer_id = item['customer_id']
        result = batch_results.get(item['id'], {'severity': 'low', 'score': 0.3})
        
        # 根据严重性评分
        severity = result['severity']
        score = result['score']
        
        if severity == 'high':
            severity_score = min(score, 0.9)
        elif severity == 'medium':
            severity_score = min(score, 0.6)
        else:
            severity_score = min(score, 0.3)
        
        # 取该客户的最严重问题
        if customer_id not in customer_problems or severity_score > customer_problems[customer_id]:
            customer_problems[customer_id] = severity_score
    
    # 为所有客户设置默认值（包括无问题的客户）
    all_customers = df[customer_id_column].astype(str).unique()
    final_results = {}
    for customer_id in all_customers:
        final_results[customer_id] = customer_problems.get(customer_id, 0.0)  # 无问题为0
    
    print(f"  ✓ 批量分析完成，共 {len(final_results)} 个客户")
    
    return final_results


if __name__ == "__main__":
    run_sentiment_analysis()
