# -*- coding: utf-8 -*-
"""
====================================================
客户流失预警与线索挖掘 - 主入口
====================================================
功能（仅输出这三个结果）:
  1. 预测未来三个月流失率
  2. 挖掘增量线索
  3. 分析客户用云数量同环比波动归因

调用方式: python main.py

依赖:
  - Python 3.8+
  - pandas, numpy, sklearn
  - Ollama (本地大模型，用于特征增强)
====================================================
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
import pandas as pd
import numpy as np

# 导入各模块
from data_loader import load_config, load_all_data
from feature_engineering import extract_all_features, add_derived_features
from churn_prediction_predict import predict_churn, generate_churn_report, load_trained_model
from incremental_analysis import analyze_increase_drivers
from attribution_analysis import analyze_consumption_change

# 大模型模块
from sentiment_analysis import (
    extract_sentiment_features,
    extract_consult_intent_features,
    extract_problem_category_features
)


def print_banner():
    """打印标题"""
    print("=" * 60)
    print("  客户流失预警与线索挖掘分析系统")
    print("=" * 60)
    print()


def extract_llm_features(data):
    """
    使用大模型提取非结构化文本特征
    
    返回:
        llm_features_df: DataFrame，包含大模型提取的特征
    """
    print("\n" + "=" * 60)
    print("【大模型特征提取】分析非结构化文本")
    print("=" * 60)
    
    llm_features = {}
    
    # 1. 工单情感分析
    print("\n1. 分析工单文本情感...")
    try:
        ticket_sentiment = extract_sentiment_features(
            data['ticket'], 
            text_column='问题描述',
            customer_id_column='客户UIN'
        )
        llm_features['ticket_sentiment'] = ticket_sentiment
        print(f"   ✓ 工单情感分析完成，影响客户数: {len(ticket_sentiment)}")
    except Exception as e:
        print(f"   ⚠️  工单情感分析失败: {e}")
        llm_features['ticket_sentiment'] = {}
    
    # 2. 售后支持情感分析
    print("\n2. 分析售后支持文本情感...")
    try:
        aftersales_sentiment = extract_sentiment_features(
            data['aftersales'],
            text_column='问题描述',
            customer_id_column='客户UIN'
        )
        llm_features['aftersales_sentiment'] = aftersales_sentiment
        print(f"   ✓ 售后支持情感分析完成，影响客户数: {len(aftersales_sentiment)}")
    except Exception as e:
        print(f"   ⚠️  售后支持情感分析失败: {e}")
        llm_features['aftersales_sentiment'] = {}
    
    # 3. 售前咨询意图识别
    print("\n3. 分析售前咨询意图...")
    try:
        consult_intent = extract_consult_intent_features(
            data['presales'],
            text_column='会话记录',
            customer_id_column='客户UIN'
        )
        llm_features['consult_intent'] = consult_intent
        print(f"   ✓ 售前咨询意图识别完成，影响客户数: {len(consult_intent)}")
    except Exception as e:
        print(f"   ⚠️  售前咨询意图识别失败: {e}")
        llm_features['consult_intent'] = {}
    
    # 4. 工单问题分类
    print("\n4. 工单问题分类...")
    try:
        problem_category = extract_problem_category_features(
            data['ticket'],
            text_column='问题描述',
            customer_id_column='客户UIN'
        )
        llm_features['problem_category'] = problem_category
        print(f"   ✓ 工单问题分类完成，影响客户数: {len(problem_category)}")
    except Exception as e:
        print(f"   ⚠️  工单问题分类失败: {e}")
        llm_features['problem_category'] = {}
    
    # 合并所有大模型特征
    print("\n5. 合并大模型特征...")
    all_customers = set()
    for feature_dict in llm_features.values():
        all_customers.update(feature_dict.keys())
    
    # 创建DataFrame
    llm_df = pd.DataFrame(index=list(all_customers))
    llm_df.index.name = 'customer_id'
    
    # 添加特征列
    for feature_name, feature_dict in llm_features.items():
        llm_df[feature_name] = llm_df.index.map(lambda x: feature_dict.get(x, 0))
    
    print(f"\n✓ 大模型特征提取完成，共 {len(llm_df)} 个客户")
    print(f"提取的特征: {list(llm_df.columns)}")
    
    return llm_df


def merge_features(structured_df, llm_df):
    """
    融合结构化特征和大模型特征
    
    参数:
        structured_df: 结构化特征DataFrame
        llm_df: 大模型特征DataFrame
    
    返回:
        merged_df: 融合后的特征DataFrame
    """
    print("\n" + "=" * 60)
    print("【特征融合】结构化特征 + 大模型特征")
    print("=" * 60)
    
    # 确保customer_id类型一致
    structured_df['customer_id'] = structured_df['customer_id'].astype(str)
    llm_df.index = llm_df.index.astype(str)
    
    # 合并特征
    merged_df = structured_df.merge(
        llm_df, 
        left_on='customer_id', 
        right_index=True, 
        how='left'
    )
    
    # 填充缺失值（对于没有文本数据的客户）
    llm_columns = llm_df.columns.tolist()
    for col in llm_columns:
        if col in merged_df.columns:
            if merged_df[col].dtype == 'object':
                merged_df[col] = merged_df[col].fillna('unknown')
            else:
                merged_df[col] = merged_df[col].fillna(0)
    
    print(f"\n✓ 特征融合完成")
    print(f"  - 结构化特征: {len(structured_df.columns)} 列")
    print(f"  - 大模型特征: {len(llm_df.columns)} 列")
    print(f"  - 融合后特征: {len(merged_df.columns)} 列")
    print(f"  - 客户数量: {len(merged_df)} 个")
    
    return merged_df


def run_churn_prediction(merged_df, config):
    """
    运行流失预测（基于融合特征）
    """
    print("\n" + "=" * 60)
    print("【任务1】预测未来三个月流失率")
    print("=" * 60)
    
    try:
        # 加载模型
        model, feature_cols = load_trained_model()
        
        # 准备特征（确保所有需要的特征都存在）
        missing_cols = set(feature_cols) - set(merged_df.columns)
        if missing_cols:
            print(f"⚠️  缺少特征: {missing_cols}")
            for col in missing_cols:
                merged_df[col] = 0
        
        # 预测
        churn_proba = predict_churn(merged_df, model_path=None)
        
        # 生成报告
        report, result_df = generate_churn_report(merged_df, churn_proba, config)
        
        print("\n===== 流失预测结果汇总 =====")
        print(f"• 预计整体流失率: {report['overall_churn_rate']:.2f}%")
        print(f"• 高风险客户数: {report['high_risk_count']}")
        print(f"• 中风险客户数: {report['medium_risk_count']}")
        print(f"• 低风险客户数: {report['low_risk_count']}")
        
        # 保存结果
        output_dir = Path(__file__).parent / config['data']['output_dir']
        result_df.to_csv(output_dir / "流失预测结果.csv", index=False, encoding='utf-8-sig')
        print(f"\n详细结果已保存到: {output_dir / '流失预测结果.csv'}")
        
        return report, result_df
        
    except Exception as e:
        print(f"\n⚠️  流失预测失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def run_incremental_analysis(merged_df, data, config):
    """
    运行增量线索分析（基于融合特征）
    """
    print("\n" + "=" * 60)
    print("【任务2】挖掘增量线索")
    print("=" * 60)
    
    # 将融合特征传递给增量分析
    drivers, paths = analyze_increase_drivers(
        data=data,
        customer_features=merged_df  # 传递融合特征
    )
    
    print("\n===== 增量线索分析汇总 =====")
    print("增购驱动因素排名:")
    for i, driver in enumerate(drivers, 1):
        print(f"  {i}. {driver['factor']} (影响程度: {driver['impact_score']*100:.1f}%)")
    
    return drivers


def run_attribution_analysis(merged_df, data, config):
    """
    运行波动归因分析（基于融合特征）
    """
    print("\n" + "=" * 60)
    print("【任务3】分析客户用云数量同环比波动归因")
    print("=" * 60)
    
    # 将融合特征传递给归因分析
    result = analyze_consumption_change(
        data=data,
        customer_features=merged_df  # 传递融合特征
    )
    
    print("\n===== 归因分析汇总 =====")
    time_data = result.get('time', {})
    print(f"• 总体消耗变化: {time_data.get('total_change', 0):+.2f} 元")
    
    return result


def main():
    """主函数"""
    print_banner()
    
    config = load_config()
    print(f"配置加载成功")
    print(f"数据目录: {config['data']['input_dir']}")
    
    # 缓存文件路径
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / "llm_features.xlsx"
    
    # 步骤1: 加载数据
    print("\n【步骤1】加载数据...")
    data = load_all_data()
    
    # 检查缓存文件是否存在
    use_cache = False
    llm_df = None
    if cache_file.exists():
        print(f"\n【发现缓存文件】{cache_file}")
        print("  加载缓存的大模型特征数据，跳过大模型处理...")
        try:
            # 安全加载缓存
            llm_df = pd.read_excel(cache_file, index_col=0)
            print(f"  ✓ 成功加载缓存，{len(llm_df)} 条记录")
            use_cache = True
        except Exception as e:
            print(f"  ⚠️  缓存加载失败: {e}")
            print("  删除损坏的缓存文件...")
            try:
                os.remove(cache_file)
                print("  缓存文件已删除")
            except:
                pass
            print("  将重新提取特征...")
    
    # 如果没有缓存，则重新提取特征
    if not use_cache:
        # 步骤2: 提取结构化特征
        print("\n【步骤2】提取结构化特征...")
        structured_df = extract_all_features()
        structured_df = add_derived_features(structured_df)
        
        # 步骤3: 大模型特征提取（关键步骤）
        print("\n【步骤3】大模型提取非结构化文本特征...")
        try:
            llm_df = extract_llm_features(data)
            
            # 保存大模型特征缓存文件
            print(f"\n【保存缓存】{cache_file}")
            llm_df.to_excel(cache_file)
            print("  ✓ 大模型特征缓存已保存，下次运行将直接加载")
            
        except Exception as e:
            print(f"\n⚠️  大模型特征提取失败: {e}")
            print("跳过特征融合，仅使用结构化特征...")
            import traceback
            traceback.print_exc()
            llm_df = None
    
    # 步骤4: 特征融合
    if llm_df is not None:
        print("\n【步骤4】融合结构化特征与大模型特征...")
        merged_df = merge_features(structured_df, llm_df)
    else:
        merged_df = structured_df
    
    # 步骤5: 运行三大核心分析（基于融合特征）
    churn_report, churn_df = run_churn_prediction(merged_df, config)
    incremental_drivers = run_incremental_analysis(merged_df, data, config)
    attribution_result = run_attribution_analysis(merged_df, data, config)
    
    print("\n" + "=" * 60)
    print("所有分析任务完成!")
    print("=" * 60)
    
    print("\n最终输出文件:")
    print("  • 流失预测结果.csv - 融合大模型特征的流失预测")
    print("  • 增量驱动因素分析.csv - 融合咨询意图的增购分析")
    print("  • 归因_产品维度.csv + 归因_地域维度.csv - 融合工单分类的归因")


if __name__ == "__main__":
    main()
