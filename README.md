# 客户流失预警与线索挖掘系统

## 项目简介

本项目是一个基于机器学习和自然语言处理的客户分析系统，主要功能包括：

1. **预测未来三个月流失率** - 使用RandomForest模型预测客户流失概率
2. **挖掘增量线索** - 分析客户增购驱动因素
3. **分析客户用云数量同环比波动归因** - 结合大模型进行深度归因分析

## 系统架构

```mermaid
flowchart TB
    subgraph DATA_SOURCES["📥 数据源"]
        direction LR
        DS1["费用账单.csv<br/>结构化数据"]
        DS2["消耗账单.csv<br/>结构化数据"]
        DS3["售前咨询.csv<br/>非结构化文本"]
        DS4["售后支持.csv<br/>非结构化文本"]
        DS5["工单列表.csv<br/>非结构化文本"]
    end

    subgraph DATA_LAYER["📦 数据加载层"]
        DL1["data_loader.py<br/>load_all_data()"]
        DL2["config.yml<br/>配置参数"]
    end

    subgraph FEATURE_LAYER["🔧 特征工程层"]
        direction TB
        
        subgraph STRUCTURED["📊 结构化特征提取"]
            FL1["feature_engineering.py"]
            FL2["充值特征<br/>总金额/频次/趋势<br/>距上次充值天数"]
            FL3["消耗特征<br/>总消耗/产品数<br/>消耗趋势"]
            FL4["时间特征<br/>近期1/3/6月统计<br/>活跃度评分"]
        end
        
        subgraph LLM["🧠 大模型文本分析"]
            LLM1["sentiment_analysis.py"]
            LLM2["Ollama/qwen2.5:14b<br/>本地大模型"]
            
            subgraph LLM_FEATURES["非结构化特征"]
                LF1["情感分析<br/>positive/negative<br/>sentiment_score"]
                LF2["意图识别<br/>购买/咨询/投诉<br/>intent_type"]
                LF3["问题分类<br/>技术/账单/产品<br/>problem_category"]
            end
        end
        
        FL_MERGE["特征融合<br/>结构化(36维) + 非结构化(12维) = 48维"]
        CACHE["cache/llm_features.xlsx<br/>缓存大模型特征"]
    end

    subgraph ANALYSIS_LAYER["📊 三大核心分析"]
        direction TB
        
        subgraph TASK1["任务1: 流失预测"]
            A1["churn_prediction_predict.py"]
            A1_ML["RandomForest模型<br/>预测流失概率"]
            A1_OUT["流失率计算<br/>Σ概率/总人数×100%"]
        end
        
        subgraph TASK2["任务2: 增量线索挖掘"]
            A2["incremental_analysis.py"]
            A2_RULE["规则引擎<br/>消耗增长模式识别"]
            A2_INTENT["意向分析<br/>购买意向+咨询深度"]
        end
        
        subgraph TASK3["任务3: 波动归因分析"]
            A3["attribution_analysis.py"]
            A3_STAT["统计分析<br/>环比/同比/贡献度"]
            A3_LLM["大模型归因<br/>分析下降原因+建议"]
        end
    end

    subgraph OUTPUT_LAYER["📤 最终输出"]
        direction TB
        
        subgraph OUT1["输出1: 流失预测"]
            O1_1["流失预测结果.csv<br/>每人流失概率/风险等级"]
            O1_2["流失率预测汇总.csv<br/>整体流失率/分层统计"]
        end
        
        subgraph OUT2["输出2: 增量线索"]
            O2["增量驱动因素分析.csv<br/>因素/影响分数/建议"]
        end
        
        subgraph OUT3["输出3: 波动归因"]
            O3_1["归因_产品维度.csv"]
            O3_2["归因_地域维度.csv"]
            O3_3["归因_综合分析.csv<br/>大模型深度归因"]
        end
        
        DASH["dashboard.html<br/>可视化仪表板"]
    end

    DS1 --> DL1
    DS2 --> DL1
    DS3 --> DL1
    DS4 --> DL1
    DS5 --> DL1
    
    DL2 -.->|"配置"| DL1
    
    DL1 --> FL1
    DL1 --> LLM1
    
    FL1 --> FL2
    FL1 --> FL3
    FL1 --> FL4
    
    LLM2 -->|"API调用"| LLM1
    LLM1 --> LF1
    LLM1 --> LF2
    LLM1 --> LF3
    
    FL2 --> FL_MERGE
    FL3 --> FL_MERGE
    FL4 --> FL_MERGE
    LF1 --> FL_MERGE
    LF2 --> FL_MERGE
    LF3 --> FL_MERGE
    
    FL_MERGE --> CACHE
    CACHE --> A1
    CACHE --> A2
    CACHE --> A3
    
    A1 --> A1_ML
    A1_ML --> A1_OUT
    A1_OUT --> O1_1
    A1_OUT --> O1_2
    
    A2 --> A2_RULE
    A2 --> A2_INTENT
    A2_RULE --> O2
    A2_INTENT --> O2
    
    A3 --> A3_STAT
    A3 --> A3_LLM
    A3_STAT --> O3_1
    A3_STAT --> O3_2
    A3_LLM --> O3_3
    
    O1_1 --> DASH
    O1_2 --> DASH
    O2 --> DASH
    O3_1 --> DASH
    O3_2 --> DASH
    O3_3 --> DASH

    classDef source fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000000
    classDef process fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000000
    classDef output fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000000
    classDef config fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000000
    classDef llm fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,color:#000000
    classDef merge fill:#e1f5fe,stroke:#0288d1,stroke-width:3px,color:#000000
    classDef task fill:#fce4ec,stroke:#c2185b,stroke-width:2px,color:#000000
    
    class DS1,DS2,DS3,DS4,DS5 source
    class DL1,FL1,A1,A2,A3 process
    class FL_MERGE,CACHE merge
    class LLM1,LLM2,LF1,LF2,LF3,A3_LLM llm
    class O1_1,O1_2,O2,O3_1,O3_2,O3_3,DASH output
    class DL2 config
    class A1_ML,A1_OUT,A2_RULE,A2_INTENT,A3_STAT task
```

## 环境要求

- Python 3.8+
- 依赖包：pandas, numpy, scikit-learn, pyyaml, requests, openpyxl
- Ollama（本地大模型服务，可选）

## 安装步骤

### 1. 创建虚拟环境

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. 安装依赖

```bash
pip install pandas numpy scikit-learn pyyaml requests openpyxl
```

### 3. 配置Ollama大模型（可选）

如果需要使用大模型文本分析功能：

1. 下载并安装 [Ollama](https://ollama.com/)
2. 拉取模型：
   ```bash
   ollama pull qwen2.5:14b
   ```
3. 确保Ollama服务运行在 `http://localhost:11434`

## 数据准备

将以下CSV文件放入 `input/` 目录：

| 文件名 | 说明 | 数据类型 |
|--------|------|----------|
| 费用账单_模拟.csv | 客户充值记录 | 结构化 |
| 消耗账单_模拟.csv | 产品消耗记录 | 结构化 |
| 售前咨询_模拟.csv | 售前咨询内容 | 非结构化文本 |
| 售后支持_模拟.csv | 售后支持记录 | 非结构化文本 |
| 工单列表_模拟.csv | 工单问题描述 | 非结构化文本 |

## 运行分析

### 方式一：运行完整分析（推荐）

```bash
python main.py
```

这将依次执行：
1. 流失预测分析
2. 增量线索挖掘
3. 波动归因分析

### 方式二：单独运行各模块

```bash
# 仅运行流失预测
python churn_prediction_predict.py

# 仅运行增量分析
python incremental_analysis.py

# 仅运行归因分析
python attribution_analysis.py
```

## 查看可视化结果

### ⚠️ 重要提示：必须通过HTTP服务器访问

**直接双击打开 `dashboard.html` 无法加载CSV数据！**

#### 方法一：使用VS Code Live Server（推荐）

1. 在VS Code中安装 **"Live Server"** 插件
2. 右键点击 `dashboard.html` → **"Open with Live Server"**
3. 浏览器会自动打开 `http://127.0.0.1:5500/dashboard.html`

#### 方法二：使用Python HTTP服务器

```bash
# 在项目根目录执行
python -m http.server 8080

# 然后在浏览器访问
# http://localhost:8080/dashboard.html
```

#### 方法三：使用Node.js http-server

```bash
# 安装http-server
npm install -g http-server

# 在项目根目录执行
http-server -p 8080

# 访问 http://localhost:8080/dashboard.html
```

**正确的访问地址格式：**
- `http://127.0.0.1:5500/dashboard.html` （VS Code Live Server默认端口）
- `http://localhost:8080/dashboard.html` （Python HTTP服务器）

## 输出文件说明

运行后会生成以下文件在 `output/` 目录：

### 流失预测
- `流失预测结果.csv` - 每个客户的流失概率和风险等级
- `流失率预测汇总.csv` - 整体流失率统计

### 增量线索
- `增量驱动因素分析.csv` - 增购驱动因素及影响分数

### 波动归因
- `归因_时间维度.csv` - 月度消耗趋势
- `归因_产品维度.csv` - 各产品消耗变化
- `归因_地域维度.csv` - 各地域消耗变化
- `归因_综合分析.csv` - 大模型深度归因分析

## 项目结构

```
.
├── input/                      # 输入数据目录
│   ├── 费用账单_模拟.csv      # 客户充值记录（结构化）
│   ├── 消耗账单_模拟.csv      # 产品消耗记录（结构化）
│   ├── 售前咨询_模拟.csv      # 售前咨询内容（非结构化文本）
│   ├── 售后支持_模拟.csv      # 售后支持记录（非结构化文本）
│   └── 工单列表_模拟.csv      # 工单问题描述（非结构化文本）
│
├── output/                     # 输出结果目录
│   ├── 流失预测结果.csv      # 每人流失概率/风险等级
│   ├── 增量驱动因素分析.csv      # 增量因素/影响分数/建议
│   ├── 归因_基础分析.csv      # 因素归因基础分析
│   ├── 归因_时间维度.csv      # 月度消耗趋势
│   ├── 归因_产品维度.csv      # 各产品消耗变化
│   ├── 归因_地域维度.csv      # 各地域消耗变化
│   └── 归因_综合分析.csv      # 大模型深度归因
│
├── models/                     # 模型目录
│   └── churn_model.pkl         # 流失预测模型
│
├── .gitignore                  # Git忽略文件
├── data_loader.py              # 数据加载模块：加载5张CSV表
├── feature_engineering.py      # 特征工程模块：提取结构化特征
├── sentiment_analysis.py       # 大模型文本分析：情感/意图/问题分类
├── churn_prediction_predict.py # 流失预测模块：RandomForest模型预测
├── churn_prediction_train.py   # 模型训练模块：训练流失预测模型
├── incremental_analysis.py     # 增量分析模块：挖掘增购驱动因素
├── attribution_analysis.py     # 归因分析模块：同环比波动归因+大模型分析
├── customer_churn_analysis.py  # 客户流失分析模块
├── generate_simulation_data.py # 模拟数据生成模块
├── health_score.py             # 客户健康评分模块
├── main.py                     # 主入口模块：依次执行三大分析
├── dashboard.html              # 可视化仪表板：Chart.js交互式图表
├── config.yml                  # 配置文件：数据路径/阈值/大模型配置
├── requirements.txt            # 依赖包列表
├── 架构图.png                   # 系统架构图
└── README.md                   # 项目说明文档
```

## 配置说明

修改 `config.yml` 可调整以下参数：

```yaml
# 数据路径
data:
  input_dir: input
  output_dir: output

# 流失预测阈值
churn:
  high_risk_threshold: 0.7      # 高风险阈值
  medium_risk_threshold: 0.3    # 中风险阈值

# 大模型配置
llm:
  base_url: http://localhost:11434/api/chat
  model: qwen2.5:14b
  temperature: 0.3
```

## 核心算法说明

### 1. 流失率计算

```
流失率 = (Σ 每人流失概率) / 总人数 × 100%

例如：100个客户，每人流失概率0.3
预计流失人数 = 100 × 0.3 = 30人
流失率 = 30 / 100 × 100% = 30%
```

### 2. 特征融合

- **结构化特征（36维）**：充值、消耗、时间、行为特征
- **非结构化特征（12维）**：情感、意图、问题分类
- **融合特征（48维）**：用于模型训练和预测

### 3. 大模型归因

归因分析不仅使用统计方法，还通过Ollama大模型：
1. 提取下降产品/地域相关的工单/咨询文本
2. 发送Prompt给大模型分析原因
3. 返回JSON格式：主要原因、原因类别、置信度、建议措施

## 注意事项

1. **首次运行**需要先训练模型：
   ```bash
   python churn_prediction_train.py
   ```

2. **大模型功能可选**：如果不配置Ollama，系统仍可使用结构化特征运行，但文本分析功能会跳过

3. **缓存机制**：大模型特征会缓存到 `cache/llm_features.xlsx`，避免重复调用

4. **浏览器访问**：必须通过 `http://localhost` 或 `http://127.0.0.1` 访问dashboard.html，不能直接打开文件

