# 通用 RAG 检索增强引擎

轻量级 RAG 框架，支持文档嵌入、向量存储、语义检索、多源信息融合，解决"海量文档语义搜索 + 精准答案生成"的通用需求。

## 功能特性

- ✅ **文档解析**：支持 PDF、Word (.docx)、Markdown、TXT 等格式
- ✅ **智能预处理**：语义分段、去重、元数据提取
- ✅ **向量存储**：基于 ChromaDB，支持本地和云端部署
- ✅ **混合检索**：语义相似度 + 元数据过滤 + 关键词匹配 + 文档权重
- ✅ **答案生成**：融合检索结果与 Google 搜索，生成结构化回答
- ✅ **版本控制**：文档版本管理，支持增量更新和软删除
- ✅ **反馈优化**：用户反馈收集，自动调整检索权重
- ✅ **离线评估**：相关性、响应时间等指标自动计算

## 快速开始

### 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 配置

#### 方式1：使用环境变量（推荐）

创建 `.env` 文件：

```env
# DeepSeek API Key（必需，用于答案生成）
DEEPSEEK_API_KEY=your_deepseek_api_key

# Google Custom Search（可选，用于外部搜索补充）
GOOGLE_API_KEY=your_google_api_key
GOOGLE_CX=your_google_cx
```

#### 方式2：使用 config.yaml

编辑 `config.yaml`：

```yaml
embedding_model: BAAI/bge-large-zh-v1.5  # 中文嵌入模型
storage:
  backend: chroma
  chroma_path: ./vector_store
llm:
  provider: deepseek  # "deepseek" 或 "mock"
  api_key: ""  # 优先从环境变量 DEEPSEEK_API_KEY 读取
  model: deepseek-chat  # deepseek-chat 或 deepseek-coder
answer:
  enable_google_search: true  # 是否启用 Google 搜索
  num_google_results: 3
```

**注意**：环境变量优先级高于 `config.yaml`。

## 基本使用

### 1. 导入文档

```bash
# 导入单个文档
python -m rag_engine.cli ingest "docs/example.pdf"

# 导入多个文档
python -m rag_engine.cli ingest "docs/doc1.pdf" "docs/doc2.docx"
```

### 2. 查询检索

```bash
# 基本查询
python -m rag_engine.cli query "你的问题" --top-k 5

# 带元数据过滤
python -m rag_engine.cli query "你的问题" \
  --metadata-filter '{"extension":".pdf","status":"active"}'

# 指定版本查询
python -m rag_engine.cli query "你的问题" --version 1
```

### 3. 生成答案

```bash
# 生成答案（优先使用知识库，无结果时使用 Google 搜索）
python -m rag_engine.cli answer "你的问题" --top-k 5

# 不保存答案文件
python -m rag_engine.cli answer "你的问题" --no-save
```

**答案输出包含检索质量评估**：
- 检索结果数量
- 平均相似度、最高/最低相似度
- Top1相似度（最相关结果）
- 响应时间

这些信息会显示在：
- CLI输出的JSON中（`retrieval_metrics`字段）
- 保存的答案文件中（Markdown/JSON格式）

### 4. 向量库管理

```bash
# 查看向量库信息
python -m rag_engine.cli vector info

# 重置向量库（删除所有数据）
python -m rag_engine.cli vector reset

# 删除文档（软删除）
python -m rag_engine.cli vector delete --document-ids "doc_id1" "doc_id2" --soft-delete

# 硬删除文档
python -m rag_engine.cli vector delete --document-ids "doc_id1" --hard-delete
```

## 高级功能

### 版本控制

```bash
# 查看文档版本列表
python -m rag_engine.cli version list --document-id "doc_id"

# 获取指定版本信息
python -m rag_engine.cli version get --document-id "doc_id" --version 1
```

### 用户反馈

```bash
# 添加反馈（like/dislike/rating/click）
python -m rag_engine.cli feedback add \
  --chunk-id "chunk_id" \
  --document-id "doc_id" \
  --type like \
  --user-id "user123"

# 查看反馈摘要
python -m rag_engine.cli feedback summary --document-id "doc_id"
```

### 离线评估

```bash
python -m rag_engine.cli evaluate \
  --test-file test_cases.json \
  --output-dir ./evaluation_reports
```

测试用例格式（`test_cases.json`）：

```json
[
  {
    "query": "什么是需求结构化",
    "expected_document_ids": ["doc_id1"],
    "expected_keywords": ["结构化", "需求"]
  },
  {
    "query": "如何进行文档预处理",
    "expected_document_ids": ["doc_id2"],
    "expected_keywords": ["预处理", "文档"]
  }
]
```

## HTTP API

### 什么是 HTTP API？

**HTTP API** = 通过网络调用程序的服务接口

- **类比**：就像餐厅的"点餐窗口"，你可以通过网络"点餐"（调用功能）
- **用途**：网页应用、移动App、系统集成、远程访问
- **优点**：跨平台、远程访问、易于集成

### 启动服务

```bash
uvicorn rag_engine.api:app --reload --host 0.0.0.0 --port 8000
```

### 访问 API 文档

浏览器打开：`http://localhost:8000/docs`

会自动显示交互式API文档（Swagger UI），可以直接测试所有接口。

### 主要接口

- `POST /ingest` - 导入文档
- `POST /query` - 执行检索
- `POST /answer` - 生成答案
- `GET /vector/info` - 向量库信息
- `POST /vector/reset` - 重置向量库
- `POST /feedback` - 添加用户反馈
- `GET /version/{document_id}` - 获取文档版本

### 调用示例

**Python 调用**：
```python
import requests

# 查询
response = requests.post('http://localhost:8000/query', json={
    'question': '什么是需求结构化？',
    'top_k': 5
})
print(response.json())
```

**JavaScript 调用（网页）**：
```javascript
fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    question: '什么是需求结构化？',
    top_k: 5
  })
})
.then(res => res.json())
.then(data => console.log(data));
```

## CLI vs HTTP API

### CLI（命令行界面）

**什么是 CLI？**
- Command Line Interface（命令行界面）
- 在终端/命令行里输入文字命令
- **类比**：就像电视遥控器，你按按钮，电视执行操作

**使用场景**：
- ✅ 自己使用（本地操作）
- ✅ 批量处理（写脚本自动化）
- ✅ 调试和测试

**使用示例**：
```bash
# 导入文档
python -m rag_engine.cli ingest "docs/example.pdf"

# 查询
python -m rag_engine.cli query "你的问题" --top-k 5
```

### HTTP API（网络接口）

**使用场景**：
- ✅ 网页应用（前端调用后端）
- ✅ 移动App（手机App调用服务器）
- ✅ 系统集成（系统A调用系统B）
- ✅ 远程访问（从其他电脑访问）

**详细说明**：查看 `CLI和HTTP_API详解.md`

## 目录结构

```
.
├── rag_engine/             # 核心引擎代码
│   ├── __init__.py
│   ├── __main__.py         # CLI 入口
│   ├── answer_generator.py # 答案生成模块
│   ├── api.py              # FastAPI HTTP API
│   ├── cli.py              # 命令行接口
│   ├── config.py           # 配置加载
│   ├── document_loader.py  # 文档解析
│   ├── embeddings.py       # 嵌入模型
│   ├── engine.py           # RAG 引擎核心逻辑
│   ├── evaluation.py       # 离线评估
│   ├── feedback.py         # 用户反馈管理
│   ├── google_search.py    # Google 搜索客户端
│   ├── llm_provider.py     # LLM 提供商抽象
│   ├── preprocessing.py    # 文档预处理
│   ├── retrieval.py        # 混合检索逻辑
│   ├── types.py            # 数据类型定义
│   ├── vector_store.py     # 向量存储抽象与 Chroma 实现
│   └── version_control.py  # 文档版本控制
├── docs/                   # 示例文档
├── config.yaml             # 默认配置文件
├── requirements.txt        # Python 依赖
├── README.md               # 项目说明
├── 开发计划.md             # 开发计划
└── 需求说明.md             # 需求说明
```

## 配置说明

### 环境变量

- `DEEPSEEK_API_KEY` - DeepSeek API 密钥（必需，用于答案生成）
- `GOOGLE_API_KEY` - Google Custom Search API 密钥（可选）
- `GOOGLE_CX` - Google 搜索引擎 ID（可选）
- `RAG_EMBEDDING_MODEL` - 嵌入模型（覆盖 config.yaml）
- `RAG_STORAGE_BACKEND` - 向量库后端（覆盖 config.yaml）
- `RAG_LLM_PROVIDER` - LLM 提供商（覆盖 config.yaml）
- `RAG_LLM_MODEL` - LLM 模型（覆盖 config.yaml）

### config.yaml 主要配置

```yaml
# 嵌入模型
embedding_model: BAAI/bge-large-zh-v1.5

# 存储配置
storage:
  backend: chroma
  chroma_path: ./vector_store

# 预处理配置
preprocess:
  chunk_size: 400        # 分块大小
  chunk_overlap: 50      # 重叠大小
  remove_patterns:       # 正则表达式，用于过滤页眉页脚等
    - "^第?\\s?\\d+\\s?页$"
    - "^Page\\s+\\d+$"

# 检索配置
retrieval:
  top_k: 5               # 默认返回TopK
  report_output_dir: ./retrieval_reports

# LLM 配置
llm:
  provider: deepseek     # "deepseek" 或 "mock"
  model: deepseek-chat   # deepseek-chat 或 deepseek-coder
  temperature: 0.7
  max_tokens: 2000

# 答案生成配置
answer:
  enable_google_search: true
  num_google_results: 3
  output_dir: ./answers
  output_format: markdown  # "markdown" 或 "json"
```

## 技术架构

- **向量存储**：ChromaDB（本地），支持 Pinecone/Weaviate 扩展（抽象层设计，切换≤10行代码）
- **嵌入模型**：BAAI/bge-large-zh-v1.5（中文优化），支持其他 sentence-transformers 模型
- **检索策略**：余弦相似度 + 元数据过滤 + 关键词匹配 + 文档权重 + 反馈调整
- **LLM 集成**：DeepSeek API（兼容 OpenAI 格式），支持 Mock 模式用于测试
- **外部搜索**：Google Custom Search API（可选，用于补充实时信息）

## 性能指标

- **检索响应时间**：< 1秒（10万级向量）
- **检索相关性**：Top5 匹配度 ≥ 85%（人工评估）
- **扩展性**：切换向量库 ≤ 10 行代码修改
- **版本控制**：支持文档增量更新，无需重建整个向量库

## 核心特性说明

### 混合检索策略

1. **语义相似度检索**：基于向量余弦相似度，找到语义相关的文档片段
2. **元数据过滤**：支持按文档类型、版本、状态等过滤
3. **关键词匹配**：支持 must_include 和 must_not_include 关键词过滤
4. **文档权重**：根据用户反馈自动调整文档权重，提升相关结果排序
5. **版本过滤**：支持查询指定版本或最新版本的文档

### 答案生成流程

1. **优先使用知识库**：首先从向量库检索相关文档片段
2. **外部搜索补充**：如果知识库无结果，使用 Google 搜索补充信息
3. **多源融合**：将检索结果和外部搜索结果合并，生成结构化回答
4. **引用来源**：答案中包含每条信息的引用来源和置信度

### 版本控制机制

- **自动版本管理**：文档更新时自动创建新版本
- **软删除支持**：删除文档时保留历史版本，支持恢复
- **版本查询**：检索时可指定版本号，或查询最新版本

### 反馈优化机制

- **反馈类型**：支持 like、dislike、rating、click 等反馈类型
- **权重调整**：根据反馈自动调整文档权重，影响检索排序
- **反馈统计**：提供反馈摘要，便于分析文档质量


## 许可证

MIT License
