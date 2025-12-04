# 通用 RAG 检索增强引擎

轻量级 RAG 框架，支持文档嵌入、向量存储、语义检索、多源信息融合，解决"海量文档语义搜索 + 精准答案生成"的通用需求。

## ✨ 功能特性

- ✅ **文档解析**：支持 PDF、Word (.docx)、Markdown、TXT 等格式
- ✅ **智能预处理**：语义分段、去重、元数据提取
- ✅ **向量存储**：基于 ChromaDB，支持本地和云端部署
- ✅ **混合检索**：语义相似度 + 元数据过滤 + 关键词匹配 + 文档权重
- ✅ **答案生成**：融合检索结果与 Google 搜索，生成结构化回答
- ✅ **版本控制**：文档版本管理，支持增量更新和软删除
- ✅ **反馈优化**：用户反馈收集，自动调整检索权重
- ✅ **离线评估**：相关性、响应时间等指标自动计算

## 🚀 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API 密钥

创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
```

**注意**：如果只是测试，可以使用 Mock 模式（无需 API Key）

修改 `config.yaml`：
```yaml
llm:
  provider: mock  # 使用 Mock 模式，无需 API Key
```

### 3. 导入文档

```bash
python -m rag_engine.cli ingest docs/fulltext.pdf
```

### 4. 查询

```bash
# 查询
python -m rag_engine.cli query "你的问题"

# 生成答案
python -m rag_engine.cli answer "你的问题"
```

## 📖 详细文档

- [架构设计文档](docs/ARCHITECTURE.md) - 系统架构和设计原理
- [开发文档](docs/DEVELOPMENT.md) - 开发环境设置和开发指南
- [测试文档](docs/TESTING.md) - 测试框架和测试用例
- [部署文档](docs/DEPLOYMENT.md) - 部署指南（本地/云端）

## 🧪 运行测试

```bash
# 安装测试依赖（已包含在 requirements.txt）
pip install pytest pytest-cov httpx

# 运行所有测试
pytest

# 运行核心功能测试
pytest tests/test_config.py tests/test_preprocessing.py -v

# 运行测试并查看覆盖率
pytest --cov=rag_engine --cov-report=html
```

**测试状态**：
- ✅ 配置模块测试：5/5 通过
- ✅ 预处理模块测试：4/4 通过
- ✅ API接口测试：8/8 通过
- ✅ 文档加载器测试：5/5 通过

## 📁 项目结构

```
rag_engine/
├── rag_engine/          # 核心代码
│   ├── engine.py        # RAG 引擎核心逻辑
│   ├── config.py        # 配置管理
│   ├── document_loader.py  # 文档解析
│   ├── preprocessing.py    # 预处理
│   ├── vector_store.py     # 向量存储
│   ├── retrieval.py        # 检索
│   ├── answer_generator.py # 答案生成
│   ├── cli.py              # CLI 接口
│   └── api.py              # FastAPI 接口
├── tests/               # 测试代码
│   ├── test_config.py
│   ├── test_preprocessing.py
│   ├── test_document_loader.py
│   ├── test_cli.py
│   ├── test_api.py
│   └── test_engine.py
├── docs/                # 文档
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT.md
│   ├── TESTING.md
│   └── DEPLOYMENT.md
├── config.yaml          # 配置文件
├── requirements.txt     # 依赖列表
└── README.md           # 项目说明
```

## 🔧 配置说明

### 环境变量

- `DEEPSEEK_API_KEY` - DeepSeek API 密钥（必需，用于答案生成）
- `GOOGLE_API_KEY` - Google Custom Search API 密钥（可选）
- `GOOGLE_CX` - Google 搜索引擎 ID（可选）

### config.yaml 主要配置

```yaml
embedding_model: BAAI/bge-large-en-v1.5  # 嵌入模型
storage:
  backend: chroma                         # 向量存储后端
  chroma_path: ./vector_store             # 存储路径
preprocess:
  chunk_size: 600                         # chunk大小
  use_semantic_split: true                # 是否使用语义分段
retrieval:
  top_k: 5                                # 返回TopK结果
llm:
  provider: deepseek                      # LLM提供商
  model: deepseek-chat                    # 模型名称
```

详细配置说明请参考 [开发文档](docs/DEVELOPMENT.md)。

## 💡 使用示例

### CLI 使用

```bash
# 导入文档
python -m rag_engine.cli ingest "docs/document.pdf"

# 查询
python -m rag_engine.cli query "什么是authentic leadership?" --top-k 5

# 生成答案
python -m rag_engine.cli answer "什么是authentic leadership?"

# 查看向量库信息
python -m rag_engine.cli vector info

# 重置向量库
python -m rag_engine.cli vector reset
```

### HTTP API 使用

```bash
# 启动服务
uvicorn rag_engine.api:app --reload --host 0.0.0.0 --port 8000

# 访问 API 文档
# 浏览器打开: http://localhost:8000/docs
```

**Python 调用示例**：
```python
import requests

response = requests.post('http://localhost:8000/query', json={
    'question': '你的问题',
    'top_k': 5
})
print(response.json())
```

## 🔍 技术架构

- **向量存储**：ChromaDB（本地），支持 Pinecone/Weaviate 扩展
- **嵌入模型**：BAAI/bge-large-en-v1.5（英文优化）
- **检索策略**：余弦相似度 + 元数据过滤 + 关键词匹配 + 文档权重
- **LLM 集成**：DeepSeek API（兼容 OpenAI 格式），支持 Mock 模式
- **外部搜索**：Google Custom Search API（可选）

## 📊 性能指标

- **检索响应时间**：< 1秒（10万级向量）
- **检索相关性**：Top5 匹配度 ≥ 85%
- **扩展性**：切换向量库 ≤ 10 行代码修改

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📝 许可证

MIT License

