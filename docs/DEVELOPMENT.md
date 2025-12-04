# 开发文档

## 1. 开发环境设置

### 1.1 系统要求

- Python 3.8+
- pip 或 conda
- Git（可选）

### 1.2 安装步骤

#### 步骤1：克隆项目（如果使用Git）

```bash
git clone <repository-url>
cd rag_engine
```

#### 步骤2：创建虚拟环境

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python -m venv .venv
source .venv/bin/activate
```

#### 步骤3：安装依赖

```bash
pip install -r requirements.txt
```

#### 步骤4：配置环境变量

创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
GOOGLE_API_KEY=your_google_api_key
GOOGLE_CX=your_google_cx
```

#### 步骤5：验证安装

```bash
python -m rag_engine.cli --help
```

---

## 2. 项目结构

```
rag_engine/
├── rag_engine/              # 核心代码
│   ├── __init__.py
│   ├── engine.py           # 核心引擎
│   ├── config.py           # 配置管理
│   ├── document_loader.py  # 文档解析
│   ├── preprocessing.py    # 预处理
│   ├── embeddings.py       # 嵌入模型
│   ├── vector_store.py     # 向量存储
│   ├── retrieval.py        # 检索
│   ├── answer_generator.py # 答案生成
│   ├── llm_provider.py     # LLM提供商
│   ├── version_control.py  # 版本控制
│   ├── feedback.py         # 反馈管理
│   ├── evaluation.py       # 评估
│   ├── google_search.py    # Google搜索
│   ├── types.py            # 类型定义
│   ├── cli.py              # CLI接口
│   └── api.py              # FastAPI接口
├── tests/                   # 测试代码
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_document_loader.py
│   ├── test_preprocessing.py
│   ├── test_cli.py
│   ├── test_api.py
│   └── test_engine.py
├── docs/                    # 文档
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT.md
│   ├── TESTING.md
│   └── DEPLOYMENT.md
├── config.yaml             # 配置文件
├── requirements.txt        # 依赖列表
├── pyproject.toml         # 项目配置
├── README.md              # 项目说明
└── .env                   # 环境变量（需创建）
```

---

## 3. 代码规范

### 3.1 代码风格

- 使用 **Black** 格式化代码
- 使用 **flake8** 检查代码风格
- 遵循 **PEP 8** 规范

### 3.2 类型注解

所有函数都应该有类型注解：

```python
def process_document(path: Path) -> ParsedDocument:
    """处理文档并返回解析结果"""
    ...
```

### 3.3 文档字符串

所有类和方法都应该有文档字符串：

```python
class DocumentParser:
    """
    文档解析器，支持多种文档格式。
    
    Attributes:
        _loaders: 文档加载器字典
    """
    
    def parse(self, path: Path) -> ParsedDocument:
        """
        解析文档。
        
        Args:
            path: 文档路径
            
        Returns:
            ParsedDocument: 解析后的文档对象
            
        Raises:
            FileNotFoundError: 文件不存在
            UnsupportedDocumentError: 不支持的文件格式
        """
        ...
```

### 3.4 错误处理

使用适当的异常类型：

```python
from .document_loader import UnsupportedDocumentError

if not path.exists():
    raise FileNotFoundError(f"文件不存在: {path}")

if suffix not in self._loaders:
    raise UnsupportedDocumentError(f"不支持的文件格式: {suffix}")
```

---

## 4. 核心模块开发指南

### 4.1 添加新的文档格式

#### 步骤1：添加加载器

在 `document_loader.py` 中添加：

```python
from langchain_community.document_loaders import YourLoader

def __init__(self):
    self._loaders = {
        ...
        ".your_format": lambda path: YourLoader(str(path)).load(),
    }
```

#### 步骤2：添加依赖

在 `requirements.txt` 中添加对应的依赖包。

#### 步骤3：添加测试

在 `tests/test_document_loader.py` 中添加测试用例。

### 4.2 添加新的向量存储后端

#### 步骤1：实现接口

创建新文件，实现 `BaseVectorStore`：

```python
from .vector_store import BaseVectorStore

class YourVectorStore(BaseVectorStore):
    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        ...
    
    def similarity_search(self, ...) -> List[RetrievalResult]:
        ...
```

#### 步骤2：注册实现

在 `vector_store.py` 的 `build_vector_store` 函数中注册：

```python
def build_vector_store(...) -> BaseVectorStore:
    if backend == "your_backend":
        return YourVectorStore(...)
```

### 4.3 添加新的 LLM 提供商

#### 步骤1：实现接口

在 `llm_provider.py` 中实现 `BaseLLMProvider`：

```python
class YourLLMProvider(BaseLLMProvider):
    def generate(self, prompt: str, **kwargs) -> str:
        ...
```

#### 步骤2：注册实现

在 `build_llm_provider` 函数中注册：

```python
def build_llm_provider(...) -> BaseLLMProvider:
    if provider_type == "your_provider":
        return YourLLMProvider(...)
```

---

## 5. 调试技巧

### 5.1 日志设置

使用 Python 的 logging 模块：

```python
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# 在代码中使用
logger.debug("调试信息")
logger.info("一般信息")
logger.warning("警告信息")
logger.error("错误信息")
```

### 5.2 断点调试

使用 `pdb` 或 IDE 的断点功能：

```python
import pdb; pdb.set_trace()  # 设置断点
```

### 5.3 测试单个模块

```bash
# 运行单个测试文件
pytest tests/test_config.py -v

# 运行单个测试用例
pytest tests/test_config.py::test_preprocess_config_defaults -v
```

---

## 6. 常见问题

### 6.1 依赖冲突

如果遇到依赖冲突：

```bash
# 查看已安装的包
pip list

# 卸载冲突的包
pip uninstall package_name

# 重新安装
pip install -r requirements.txt
```

### 6.2 向量模型下载慢

嵌入模型会自动从 HuggingFace 下载，如果下载慢：

1. 使用镜像源
2. 手动下载模型到本地
3. 使用 `cache_dir` 参数指定缓存目录

### 6.3 内存不足

如果遇到内存不足：

1. 减少 `chunk_size`
2. 禁用语义分段（`use_semantic_split: false`）
3. 使用更小的嵌入模型

---

## 7. 贡献指南

### 7.1 提交代码

1. Fork 项目
2. 创建功能分支
3. 提交更改
4. 推送到分支
5. 创建 Pull Request

### 7.2 代码审查

- 确保所有测试通过
- 确保代码符合规范
- 添加必要的文档

### 7.3 问题报告

报告问题时请提供：
- 问题描述
- 重现步骤
- 环境信息
- 错误日志

