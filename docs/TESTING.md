# 测试文档

## 1. 测试框架

本项目使用 **pytest** 作为测试框架。

### 1.1 安装测试依赖

```bash
pip install pytest pytest-cov httpx
```

### 1.2 运行测试

```bash
# 运行所有测试
pytest

# 运行特定测试文件
pytest tests/test_config.py

# 运行特定测试用例
pytest tests/test_config.py::test_preprocess_config_defaults

# 显示详细输出
pytest -v

# 显示覆盖率
pytest --cov=rag_engine --cov-report=html
```

---

## 2. 测试结构

```
tests/
├── __init__.py
├── conftest.py              # pytest 配置和 fixtures
├── test_config.py           # 配置模块测试
├── test_document_loader.py  # 文档加载器测试
├── test_preprocessing.py    # 预处理模块测试
├── test_cli.py              # CLI 命令测试
├── test_api.py              # API 接口测试
└── test_engine.py           # 核心引擎测试
```

---

## 3. 测试分类

### 3.1 单元测试

测试各个模块的独立功能：

- `test_config.py`：配置加载和验证
- `test_document_loader.py`：文档解析
- `test_preprocessing.py`：文本预处理

### 3.2 集成测试

测试模块之间的交互：

- `test_engine.py`：完整流程测试
- `test_cli.py`：CLI 命令执行
- `test_api.py`：API 接口调用

---

## 4. 测试用例示例

### 4.1 配置测试

```python
def test_preprocess_config_defaults():
    """测试 PreprocessConfig 默认值"""
    config = PreprocessConfig()
    assert config.chunk_size == 600
    assert config.use_semantic_split is True
```

### 4.2 文档加载测试

```python
def test_load_txt_file(sample_txt_path: Path):
    """测试加载TXT文件"""
    parser = DocumentParser()
    doc = parser.parse(sample_txt_path)
    
    assert doc.document_id is not None
    assert len(doc.content) > 0
```

### 4.3 API 测试

```python
def test_query_success(client: TestClient, mock_engine):
    """测试成功查询"""
    mock_engine.query.return_value = {
        "results": [...],
        "report": {...},
    }
    
    response = client.post("/query", json={"question": "test"})
    assert response.status_code == 200
```

---

## 5. Fixtures

### 5.1 常用 Fixtures

定义在 `conftest.py` 中：

- `temp_dir`：临时目录
- `test_config`：测试配置
- `sample_text`：示例文本
- `sample_txt_path`：示例TXT文件
- `sample_markdown_path`：示例Markdown文件

### 5.2 使用 Fixtures

```python
def test_something(temp_dir: Path, test_config):
    """测试用例可以使用 fixtures"""
    # temp_dir 会自动创建和清理
    # test_config 是预配置的测试配置
    ...
```

---

## 6. Mock 使用

### 6.1 Mock 外部依赖

```python
@patch("rag_engine.cli.RAGEngine")
def test_something(mock_engine_class):
    """使用 Mock 替换外部依赖"""
    mock_engine = MagicMock()
    mock_engine_class.return_value = mock_engine
    ...
```

### 6.2 Mock API 调用

```python
@patch("rag_engine.google_search.GoogleSearchClient.search")
def test_google_search(mock_search):
    """Mock Google 搜索 API"""
    mock_search.return_value = [...]
    ...
```

---

## 7. 测试覆盖率

### 7.1 生成覆盖率报告

```bash
# 生成 HTML 报告
pytest --cov=rag_engine --cov-report=html

# 报告会生成在 htmlcov/ 目录
```

### 7.2 覆盖率目标

- 核心模块：≥ 80%
- 工具模块：≥ 70%
- 整体覆盖率：≥ 75%

---

## 8. 持续集成

### 8.1 GitHub Actions 配置示例

创建 `.github/workflows/test.yml`：

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      - run: pip install -r requirements.txt
      - run: pytest --cov=rag_engine
```

---

## 9. 测试最佳实践

### 9.1 测试命名

- 测试函数名应该描述测试内容
- 使用 `test_` 前缀
- 使用描述性的名称

```python
# ✅ 好
def test_load_pdf_with_multiple_pages():
    ...

# ❌ 不好
def test1():
    ...
```

### 9.2 测试独立性

- 每个测试应该是独立的
- 不依赖其他测试的执行顺序
- 不依赖外部状态

### 9.3 测试数据

- 使用 fixtures 提供测试数据
- 使用临时目录存储测试文件
- 测试结束后清理资源

### 9.4 断言清晰

```python
# ✅ 好：清晰的断言
assert doc.document_id is not None
assert len(chunks) > 0

# ❌ 不好：模糊的断言
assert doc
assert chunks
```

---

## 10. 常见问题

### 10.1 测试失败

如果测试失败：

1. 查看错误信息
2. 检查测试环境
3. 检查依赖是否安装
4. 运行单个测试用例定位问题

### 10.2 测试速度慢

如果测试运行慢：

1. 使用 Mock 替换外部调用
2. 使用更小的测试数据
3. 并行运行测试：`pytest -n auto`

### 10.3 测试不稳定

如果测试不稳定：

1. 检查是否有竞态条件
2. 确保测试独立性
3. 使用固定时间戳和随机数种子

