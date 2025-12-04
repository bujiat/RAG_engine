"""
pytest 配置文件，提供测试用的 fixtures
"""
import os
import tempfile
import shutil
from pathlib import Path
from typing import Generator

import pytest

# 在导入任何可能触发 torch 的模块之前，设置环境变量
os.environ.setdefault("RAG_SKIP_TORCH", "1")

from rag_engine.config import EngineConfig, PreprocessConfig, StorageConfig, RetrievalConfig, LLMConfig, AnswerConfig


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """创建临时目录，测试结束后自动清理"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def test_config(temp_dir: Path) -> EngineConfig:
    """测试用的配置"""
    return EngineConfig(
        embedding_model="BAAI/bge-small-en-v1.5",  # 使用小模型加快测试速度
        storage=StorageConfig(
            backend="chroma",
            chroma_path=str(temp_dir / "test_vector_store"),
        ),
        preprocess=PreprocessConfig(
            chunk_size=200,
            chunk_overlap=20,
            use_semantic_split=False,  # 测试时禁用语义分段以加快速度
            semantic_similarity_threshold=0.7,
        ),
        retrieval=RetrievalConfig(
            top_k=3,
            report_output_dir=str(temp_dir / "retrieval_reports"),
        ),
        llm=LLMConfig(
            provider="mock",
            api_key="",
            model="mock-llm",
            temperature=0.7,
            max_tokens=500,
        ),
        answer=AnswerConfig(
            enable_google_search=False,  # 测试时禁用Google搜索
            num_google_results=0,
            output_dir=str(temp_dir / "answers"),
            output_format="markdown",
        ),
    )


@pytest.fixture
def sample_text() -> str:
    """示例文本用于测试"""
    return """
    Authentic leadership is a leadership style that emphasizes the leader's self-awareness, 
    transparency, and ethical behavior. Authentic leaders are genuine and consistent in their 
    actions and decisions, which builds trust and credibility with their followers.
    
    The concept of authentic leadership has gained significant attention in recent years as 
    organizations seek leaders who can inspire and motivate their teams through genuine 
    connections and ethical practices.
    
    Research has shown that authentic leadership is positively associated with employee 
    engagement, job satisfaction, and organizational performance.
    """


@pytest.fixture
def sample_pdf_path(temp_dir: Path) -> Path:
    """创建示例PDF文件路径（实际测试中可以使用真实PDF或模拟）"""
    pdf_path = temp_dir / "test_document.pdf"
    # 如果存在真实的测试PDF，可以复制到这里
    return pdf_path


@pytest.fixture
def sample_markdown_path(temp_dir: Path) -> Path:
    """创建示例Markdown文件"""
    md_path = temp_dir / "test_document.md"
    md_path.write_text(
        """# Test Document

This is a test document for unit testing.

## Section 1

Content of section 1.

## Section 2

Content of section 2.
""",
        encoding="utf-8",
    )
    return md_path


@pytest.fixture
def sample_txt_path(temp_dir: Path) -> Path:
    """创建示例TXT文件"""
    txt_path = temp_dir / "test_document.txt"
    txt_path.write_text(
        """Test Document

This is a plain text document for testing.

It contains multiple paragraphs and sentences.
""",
        encoding="utf-8",
    )
    return txt_path
