"""
测试预处理模块
"""
from pathlib import Path
import pytest

from rag_engine.preprocessing import PreprocessPipeline
from rag_engine.config import PreprocessConfig
from rag_engine.types import ParsedDocument


def test_preprocessing_basic(sample_text: str, test_config):
    """测试基本预处理流程"""
    # 创建文档对象
    doc = ParsedDocument(
        document_id="test-doc-1",
        source_path=Path("test.txt"),
        content=sample_text,
        metadata={"filename": "test.txt"},
    )
    
    # 使用字符分段（不使用语义分段以加快测试）
    preprocess = PreprocessPipeline(
        config=test_config.preprocess,
        embedding_provider=None,  # 字符分段不需要embedding
    )
    
    chunks = preprocess.run(doc)
    
    assert len(chunks) > 0
    assert all(len(chunk.text) > 0 for chunk in chunks)
    assert all(chunk.document_id == doc.document_id for chunk in chunks)


def test_preprocessing_cleaning():
    """测试文本清洗"""
    from rag_engine.preprocessing import PreprocessPipeline
    from rag_engine.config import PreprocessConfig
    
    config = PreprocessConfig(
        remove_patterns=(
            r"^Page\s+\d+$",
            r"^copyright.*$",
        ),
    )
    
    preprocess = PreprocessPipeline(config=config, embedding_provider=None)
    
    dirty_text = """
    Page 1
    This is actual content.
    Page 2
    More content here.
    copyright 2024
    """
    
    doc = ParsedDocument(
        document_id="test",
        source_path=Path("test.txt"),
        content=dirty_text,
        metadata={},
    )
    
    chunks = preprocess.run(doc)
    
    # 检查清洗后的内容
    combined_text = " ".join(chunk.text for chunk in chunks)
    assert "Page 1" not in combined_text
    assert "Page 2" not in combined_text
    assert "copyright" not in combined_text.lower()


def test_preprocessing_empty_document():
    """测试空文档处理"""
    from rag_engine.preprocessing import PreprocessPipeline
    
    preprocess = PreprocessPipeline(
        config=PreprocessConfig(),
        embedding_provider=None,
    )
    
    doc = ParsedDocument(
        document_id="empty",
        source_path=Path("empty.txt"),
        content="",
        metadata={},
    )
    
    chunks = preprocess.run(doc)
    assert len(chunks) == 0


def test_preprocessing_chunk_metadata(sample_text: str, test_config):
    """测试chunk元数据"""
    doc = ParsedDocument(
        document_id="test-doc-2",
        source_path=Path("test.txt"),
        content=sample_text,
        metadata={"filename": "test.txt", "author": "Test Author"},
    )
    
    preprocess = PreprocessPipeline(
        config=test_config.preprocess,
        embedding_provider=None,
    )
    
    chunks = preprocess.run(doc)
    
    assert len(chunks) > 0
    for i, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == i
        assert chunk.metadata["document_id"] == doc.document_id
        assert chunk.metadata["filename"] == "test.txt"
        assert "chunk_size" in chunk.metadata
        assert "generated_at" in chunk.metadata

