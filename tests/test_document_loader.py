"""
测试文档加载器
"""
from pathlib import Path

import pytest

from rag_engine.document_loader import DocumentParser, UnsupportedDocumentError


def test_load_txt_file(sample_txt_path: Path):
    """测试加载TXT文件"""
    parser = DocumentParser()
    doc = parser.parse(sample_txt_path)
    
    assert doc.document_id is not None
    assert len(doc.content) > 0
    # 路径比较：检查文件名和文件是否存在，避免Windows短路径名问题
    assert doc.source_path.exists()
    assert doc.source_path.name == sample_txt_path.name
    assert doc.metadata["filename"] == sample_txt_path.name
    assert doc.metadata["extension"] == ".txt"


def test_load_markdown_file(sample_markdown_path: Path):
    """测试加载Markdown文件"""
    parser = DocumentParser()
    # Markdown加载需要unstructured依赖，如果没有则跳过
    try:
        doc = parser.parse(sample_markdown_path)
        assert doc.document_id is not None
        assert len(doc.content) > 0
        assert doc.metadata["extension"] == ".md"
        assert "Section 1" in doc.content or "section" in doc.content.lower()
    except (ModuleNotFoundError, ImportError):
        pytest.skip("unstructured module not installed, skipping markdown test")


def test_unsupported_format(temp_dir: Path):
    """测试不支持的文件格式"""
    parser = DocumentParser()
    fake_path = temp_dir / "test.unsupported"
    fake_path.write_text("test")  # 创建文件
    
    with pytest.raises(UnsupportedDocumentError):
        parser.parse(fake_path)


def test_file_not_found():
    """测试文件不存在的情况"""
    parser = DocumentParser()
    fake_path = Path("nonexistent_file.txt")
    
    with pytest.raises(FileNotFoundError):
        parser.parse(fake_path)


def test_document_id_consistency(sample_txt_path: Path):
    """测试文档ID的一致性（相同文件应该生成相同的ID）"""
    parser = DocumentParser()
    doc1 = parser.parse(sample_txt_path)
    doc2 = parser.parse(sample_txt_path)
    
    assert doc1.document_id == doc2.document_id


def test_page_boundaries_for_pdf():
    """测试PDF页码边界信息"""
    # 这个测试需要真实的PDF文件
    pdf_path = Path("docs/fulltext.pdf")
    if pdf_path.exists():
        parser = DocumentParser()
        doc = parser.parse(pdf_path)
        
        # 检查是否有页码边界信息
        assert "_page_boundaries" in doc.metadata
        page_boundaries = doc.metadata["_page_boundaries"]
        assert isinstance(page_boundaries, list)
        if len(page_boundaries) > 0:
            assert "page" in page_boundaries[0]
            assert "start" in page_boundaries[0]
            assert "end" in page_boundaries[0]

