"""
集成测试：测试RAG引擎核心功能的完整流程
"""
from pathlib import Path

import pytest

from rag_engine.engine import RAGEngine


def test_engine_initialization(test_config):
    """测试引擎初始化"""
    engine = RAGEngine(test_config)
    assert engine is not None
    assert engine.config == test_config


def test_engine_ingest_documents(test_config, sample_txt_path: Path):
    """测试文档导入完整流程：解析 → 预处理 → 向量化 → 存储"""
    engine = RAGEngine(test_config)
    
    result = engine.ingest_documents([sample_txt_path])
    
    assert result["status"] in ["ok", "partial"]
    assert "chunk_count" in result
    assert "inserted_vectors" in result
    
    # 如果导入成功，应该有chunks
    if result["status"] == "ok":
        assert result["chunk_count"] > 0
        assert result["inserted_vectors"] > 0
        
        # 验证向量库中确实有数据
        vector_info = engine.describe_vector_store()
        assert vector_info["status"] == "ok"
        assert vector_info["vector_store"]["vector_count"] > 0


def test_engine_query(test_config, sample_txt_path: Path):
    """测试查询完整流程：问题 → 向量化 → 检索 → 过滤 → 排序"""
    engine = RAGEngine(test_config)
    
    # 先导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    
    # 如果导入成功，执行查询
    if ingest_result.get("chunk_count", 0) > 0:
        result = engine.query("test question")
        
        assert result is not None
        assert result["status"] == "ok"
        assert "results" in result
        assert "report" in result
        assert isinstance(result["results"], list)
        
        # 验证结果格式
        if len(result["results"]) > 0:
            first_result = result["results"][0]
            assert "chunk_id" in first_result
            assert "text" in first_result
            assert "similarity_score" in first_result


def test_engine_query_empty_store(test_config):
    """测试空向量库查询"""
    engine = RAGEngine(test_config)
    
    result = engine.query("test question")
    
    # 空向量库应该返回空结果，而不是报错
    assert result["status"] == "ok"
    assert isinstance(result["results"], list)
    assert len(result["results"]) == 0


def test_engine_query_with_filters(test_config, sample_txt_path: Path):
    """测试带过滤条件的查询"""
    engine = RAGEngine(test_config)
    
    # 先导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    
    if ingest_result.get("chunk_count", 0) > 0:
        # 测试元数据过滤
        result = engine.query(
            "test",
            filters={
                "metadata": {"extension": ".txt"}
            }
        )
        
        assert result["status"] == "ok"
        assert isinstance(result["results"], list)


def test_engine_generate_answer(test_config, sample_txt_path: Path):
    """测试答案生成完整流程：检索 → LLM生成 → 格式化"""
    engine = RAGEngine(test_config)
    
    # 先导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    
    if ingest_result.get("chunk_count", 0) > 0:
        # 生成答案（使用Mock LLM）
        result = engine.generate_answer("test question", save_output=False)
        
        # 验证结果格式
        assert result["status"] == "ok"
        assert "answer" in result
        assert "citations" in result
        assert "usage" in result
        assert isinstance(result["citations"], list)


def test_engine_generate_answer_empty_store(test_config):
    """测试空向量库生成答案"""
    engine = RAGEngine(test_config)
    
    # 即使没有文档，也应该能生成答案（虽然质量可能不好）
    result = engine.generate_answer("test question", save_output=False)
    
    assert result["status"] == "ok"
    assert "answer" in result


def test_engine_reset_vector_store(test_config, sample_txt_path: Path):
    """测试重置向量库"""
    engine = RAGEngine(test_config)
    
    # 先导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    assert ingest_result.get("chunk_count", 0) > 0
    
    # 重置向量库
    result = engine.reset_vector_store()
    
    assert result["status"] == "ok"
    assert "vector_store" in result
    assert result["vector_store"]["vector_count"] == 0
    
    # 验证向量库确实被清空
    info = engine.describe_vector_store()
    assert info["vector_store"]["vector_count"] == 0


def test_engine_remove_documents(test_config, sample_txt_path: Path):
    """测试删除文档"""
    engine = RAGEngine(test_config)
    
    # 先导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    
    if ingest_result.get("chunk_count", 0) > 0:
        # 获取文档ID
        document_id = ingest_result["documents"][0]
        
        # 删除文档
        result = engine.remove_documents([document_id])
        
        assert result["status"] == "ok"
        assert "removed_vectors" in result
        assert result["removed_vectors"] > 0


def test_engine_describe_vector_store(test_config):
    """测试获取向量库信息"""
    engine = RAGEngine(test_config)
    
    info = engine.describe_vector_store()
    
    assert info["status"] == "ok"
    assert "vector_store" in info
    assert "backend" in info["vector_store"]
    assert "vector_count" in info["vector_store"]
    assert info["vector_store"]["backend"] == "chroma"


def test_engine_ingest_multiple_documents(test_config, sample_txt_path: Path, sample_markdown_path: Path):
    """测试导入多个文档"""
    engine = RAGEngine(test_config)
    
    result = engine.ingest_documents([sample_txt_path, sample_markdown_path])
    
    assert result["status"] in ["ok", "partial"]
    assert result["chunk_count"] > 0
    assert len(result["documents"]) > 0


def test_engine_ingest_invalid_file(test_config, temp_dir: Path):
    """测试导入无效文件时的错误处理"""
    engine = RAGEngine(test_config)
    invalid_path = temp_dir / "nonexistent.pdf"
    
    result = engine.ingest_documents([invalid_path])
    
    # 应该返回错误信息，而不是崩溃
    assert result["status"] in ["ok", "partial"]
    if result["status"] == "partial":
        assert "errors" in result


def test_engine_version_control(test_config, sample_txt_path: Path):
    """测试版本控制功能"""
    engine = RAGEngine(test_config)
    
    # 第一次导入
    result1 = engine.ingest_documents([sample_txt_path])
    
    if result1.get("chunk_count", 0) > 0:
        document_id = result1["documents"][0]
        
        # 再次导入相同文档（应该创建新版本）
        result2 = engine.ingest_documents([sample_txt_path])
        
        # 验证版本信息
        if "versions" in result2:
            assert document_id in result2["versions"]


def test_engine_query_with_keyword_filters(test_config, sample_txt_path: Path):
    """测试关键词过滤"""
    engine = RAGEngine(test_config)
    
    ingest_result = engine.ingest_documents([sample_txt_path])
    
    if ingest_result.get("chunk_count", 0) > 0:
        # 测试必须包含关键词
        result = engine.query(
            "test",
            filters={
                "must_include": ["document", "test"]
            }
        )
        
        assert result["status"] == "ok"
        assert isinstance(result["results"], list)


def test_end_to_end_workflow(test_config, sample_txt_path: Path):
    """端到端测试：完整的文档导入 → 查询 → 生成答案流程"""
    engine = RAGEngine(test_config)
    
    # 1. 导入文档
    ingest_result = engine.ingest_documents([sample_txt_path])
    assert ingest_result["status"] == "ok"
    assert ingest_result["chunk_count"] > 0
    
    # 2. 执行查询
    query_result = engine.query("What is this document about?")
    assert query_result["status"] == "ok"
    assert len(query_result["results"]) > 0
    
    # 3. 生成答案
    answer_result = engine.generate_answer("What is this document about?", save_output=False)
    assert answer_result["status"] == "ok"
    assert len(answer_result["answer"]) > 0
    
    # 4. 验证向量库信息
    vector_info = engine.describe_vector_store()
    assert vector_info["vector_store"]["vector_count"] > 0
