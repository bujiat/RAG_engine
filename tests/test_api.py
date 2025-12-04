"""
测试FastAPI接口
"""
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest

from rag_engine.api import app, ingest_documents, query, answer, vector_info, vector_reset, vector_delete


@pytest.fixture
def mock_engine():
    """Mock RAGEngine"""
    with patch("rag_engine.api._get_engine") as mock_get_engine:
        mock_engine = MagicMock()
        mock_get_engine.return_value = mock_engine
        yield mock_engine


class TestIngestAPI:
    """测试文档导入接口"""
    
    def test_ingest_success(self, mock_engine):
        """测试成功导入文档"""
        from rag_engine.api import IngestRequest
        
        mock_engine.ingest_documents.return_value = {
            "status": "ok",
            "chunk_count": 5,
            "inserted_vectors": 5,
            "documents": ["doc-1"],
        }
        
        request = IngestRequest(paths=[Path("test.pdf")])
        result = ingest_documents(request)
        
        assert result["status"] == "ok"
        assert result["chunk_count"] == 5
        mock_engine.ingest_documents.assert_called_once()
    
    def test_ingest_with_metadata(self, mock_engine):
        """测试带元数据导入"""
        from rag_engine.api import IngestRequest
        
        mock_engine.ingest_documents.return_value = {
            "status": "ok",
            "chunk_count": 3,
        }
        
        request = IngestRequest(
            paths=[Path("test.txt")],
            metadata={"category": "test"}
        )
        result = ingest_documents(request)
        
        assert result["status"] == "ok"
        # 验证metadata参数被正确传递（metadata是第二个位置参数）
        call_args = mock_engine.ingest_documents.call_args
        assert len(call_args[0]) >= 2  # paths和metadata都是位置参数
        assert call_args[0][1] == {"category": "test"}  # metadata是第二个位置参数


class TestQueryAPI:
    """测试查询接口"""
    
    def test_query_success(self, mock_engine):
        """测试成功查询"""
        from rag_engine.api import QueryRequest
        
        mock_engine.query.return_value = {
            "status": "ok",
            "question": "test question",
            "results": [
                {
                    "chunk_id": "chunk-1",
                    "text": "test content",
                    "similarity_score": 0.85,
                }
            ],
            "report": {},
        }
        
        request = QueryRequest(question="test question", top_k=5)
        result = query(request)
        
        assert result["status"] == "ok"
        assert "results" in result
        assert len(result["results"]) > 0
        mock_engine.query.assert_called_once()
    
    def test_query_with_filters(self, mock_engine):
        """测试带过滤条件的查询"""
        from rag_engine.api import QueryRequest
        
        mock_engine.query.return_value = {
            "status": "ok",
            "results": [],
            "report": {}
        }
        
        request = QueryRequest(
            question="test",
            filters={
                "metadata": {"extension": ".pdf"},
                "must_include": ["keyword1", "keyword2"],
            }
        )
        result = query(request)
        
        assert result["status"] == "ok"
        call_args = mock_engine.query.call_args
        assert call_args[1]["filters"] is not None


class TestAnswerAPI:
    """测试答案生成接口"""
    
    def test_answer_success(self, mock_engine):
        """测试成功生成答案"""
        from rag_engine.api import AnswerRequest
        
        mock_engine.generate_answer.return_value = {
            "answer": "This is a test answer.",
            "citations": [],
            "usage": {},
        }
        
        request = AnswerRequest(question="test question")
        result = answer(request)
        
        assert "answer" in result
        assert "citations" in result
        mock_engine.generate_answer.assert_called_once()


class TestVectorAPI:
    """测试向量库操作接口"""
    
    def test_vector_info(self, mock_engine):
        """测试获取向量库信息"""
        mock_engine.describe_vector_store.return_value = {
            "backend": "chroma",
            "vector_count": 100,
        }
        
        result = vector_info()
        
        assert result["backend"] == "chroma"
        assert result["vector_count"] == 100
        mock_engine.describe_vector_store.assert_called_once()
    
    def test_vector_reset(self, mock_engine):
        """测试重置向量库"""
        mock_engine.reset_vector_store.return_value = {
            "status": "ok",
            "vector_count": 0,
        }
        
        result = vector_reset()
        
        assert result["status"] == "ok"
        assert result["vector_count"] == 0
        mock_engine.reset_vector_store.assert_called_once()
    
    def test_vector_delete(self, mock_engine):
        """测试删除文档"""
        from rag_engine.api import VectorDeleteRequest
        
        mock_engine.remove_documents.return_value = {
            "status": "ok",
            "removed_vectors": 10,
        }
        
        request = VectorDeleteRequest(document_ids=["doc-1", "doc-2"])
        result = vector_delete(request)
        
        assert result["status"] == "ok"
        assert "removed_vectors" in result
        mock_engine.remove_documents.assert_called_once()
