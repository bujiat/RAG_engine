"""
测试CLI命令
"""
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest

from rag_engine.cli import main, _create_parser, _engine_from_args


class TestCLIParser:
    """测试CLI参数解析"""
    
    def test_create_parser(self):
        """测试创建解析器"""
        parser = _create_parser()
        assert parser is not None
        
        # 检查子命令是否存在
        subcommands = parser._subparsers._group_actions[0].choices.keys()
        assert "ingest" in subcommands
        assert "query" in subcommands
        assert "answer" in subcommands
        assert "vector" in subcommands
        assert "feedback" in subcommands
        assert "version" in subcommands
    
    def test_ingest_command_args(self):
        """测试ingest命令参数"""
        parser = _create_parser()
        args = parser.parse_args(["ingest", "test.pdf", "test2.txt"])
        assert args.command == "ingest"
        assert "test.pdf" in args.paths
        assert "test2.txt" in args.paths
    
    def test_query_command_args(self):
        """测试query命令参数"""
        parser = _create_parser()
        args = parser.parse_args([
            "query",
            "test question",
            "--top-k", "10",
            "--metadata-filter", '{"extension": ".pdf"}',
            "--no-report",
        ])
        assert args.command == "query"
        assert args.question == "test question"
        assert args.top_k == 10
        assert args.no_report is True
    
    def test_answer_command_args(self):
        """测试answer命令参数"""
        parser = _create_parser()
        args = parser.parse_args([
            "answer",
            "test question",
            "--top-k", "5",
            "--no-save",
        ])
        assert args.command == "answer"
        assert args.question == "test question"
        assert args.top_k == 5
        assert args.no_save is True
    
    def test_vector_command_args(self):
        """测试vector命令参数"""
        parser = _create_parser()
        
        # info子命令
        args = parser.parse_args(["vector", "info"])
        assert args.command == "vector"
        assert args.action == "info"
        
        # reset子命令
        args = parser.parse_args(["vector", "reset"])
        assert args.action == "reset"
        
        # delete子命令
        args = parser.parse_args([
            "vector",
            "delete",
            "--document-ids", "doc1", "doc2",
            "--hard-delete",
        ])
        assert args.action == "delete"
        assert "doc1" in args.document_ids
        assert args.hard_delete is True


class TestCLIExecution:
    """测试CLI命令执行"""
    
    @patch("rag_engine.cli.RAGEngine")
    @patch("rag_engine.cli.load_config")
    def test_ingest_command_execution(self, mock_load_config, mock_rag_engine_class, sample_txt_path: Path):
        """测试ingest命令执行"""
        # 设置mock
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        mock_engine = MagicMock()
        mock_engine.ingest_documents.return_value = {
            "status": "ok",
            "chunk_count": 2,
            "inserted_vectors": 2,
        }
        mock_rag_engine_class.return_value = mock_engine
        
        # 模拟命令行参数
        with patch("sys.argv", ["cli.py", "ingest", str(sample_txt_path)]):
            with patch("sys.stdout") as mock_stdout:
                main()
        
        # 验证调用
        mock_engine.ingest_documents.assert_called_once()
        call_args = mock_engine.ingest_documents.call_args
        assert len(call_args[0][0]) > 0  # paths参数
    
    @patch("rag_engine.cli.RAGEngine")
    @patch("rag_engine.cli.load_config")
    def test_query_command_execution(self, mock_load_config, mock_rag_engine_class):
        """测试query命令执行"""
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        mock_engine = MagicMock()
        mock_engine.query.return_value = {
            "results": [],
            "report": {},
        }
        mock_rag_engine_class.return_value = mock_engine
        
        with patch("sys.argv", ["cli.py", "query", "test question"]):
            with patch("sys.stdout") as mock_stdout:
                main()
        
        mock_engine.query.assert_called_once()
    
    @patch("rag_engine.cli.RAGEngine")
    @patch("rag_engine.cli.load_config")
    def test_vector_info_command(self, mock_load_config, mock_rag_engine_class):
        """测试vector info命令"""
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        mock_engine = MagicMock()
        mock_engine.describe_vector_store.return_value = {
            "backend": "chroma",
            "vector_count": 100,
        }
        mock_rag_engine_class.return_value = mock_engine
        
        with patch("sys.argv", ["cli.py", "vector", "info"]):
            with patch("sys.stdout") as mock_stdout:
                main()
        
        mock_engine.describe_vector_store.assert_called_once()






