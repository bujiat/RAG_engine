"""
测试配置模块
"""
import tempfile
from pathlib import Path
import yaml

import pytest

from rag_engine.config import (
    EngineConfig,
    PreprocessConfig,
    StorageConfig,
    RetrievalConfig,
    LLMConfig,
    AnswerConfig,
    load_config,
)


def test_preprocess_config_defaults():
    """测试 PreprocessConfig 默认值"""
    config = PreprocessConfig()
    assert config.chunk_size == 600
    assert config.chunk_overlap == 50
    assert config.use_semantic_split is True
    assert config.semantic_similarity_threshold == 0.6  # 默认值是0.6
    assert len(config.remove_patterns) > 0


def test_storage_config_defaults():
    """测试 StorageConfig 默认值"""
    config = StorageConfig(backend="chroma")  # backend是必需参数
    assert config.backend == "chroma"
    assert config.chroma_path is None  # 默认值是None


def test_engine_config_creation(test_config: EngineConfig):
    """测试 EngineConfig 创建"""
    assert test_config.embedding_model is not None
    assert test_config.storage is not None
    assert test_config.preprocess is not None
    assert test_config.retrieval is not None
    assert test_config.llm is not None
    assert test_config.answer is not None


def test_load_config_from_file(tmp_path: Path):
    """测试从文件加载配置"""
    config_file = tmp_path / "test_config.yaml"
    config_data = {
        "embedding_model": "test-model",
        "storage": {
            "backend": "chroma",
            "chroma_path": "./test_store",
        },
        "preprocess": {
            "chunk_size": 500,
        },
        "retrieval": {
            "top_k": 10,
        },
        "llm": {
            "provider": "mock",
            "model": "test-model",
        },
        "answer": {
            "enable_google_search": False,
        },
    }
    
    with config_file.open("w", encoding="utf-8") as f:
        yaml.dump(config_data, f)
    
    config = load_config(config_file)
    assert config.embedding_model == "test-model"
    assert config.preprocess.chunk_size == 500
    assert config.retrieval.top_k == 10


def test_load_config_default():
    """测试加载默认配置"""
    # 如果 config.yaml 存在，应该能加载
    default_config_path = Path("config.yaml")
    if default_config_path.exists():
        config = load_config()
        assert config is not None
        assert isinstance(config, EngineConfig)

