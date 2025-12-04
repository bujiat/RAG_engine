"""
集中式配置加载模块。

职责：
- 从 config.yml 读取默认配置
- 支持通过环境变量覆盖关键项
- 暴露 dataclass，供 CLI / API 使用
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


@dataclass
class StorageConfig:
    backend: str
    chroma_path: Path | None = None
    pinecone_api_key: str | None = None
    pinecone_index: str | None = None


@dataclass
class PreprocessConfig:
    chunk_size: int = 600  # 最终chunk的目标大小（语义分段时会更大，字符分段时严格限制）
    chunk_overlap: int = 50
    use_semantic_split: bool = True  # 是否使用语义分段
    semantic_similarity_threshold: float = 0.6  # 语义相似度阈值（0-1）
    remove_patterns: tuple[str, ...] = (
        r"^第?\s?\d+\s?页$",
        r"^Page\s+\d+$",
        r"^copyright.*$",
        r"^版权所有.*$",
    )


@dataclass
class RetrievalConfig:
    top_k: int = 5
    report_output_dir: Path | None = None


@dataclass
class LLMConfig:
    provider: str = "deepseek"  # "deepseek", "mock"
    api_key: str | None = None
    model: str = "deepseek-chat"
    temperature: float = 0.7
    max_tokens: int = 2000


@dataclass
class AnswerConfig:
    enable_google_search: bool = True
    num_google_results: int = 3
    output_dir: Path | None = None
    output_format: str = "markdown"  # "markdown" 或 "json"


@dataclass
class EngineConfig:
    embedding_model: str
    storage: StorageConfig
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    google_api_key: str | None = None
    google_cx: str | None = None
    llm: LLMConfig = field(default_factory=LLMConfig)
    answer: AnswerConfig = field(default_factory=AnswerConfig)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: Path | None = None) -> EngineConfig:
    """
    从 YAML + 环境变量加载配置。
    若提供 path，则使用自定义路径，否则使用默认 config.yaml。
    
    环境变量优先级：
    1. .env 文件（自动加载）
    2. 系统环境变量
    3. config.yaml 中的配置
    """
    # 加载 .env 文件（如果存在）
    if DEFAULT_ENV_PATH.exists():
        load_dotenv(DEFAULT_ENV_PATH, override=False)
    else:
        # 尝试从项目根目录加载
        load_dotenv(override=False)

    config_path = path or DEFAULT_CONFIG_PATH
    raw = _load_yaml(config_path)

    storage_raw = raw.get("storage", {})
    storage = StorageConfig(
        backend=os.getenv("RAG_STORAGE_BACKEND", storage_raw.get("backend", "chroma")),
        chroma_path=Path(
            os.getenv("RAG_CHROMA_PATH", storage_raw.get("chroma_path", "./vector_store"))
        ),
        pinecone_api_key=os.getenv(
            "RAG_PINECONE_API_KEY", storage_raw.get("pinecone_api_key")
        ),
        pinecone_index=os.getenv(
            "RAG_PINECONE_INDEX", storage_raw.get("pinecone_index")
        ),
    )

    preprocess_raw = raw.get("preprocess", {})
    preprocess = PreprocessConfig(
        chunk_size=int(preprocess_raw.get("chunk_size", 600)),  # 默认600，语义分段更合适
        chunk_overlap=int(preprocess_raw.get("chunk_overlap", 50)),
        use_semantic_split=bool(preprocess_raw.get("use_semantic_split", True)),
        semantic_similarity_threshold=float(preprocess_raw.get("semantic_similarity_threshold", 0.7)),
        remove_patterns=tuple(preprocess_raw.get("remove_patterns", PreprocessConfig().remove_patterns)),
    )

    retrieval_raw = raw.get("retrieval", {})
    retrieval = RetrievalConfig(
        top_k=int(retrieval_raw.get("top_k", 5)),
        report_output_dir=Path(retrieval_raw["report_output_dir"]) if retrieval_raw.get("report_output_dir") else None,
    )

    llm_raw = raw.get("llm", {})
    provider = os.getenv("RAG_LLM_PROVIDER", llm_raw.get("provider", "mock"))
    
    # 从环境变量读取 DeepSeek API Key
    if provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY") or llm_raw.get("api_key")
    else:
        api_key = llm_raw.get("api_key")
    
    llm = LLMConfig(
        provider=provider,
        api_key=api_key,
        model=os.getenv("RAG_LLM_MODEL", llm_raw.get("model", "deepseek-chat")),
        temperature=float(llm_raw.get("temperature", 0.7)),
        max_tokens=int(llm_raw.get("max_tokens", 2000)),
    )

    answer_raw = raw.get("answer", {})
    answer = AnswerConfig(
        enable_google_search=bool(answer_raw.get("enable_google_search", True)),
        num_google_results=int(answer_raw.get("num_google_results", 3)),
        output_dir=Path(answer_raw["output_dir"]) if answer_raw.get("output_dir") else None,
        output_format=answer_raw.get("output_format", "markdown"),
    )

    return EngineConfig(
        embedding_model=os.getenv(
            "RAG_EMBEDDING_MODEL", raw.get("embedding_model", "BAAI/bge-large-zh-v1.5")
        ),
        storage=storage,
        preprocess=preprocess,
        retrieval=retrieval,
        google_api_key=os.getenv("GOOGLE_API_KEY", raw.get("google_api_key")),
        google_cx=os.getenv("GOOGLE_CX", raw.get("google_cx")),
        llm=llm,
        answer=answer,
    )

