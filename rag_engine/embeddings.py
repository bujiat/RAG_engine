"""
嵌入模型封装，默认使用 sentence-transformers/all-MiniLM-L6-v2。
"""

from __future__ import annotations

from functools import cache
from typing import Sequence
import os

from langchain_core.embeddings import Embeddings

# 检查环境变量，如果设置了 SKIP_TORCH，则使用 Mock
SKIP_TORCH = os.getenv("RAG_SKIP_TORCH", "").lower() in ("1", "true", "yes")


class MockEmbeddings:
    """Mock embeddings for testing when torch is not available"""
    
    def __init__(self, model_name: str = "mock-model"):
        self.model_name = model_name
        self._embedding_dim = 384
    
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1] * self._embedding_dim for _ in texts]
    
    def embed_query(self, text: str) -> list[float]:
        return [0.1] * self._embedding_dim


class EmbeddingProvider:
    """
    负责管理嵌入模型实例，提供统一的 embed 接口。
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._embedding = self._build_model(model_name)

    @staticmethod
    @cache
    def _build_model(model_name: str) -> Embeddings:
        """构建嵌入模型，如果设置了 SKIP_TORCH 或导入失败，则使用 Mock"""
        if SKIP_TORCH:
            return MockEmbeddings(model_name=model_name)  # type: ignore
        
        # 延迟导入 HuggingFaceEmbeddings，避免模块级别触发 torch
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name=model_name)
        except Exception as e:
            # 如果导入失败（例如 torch DLL 问题），使用 Mock
            import warnings
            warnings.warn(
                f"无法加载 HuggingFaceEmbeddings（可能是 torch DLL 问题），"
                f"使用 MockEmbeddings。模型名: {model_name}。错误: {e}",
                UserWarning
            )
            return MockEmbeddings(model_name=model_name)  # type: ignore

    @property
    def embedding(self) -> Embeddings:
        return self._embedding

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embedding.embed_documents(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embedding.embed_query(text)
