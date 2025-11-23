"""
嵌入模型封装，默认使用 sentence-transformers/all-MiniLM-L6-v2。
"""

from __future__ import annotations

from functools import cache
from typing import Sequence

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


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
        return HuggingFaceEmbeddings(model_name=model_name)

    @property
    def embedding(self) -> Embeddings:
        return self._embedding

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embedding.embed_documents(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embedding.embed_query(text)

