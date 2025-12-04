"""
向量存储抽象与 Chroma 实现。
"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from .config import StorageConfig
from .types import DocumentChunk


@dataclass
class RetrievalResult:
    """检索结果项"""
    chunk_id: str
    document_id: str
    text: str
    metadata: Dict[str, Any]
    similarity_score: float


class VectorStoreError(RuntimeError):
    pass


class BaseVectorStore(ABC):
    backend: str

    @abstractmethod
    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int: ...

    @abstractmethod
    def delete_documents(self, document_ids: Sequence[str]) -> int: ...

    @abstractmethod
    def drop(self) -> None: ...

    @abstractmethod
    def info(self) -> Dict[str, Any]: ...

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        metadata_filters: Dict[str, Any] | None = None,
    ) -> List[RetrievalResult]: ...


class ChromaVectorStore(BaseVectorStore):
    backend = "chroma"

    def __init__(self, path: Path, embedding: Embeddings, collection_name: str = "rag_documents") -> None:
        self.path = path
        self.collection_name = collection_name
        self.embedding = embedding
        self.path.mkdir(parents=True, exist_ok=True)
        self._vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.path),
        )

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        ids = [chunk.chunk_id for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        self._vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        # Chroma 在设置了 persist_directory 时会自动持久化，无需手动调用 persist()
        return len(chunks)

    def delete_documents(self, document_ids: Sequence[str]) -> int:
        total_deleted = 0
        collection = self._vectorstore._collection  # type: ignore[attr-defined]
        for doc_id in document_ids:
            records = collection.get(where={"document_id": doc_id}, include=[])
            ids = records.get("ids", [])
            if not ids:
                continue
            collection.delete(ids=ids)
            total_deleted += len(ids)
        return total_deleted

    def drop(self) -> None:
        """删除向量库并重建"""
        import gc
        import threading
        import time
        
        # 方法1：先尝试通过API删除collection（完全删除，包括schema）
        try:
            collection = self._vectorstore._collection  # type: ignore[attr-defined]
            # 删除整个collection（这会删除collection定义和所有数据）
            client = self._vectorstore._client  # type: ignore[attr-defined]
            if client and hasattr(client, "delete_collection"):
                try:
                    client.delete_collection(name=self.collection_name)
                except Exception:
                    # 如果delete_collection不存在，尝试删除所有数据
                    all_ids = collection.get(include=[])["ids"]
                    if all_ids:
                        batch_size = 1000
                        for i in range(0, len(all_ids), batch_size):
                            batch_ids = all_ids[i:i + batch_size]
                            collection.delete(ids=batch_ids)
        except Exception:
            pass
        
        # 关闭连接
        try:
            # 尝试关闭Chroma客户端
            if hasattr(self._vectorstore, "_client"):
                self._vectorstore._client = None  # type: ignore[attr-defined]
        except Exception:
            pass
        
        # 删除引用，触发垃圾回收
        del self._vectorstore
        gc.collect()
        
        # 等待文件句柄释放
        time.sleep(0.5)
        
        # 方法2：重命名目录而不是直接删除（Windows更安全）
        if self.path.exists():
            try:
                # 尝试直接删除
                shutil.rmtree(self.path)
            except (PermissionError, OSError):
                # 如果删除失败，重命名目录（标记为待删除）
                backup_path = self.path.parent / f"{self.path.name}_backup_{int(time.time())}"
                try:
                    self.path.rename(backup_path)
                    # 异步删除（不阻塞）
                    def delete_backup():
                        time.sleep(2)
                        try:
                            shutil.rmtree(backup_path)
                        except Exception:
                            pass
                    threading.Thread(target=delete_backup, daemon=True).start()
                except Exception:
                    # 如果重命名也失败，尝试删除单个文件
                    for file_path in self.path.rglob("*"):
                        try:
                            if file_path.is_file():
                                file_path.unlink()
                        except Exception:
                            pass
                    # 最后尝试删除空目录
                    try:
                        self.path.rmdir()
                    except Exception:
                        pass
        
        # 重新创建目录和向量库（使用新的embedding模型）
        self.path.mkdir(parents=True, exist_ok=True)
        self._vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.path),
        )

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        metadata_filters: Dict[str, Any] | None = None,
    ) -> List[RetrievalResult]:
        """
        语义相似度检索，支持元数据过滤。
        
        Args:
            query_embedding: 查询向量
            top_k: 返回TopK结果
            metadata_filters: 元数据过滤条件（Chroma支持的where格式）
        
        Returns:
            检索结果列表，按相似度降序
        """
        # 构建where条件（Chroma格式）
        where = metadata_filters or {}
        
        # 直接使用 ChromaDB 的 collection.query 方法进行查询
        # 原因：
        # 1. 我们已经有了查询向量（query_embedding），不需要文本输入
        # 2. 直接调用底层 API 可以更灵活地控制返回的数据格式
        # 3. 避免通过 LangChain 封装的额外开销
        collection = self._vectorstore._collection  # type: ignore[attr-defined]
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where if where else None,
            include=["metadatas", "documents", "distances"],
        )
        
        retrieval_results: List[RetrievalResult] = []
        
        if not results or not results.get("ids") or not results["ids"][0]:
            return retrieval_results
        
        ids = results["ids"][0]
        texts = results["documents"][0] if results.get("documents") else [""] * len(ids)
        metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)
        
        # 将距离转换为相似度分数（余弦相似度：1 - distance）
        for idx, chunk_id in enumerate(ids):
            distance = distances[idx]
            similarity = 1.0 - distance  # 余弦距离转相似度
            
            # 确保相似度在合理范围内（0-1），处理异常情况
            # 如果distance > 1.0（不应该发生），确保similarity >= 0
            similarity = max(0.0, min(1.0, similarity))
            
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            text = texts[idx] if idx < len(texts) else ""
            
            retrieval_results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document_id=metadata.get("document_id", ""),
                    text=text,
                    metadata=metadata,
                    similarity_score=similarity,
                )
            )
        
        return retrieval_results

    def info(self) -> Dict[str, Any]:
        count = self._vectorstore._collection.count()  # type: ignore[attr-defined]
        return {
            "backend": self.backend,
            "collection": self.collection_name,
            "persist_directory": str(self.path),
            "vector_count": count,
        }


def build_vector_store(config: StorageConfig, embedding: Embeddings) -> BaseVectorStore:
    backend = config.backend.lower()
    if backend == "chroma":
        if not config.chroma_path:
            raise VectorStoreError("未配置 chroma_path")
        return ChromaVectorStore(Path(config.chroma_path), embedding)
    raise VectorStoreError(f"暂不支持的向量库：{backend}，请使用 chroma 或扩展适配器。")

