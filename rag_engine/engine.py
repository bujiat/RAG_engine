"""
RAGEngine 主体：统一封装的 RAG 工作流引擎。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .answer_generator import AnswerGenerator
from .config import EngineConfig
from .document_loader import DocumentParser
from .embeddings import EmbeddingProvider
from .feedback import FeedbackManager
from .google_search import GoogleSearchClient
from .llm_provider import build_llm_provider
from .preprocessing import PreprocessPipeline
from .retrieval import HybridRetriever, QueryFilters
from .types import DocumentChunk
from .vector_store import BaseVectorStore, RetrievalResult, build_vector_store
from .version_control import VersionManager

class RAGEngine:
    """
    统一封装的 RAG 工作流引擎。

    - ingest_documents: 文档→分块→向量
    - query: 执行混合检索并返回片段
    - generate_answer: 融合外部数据生成结构化回答
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._parser = DocumentParser()
        self._embedding_provider = EmbeddingProvider(config.embedding_model)
        # 传递 embedding_provider 给 PreprocessPipeline（用于语义分段）
        self._preprocess = PreprocessPipeline(
            config.preprocess, embedding_provider=self._embedding_provider
        )
        self._vector_store: BaseVectorStore = build_vector_store(
            config.storage, self._embedding_provider.embedding
        )
        self._retriever = HybridRetriever(
            self._vector_store,
            self._embedding_provider,
            top_k=config.retrieval.top_k,
        )
        
        # 初始化版本管理器
        version_db_path = Path(config.storage.chroma_path).parent / "version_db.json"
        self._version_manager = VersionManager(version_db_path)
        
        # 初始化反馈管理器
        feedback_db_path = Path(config.storage.chroma_path).parent / "feedback_db.json"
        self._feedback_manager = FeedbackManager(feedback_db_path)
        
        # 初始化LLM和答案生成器
        self._llm_provider = build_llm_provider(
            provider_type=config.llm.provider,
            api_key=config.llm.api_key,
            model=config.llm.model,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
        )
        
        # 初始化Google搜索客户端（如果配置了）
        self._google_search_client: Optional[GoogleSearchClient] = None
        if config.google_api_key and config.google_cx:
            try:
                cache_dir = Path("./google_search_cache") if config.answer.output_dir else None
                self._google_search_client = GoogleSearchClient(
                    api_key=config.google_api_key,
                    cx=config.google_cx,
                    cache_dir=cache_dir,
                )
            except Exception as e:
                print(f"Warning: Failed to initialize Google Search client: {e}")
        
        self._answer_generator = AnswerGenerator(
            llm_provider=self._llm_provider,
            google_search_client=self._google_search_client,
            enable_google_search=config.answer.enable_google_search,
        )

    def ingest_documents(
        self,
        paths: Iterable[Path],
        metadata: Optional[Dict[str, Any]] = None,
        version: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        文档解析 + 预处理 + 向量入库（支持版本控制）。
        
        Args:
            paths: 文档路径列表
            metadata: 额外元数据
            version: 指定版本号（None表示自动递增）
        """
        chunks: List[DocumentChunk] = []
        parse_errors: List[str] = []
        document_versions: Dict[str, Any] = {}
        
        for path in paths:
            try:
                # 解析文档
                parsed = self._parser.parse(path)
                
                # 计算文件哈希（用于检测文件是否变化）
                file_hash = self._parser._build_file_hash(path, parsed.content)
                
                # 检查是否需要更新（如果文件哈希相同，可能是重复导入）
                existing_version = self._version_manager.get_latest_version(parsed.document_id)
                if existing_version and existing_version.file_hash == file_hash:
                    # 文件未变化，跳过
                    continue
                
                if metadata:
                    parsed.metadata.update(metadata)
                
                # 预处理分块
                doc_chunks = self._preprocess.run(parsed)
                
                # 检查分块结果
                if not doc_chunks:
                    parse_errors.append(f"{path}: 预处理后无有效chunk（可能被过滤或分块失败）")
                    continue
                
                # 如果文档已存在，先删除旧版本的向量（软删除）
                if existing_version:
                    self._vector_store.delete_documents([parsed.document_id])
                
                # 添加版本信息到元数据
                doc_version = self._version_manager.add_version(
                    document_id=parsed.document_id,
                    file_path=str(path.resolve()),
                    file_hash=file_hash,
                    vector_count=len(doc_chunks),
                    version=version,
                )
                
                # 为每个chunk添加版本和状态信息
                for chunk in doc_chunks:
                    chunk.metadata["version"] = doc_version.version
                    chunk.metadata["status"] = "active"
                
                chunks.extend(doc_chunks)
                document_versions[parsed.document_id] = doc_version.version
                
            except Exception as e:
                parse_errors.append(f"{path}: 处理失败 - {str(e)}")
                continue

        inserted = self._vector_store.add_chunks(chunks)
        
        # 如果有错误，在返回信息中包含
        if parse_errors:
            return {
                "status": "partial",
                "message": f"部分文档处理失败，成功处理 {len(chunks)} 个chunk",
                "chunk_count": len(chunks),
                "inserted_vectors": inserted,
                "documents": list({chunk.document_id for chunk in chunks}),
                "chunks_preview": [
                    {**chunk.metadata, "text": chunk.text[:120]} for chunk in chunks[:5]
                ],
                "vector_store": self._vector_store.info(),
                "errors": parse_errors,
            }

        result = {
            "status": "ok",
            "message": "文档解析与写入完成",
            "chunk_count": len(chunks),
            "inserted_vectors": inserted,
            "documents": list({chunk.document_id for chunk in chunks}),
            "chunks_preview": [
                {**chunk.metadata, "text": chunk.text[:120]} for chunk in chunks[:5]
            ],
            "vector_store": self._vector_store.info(),
        }
        
        if document_versions:
            result["versions"] = document_versions
        
        return result

    def remove_documents(
        self,
        document_ids: Iterable[str],
        soft_delete: bool = True,
        version: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        删除文档（支持软删除和版本控制）。
        
        Args:
            document_ids: 文档ID列表
            soft_delete: 是否软删除（True：标记为deleted，False：物理删除）
            version: 指定版本（None表示删除所有版本）
        """
        doc_ids = list(document_ids)
        
        if soft_delete:
            # 软删除：标记版本为deleted，并从向量库中删除
            for doc_id in doc_ids:
                self._version_manager.soft_delete(doc_id, version)
            removed = self._vector_store.delete_documents(doc_ids)
        else:
            # 物理删除：从向量库和版本管理中完全删除
            removed = self._vector_store.delete_documents(doc_ids)
            # 注意：版本管理中的历史记录保留，仅标记为deleted
        
        return {
            "status": "ok",
            "removed_vectors": removed,
            "soft_delete": soft_delete,
            "vector_store": self._vector_store.info(),
        }

    def reset_vector_store(self) -> Dict[str, Any]:
        self._vector_store.drop()
        return {
            "status": "ok",
            "message": "向量库已重置",
            "vector_store": self._vector_store.info(),
        }

    def describe_vector_store(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "vector_store": self._vector_store.info(),
        }

    def query(
        self,
        question: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        save_report: bool = True,
        version: Optional[int] = None,
        use_feedback: bool = True,
    ) -> Dict[str, Any]:
        """
        执行混合检索：语义相似度 + 元数据过滤 + 关键词过滤。
        
        Args:
            question: 用户问题
            filters: 过滤条件字典，格式：
                {
                    "metadata": {"document_id": "xxx", "extension": ".pdf"},
                    "must_include": ["关键词1", "关键词2"],
                    "must_not_include": ["排除词"],
                    "document_weights": {"doc_id": 1.5}
                }
            top_k: 返回TopK结果（覆盖配置）
            save_report: 是否保存检索报告
        
        Returns:
            检索结果字典，包含results和report
        """
        # 解析过滤条件
        query_filters = QueryFilters()
        if filters:
            query_filters.metadata_filters = filters.get("metadata") or {}
        else:
            query_filters.metadata_filters = {}
        
        # 添加版本过滤
        if version is not None:
            query_filters.metadata_filters["version"] = version
        # 注意：不强制过滤status，因为旧数据可能没有这个字段
        # 如果需要过滤，可以在filters中明确指定
        
        # 添加反馈权重（如果启用）
        if use_feedback:
            feedback_weights = self._feedback_manager.get_document_weights()
            if feedback_weights:
                # 合并用户指定的权重和反馈权重
                user_weights = filters.get("document_weights", {}) if filters else {}
                merged_weights = {**feedback_weights, **user_weights}
                query_filters.document_weights = merged_weights
        
        if filters:
            query_filters.must_include = filters.get("must_include")
            query_filters.must_not_include = filters.get("must_not_include")
            if not use_feedback or "document_weights" not in filters:
                # 如果用户明确指定了权重且未启用反馈，使用用户权重
                query_filters.document_weights = filters.get("document_weights")

        # 执行检索
        results, report = self._retriever.retrieve(question, query_filters, top_k=top_k)

        # 保存报告（如果配置了输出目录）
        if save_report and self.config.retrieval.report_output_dir:
            report_path = Path(self.config.retrieval.report_output_dir) / f"retrieval_report_{int(time.time())}.json"
            self._retriever.save_report(report, report_path)

        # 将RetrievalReport对象转换为字典
        from dataclasses import asdict
        report_dict = asdict(report) if hasattr(report, "__dataclass_fields__") else report

        return {
            "status": "ok",
            "question": question,
            "results": [
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "text": r.text,
                    "similarity_score": r.similarity_score,
                    "metadata": r.metadata,
                }
                for r in results
            ],
            "report": report_dict,  # 包含报告信息（字典格式）
        }

    def generate_answer(
        self,
        question: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        save_output: bool = True,
    ) -> Dict[str, Any]:
        """
        生成答案：检索 + Google搜索 + LLM生成。
        
        Args:
            question: 用户问题
            filters: 检索过滤条件（同query方法）
            top_k: 检索TopK（覆盖配置）
            save_output: 是否保存答案到文件
        
        Returns:
            答案字典，包含answer、citations等信息
        """
        # 1. 执行检索
        query_result = self.query(question, filters=filters, top_k=top_k, save_report=False)
        retrieval_results = [
            RetrievalResult(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                text=r["text"],
                metadata=r["metadata"],
                similarity_score=r["similarity_score"],
            )
            for r in query_result["results"]
        ]
        
        # 计算检索质量指标（从query_result中提取report信息）
        report_dict = query_result.get("report", {})
        retrieval_metrics = self._calculate_retrieval_metrics(retrieval_results, report_dict)
        
        # 2. 生成答案
        generated = self._answer_generator.generate(
            question=question,
            retrieval_results=retrieval_results,
            num_google_results=self.config.answer.num_google_results,
        )
        
        # 3. 保存答案到文件（如果配置了输出目录）
        output_path: Optional[Path] = None
        if save_output and self.config.answer.output_dir:
            timestamp = int(time.time())
            filename = f"enhanced_answer_{timestamp}.{self.config.answer.output_format}"
            output_path = Path(self.config.answer.output_dir) / filename
            self._answer_generator.save_answer(
                answer=generated,
                question=question,
                output_path=output_path,
                format=self.config.answer.output_format,
                retrieval_metrics=retrieval_metrics,  # 传递评估指标
            )
        
        return {
            "status": "ok",
            "question": question,
            "answer": generated.answer,
            "model": generated.model,
            "citations": [
                {
                    "source_type": c.source_type,
                    "source_id": c.source_id,
                    "text": c.text[:200] + "..." if len(c.text) > 200 else c.text,
                    "metadata": c.metadata,
                    "confidence": c.confidence,
                }
                for c in generated.citations
            ],
            "usage": generated.usage,
            "retrieval_metrics": retrieval_metrics,  # 添加检索质量指标
            "output_file": str(output_path) if output_path else None,
        }
    
    def _calculate_retrieval_metrics(
        self,
        retrieval_results: List[RetrievalResult],
        report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """计算检索质量指标"""
        if not retrieval_results:
            return {
                "retrieval_count": 0,
                "average_similarity": 0.0,
                "max_similarity": 0.0,
                "min_similarity": 0.0,
                "response_time_ms": report.get("elapsed_ms", 0.0),
            }
        
        similarities = [r.similarity_score for r in retrieval_results]
        
        return {
            "retrieval_count": len(retrieval_results),
            "average_similarity": round(sum(similarities) / len(similarities), 4),
            "max_similarity": round(max(similarities), 4),
            "min_similarity": round(min(similarities), 4),
            "response_time_ms": round(report.get("elapsed_ms", 0.0), 2),
            "top_similarity": round(similarities[0] if similarities else 0.0, 4),  # 最高相似度（第一个结果）
        }
    
    def add_feedback(
        self,
        chunk_id: str,
        document_id: str,
        feedback_type: str,
        rating: Optional[int] = None,
        user_id: Optional[str] = None,
        query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """添加用户反馈"""
        feedback = self._feedback_manager.add_feedback(
            chunk_id=chunk_id,
            document_id=document_id,
            feedback_type=feedback_type,
            rating=rating,
            user_id=user_id,
            query=query,
            metadata=metadata,
        )
        return {
            "status": "ok",
            "feedback": {
                "chunk_id": feedback.chunk_id,
                "document_id": feedback.document_id,
                "feedback_type": feedback.feedback_type,
                "rating": feedback.rating,
                "timestamp": feedback.timestamp,
            },
        }
    
    def get_document_version(self, document_id: str, version: Optional[int] = None) -> Dict[str, Any]:
        """获取文档版本信息"""
        doc_version = self._version_manager.get_version(document_id, version)
        if not doc_version:
            return {
                "status": "not_found",
                "message": f"文档 {document_id} 版本 {version} 不存在",
            }
        
        return {
            "status": "ok",
            "document_id": doc_version.document_id,
            "version": doc_version.version,
            "file_path": doc_version.file_path,
            "file_hash": doc_version.file_hash,
            "created_at": doc_version.created_at,
            "vector_count": doc_version.vector_count,
            "status": doc_version.status,
        }
    
    def list_document_versions(self, document_id: str) -> Dict[str, Any]:
        """列出文档的所有版本"""
        versions = self._version_manager.list_versions(document_id)
        return {
            "status": "ok",
            "document_id": document_id,
            "versions": [
                {
                    "version": v.version,
                    "file_path": v.file_path,
                    "created_at": v.created_at,
                    "vector_count": v.vector_count,
                    "status": v.status,
                }
                for v in versions
            ],
        }

