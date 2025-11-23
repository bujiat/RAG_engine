"""
混合检索模块：语义相似度 + 元数据过滤 + 关键词过滤。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .embeddings import EmbeddingProvider
from .vector_store import BaseVectorStore, RetrievalResult


@dataclass
class QueryFilters:
    """查询过滤条件"""
    # 元数据过滤
    metadata_filters: Dict[str, Any] | None = None
    # 关键词过滤
    must_include: List[str] | None = None  # 必须包含的关键词
    must_not_include: List[str] | None = None  # 必须不包含的关键词
    # 文档权重（用于后续排序）
    document_weights: Dict[str, float] | None = None


@dataclass
class RetrievalReport:
    """检索报告"""
    query: str
    timestamp: str
    elapsed_ms: float
    top_k: int
    total_candidates: int
    filtered_count: int
    results: List[Dict[str, Any]]
    filters_applied: Dict[str, Any]
    vector_store_info: Dict[str, Any]
    vector_store_version: str = "chroma-latest"


class HybridRetriever:
    """
    混合检索器：结合语义相似度、元数据过滤、关键词过滤。
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_provider: EmbeddingProvider,
        top_k: int = 5,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.top_k = top_k

    def retrieve(
        self,
        question: str,
        filters: QueryFilters | None = None,
        top_k: int | None = None,
    ) -> tuple[List[RetrievalResult], RetrievalReport]:
        """
        执行混合检索，返回结果和报告。
        
        Args:
            question: 用户问题
            filters: 过滤条件
            top_k: 返回TopK（覆盖默认值）
        
        Returns:
            (检索结果列表, 检索报告)
        """
        start_time = time.time()
        filters = filters or QueryFilters()
        top_k = top_k or self.top_k

        # 1. 将问题转换为向量
        query_embedding = self.embedding_provider.embed_query(question)

        # 2. 构建元数据过滤条件（Chroma格式）
        metadata_where = self._build_metadata_where(filters.metadata_filters)

        # 3. 执行语义相似度检索（扩大候选集，后续再过滤）
        # 为了确保有足够结果通过关键词过滤，先检索更多候选
        candidate_k = top_k * 3 if filters.must_include or filters.must_not_include else top_k
        candidates = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            metadata_filters=metadata_where,
        )

        # 4. 应用关键词过滤
        filtered_results = self._apply_keyword_filters(candidates, filters)
        
        # 4.5. 关键词匹配提升（如果查询包含关键词，提升匹配chunk的相似度）
        filtered_results = self._boost_keyword_matches(question, filtered_results)

        # 5. 应用文档权重（如果有）
        if filters.document_weights:
            filtered_results = self._apply_document_weights(filtered_results, filters.document_weights)

        # 6. 取TopK
        final_results = filtered_results[:top_k]

        # 7. 生成报告
        elapsed_ms = (time.time() - start_time) * 1000
        report = RetrievalReport(
            query=question,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            elapsed_ms=elapsed_ms,
            top_k=top_k,
            total_candidates=len(candidates),
            filtered_count=len(filtered_results),
            results=[
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "text": r.text[:200] + "..." if len(r.text) > 200 else r.text,
                    "similarity_score": round(r.similarity_score, 4),
                    "metadata": r.metadata,
                }
                for r in final_results
            ],
            filters_applied=asdict(filters),
            vector_store_info=self.vector_store.info(),
        )

        return final_results, report

    def _build_metadata_where(self, metadata_filters: Dict[str, Any] | None) -> Dict[str, Any] | None:
        """
        构建Chroma支持的where条件。
        
        Chroma支持的操作符：
        - $eq, $ne, $gt, $gte, $lt, $lte
        - $in, $nin
        - $and, $or
        """
        if not metadata_filters:
            return None

        where: Dict[str, Any] = {}
        for key, value in metadata_filters.items():
            if isinstance(value, (str, int, float, bool)):
                where[key] = {"$eq": value}
            elif isinstance(value, dict):
                # 已经是Chroma格式
                where[key] = value
            elif isinstance(value, list):
                where[key] = {"$in": value}
            else:
                where[key] = {"$eq": value}

        return where if where else None

    def _apply_keyword_filters(
        self,
        candidates: List[RetrievalResult],
        filters: QueryFilters,
    ) -> List[RetrievalResult]:
        """应用关键词过滤（必须包含/必须不包含）"""
        if not filters.must_include and not filters.must_not_include:
            return candidates

        filtered: List[RetrievalResult] = []
        for result in candidates:
            text_lower = result.text.lower()

            # 必须包含：所有关键词都必须出现
            if filters.must_include:
                if not all(keyword.lower() in text_lower for keyword in filters.must_include):
                    continue

            # 必须不包含：任何关键词都不能出现
            if filters.must_not_include:
                if any(keyword.lower() in text_lower for keyword in filters.must_not_include):
                    continue

            filtered.append(result)

        return filtered

    def _boost_keyword_matches(
        self,
        query: str,
        results: List[RetrievalResult],
        boost_factor: float = 0.5,
    ) -> List[RetrievalResult]:
        """
        关键词匹配提升：如果chunk中包含查询的关键词，提升相似度分数。
        
        这可以解决语义相似度低但实际包含相关内容的问题。
        """
        # 提取查询中的关键词（去除停用词和标点）
        query_lower = query.lower()
        # 简单提取：中文词和英文单词
        # 先尝试提取完整短语，再提取单个词
        keywords = []
        # 提取完整的中文短语（2-10个字符）
        phrases = re.findall(r'[\u4e00-\u9fa5]{2,10}', query_lower)
        keywords.extend(phrases)
        # 提取英文单词
        words = re.findall(r'[a-zA-Z]{2,}', query_lower)
        keywords.extend(words)
        # 去重
        keywords = list(dict.fromkeys(keywords))  # 保持顺序的去重
        
        if not keywords:
            return results
        
        boosted_results: List[RetrievalResult] = []
        for result in results:
            text_lower = result.text.lower()
            # 计算关键词匹配度
            matched_keywords = sum(1 for kw in keywords if kw in text_lower)
            match_ratio = matched_keywords / len(keywords) if keywords else 0
            
            # 如果匹配了关键词，提升相似度
            if match_ratio > 0:
                # 提升幅度：匹配比例 × boost_factor
                # 如果完全匹配所有关键词，给予更大的提升
                boost = match_ratio * boost_factor
                # 如果原分数是负数，提升幅度更大（帮助负数分数提升到正数）
                if result.similarity_score < 0:
                    # 对于负数，提升幅度更大，确保能提升到0以上
                    adjusted_score = result.similarity_score + boost * 1.5
                else:
                    adjusted_score = result.similarity_score + boost
            else:
                adjusted_score = result.similarity_score
            
            boosted_result = RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                text=result.text,
                metadata=result.metadata,
                similarity_score=adjusted_score,
            )
            boosted_results.append(boosted_result)
        
        # 按调整后的分数重新排序
        boosted_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return boosted_results

    def _apply_document_weights(
        self,
        results: List[RetrievalResult],
        document_weights: Dict[str, float],
    ) -> List[RetrievalResult]:
        """应用文档权重，调整相似度分数"""
        weighted_results: List[RetrievalResult] = []
        for result in results:
            doc_id = result.document_id
            weight = document_weights.get(doc_id, 1.0)
            # 创建新结果，调整相似度分数
            adjusted_score = result.similarity_score * weight
            weighted_result = RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                text=result.text,
                metadata=result.metadata,
                similarity_score=adjusted_score,
            )
            weighted_results.append(weighted_result)

        # 按调整后的分数重新排序
        weighted_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return weighted_results

    def save_report(self, report: RetrievalReport, output_path: Path) -> None:
        """保存检索报告为JSON"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(report), f, ensure_ascii=False, indent=2)
