"""
离线评估脚本：计算相关性、响应时间等指标。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class EvaluationResult:
    """评估结果"""
    query: str
    expected_document_ids: List[str]  # 期望匹配的文档ID
    actual_results: List[Dict[str, Any]]  # 实际检索结果
    response_time_ms: float
    precision_at_k: float  # TopK精确率
    recall_at_k: float  # TopK召回率
    average_similarity: float  # 平均相似度
    timestamp: str


class Evaluator:
    """评估器：计算检索质量指标"""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_query(
        self,
        query: str,
        expected_document_ids: List[str],
        actual_results: List[Dict[str, Any]],
        response_time_ms: float,
    ) -> EvaluationResult:
        """
        评估单个查询。
        
        Args:
            query: 查询文本
            expected_document_ids: 期望匹配的文档ID列表
            actual_results: 实际检索结果（包含document_id和similarity_score）
            response_time_ms: 响应时间（毫秒）
        """
        # 计算精确率（Precision@K）
        if not actual_results:
            precision = 0.0
        else:
            relevant_count = sum(
                1 for r in actual_results
                if r.get("document_id") in expected_document_ids
            )
            precision = relevant_count / len(actual_results)

        # 计算召回率（Recall@K）
        if not expected_document_ids:
            recall = 1.0 if not actual_results else 0.0
        else:
            retrieved_ids = {r.get("document_id") for r in actual_results}
            matched_count = sum(1 for doc_id in expected_document_ids if doc_id in retrieved_ids)
            recall = matched_count / len(expected_document_ids)

        # 计算平均相似度
        if actual_results:
            similarities = [r.get("similarity_score", 0.0) for r in actual_results]
            avg_similarity = sum(similarities) / len(similarities)
        else:
            avg_similarity = 0.0

        return EvaluationResult(
            query=query,
            expected_document_ids=expected_document_ids,
            actual_results=actual_results,
            response_time_ms=response_time_ms,
            precision_at_k=precision,
            recall_at_k=recall,
            average_similarity=avg_similarity,
            timestamp=datetime.utcnow().isoformat(),
        )

    def evaluate_batch(
        self,
        test_cases: List[Dict[str, Any]],
        query_func,
    ) -> Dict[str, Any]:
        """
        批量评估。
        
        Args:
            test_cases: 测试用例列表，每个用例包含：
                - query: 查询文本
                - expected_document_ids: 期望匹配的文档ID列表
            query_func: 查询函数，签名：query_func(query: str) -> Dict[str, Any]
        """
        results: List[EvaluationResult] = []
        total_time = 0.0

        for i, test_case in enumerate(test_cases):
            query = test_case["query"]
            expected_doc_ids = test_case.get("expected_document_ids", [])

            # 执行查询并计时
            start_time = time.time()
            query_result = query_func(query)
            elapsed_ms = (time.time() - start_time) * 1000
            total_time += elapsed_ms

            # 提取结果
            actual_results = query_result.get("results", [])

            # 评估
            eval_result = self.evaluate_query(
                query=query,
                expected_document_ids=expected_doc_ids,
                actual_results=actual_results,
                response_time_ms=elapsed_ms,
            )
            results.append(eval_result)

            print(f"评估进度: {i+1}/{len(test_cases)} - 查询: {query[:50]}...")

        # 计算总体指标
        avg_precision = sum(r.precision_at_k for r in results) / len(results) if results else 0.0
        avg_recall = sum(r.recall_at_k for r in results) / len(results) if results else 0.0
        avg_similarity = sum(r.average_similarity for r in results) / len(results) if results else 0.0
        avg_response_time = total_time / len(test_cases) if test_cases else 0.0

        # 生成报告
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "total_queries": len(test_cases),
            "summary": {
                "average_precision_at_k": round(avg_precision, 4),
                "average_recall_at_k": round(avg_recall, 4),
                "average_similarity": round(avg_similarity, 4),
                "average_response_time_ms": round(avg_response_time, 2),
                "total_time_ms": round(total_time, 2),
            },
            "results": [asdict(r) for r in results],
        }

        # 保存报告
        report_path = self.output_dir / f"evaluation_report_{int(time.time())}.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\n评估完成！报告已保存到: {report_path}")
        print(f"平均精确率: {avg_precision:.2%}")
        print(f"平均召回率: {avg_recall:.2%}")
        print(f"平均相似度: {avg_similarity:.4f}")
        print(f"平均响应时间: {avg_response_time:.2f}ms")

        return report

