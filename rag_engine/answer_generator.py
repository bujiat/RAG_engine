"""
答案生成模块：融合检索结果和外部数据，生成结构化回答。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .google_search import GoogleSearchClient, GoogleSearchResult
from .llm_provider import BaseLLMProvider, LLMResponse
from .retrieval import RetrievalResult


@dataclass
class AnswerCitation:
    """答案引用来源"""
    source_type: str  # "retrieval" 或 "google_search"
    source_id: str  # chunk_id 或 search_result的索引
    text: str  # 引用的文本片段
    metadata: Dict[str, Any]  # 元数据（文档名、链接等）
    confidence: float  # 置信度（0-1）


@dataclass
class GeneratedAnswer:
    """生成的答案"""
    answer: str  # 答案内容
    citations: List[AnswerCitation]  # 引用来源
    model: str  # 使用的LLM模型
    usage: Optional[Dict[str, Any]] = None  # LLM使用统计


class AnswerGenerator:
    """
    答案生成器：融合检索结果和Google搜索结果，调用LLM生成结构化回答。
    """

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        google_search_client: Optional[GoogleSearchClient] = None,
        enable_google_search: bool = True,
    ) -> None:
        """
        初始化答案生成器。
        
        Args:
            llm_provider: LLM提供商
            google_search_client: Google搜索客户端（可选）
            enable_google_search: 是否启用Google搜索
        """
        self.llm_provider = llm_provider
        self.google_search_client = google_search_client
        self.enable_google_search = enable_google_search and google_search_client is not None

    def generate(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
        num_google_results: int = 3,
    ) -> GeneratedAnswer:
        """
        生成答案。
        
        Args:
            question: 用户问题
            retrieval_results: 检索到的文档片段
            num_google_results: Google搜索结果数量
        
        Returns:
            生成的答案对象
        """
        # 1. 优先使用知识库：如果知识库有结果，直接使用（不调用Google搜索）
        if retrieval_results:
            try:
                prompt = self._build_prompt(question, retrieval_results, [])
                llm_response = self.llm_provider.generate(prompt)
                citations = self._extract_citations(retrieval_results, [])
                return GeneratedAnswer(
                    answer=llm_response.content,
                    citations=citations,
                    model=llm_response.model,
                    usage=llm_response.usage,
                )
            except Exception as e:
                # LLM调用失败，返回基于检索结果的简单回答
                error_msg = str(e)
                if "quota" in error_msg.lower() or "429" in error_msg:
                    # API配额不足，返回基于检索结果的回答
                    answer_parts = [
                        "基于知识库检索结果，以下是相关信息：\n",
                    ]
                    for i, result in enumerate(retrieval_results[:3], 1):
                        answer_parts.append(f"### 片段 {i}\n")
                        answer_parts.append(f"{result.text}\n")
                        answer_parts.append(f"*来源：{result.metadata.get('filename', '未知')}*\n\n")
                    
                    answer_parts.append("\n---\n")
                    answer_parts.append("*注意：由于LLM API配额限制，无法生成完整回答。请检查API配额或使用Mock模式。*")
                    
                    return GeneratedAnswer(
                        answer="".join(answer_parts),
                        citations=self._extract_citations(retrieval_results, []),
                        model="retrieval-only",
                        usage=None,
                    )
                else:
                    # 其他错误，重新抛出
                    raise
        
        # 2. 知识库没有结果，尝试Google搜索
        google_results: List[GoogleSearchResult] = []
        if self.enable_google_search:
            try:
                google_results = self.google_search_client.search(
                    query=question,
                    num_results=num_google_results,
                )
            except Exception as e:
                print(f"Warning: Google Search failed: {e}")

        # 3. 如果Google搜索也没有结果，返回提示信息
        if not google_results:
            return GeneratedAnswer(
                answer="抱歉，在知识库和外部搜索中都没有找到相关信息。\n\n建议：\n1. 检查问题是否准确\n2. 确认知识库中是否包含相关内容\n3. 尝试使用不同的关键词查询",
                citations=[],
                model="none",
                usage=None,
            )

        # 4. 使用Google搜索结果生成答案
        prompt = self._build_prompt(question, [], google_results)
        llm_response = self.llm_provider.generate(prompt)
        citations = self._extract_citations([], google_results)

        return GeneratedAnswer(
            answer=llm_response.content,
            citations=citations,
            model=llm_response.model,
            usage=llm_response.usage,
        )

    def _build_prompt(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
        google_results: List[GoogleSearchResult],
    ) -> str:
        """构建LLM prompt"""
        prompt_parts = [
            "# 任务",
            "基于以下上下文信息回答用户问题。",
            "优先使用知识库中的信息，如果知识库中没有相关信息，再使用外部搜索结果。",
            "如果所有信息都不足以回答问题，请明确说明。",
            "请提供结构化的回答，并在适当位置标注引用来源。",
            "",
            "## 用户问题",
            question,
            "",
        ]

        # 添加检索到的文档片段（优先使用知识库）
        if retrieval_results:
            prompt_parts.extend([
                "## 知识库检索结果",
                "以下是从知识库中检索到的相关文档片段（优先使用这些信息）：",
                "",
            ])
            for i, result in enumerate(retrieval_results, 1):
                metadata_info = self._format_metadata(result.metadata)
                prompt_parts.extend([
                    f"### 片段 {i} [来源: {metadata_info}]",
                    f"相似度分数: {result.similarity_score:.4f}",
                    f"内容:\n{result.text}",
                    "",
                ])
        else:
            # 知识库中没有相关信息
            prompt_parts.extend([
                "## 知识库检索结果",
                "⚠️ 知识库中没有找到相关信息。",
                "",
            ])

        # 添加Google搜索结果（仅在知识库信息不足时使用）
        if google_results:
            if not retrieval_results:
                prompt_parts.extend([
                    "## 外部搜索结果",
                    "由于知识库中没有相关信息，以下是从Google搜索获取的信息：",
                    "",
                ])
            else:
                prompt_parts.extend([
                    "## 外部搜索结果（补充信息）",
                    "以下是从Google搜索获取的补充信息：",
                    "",
                ])
            for i, result in enumerate(google_results, 1):
                prompt_parts.extend([
                    f"### 搜索结果 {i}",
                    f"标题: {result.title}",
                    f"链接: {result.link}",
                    f"摘要: {result.snippet}",
                    "",
                ])

        prompt_parts.extend([
            "## 要求",
            "1. 优先使用知识库中的信息回答问题。",
            "2. 如果知识库中没有相关信息，可以使用外部搜索结果。",
            "3. 在回答中标注引用来源（如：根据[片段1]和[搜索结果1]...）。",
            "4. 如果所有信息都不足以回答问题，请明确说明需要哪些额外信息。",
            "5. 使用Markdown格式输出，保持结构清晰。",
            "",
            "## 回答",
        ])

        return "\n".join(prompt_parts)

    def _format_metadata(self, metadata: Dict[str, Any]) -> str:
        """格式化元数据为可读字符串"""
        parts = []
        if "filename" in metadata:
            parts.append(f"文件: {metadata['filename']}")
        if "page" in metadata:
            page = metadata["page"]
            if page is not None and page >= 0:
                parts.append(f"页码: {page + 1}")  # 显示时从1开始，存储时从0开始
            else:
                parts.append(f"页码: 未知")
        if "document_id" in metadata:
            parts.append(f"文档ID: {metadata['document_id'][:8]}...")
        return " | ".join(parts) if parts else "未知来源"
    
    @staticmethod
    def _truncate_text_smart(text: str, max_length: int = 300) -> str:
        """
        智能截断文本：按单词边界或句子边界截断，避免切断单词。
        
        Args:
            text: 待截断的文本
            max_length: 最大长度（字符数）
        
        Returns:
            截断后的文本
        """
        if len(text) <= max_length:
            return text
        
        # 先尝试在句子边界截断
        truncated = text[:max_length]
        
        # 查找最后一个句号、问号、感叹号（英文和中文）
        sentence_endings = ['. ', '。', '! ', '！', '? ', '？', '\n']
        last_sentence_end = -1
        
        for ending in sentence_endings:
            pos = truncated.rfind(ending)
            if pos > max_length * 0.7:  # 在70%位置之后才考虑截断
                last_sentence_end = max(last_sentence_end, pos + len(ending))
        
        if last_sentence_end > 0:
            return text[:last_sentence_end].strip() + "..."
        
        # 如果没有找到句子边界，尝试在单词边界截断（针对英文）
        # 查找最后一个空格
        last_space = truncated.rfind(' ')
        if last_space > max_length * 0.8:  # 在80%位置之后才考虑截断
            return text[:last_space].strip() + "..."
        
        # 如果都不行，直接截断（但尽量避免在单词中间）
        # 查找最后一个非字母数字字符
        for i in range(max_length - 1, max(int(max_length * 0.9), 0), -1):
            if not text[i].isalnum():
                return text[:i + 1].strip() + "..."
        
        # 最后的选择：直接截断
        return truncated.strip() + "..."

    def _extract_citations(
        self,
        retrieval_results: List[RetrievalResult],
        google_results: List[GoogleSearchResult],
    ) -> List[AnswerCitation]:
        """提取引用来源"""
        citations: List[AnswerCitation] = []

        # 添加检索结果的引用
        for result in retrieval_results:
            # 按单词边界截断文本，避免切断单词
            preview_text = self._truncate_text_smart(result.text, max_length=300)
            
            citations.append(
                AnswerCitation(
                    source_type="retrieval",
                    source_id=result.chunk_id,
                    text=preview_text,
                    metadata={
                        "document_id": result.document_id,
                        "filename": result.metadata.get("filename", "未知"),
                        "page": result.metadata.get("page", -1),  # 使用-1表示未知，而不是"未知"
                        "similarity_score": result.similarity_score,
                    },
                    confidence=max(0.0, min(result.similarity_score, 1.0)),  # 确保置信度在0-1之间
                )
            )

        # 添加Google搜索结果的引用
        for i, result in enumerate(google_results):
            citations.append(
                AnswerCitation(
                    source_type="google_search",
                    source_id=f"google_{i}",
                    text=result.snippet,
                    metadata={
                        "title": result.title,
                        "link": result.link,
                        "display_link": result.display_link,
                    },
                    confidence=0.7,  # Google搜索结果默认置信度
                )
            )

        return citations

    def save_answer(
        self,
        answer: GeneratedAnswer,
        question: str,
        output_path: Path,
        format: str = "markdown",
        retrieval_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        保存生成的答案到文件。
        
        Args:
            answer: 生成的答案
            question: 用户问题
            output_path: 输出文件路径
            format: 输出格式（"markdown" 或 "json"）
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "markdown":
            self._save_markdown(answer, question, output_path, retrieval_metrics)
        elif format == "json":
            self._save_json(answer, question, output_path, retrieval_metrics)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _save_markdown(
        self,
        answer: GeneratedAnswer,
        question: str,
        output_path: Path,
        retrieval_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """保存为Markdown格式"""
        lines = [
            "# 生成的答案",
            "",
            f"**问题**: {question}",
            "",
            f"**模型**: {answer.model}",
            "",
        ]
        
        # 添加检索质量评估信息
        if retrieval_metrics:
            lines.extend([
                "---",
                "",
                "## 检索质量评估",
                "",
                f"- **检索结果数量**: {retrieval_metrics.get('retrieval_count', 0)}",
                f"- **平均相似度**: {retrieval_metrics.get('average_similarity', 0.0):.4f}",
                f"- **最高相似度**: {retrieval_metrics.get('max_similarity', 0.0):.4f}",
                f"- **最低相似度**: {retrieval_metrics.get('min_similarity', 0.0):.4f}",
                f"- **Top1相似度**: {retrieval_metrics.get('top_similarity', 0.0):.4f}",
                f"- **响应时间**: {retrieval_metrics.get('response_time_ms', 0.0):.2f}ms",
                "",
            ])
        
        lines.extend([
            "---",
            "",
            "## 答案",
            "",
            answer.answer,
            "",
            "---",
            "",
            "## 引用来源",
            "",
        ])

        for i, citation in enumerate(answer.citations, 1):
            lines.extend([
                f"### 引用 {i}",
                f"- **来源类型**: {citation.source_type}",
                f"- **置信度**: {citation.confidence:.2%}",
                "",
            ])

            if citation.source_type == "retrieval":
                page = citation.metadata.get('page', -1)
                page_display = f"{page + 1}" if page is not None and page >= 0 else "未知"
                lines.extend([
                    f"- **文档**: {citation.metadata.get('filename', '未知')}",
                    f"- **页码**: {page_display}",
                    f"- **相似度**: {citation.metadata.get('similarity_score', 0):.4f}",
                ])
            elif citation.source_type == "google_search":
                lines.extend([
                    f"- **标题**: {citation.metadata.get('title', '未知')}",
                    f"- **链接**: {citation.metadata.get('link', '未知')}",
                ])

            lines.extend([
                f"- **内容片段**:",
                f"```",
                citation.text[:300] + "..." if len(citation.text) > 300 else citation.text,
                "```",
                "",
            ])

        if answer.usage:
            lines.extend([
                "---",
                "",
                "## LLM使用统计",
                "",
                f"- **Prompt Tokens**: {answer.usage.get('prompt_tokens', 'N/A')}",
                f"- **Completion Tokens**: {answer.usage.get('completion_tokens', 'N/A')}",
                f"- **Total Tokens**: {answer.usage.get('total_tokens', 'N/A')}",
                "",
            ])

        with output_path.open("w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _save_json(
        self,
        answer: GeneratedAnswer,
        question: str,
        output_path: Path,
        retrieval_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """保存为JSON格式"""
        data = {
            "question": question,
            "answer": answer.answer,
            "model": answer.model,
            "citations": [
                {
                    "source_type": c.source_type,
                    "source_id": c.source_id,
                    "text": c.text,
                    "metadata": c.metadata,
                    "confidence": c.confidence,
                }
                for c in answer.citations
            ],
            "usage": answer.usage,
        }
        
        # 添加检索质量评估信息
        if retrieval_metrics:
            data["retrieval_metrics"] = retrieval_metrics

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

