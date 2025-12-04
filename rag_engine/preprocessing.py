"""
文档预处理：清洗、分块、元数据补全。
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import numpy as np

from .config import PreprocessConfig
from .embeddings import EmbeddingProvider
from .types import DocumentChunk, ParsedDocument


# 检查环境变量，如果设置了 SKIP_TORCH，则使用简单的文本分割器
SKIP_TORCH = os.getenv("RAG_SKIP_TORCH", "").lower() in ("1", "true", "yes")


class SimpleTextSplitter:
    """简单的文本分割器，不依赖 torch"""
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "。", "! ", "！", "? ", "？", " ", ""]
    
    def split_text(self, text: str) -> List[str]:
        """简单的文本分割"""
        if not text or not text.strip():
            return []
        
        chunks = []
        current_chunk = ""
        
        # 按分隔符分割
        for separator in self.separators:
            if separator in text:
                parts = text.split(separator)
                break
        else:
            parts = [text]
        
        for part in parts:
            part_text = part + (separator if separator else "")
            
            # 如果当前chunk加上新部分不超过限制，就合并
            if len(current_chunk) + len(part_text) <= self.chunk_size:
                current_chunk += part_text
            else:
                # 保存当前chunk
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # 如果单个部分就超过限制，强制分割
                if len(part_text) > self.chunk_size:
                    # 按字符强制分割
                    for i in range(0, len(part_text), self.chunk_size - self.chunk_overlap):
                        chunk = part_text[i:i + self.chunk_size]
                        if chunk.strip():
                            chunks.append(chunk.strip())
                    current_chunk = ""
                else:
                    current_chunk = part_text
        
        # 添加最后一个chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # 处理overlap
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped_chunks = []
            for i in range(len(chunks)):
                chunk = chunks[i]
                
                # 添加前一个chunk的尾部
                if i > 0:
                    prev_chunk = chunks[i - 1]
                    overlap_text = prev_chunk[-self.chunk_overlap:]
                    chunk = overlap_text + "\n\n" + chunk
                
                # 添加后一个chunk的头部
                if i < len(chunks) - 1:
                    next_chunk = chunks[i + 1]
                    overlap_text = next_chunk[:self.chunk_overlap]
                    chunk = chunk + "\n\n" + overlap_text
                
                overlapped_chunks.append(chunk)
            chunks = overlapped_chunks
        
        return chunks


class SemanticTextSplitter:
    """
    基于语义相似度的文本分段器。
    
    工作原理：
    1. 先用字符分段作为基础分段
    2. 计算相邻chunk的语义相似度
    3. 合并高相似度的chunk（保持语义完整性）
    4. 确保不超过最大长度
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        similarity_threshold: float = 0.7,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold
        
        # 延迟导入 RecursiveCharacterTextSplitter，避免模块级别触发 torch
        if SKIP_TORCH:
            self.base_splitter = SimpleTextSplitter(
                chunk_size=max(chunk_size * 3, 1200),
                chunk_overlap=chunk_overlap,
            )
        else:
            try:
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                base_chunk_size = max(chunk_size * 3, 1200)
                self.base_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=base_chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=[
                        "\n\n",
                        "\n",
                        ". ",
                        "。",
                        "! ",
                        "！",
                        "? ",
                        "？",
                        " ",
                        "",
                    ],
                )
            except Exception:
                # 如果导入失败，使用简单分割器
                self.base_splitter = SimpleTextSplitter(
                    chunk_size=max(chunk_size * 3, 1200),
                    chunk_overlap=chunk_overlap,
                )

    def split(self, text: str) -> List[str]:
        """
        语义分段主流程。
        
        Args:
            text: 待分段文本
        
        Returns:
            分段后的文本列表
        """
        if not text or not text.strip():
            return []
        
        # 1. 基础字符分段
        if isinstance(self.base_splitter, SimpleTextSplitter):
            base_chunks = self.base_splitter.split_text(text)
        else:
            base_chunks = self.base_splitter.split_text(text)
        
        if len(base_chunks) <= 1:
            return base_chunks
        
        # 2. 计算相邻chunk的语义相似度
        embeddings = self.embedding_provider.embed_documents(base_chunks)
        
        # 3. 合并相似度高的chunk
        merged_chunks = []
        i = 0
        while i < len(base_chunks):
            current_chunk = base_chunks[i]
            current_emb = embeddings[i]
            
            # 尝试合并后续相似的chunk
            j = i + 1
            while j < len(base_chunks):
                next_chunk = base_chunks[j]
                next_emb = embeddings[j]
                
                # 计算相似度
                similarity = np.dot(current_emb, next_emb) / (
                    np.linalg.norm(current_emb) * np.linalg.norm(next_emb)
                )
                
                # 如果相似度高且合并后不超过最大长度，则合并
                merged_text = current_chunk + "\n\n" + next_chunk
                if similarity >= self.similarity_threshold and len(merged_text) <= self.chunk_size * 2:
                    current_chunk = merged_text
                    # 更新嵌入向量（简单的平均值）
                    current_emb = (np.array(current_emb) + np.array(next_emb)) / 2
                    j += 1
                else:
                    break
            
            merged_chunks.append(current_chunk)
            i = j
        
        # 4. 确保每个chunk不超过最大长度（如果超过，再次分段）
        final_chunks = []
        for chunk in merged_chunks:
            if len(chunk) <= self.chunk_size:
                final_chunks.append(chunk)
            else:
                # 超长chunk，再次分段
                if isinstance(self.base_splitter, SimpleTextSplitter):
                    sub_chunks = self.base_splitter.split_text(chunk)
                else:
                    sub_chunks = self.base_splitter.split_text(chunk)
                final_chunks.extend(sub_chunks)
        
        # 5. 处理overlap（在相邻chunk之间添加重叠）
        if self.chunk_overlap > 0 and len(final_chunks) > 1:
            overlapped_chunks = []
            for i in range(len(final_chunks)):
                chunk = final_chunks[i]
                
                # 添加前一个chunk的尾部
                if i > 0:
                    prev_chunk = final_chunks[i - 1]
                    overlap_text = prev_chunk[-self.chunk_overlap:]
                    chunk = overlap_text + "\n\n" + chunk
                
                # 添加后一个chunk的头部
                if i < len(final_chunks) - 1:
                    next_chunk = final_chunks[i + 1]
                    overlap_text = next_chunk[:self.chunk_overlap]
                    chunk = chunk + "\n\n" + overlap_text
                
                overlapped_chunks.append(chunk)
            final_chunks = overlapped_chunks
        
        return final_chunks

    @staticmethod
    def _infer_page_number(chunk_text: str, chunk_start_pos: int, page_boundaries: List[Dict]) -> Optional[int]:
        """
        根据chunk在文档中的位置推断页码。
        
        Args:
            chunk_text: chunk文本
            chunk_start_pos: chunk在合并文档中的起始位置
            page_boundaries: 页面边界信息列表，每个元素包含 {"page": int, "start": int, "end": int}
        
        Returns:
            页码（从1开始），如果无法推断则返回None
        """
        if not page_boundaries:
            return None
        
        # 找到chunk所在的页面
        for boundary in page_boundaries:
            if boundary["start"] <= chunk_start_pos < boundary["end"]:
                return boundary["page"]
        
        # 如果没找到，返回最后一个页面
        return page_boundaries[-1]["page"] if page_boundaries else None


class PreprocessPipeline:
    """
    文档预处理流水线：清洗 → 分段 → 元数据补全。
    """

    def __init__(
        self,
        config: PreprocessConfig,
        embedding_provider: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.config = config
        self.embedding_provider = embedding_provider
        
        # 延迟导入 RecursiveCharacterTextSplitter，避免模块级别触发 torch
        if SKIP_TORCH:
            # 使用简单分割器
            self.char_splitter = SimpleTextSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        else:
            try:
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                self.char_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                    separators=[
                        "\n\n",
                        "\n",
                        ". ",
                        "。",
                        "! ",
                        "！",
                        "? ",
                        "？",
                        " ",
                        "",
                    ],
                )
            except Exception:
                # 如果导入失败，使用简单分割器
                self.char_splitter = SimpleTextSplitter(
                    chunk_size=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                )
        
        # 如果启用语义分段且有embedding_provider，创建语义分段器
        self.semantic_splitter: Optional[SemanticTextSplitter] = None
        if config.use_semantic_split and embedding_provider:
            self.semantic_splitter = SemanticTextSplitter(
                embedding_provider=embedding_provider,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                similarity_threshold=config.semantic_similarity_threshold,
            )

    def run(self, document: ParsedDocument) -> List[DocumentChunk]:
        """
        执行预处理流水线。
        
        Args:
            document: 解析后的文档对象
        
        Returns:
            预处理后的文档块列表
        """
        # 1. 清洗
        cleaned_text = self._clean_text(document.content)
        
        if not cleaned_text.strip():
            return []
        
        # 2. 分段
        if self.semantic_splitter:
            text_chunks = self.semantic_splitter.split(cleaned_text)
        else:
            if isinstance(self.char_splitter, SimpleTextSplitter):
                text_chunks = self.char_splitter.split_text(cleaned_text)
            else:
                text_chunks = self.char_splitter.split_text(cleaned_text)
        
        if not text_chunks:
            return []
        
        # 3. 构建 DocumentChunk 对象
        chunks = []
        page_boundaries = document.metadata.get("_page_boundaries", [])
        
        current_pos = 0
        for i, chunk_text in enumerate(text_chunks):
            # 推断页码
            page_number = None
            if page_boundaries:
                page_number = SemanticTextSplitter._infer_page_number(
                    chunk_text, current_pos, page_boundaries
                )
            
            # 构建chunk元数据
            chunk_metadata = {
                "chunk_index": i,
                "document_id": document.document_id,
                "chunk_size": len(chunk_text),
                "generated_at": datetime.now().isoformat(),
            }
            
            # 添加文档的原始元数据
            for key, value in document.metadata.items():
                if key not in ["_page_boundaries"]:  # 排除内部字段
                    chunk_metadata[key] = value
            
            # 添加页码信息
            if page_number is not None:
                chunk_metadata["page"] = page_number
            
            chunk = DocumentChunk(
                chunk_id=f"{document.document_id}_chunk_{i}",
                document_id=document.document_id,
                text=chunk_text,
                metadata=chunk_metadata,
            )
            chunks.append(chunk)
            
            current_pos += len(chunk_text) + 2  # +2 for "\n\n"
        
        return chunks

    def _clean_text(self, text: str) -> str:
        """清洗文本：移除多余空白、删除页眉页脚等。"""
        if not text:
            return ""
        
        lines = text.split("\n")
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                cleaned_lines.append("")
                continue
            
            # 检查是否需要移除（匹配remove_patterns）
            should_remove = False
            for pattern in self.config.remove_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    should_remove = True
                    break
            
            if not should_remove:
                cleaned_lines.append(line)
        
        # 合并并清理多余空行
        cleaned_text = "\n".join(cleaned_lines)
        cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)  # 最多保留两个连续换行
        
        return cleaned_text.strip()
