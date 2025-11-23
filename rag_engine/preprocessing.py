"""
文档预处理：清洗、分块、元数据补全。
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import PreprocessConfig
from .types import DocumentChunk, ParsedDocument


class PreprocessPipeline:
    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "。",  # 中文句号
                "!",
                "?",
                ";",
                "；",
                " ",
            ],
        )
        self._remove_patterns = [re.compile(pat, flags=re.IGNORECASE) for pat in config.remove_patterns]

    def run(self, document: ParsedDocument) -> List[DocumentChunk]:
        cleaned = self._clean_text(document.content)
        
        # 如果清洗后内容为空，返回空列表
        if not cleaned or not cleaned.strip():
            return []
        
        chunks = self.splitter.split_text(cleaned)
        
        # 过滤掉过短的chunk（可能是噪声）
        chunks = [chunk for chunk in chunks if len(chunk.strip()) > 10]

        now = datetime.utcnow().isoformat()
        result: List[DocumentChunk] = []

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{document.document_id}-{idx}"
            metadata = {
                **document.metadata,
                "chunk_index": idx,
                "chunk_size": len(chunk),
                "generated_at": now,
                "document_id": document.document_id,
            }
            result.append(
                DocumentChunk(
                    document_id=document.document_id,
                    chunk_id=chunk_id,
                    text=chunk,
                    metadata=metadata,
                )
            )
        return result

    def _clean_text(self, text: str) -> str:
        lines = text.splitlines()
        cleaned_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if any(pattern.match(stripped) for pattern in self._remove_patterns):
                continue
            cleaned_lines.append(stripped)
        deduplicated = self._deduplicate_lines(cleaned_lines)
        return "\n".join(deduplicated)

    @staticmethod
    def _deduplicate_lines(lines: Iterable[str]) -> List[str]:
        seen = set()
        result: List[str] = []
        for line in lines:
            if line in seen:
                continue
            seen.add(line)
            result.append(line)
        return result

