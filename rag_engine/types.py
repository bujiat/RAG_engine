"""
通用数据模型定义。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class ParsedDocument:
    document_id: str
    source_path: Path
    content: str
    metadata: Dict[str, Any]


@dataclass
class DocumentChunk:
    document_id: str
    chunk_id: str
    text: str
    metadata: Dict[str, Any]

