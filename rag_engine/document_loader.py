"""
文档解析工具：支持 PDF、Word、Markdown。
延迟导入 langchain loaders 以避免 torch DLL 问题。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional

from langchain_core.documents import Document

from .types import ParsedDocument


class UnsupportedDocumentError(Exception):
    """当前解析器不支持的文件类型。"""


class DocumentParser:
    """文档解析器，延迟加载 langchain loaders 以避免 torch DLL 问题"""
    
    def __init__(self) -> None:
        self._loaders: Dict[str, Callable[[Path], List[Document]]] = {}
        self._loader_classes: Optional[Dict[str, type]] = None
    
    def _get_loaders(self) -> Dict[str, type]:
        """延迟导入 loaders，避免模块级别导入触发 torch"""
        if self._loader_classes is not None:
            return self._loader_classes
        
        try:
            from langchain_community.document_loaders import (
                Docx2txtLoader,
                PyPDFLoader,
                TextLoader,
                UnstructuredMarkdownLoader,
            )
            self._loader_classes = {
                "PyPDFLoader": PyPDFLoader,
                "Docx2txtLoader": Docx2txtLoader,
                "TextLoader": TextLoader,
                "UnstructuredMarkdownLoader": UnstructuredMarkdownLoader,
            }
            return self._loader_classes
        except Exception as e:
            # 如果导入失败（例如 torch DLL 问题），使用空的字典
            import warnings
            warnings.warn(
                f"无法加载 langchain_community document loaders: {e}。"
                f"文档解析功能将不可用。",
                UserWarning
            )
            self._loader_classes = {}
            return self._loader_classes
    
    def _ensure_loaders_initialized(self):
        """确保加载器已初始化（延迟到真正使用时）"""
        if self._loaders:
            return
        
        loader_classes = self._get_loaders()
        
        if loader_classes.get("PyPDFLoader"):
            self._loaders[".pdf"] = lambda path: loader_classes["PyPDFLoader"](str(path)).load()
        
        if loader_classes.get("Docx2txtLoader"):
            self._loaders[".docx"] = lambda path: loader_classes["Docx2txtLoader"](str(path)).load()
        
        if loader_classes.get("UnstructuredMarkdownLoader"):
            self._loaders[".md"] = lambda path: loader_classes["UnstructuredMarkdownLoader"](str(path)).load()
        
        if loader_classes.get("TextLoader"):
            self._loaders[".txt"] = lambda path: loader_classes["TextLoader"](str(path), encoding="utf-8").load()

    def parse(self, path: Path) -> ParsedDocument:
        # 延迟初始化加载器（只在真正使用时才导入）
        self._ensure_loaders_initialized()
        
        # 确保路径是绝对路径且存在
        if not path.is_absolute():
            path = path.resolve()
        
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        
        suffix = path.suffix.lower()
        loader_fn = self._loaders.get(suffix)
        if loader_fn is None:
            raise UnsupportedDocumentError(f"暂不支持的文件类型: {suffix}")

        documents = loader_fn(path)
        if not documents:
            raise ValueError(f"未能从文档中读取到内容: {path}")

        # 合并所有文档内容，同时保留页码信息
        content_parts = []
        page_boundaries = []  # 记录每页在合并内容中的位置
        current_position = 0
        
        for doc in documents:
            if doc.page_content and doc.page_content.strip():
                page_content = doc.page_content.strip()
                content_parts.append(page_content)
                
                # 记录页码和位置信息
                page_num = doc.metadata.get("page", len(page_boundaries))
                page_boundaries.append({
                    "page": page_num,
                    "start": current_position,
                    "end": current_position + len(page_content),
                })
                current_position += len(page_content) + 1  # +1 for newline
        
        content = "\n".join(content_parts)
        
        if not content or not content.strip():
            # 检测是否为扫描版PDF
            is_scanned = self._check_if_scanned_pdf(path, documents)
            if is_scanned:
                raise ValueError(
                    f"文档解析后内容为空: {path}\n"
                    f"检测到这是扫描版PDF（图片PDF），当前系统不支持OCR功能。\n"
                    f"扫描版PDF无法直接提取文本，需要使用OCR工具进行识别。"
                )
            else:
                raise ValueError(
                    f"文档解析后内容为空（可能是空白页或格式问题）: {path}"
                )
        document_id = self._build_document_id(path, content)

        merged_metadata = self._merge_metadata(path, documents)
        # 保存页码边界信息，用于后续分段时推断页码
        merged_metadata["_page_boundaries"] = page_boundaries

        return ParsedDocument(
            document_id=document_id,
            source_path=path,
            content=content,
            metadata=merged_metadata,
        )

    @staticmethod
    def _build_document_id(path: Path, content: str) -> str:
        """生成文档ID（基于文件路径和内容，不包含时间戳，便于版本控制）"""
        digest = hashlib.sha1()
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(content[:2000].encode("utf-8"))
        return digest.hexdigest()
    
    @staticmethod
    def _build_file_hash(path: Path, content: str) -> str:
        """生成文件哈希（用于检测文件是否变化）"""
        digest = hashlib.sha1()
        digest.update(str(path.stat().st_mtime_ns).encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
        digest.update(content[:5000].encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _check_if_scanned_pdf(path: Path, documents: List[Document]) -> bool:
        """检测PDF是否为扫描版（图片PDF）"""
        if path.suffix.lower() != ".pdf" or not documents:
            return False
        
        # 检查已加载的文档内容
        total_text = sum(len(doc.page_content.strip()) for doc in documents if doc.page_content)
        if len(documents) > 1 and total_text < len(documents) * 10:
            return True
        
        # 如果文档内容为空，用pypdf进一步验证
        if total_text == 0:
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                if len(reader.pages) == 0:
                    return False
                
                check_pages = min(3, len(reader.pages))
                text_length = sum(
                    len(reader.pages[i].extract_text().strip())
                    for i in range(check_pages)
                    if reader.pages[i].extract_text()
                )
                return text_length / check_pages < 50 if check_pages > 0 else True
            except Exception:
                return False
        
        return False

    @staticmethod
    def _merge_metadata(path: Path, documents: List[Document]) -> Dict[str, object]:
        meta = {
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
            "page_count": len(documents),
        }
        if documents:
            # 以首个文档的元数据为基础（例如页码）。
            meta.update(documents[0].metadata or {})
        return meta
