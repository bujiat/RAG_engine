"""
rag_engine package 初始化。

该包提供通用 RAG 检索增强引擎的核心组件，包括：
- 配置加载（config）
- 引擎主类（engine.RAGEngine）
- CLI 与 FastAPI 接口入口

后续模块在该包内逐步完善。
"""

from .engine import RAGEngine
from .config import EngineConfig

__all__ = ["RAGEngine", "EngineConfig"]

