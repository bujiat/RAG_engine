"""
rag_engine package 初始化。

该包提供通用 RAG 检索增强引擎的核心组件，包括：
- 配置加载（config）
- 引擎主类（engine.RAGEngine）
- CLI 与 FastAPI 接口入口

后续模块在该包内逐步完善。
"""

# 延迟导入 RAGEngine，避免在导入时就触发 torch 加载
def __getattr__(name: str):
    """延迟导入，避免模块级别导入触发 torch DLL 问题"""
    if name == "RAGEngine":
        from .engine import RAGEngine
        return RAGEngine
    if name == "EngineConfig":
        from .config import EngineConfig
        return EngineConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# 直接导入 config，因为它是纯配置类，不依赖 torch
from .config import EngineConfig

__all__ = ["RAGEngine", "EngineConfig"]
