"""
FastAPI 服务入口，后续会填充具体业务逻辑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import EngineConfig, load_config
from .engine import RAGEngine

app = FastAPI(title="通用 RAG 检索增强引擎")


class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="过滤条件：metadata（元数据）、must_include（必须包含）、must_not_include（必须不包含）、document_weights（文档权重）",
    )
    top_k: Optional[int] = Field(default=None, description="返回TopK结果（覆盖配置）")
    save_report: bool = Field(default=True, description="是否保存检索报告")


class IngestRequest(BaseModel):
    paths: List[Path]
    metadata: Optional[Dict[str, Any]] = None


class AnswerRequest(BaseModel):
    question: str
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="检索过滤条件：metadata（元数据）、must_include（必须包含）、must_not_include（必须不包含）、document_weights（文档权重）",
    )
    top_k: Optional[int] = Field(default=None, description="检索TopK（覆盖配置）")
    save_output: bool = Field(default=True, description="是否保存答案到文件")


class VectorDeleteRequest(BaseModel):
    document_ids: List[str]


def _get_engine() -> RAGEngine:
    config: EngineConfig = load_config()
    return RAGEngine(config)


@app.post("/ingest")
def ingest_documents(payload: IngestRequest) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.ingest_documents(payload.paths, payload.metadata)


@app.post("/query")
def query(payload: QueryRequest) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.query(
        payload.question,
        filters=payload.filters,
        top_k=payload.top_k,
        save_report=payload.save_report,
    )


@app.post("/answer")
def answer(payload: AnswerRequest) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.generate_answer(
        payload.question,
        filters=payload.filters,
        top_k=payload.top_k,
        save_output=payload.save_output,
    )


@app.get("/vector/info")
def vector_info() -> Dict[str, Any]:
    engine = _get_engine()
    return engine.describe_vector_store()


@app.post("/vector/reset")
def vector_reset() -> Dict[str, Any]:
    engine = _get_engine()
    return engine.reset_vector_store()


@app.post("/vector/delete")
def vector_delete(payload: VectorDeleteRequest) -> Dict[str, Any]:
    engine = _get_engine()
    return engine.remove_documents(payload.document_ids)

