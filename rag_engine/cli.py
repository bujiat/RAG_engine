"""
命令行入口：提供 ingest / query / answer 三类操作。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from .config import EngineConfig, load_config
from .engine import RAGEngine

# 设置输出编码为UTF-8（Windows兼容）
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="通用 RAG 检索增强引擎 CLI")
    parser.add_argument("--config", type=Path, help="config.yaml 路径，默认使用项目根目录配置")

    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="导入文档并写入向量库")
    ingest.add_argument("paths", nargs="+", type=str, help="待导入文档路径")

    query = sub.add_parser("query", help="执行混合检索")
    query.add_argument("question", type=str, help="用户问题")
    query.add_argument("--top-k", type=int, help="返回TopK结果（覆盖配置）")
    query.add_argument("--metadata-filter", type=str, help="元数据过滤JSON，如：'{\"extension\":\".pdf\"}'")
    query.add_argument("--must-include", nargs="+", help="必须包含的关键词列表")
    query.add_argument("--must-not-include", nargs="+", help="必须不包含的关键词列表")
    query.add_argument("--no-report", action="store_true", help="不保存检索报告")
    query.add_argument("--version", type=int, help="指定文档版本（None表示最新版本）")
    query.add_argument("--no-feedback", action="store_true", help="禁用反馈权重调整")

    answer = sub.add_parser("answer", help="生成结构化回答（检索+Google搜索+LLM）")
    answer.add_argument("question", type=str, help="用户问题")
    answer.add_argument("--top-k", type=int, help="检索TopK（覆盖配置）")
    answer.add_argument("--metadata-filter", type=str, help="元数据过滤JSON，如：'{\"extension\":\".pdf\"}'")
    answer.add_argument("--must-include", nargs="+", help="必须包含的关键词列表")
    answer.add_argument("--must-not-include", nargs="+", help="必须不包含的关键词列表")
    answer.add_argument("--no-save", action="store_true", help="不保存答案到文件")

    vector = sub.add_parser("vector", help="向量库生命周期操作")
    vector.add_argument(
        "action",
        choices=["info", "reset", "delete"],
        help="info：查看信息；reset：重置；delete：按 document_id 删除",
    )
    vector.add_argument(
        "--document-ids",
        nargs="*",
        default=[],
        help="当 action=delete 时需要传入 document_id 列表",
    )
    vector.add_argument("--soft-delete", action="store_true", default=True, help="软删除（默认）")
    vector.add_argument("--hard-delete", action="store_true", help="硬删除（物理删除）")
    vector.add_argument("--version", type=int, help="指定版本（仅用于删除）")

    feedback = sub.add_parser("feedback", help="用户反馈管理")
    feedback.add_argument("action", choices=["add", "summary"], help="add：添加反馈；summary：查看反馈摘要")
    feedback.add_argument("--chunk-id", type=str, help="chunk_id（add时必需）")
    feedback.add_argument("--document-id", type=str, help="document_id（add时必需）")
    feedback.add_argument("--type", type=str, choices=["click", "like", "dislike", "rating"], help="反馈类型")
    feedback.add_argument("--rating", type=int, help="评分（1-5，仅当type=rating时使用）")
    feedback.add_argument("--user-id", type=str, help="用户ID")
    feedback.add_argument("--query", type=str, help="关联的查询")

    version = sub.add_parser("version", help="版本控制")
    version.add_argument("action", choices=["get", "list"], help="get：获取版本信息；list：列出所有版本")
    version.add_argument("--document-id", type=str, required=True, help="文档ID")
    version.add_argument("--version", type=int, help="版本号（get时使用，None表示最新）")

    evaluate = sub.add_parser("evaluate", help="离线评估")
    evaluate.add_argument("--test-file", type=Path, required=True, help="测试用例JSON文件路径")
    evaluate.add_argument("--output-dir", type=Path, help="评估报告输出目录（默认：./evaluation_reports）")

    return parser


def _engine_from_args(args: argparse.Namespace) -> RAGEngine:
    engine_config: EngineConfig = load_config(args.config)
    return RAGEngine(engine_config)


def main() -> None:
    parser = _create_parser()
    args = parser.parse_args()
    engine = _engine_from_args(args)

    if args.command == "ingest":
        # 将相对路径转换为绝对路径（相对于当前工作目录）
        # 处理Windows下中文路径编码问题：如果路径不存在，尝试在目录中查找匹配的文件
        resolved_paths = []
        for path_str in args.paths:
            p = Path(path_str)
            if p.is_absolute():
                resolved_path = p
            else:
                # 相对路径：先尝试相对于当前工作目录
                abs_path = Path.cwd() / path_str
                if not abs_path.exists():
                    # 如果当前目录下不存在，尝试项目根目录（cli.py所在目录的父目录）
                    project_root = Path(__file__).parent.parent
                    abs_path = project_root / path_str
                
                # 如果路径仍然不存在，可能是编码问题，尝试在目录中查找匹配的文件
                if not abs_path.exists() and abs_path.parent.exists():
                    import os
                    try:
                        dir_path = abs_path.parent
                        pdfs = [f for f in os.listdir(dir_path) if f.lower().endswith('.pdf')]
                        
                        if len(pdfs) == 1:
                            # 如果目录中只有一个PDF文件，直接使用它
                            abs_path = dir_path / pdfs[0]
                        elif len(pdfs) > 1:
                            # 多个PDF时，尝试从原始路径字符串中提取关键词进行匹配
                            # 原始路径可能包含"文字版"、"扫描版"等关键词
                            original_path_lower = path_str.lower()
                            
                            # 提取关键词（常见的中文关键词）
                            keywords = []
                            if '文字' in original_path_lower or 'wenzi' in original_path_lower:
                                keywords.append('文字')
                            if '扫描' in original_path_lower or 'saomiao' in original_path_lower or 'scan' in original_path_lower:
                                keywords.append('扫描')
                            
                            # 尝试匹配包含关键词的文件
                            matched = None
                            for f in pdfs:
                                f_lower = f.lower()
                                # 如果文件名包含任何关键词，就匹配
                                if any(kw in f_lower for kw in keywords):
                                    matched = f
                                    break
                            
                            if matched:
                                abs_path = dir_path / matched
                            else:
                                # 如果无法匹配，使用第一个PDF（并给出警告）
                                abs_path = dir_path / pdfs[0]
                    except Exception:
                        pass
                
                resolved_path = abs_path.resolve()
            resolved_paths.append(resolved_path)
        result = engine.ingest_documents(resolved_paths)
    elif args.command == "query":
        filters: Dict[str, Any] | None = None
        if args.metadata_filter or args.must_include or args.must_not_include:
            filters = {}
            if args.metadata_filter:
                filters["metadata"] = json.loads(args.metadata_filter)
            if args.must_include:
                filters["must_include"] = args.must_include
            if args.must_not_include:
                filters["must_not_include"] = args.must_not_include
        result = engine.query(
            args.question,
            filters=filters,
            top_k=args.top_k,
            save_report=not args.no_report,
            version=args.version,
            use_feedback=not args.no_feedback,
        )
    elif args.command == "answer":
        filters: Dict[str, Any] | None = None
        if args.metadata_filter or args.must_include or args.must_not_include:
            filters = {}
            if args.metadata_filter:
                filters["metadata"] = json.loads(args.metadata_filter)
            if args.must_include:
                filters["must_include"] = args.must_include
            if args.must_not_include:
                filters["must_not_include"] = args.must_not_include
        result = engine.generate_answer(
            args.question,
            filters=filters,
            top_k=args.top_k,
            save_output=not args.no_save,
        )
    elif args.command == "vector":
        if args.action == "info":
            result = engine.describe_vector_store()
        elif args.action == "reset":
            result = engine.reset_vector_store()
        elif args.action == "delete":
            if not args.document_ids:
                parser.error("删除文档需要提供 --document-ids")
            soft_delete = not args.hard_delete
            result = engine.remove_documents(
                args.document_ids,
                soft_delete=soft_delete,
                version=args.version,
            )
        else:
            parser.error("未知的向量库操作")
            return
    elif args.command == "feedback":
        if args.action == "add":
            if not args.chunk_id or not args.document_id or not args.type:
                parser.error("添加反馈需要提供 --chunk-id, --document-id, --type")
                return
            result = engine.add_feedback(
                chunk_id=args.chunk_id,
                document_id=args.document_id,
                feedback_type=args.type,
                rating=args.rating,
                user_id=args.user_id,
                query=args.query,
            )
        elif args.action == "summary":
            if not args.document_id:
                parser.error("查看反馈摘要需要提供 --document-id")
                return
            summary = engine._feedback_manager.get_document_feedback_summary(args.document_id)
            result = {"status": "ok", "summary": summary}
    elif args.command == "version":
        if args.action == "get":
            result = engine.get_document_version(args.document_id, args.version)
        elif args.action == "list":
            result = engine.list_document_versions(args.document_id)
    elif args.command == "evaluate":
        from .evaluation import Evaluator
        
        # 加载测试用例
        with args.test_file.open("r", encoding="utf-8") as f:
            test_cases = json.load(f)
        
        # 创建评估器
        output_dir = args.output_dir or Path("./evaluation_reports")
        evaluator = Evaluator(output_dir)
        
        # 执行评估
        result = evaluator.evaluate_batch(
            test_cases,
            lambda q: engine.query(q, save_report=False, use_feedback=False)
        )
    else:
        parser.error("未知命令")
        return

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

