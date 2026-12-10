#!/usr/bin/env python
"""从指定知识库检索资料的命令行入口。可显示双路召回和融合结果；这个脚本返回片段，不负责生成自然语言答案。"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 把项目根目录加入模块搜索路径，便于直接运行本脚本。
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

# 在 Windows 终端使用 UTF-8，避免中文输出乱码。
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# 保证能从脚本中导入项目模块。
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.bootstrap import build_retrieval
from src.settings import load_settings
from src.observability.trace import TraceContext, TraceCollector
from src.observability.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """读取查询参数。由 argparse 返回问题、知识库、返回数量以及重排和详情开关。"""
    parser = argparse.ArgumentParser(
        description="Query documents from the Modular RAG knowledge hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--query", "-q",
        required=True,
        help="Query string."
    )

    parser.add_argument(
        "--collection", "-c",
        default="default",
        help="Collection name (default: 'default')"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Max number of results (default: 10)"
    )

    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "settings.yaml"),
        help="Path to configuration file (default: config/settings.yaml)"
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable reranking even if enabled in settings"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print intermediate results (dense/sparse/fusion/rerank)"
    )

    return parser.parse_args()


def _format_filters(filters: Dict[str, Any]) -> str:
    """把筛选条件字典拼成便于终端阅读的字符串；条件为空时返回占位说明。"""
    if not filters:
        return "(none)"
    return ", ".join(f"{k}={v}" for k, v in filters.items())


def _print_results(results: List[Any], top_k: int, title: str = "RESULTS") -> None:
    """把检索结果打印到终端。输入结果列表、数量上限及标题；显示得分、片段 ID、来源和正文摘要，无返回值。"""
    print("\n" + "=" * 60)
    print(f"{title} (top_k={top_k}, returned={len(results)})")
    print("=" * 60)

    for idx, result in enumerate(results, start=1):
        metadata = result.metadata or {}
        source_path = metadata.get("source_path", "")
        chunk_index = metadata.get("chunk_index", "")
        page_num = metadata.get("page_num", "")
        snippet = (result.text or "").replace("\n", " ")[:200]

        print(f"#{idx:02d}  score={result.score:.4f}  id={result.chunk_id}")
        print(f"     source_path={source_path}")
        if chunk_index != "":
            print(f"     chunk_index={chunk_index}")
        if page_num != "":
            print(f"     page_num={page_num}")
        print(f"     text={snippet}...")

    print("=" * 60)



def _run_query(
    hybrid_search,
    reranker,
    query: str,
    top_k: Optional[int],
    use_rerank: bool,
    verbose: bool,
) -> int:
    """执行一次检索并打印结果。输入检索器、重排器、问题、数量和开关；先调用 hybrid_search.search，需要时调用 reranker.rerank；保存追踪并返回成功或失败退出码。"""
    trace = TraceContext(trace_type="query")
    trace.metadata["query"] = query[:200]
    trace.metadata["top_k"] = top_k

    try:
        hybrid_result = hybrid_search.search(
            query=query,
            top_k=top_k,
            filters=None,
            trace=trace,
            return_details=verbose,
        )
    except Exception as e:
        print(f"[FAIL] Hybrid search failed: {e}")
        TraceCollector().collect(trace)
        return 1

    if verbose:
        results = hybrid_result.results
        if hybrid_result.used_fallback:
            print(
                f"[WARN] HybridSearch fallback used. "
                f"dense_error={hybrid_result.dense_error}, "
                f"sparse_error={hybrid_result.sparse_error}"
            )
        if hybrid_result.processed_query:
            print(
                f"[INFO] ProcessedQuery keywords={hybrid_result.processed_query.keywords} "
                f"filters={_format_filters(hybrid_result.processed_query.filters)}"
            )
        _print_results(hybrid_result.dense_results or [], top_k=top_k, title="DENSE RESULTS")
        _print_results(hybrid_result.sparse_results or [], top_k=top_k, title="SPARSE RESULTS")
        _print_results(hybrid_result.results, top_k=top_k, title="FUSION RESULTS")
    else:
        results = hybrid_result

    effective_top_k = top_k if top_k is not None else len(results)

    if not results:
        print("[INFO] 未找到相关文档，请先运行 ingest.py 摄取数据。")
        return 0

    # 只有配置开启时才执行重排
    if use_rerank and reranker.is_enabled:
        try:
            rerank_result = reranker.rerank(query=query, results=results, top_k=top_k, trace=trace)
            results = rerank_result.results
            if verbose and rerank_result.used_fallback:
                print(
                    f"[WARN] Rerank fallback used: {rerank_result.fallback_reason} "
                    f"(reranker={rerank_result.reranker_type})"
                )
            if verbose:
                _print_results(results, top_k=top_k, title="RERANK RESULTS")
        except Exception as e:
            print(f"[WARN] Reranking failed: {e}. Using original order.")
    elif verbose and not reranker.is_enabled:
        print("[INFO] Reranking disabled by settings.")

    _print_results(results, top_k=effective_top_k)
    TraceCollector().collect(trace)
    return 0


def main() -> int:
    """查询脚本入口。读取参数与配置，调用 build_retrieval 连接所选知识库，再交给 _run_query 执行；返回退出码。"""
    args = parse_args()

    # 读取配置
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[FAIL] Configuration file not found: {config_path}")
            return 2
        settings = load_settings(str(config_path))
        print(f"[OK] Configuration loaded from: {config_path}")
    except Exception as e:
        print(f"[FAIL] Failed to load configuration: {e}")
        return 2

    print("[*] Modular RAG Query Script")
    print("=" * 60)
    print(f"Collection: {args.collection}")

    try:
        components = build_retrieval(settings, args.collection)
        hybrid_search, reranker = components.hybrid_search, components.reranker
    except Exception as e:
        print(f"[FAIL] Failed to initialize query components: {e}")
        logger.exception("Query initialization failed")
        return 2

    use_rerank = not args.no_rerank

    # 执行当前这一个问题的检索
    return _run_query(
        hybrid_search=hybrid_search,
        reranker=reranker,
        query=args.query,
        top_k=args.top_k,
        use_rerank=use_rerank,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    sys.exit(main())
