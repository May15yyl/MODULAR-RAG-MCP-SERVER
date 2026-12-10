"""协调查询预处理、向量检索、BM25 检索、结果融合与过滤。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from src.types import ProcessedQuery, RetrievalResult

if TYPE_CHECKING:
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.fusion import RRFFusion
    from src.retrieval.query_processor import QueryProcessor
    from src.retrieval.sparse_retriever import SparseRetriever
    from src.settings import Settings

logger = logging.getLogger(__name__)


def _snapshot_results(
    results: Optional[List[RetrievalResult]],
) -> List[Dict[str, Any]]:
    """将检索结果转换为包含块 ID、四位小数分数、正文和来源的字典列表，用于记录追踪快照。

    输入：
        results：检索结果列表。
    """
    if not results:
        return []
    return [
        {
            "chunk_id": r.chunk_id,
            "score": round(r.score, 4),
            "text": r.text or "",
            "source": r.metadata.get("source_path", r.metadata.get("source", "")),
        }
        for r in results
    ]


@dataclass
class HybridSearchConfig:
    """两路召回数量、融合数量、检索开关、并行方式和后过滤配置。
    """
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_top_k: int = 10
    enable_dense: bool = True
    enable_sparse: bool = True
    parallel_retrieval: bool = True
    metadata_filter_post: bool = True


@dataclass
class HybridSearchResult:
    """混合检索结果，包含最终列表、各路结果、错误和回退情况。
    """
    results: List[RetrievalResult] = field(default_factory=list)
    dense_results: Optional[List[RetrievalResult]] = None
    sparse_results: Optional[List[RetrievalResult]] = None
    dense_error: Optional[str] = None
    sparse_error: Optional[str] = None
    used_fallback: bool = False
    processed_query: Optional[ProcessedQuery] = None


class HybridSearch:
    """协调查询预处理、向量检索、BM25 检索、结果融合与过滤。
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        query_processor: Optional[QueryProcessor] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        fusion: Optional[RRFFusion] = None,
        config: Optional[HybridSearchConfig] = None,
    ) -> None:
        """保存查询处理器、两路检索器及融合器，优先使用显式配置，否则从设置提取。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            query_processor：查询预处理组件。
            dense_retriever：向量检索组件。
            sparse_retriever：关键词检索组件。
            fusion：结果融合组件。
            config：本组件配置。

        主要调用：self._extract_config。
        """
        self.query_processor = query_processor
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.fusion = fusion

        # 优先使用传入配置，否则从设置提取或使用默认值
        self.config = config or self._extract_config(settings)

        logger.info(
            f"HybridSearch initialized: dense={self.dense_retriever is not None}, "
            f"sparse={self.sparse_retriever is not None}, "
            f"config={self.config}"
        )

    def _extract_config(self, settings: Optional[Settings]) -> HybridSearchConfig:
        """从 Settings.retrieval 读取两路召回和融合数量，未配置时使用默认值，返回 HybridSearchConfig。

        输入：
            settings：应用配置。
        """
        if settings is None:
            return HybridSearchConfig()

        retrieval_config = getattr(settings, 'retrieval', None)
        if retrieval_config is None:
            return HybridSearchConfig()

        return HybridSearchConfig(
            dense_top_k=getattr(retrieval_config, 'dense_top_k', 20),
            sparse_top_k=getattr(retrieval_config, 'sparse_top_k', 20),
            fusion_top_k=getattr(retrieval_config, 'fusion_top_k', 10),
            enable_dense=True,
            enable_sparse=True,
            parallel_retrieval=True,
            metadata_filter_post=True,
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        return_details: bool = False,
    ) -> List[RetrievalResult] | HybridSearchResult:
        """用“按意思搜索”和“按关键词搜索”两条路查资料，再合成一份结果。

        输入：query 是问题；top_k 限制最终返回数量；filters 限制文档范围；trace 可记录过程。
        输出：默认返回 RetrievalResult 列表；return_details=True 时返回 HybridSearchResult，
        里面还会保留两路候选、错误和是否降级，方便网页展示与排查。
        关键调用：_process_query 整理问题，_run_retrievals 执行两路检索，
        _fuse_results 通过 RRF 合并排名，_apply_metadata_filters 补做过滤。
        单路失败时会尝试使用另一路；两路都失败会报错。这里负责检索，不生成自然语言答案。"""
        # 检查查询
        if not query or not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

        effective_top_k = top_k if top_k is not None else self.config.fusion_top_k

        logger.debug(f"HybridSearch: query='{query[:50]}...', top_k={effective_top_k}")

        # 步骤 1：预处理查询
        _t0 = time.monotonic()
        processed_query = self._process_query(query)
        _elapsed = (time.monotonic() - _t0) * 1000.0
        if trace is not None:
            trace.record_stage("query_processing", {
                "method": "query_processor",
                "original_query": query,
                "keywords": processed_query.keywords,
            }, elapsed_ms=_elapsed)

        # 合并查询内条件和显式过滤条件
        merged_filters = self._merge_filters(processed_query.filters, filters)

        # 步骤 2：执行检索
        dense_results, sparse_results, dense_error, sparse_error = self._run_retrievals(
            processed_query=processed_query,
            filters=merged_filters,
            trace=trace,
        )

        # 步骤 3：处理检索失败时的回退
        used_fallback = False
        if dense_error and sparse_error:
            # 两路均失败时抛出异常
            raise RuntimeError(
                f"Both retrieval paths failed. "
                f"Dense error: {dense_error}. Sparse error: {sparse_error}"
            )
        elif dense_error:
            # 向量检索失败，仅使用关键词结果
            logger.warning(f"Dense retrieval failed, using sparse only: {dense_error}")
            used_fallback = True
            fused_results = sparse_results or []
        elif sparse_error:
            # 关键词检索失败，仅使用向量结果
            logger.warning(f"Sparse retrieval failed, using dense only: {sparse_error}")
            used_fallback = True
            fused_results = dense_results or []
        elif not dense_results and not sparse_results:
            # 两路成功但都没有结果
            fused_results = []
        else:
            # 步骤 4：合并结果
            fused_results = self._fuse_results(
                dense_results=dense_results or [],
                sparse_results=sparse_results or [],
                top_k=effective_top_k,
                trace=trace,
            )

        # 步骤 5：按元数据再次过滤
        if merged_filters and self.config.metadata_filter_post:
            fused_results = self._apply_metadata_filters(fused_results, merged_filters)

        # 步骤 6：截取前 top_k 条
        final_results = fused_results[:effective_top_k]

        logger.debug(f"HybridSearch: returning {len(final_results)} results")

        if return_details:
            return HybridSearchResult(
                results=final_results,
                dense_results=dense_results,
                sparse_results=sparse_results,
                dense_error=dense_error,
                sparse_error=sparse_error,
                used_fallback=used_fallback,
                processed_query=processed_query,
            )

        return final_results

    def _process_query(self, query: str) -> ProcessedQuery:
        """调用 QueryProcessor.process 返回结构化查询；未配置处理器时按空白分词并使用空过滤条件。

        输入：
            query：用户查询。

        主要调用：self.query_processor.process。
        """
        if self.query_processor is None:
            # 无法正常预处理时构造基础 ProcessedQuery
            logger.warning("No QueryProcessor configured, using basic tokenization")
            keywords = query.split()
            return ProcessedQuery(
                original_query=query,
                keywords=keywords,
                filters={},
            )

        return self.query_processor.process(query)

    def _merge_filters(
        self,
        query_filters: Dict[str, Any],
        explicit_filters: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """复制查询中提取的条件，再用显式条件覆盖同名字段，返回合并后的字典。

        输入：
            query_filters：从查询中提取的条件。
            explicit_filters：调用方显式提供的条件。
        """
        merged = query_filters.copy() if query_filters else {}
        if explicit_filters:
            merged.update(explicit_filters)
        return merged

    def _run_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[
        Optional[List[RetrievalResult]],
        Optional[List[RetrievalResult]],
        Optional[str],
        Optional[str],
    ]:
        """依据配置、组件和关键词选择检索分支，按设置并行或顺序执行，返回两路结果和两路错误组成的四元组。

        输入：
            processed_query：包含原查询、关键词及条件的结构化查询。
            filters：元数据过滤条件。
            trace：可选追踪对象。

        主要调用：self._run_parallel_retrievals、self._run_dense_retrieval、self._run_sparse_retrieval。
        """
        dense_results: Optional[List[RetrievalResult]] = None
        sparse_results: Optional[List[RetrievalResult]] = None
        dense_error: Optional[str] = None
        sparse_error: Optional[str] = None

        # 确定需要执行的检索分支
        run_dense = (
            self.config.enable_dense
            and self.dense_retriever is not None
        )
        run_sparse = (
            self.config.enable_sparse
            and self.sparse_retriever is not None
            and processed_query.keywords  # 关键词检索需要非空关键词
        )

        if not run_dense and not run_sparse:
            # 没有可执行的分支
            if self.dense_retriever is None and self.sparse_retriever is None:
                dense_error = "No retriever configured"
                sparse_error = "No retriever configured"
            return dense_results, sparse_results, dense_error, sparse_error

        if self.config.parallel_retrieval and run_dense and run_sparse:
            # 并行执行
            dense_results, sparse_results, dense_error, sparse_error = (
                self._run_parallel_retrievals(processed_query, filters, trace)
            )
        else:
            # 顺序执行
            if run_dense:
                dense_results, dense_error = self._run_dense_retrieval(
                    processed_query.original_query, filters, trace
                )

            if run_sparse:
                sparse_results, sparse_error = self._run_sparse_retrieval(
                    processed_query.keywords, filters, trace
                )

        return dense_results, sparse_results, dense_error, sparse_error

    def _run_parallel_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[
        Optional[List[RetrievalResult]],
        Optional[List[RetrievalResult]],
        Optional[str],
        Optional[str],
    ]:
        """在线程池中提交两路检索并收集结果，返回向量结果、关键词结果及各自错误；单次等待使用 30 秒超时。

        输入：
            processed_query：包含原查询、关键词及条件的结构化查询。
            filters：元数据过滤条件。
            trace：可选追踪对象。

        主要调用：ThreadPoolExecutor。
        """
        dense_results: Optional[List[RetrievalResult]] = None
        sparse_results: Optional[List[RetrievalResult]] = None
        dense_error: Optional[str] = None
        sparse_error: Optional[str] = None

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}

            # 提交向量检索任务
            futures['dense'] = executor.submit(
                self._run_dense_retrieval,
                processed_query.original_query,
                filters,
                trace,
            )

            # 提交关键词检索任务
            futures['sparse'] = executor.submit(
                self._run_sparse_retrieval,
                processed_query.keywords,
                filters,
                trace,
            )

            # 收集处理结果
            for name, future in futures.items():
                try:
                    results, error = future.result(timeout=30)
                    if name == 'dense':
                        dense_results = results
                        dense_error = error
                    else:
                        sparse_results = results
                        sparse_error = error
                except Exception as e:
                    error_msg = f"{name} retrieval failed with exception: {e}"
                    logger.error(error_msg)
                    if name == 'dense':
                        dense_error = error_msg
                    else:
                        sparse_error = error_msg

        return dense_results, sparse_results, dense_error, sparse_error

    def _run_dense_retrieval(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[Optional[List[RetrievalResult]], Optional[str]]:
        """调用 dense_retriever.retrieve 并记录耗时与结果快照，返回结果和错误的二元组；异常转为错误字符串。

        输入：
            query：用户查询。
            filters：元数据过滤条件。
            trace：可选追踪对象。

        主要调用：self.dense_retriever.retrieve。
        """
        if self.dense_retriever is None:
            return None, "Dense retriever not configured"

        try:
            _t0 = time.monotonic()
            results = self.dense_retriever.retrieve(
                query=query,
                top_k=self.config.dense_top_k,
                filters=filters,
                trace=trace,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "provider": getattr(self.dense_retriever, 'provider_name', 'unknown'),
                    "top_k": self.config.dense_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Dense retrieval error: {e}"
            logger.error(error_msg)
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "error": error_msg,
                    "result_count": 0,
                })
            return None, error_msg

    def _run_sparse_retrieval(
        self,
        keywords: List[str],
        filters: Optional[Dict[str, Any]],
        trace: Optional[Any],
    ) -> Tuple[Optional[List[RetrievalResult]], Optional[str]]:
        """从过滤条件提取集合后调用 sparse_retriever.retrieve，返回结果和错误的二元组；无关键词返回空列表，异常转为错误字符串。

        输入：
            keywords：查询关键词列表。
            filters：元数据过滤条件。
            trace：可选追踪对象。

        主要调用：self.sparse_retriever.retrieve。
        """
        if self.sparse_retriever is None:
            return None, "Sparse retriever not configured"

        if not keywords:
            return [], None  # 没有关键词时正常返回空列表

        try:
            # 从过滤条件中读取集合名（若提供）
            collection = filters.get('collection') if filters else None

            _t0 = time.monotonic()
            results = self.sparse_retriever.retrieve(
                keywords=keywords,
                top_k=self.config.sparse_top_k,
                collection=collection,
                trace=trace,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("sparse_retrieval", {
                    "method": "bm25",
                    "keyword_count": len(keywords),
                    "top_k": self.config.sparse_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Sparse retrieval error: {e}"
            logger.error(error_msg)
            return None, error_msg

    def _fuse_results(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        top_k: int,
        trace: Optional[Any],
    ) -> List[RetrievalResult]:
        """有两路结果时调用 fusion.fuse，仅一路时直接截取；未配置融合器时交替合并，返回最多 top_k 个结果。

        输入：
            dense_results：向量检索结果。
            sparse_results：关键词检索结果。
            top_k：最多返回的结果数量。
            trace：可选追踪对象。

        主要调用：self.fusion.fuse、self._interleave_results。
        """
        if self.fusion is None:
            # 未配置融合器时轮流取两路结果
            logger.warning("No fusion configured, using simple interleave")
            return self._interleave_results(dense_results, sparse_results, top_k)

        # 构造参与 RRF 的结果列表
        ranking_lists = []
        if dense_results:
            ranking_lists.append(dense_results)
        if sparse_results:
            ranking_lists.append(sparse_results)

        if not ranking_lists:
            return []

        if len(ranking_lists) == 1:
            # 只有一路结果时无需融合
            return ranking_lists[0][:top_k]

        _t0 = time.monotonic()
        fused = self.fusion.fuse(
            ranking_lists=ranking_lists,
            top_k=top_k,
            trace=trace,
        )
        _elapsed = (time.monotonic() - _t0) * 1000.0
        if trace is not None:
            trace.record_stage("fusion", {
                "method": "rrf",
                "input_lists": len(ranking_lists),
                "top_k": top_k,
                "result_count": len(fused),
                "chunks": _snapshot_results(fused),
            }, elapsed_ms=_elapsed)
        return fused

    def _interleave_results(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """交替取向量和关键词检索结果，按 chunk_id 去重，返回最多 top_k 个结果。

        输入：
            dense_results：向量检索结果。
            sparse_results：关键词检索结果。
            top_k：最多返回的结果数量。
        """
        seen_ids = set()
        interleaved = []

        d_idx, s_idx = 0, 0
        while len(interleaved) < top_k and (d_idx < len(dense_results) or s_idx < len(sparse_results)):
            # 交替取向量和关键词检索结果
            if d_idx < len(dense_results):
                r = dense_results[d_idx]
                d_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)

            if len(interleaved) >= top_k:
                break

            if s_idx < len(sparse_results):
                r = sparse_results[s_idx]
                s_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)

        return interleaved

    def _apply_metadata_filters(
        self,
        results: List[RetrievalResult],
        filters: Dict[str, Any],
    ) -> List[RetrievalResult]:
        """逐项调用 _matches_filters 检查结果元数据，返回满足所有条件的结果列表，保留原顺序。

        输入：
            results：检索结果列表。
            filters：元数据过滤条件。

        主要调用：self._matches_filters。
        """
        if not filters:
            return results

        filtered = []
        for result in results:
            if self._matches_filters(result.metadata, filters):
                filtered.append(result)

        return filtered

    def _matches_filters(
        self,
        metadata: Dict[str, Any],
        filters: Dict[str, Any],
    ) -> bool:
        """检查集合、文档类型、标签交集、来源路径子串和其他字段精确值，返回是否满足全部条件。

        输入：
            metadata：待检查的元数据。
            filters：元数据过滤条件。
        """
        for key, value in filters.items():
            if key == "collection":
                # 兼容元数据中不同的集合字段名
                meta_collection = (
                    metadata.get("collection")
                    or metadata.get("source_collection")
                )
                if meta_collection != value:
                    return False
            elif key == "doc_type":
                if metadata.get("doc_type") != value:
                    return False
            elif key == "tags":
                # 标签为列表，只要有交集即匹配
                meta_tags = metadata.get("tags", [])
                if not isinstance(value, list):
                    value = [value]
                if not set(meta_tags) & set(value):
                    return False
            elif key == "source_path":
                # 路径按子串匹配
                source = metadata.get("source_path", "")
                if value not in source:
                    return False
            else:
                # 其他字段按精确值匹配
                if metadata.get(key) != value:
                    return False

        return True


def create_hybrid_search(
    settings: Optional[Settings] = None,
    query_processor: Optional[QueryProcessor] = None,
    dense_retriever: Optional[DenseRetriever] = None,
    sparse_retriever: Optional[SparseRetriever] = None,
    fusion: Optional[RRFFusion] = None,
) -> HybridSearch:
    """使用传入组件创建 HybridSearch；未传融合器时依据设置创建 RRFFusion，返回搜索实例。

    输入：
        settings：应用配置。
        query_processor：查询预处理组件。
        dense_retriever：向量检索组件。
        sparse_retriever：关键词检索组件。
        fusion：结果融合组件。
    """
    # 未传入融合器时创建默认实例
    if fusion is None:
        from src.retrieval.fusion import RRFFusion
        rrf_k = 60
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                rrf_k = getattr(retrieval_config, 'rrf_k', 60)
        fusion = RRFFusion(k=rrf_k)

    return HybridSearch(
        settings=settings,
        query_processor=query_processor,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
    )
