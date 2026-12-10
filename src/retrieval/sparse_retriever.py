"""用 BM25 召回关键词命中块，再从向量库补取正文与元数据。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.types import RetrievalResult

if TYPE_CHECKING:
    from src.settings import Settings
    from src.providers.storage.bm25_indexer import BM25Indexer
    from src.providers.storage.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class SparseRetriever:
    """用 BM25 召回关键词命中块，再从向量库补取正文与元数据。
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        bm25_indexer: Optional[BM25Indexer] = None,
        vector_store: Optional[BaseVectorStore] = None,
        default_top_k: int = 10,
        default_collection: str = "default",
    ) -> None:
        """保存 BM25、向量库和默认集合，优先从设置读取默认召回数量。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            bm25_indexer：BM25 索引器。
            vector_store：向量存储实现。
            default_top_k：默认召回数量。
            default_collection：默认检索集合。
        """
        self.bm25_indexer = bm25_indexer
        self.vector_store = vector_store
        self.default_collection = default_collection

        # 从设置读取 default_top_k（若提供）
        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'sparse_top_k', default_top_k
                )

        logger.info(
            f"SparseRetriever initialized with default_top_k={self.default_top_k}, "
            f"default_collection='{self.default_collection}'"
        )

    def retrieve(
        self,
        keywords: List[str],
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """确保集合索引已加载后调用 BM25 查询，再按命中 ID 从向量库补取正文和元数据，返回带 BM25 分数的 RetrievalResult 列表。

        输入：
            keywords：查询关键词列表。
            top_k：最多返回的结果数量。
            collection：集合名；None 通常表示未指定。
            trace：可选追踪对象。

        主要调用：self._validate_keywords、self._validate_dependencies、self._merge_results、self._ensure_index_loaded、self.bm25_indexer.query、self.vector_store.get_by_ids。
        """
        # 检查输入
        self._validate_keywords(keywords)
        self._validate_dependencies()

        # 未指定参数时使用默认值
        effective_top_k = top_k if top_k is not None else self.default_top_k
        effective_collection = collection if collection is not None else self.default_collection

        logger.debug(
            f"Retrieving for keywords={keywords[:5]}{'...' if len(keywords) > 5 else ''}, "
            f"top_k={effective_top_k}, collection='{effective_collection}'"
        )

        # 步骤 1：确保集合索引已加载
        if not self._ensure_index_loaded(effective_collection):
            logger.warning(
                f"BM25 index for collection '{effective_collection}' not available. "
                "Returning empty results."
            )
            return []

        # 步骤 2：查询 BM25 索引
        try:
            bm25_results = self.bm25_indexer.query(
                query_terms=keywords,
                top_k=effective_top_k,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query BM25 index: {e}. "
                "Check index availability and query terms."
            ) from e

        # 没有命中时直接返回
        if not bm25_results:
            logger.debug("BM25 query returned no results")
            return []

        # 步骤 3：从向量库补取正文和元数据
        chunk_ids = [r["chunk_id"] for r in bm25_results]
        try:
            records = self.vector_store.get_by_ids(chunk_ids, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch records from vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e

        # 步骤 4：合并 BM25 分数与正文、元数据
        results = self._merge_results(bm25_results, records)

        logger.debug(f"Retrieved {len(results)} results for keywords")
        return results

    def _validate_keywords(self, keywords: List[str]) -> None:
        """检查关键词参数是字符串列表；不合法时抛出 ValueError，通过时无返回值，允许列表中的空字符串。

        输入：
            keywords：查询关键词列表。
        """
        if not isinstance(keywords, list):
            raise ValueError(
                f"Keywords must be a list, got {type(keywords).__name__}"
            )
        if not keywords:
            raise ValueError("Keywords list cannot be empty")
        # 允许关键词列表中含有空字符串
        # 空字符串本身不会匹配任何内容

    def _validate_dependencies(self) -> None:
        """检查 BM25 索引器和向量库是否配置；缺失时抛出 RuntimeError，通过时无返回值。

        输入：无额外参数，使用实例保存的状态。
        """
        if self.bm25_indexer is None:
            raise RuntimeError(
                "SparseRetriever requires a bm25_indexer. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "SparseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )

    def _ensure_index_loaded(self, collection: str) -> bool:
        """调用 bm25_indexer.load 加载指定集合，返回其布尔结果；发生异常时记录警告并返回 False。

        输入：
            collection：集合名；None 通常表示未指定。

        主要调用：self.bm25_indexer.load。
        """
        try:
            loaded = self.bm25_indexer.load(collection=collection)
            return loaded
        except Exception as e:
            logger.warning(f"Failed to load BM25 index for collection '{collection}': {e}")
            return False

    def _merge_results(
        self,
        bm25_results: List[Dict[str, Any]],
        records: List[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        """将 BM25 命中分数与对应存储记录合并为 RetrievalResult 列表并返回，缺失记录按实现跳过。

        输入：
            bm25_results：BM25 命中及评分。
            records：从存储读取的正文和元数据。
        """
        results = []

        for bm25_result, record in zip(bm25_results, records):
            chunk_id = bm25_result["chunk_id"]
            score = bm25_result["score"]

            # 处理向量库未找到对应记录的情况
            if not record:
                logger.warning(
                    f"No record found in vector store for chunk_id='{chunk_id}'. "
                    "Skipping this result."
                )
                continue

            # 检查记录包含预期字段
            text = record.get('text', '')
            metadata = record.get('metadata', {})

            try:
                result = RetrievalResult(
                    chunk_id=chunk_id,
                    score=float(score),
                    text=str(text),
                    metadata=metadata,
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to create RetrievalResult for chunk_id='{chunk_id}': {e}. "
                    "Skipping this result."
                )
                continue

        return results


def create_sparse_retriever(
    settings: Settings,
    bm25_indexer: Optional[BM25Indexer] = None,
    vector_store: Optional[BaseVectorStore] = None,
    index_dir: str = "data/db/bm25",
) -> SparseRetriever:
    """使用传入索引器和向量库，缺省时创建对应组件，返回 SparseRetriever。

    输入：
        settings：应用配置。
        bm25_indexer：BM25 索引器。
        vector_store：向量存储实现。
        index_dir：BM25 索引目录。

    主要调用：VectorStoreFactory.create。
    """
    # 延迟导入以避免循环依赖
    if bm25_indexer is None:
        from src.providers.storage.bm25_indexer import BM25Indexer
        bm25_indexer = BM25Indexer(index_dir=index_dir)

    if vector_store is None:
        from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)

    return SparseRetriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
