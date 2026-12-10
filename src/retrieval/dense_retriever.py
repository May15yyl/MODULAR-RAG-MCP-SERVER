"""将查询编码为向量，从向量库检索语义相近的文本块。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.types import RetrievalResult

if TYPE_CHECKING:
    from src.settings import Settings
    from src.providers.embedding.base_embedding import BaseEmbedding
    from src.providers.storage.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """将查询编码为向量，从向量库检索语义相近的文本块。
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_client: Optional[BaseEmbedding] = None,
        vector_store: Optional[BaseVectorStore] = None,
        default_top_k: int = 10,
    ) -> None:
        """保存嵌入客户端、向量库和默认召回数量，优先读取设置中的数量。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            embedding_client：查询嵌入客户端。
            vector_store：向量存储实现。
            default_top_k：默认召回数量。
        """
        self.embedding_client = embedding_client
        self.vector_store = vector_store

        # 从设置读取 default_top_k（若提供）
        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'dense_top_k', default_top_k
                )

        logger.info(
            f"DenseRetriever initialized with default_top_k={self.default_top_k}"
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """校验查询与依赖后调用 embedding_client.embed 生成查询向量，再调用 vector_store.query 并转换结果，返回按相似度排列的文本块列表。

        输入：
            query：用户查询。
            top_k：最多返回的结果数量。
            filters：元数据过滤条件。
            trace：可选追踪对象。

        主要调用：self._validate_query、self._validate_dependencies、self._transform_results、self.embedding_client.embed、self.vector_store.query。
        """
        # 检查输入
        self._validate_query(query)
        self._validate_dependencies()

        # 未指定 top_k 时使用默认值
        effective_top_k = top_k if top_k is not None else self.default_top_k

        logger.debug(f"Retrieving for query='{query[:50]}...', top_k={effective_top_k}")

        # 步骤 1：将查询编码为向量
        try:
            query_vectors = self.embedding_client.embed([query], trace=trace)
            query_vector = query_vectors[0]
        except Exception as e:
            raise RuntimeError(
                f"Failed to embed query: {e}. "
                "Check embedding client configuration and connectivity."
            ) from e

        # 步骤 2：查询向量库
        try:
            raw_results = self.vector_store.query(
                vector=query_vector,
                top_k=effective_top_k,
                filters=filters,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e

        # 步骤 3：转换为 RetrievalResult
        results = self._transform_results(raw_results)

        logger.debug(f"Retrieved {len(results)} results for query")
        return results

    def _validate_query(self, query: str) -> None:
        """检查查询为非空字符串；无效时抛出 ValueError，通过时无返回值。

        输入：
            query：用户查询。
        """
        if not isinstance(query, str):
            raise ValueError(
                f"Query must be a string, got {type(query).__name__}"
            )
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

    def _validate_dependencies(self) -> None:
        """检查嵌入客户端和向量库已配置；缺失时抛出 RuntimeError，通过时无返回值。

        输入：无额外参数，使用实例保存的状态。
        """
        if self.embedding_client is None:
            raise RuntimeError(
                "DenseRetriever requires an embedding_client. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "DenseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )

    def _transform_results(
        self,
        raw_results: List[Dict[str, Any]],
    ) -> List[RetrievalResult]:
        """将向量库返回的原始字典转换为 RetrievalResult 列表并返回，跳过无法转换的记录。

        输入：
            raw_results：向量库返回的原始记录。
        """
        results = []
        for raw in raw_results:
            try:
                result = RetrievalResult(
                    chunk_id=str(raw.get('id', '')),
                    score=float(raw.get('score', 0.0)),
                    text=str(raw.get('text', '')),
                    metadata=raw.get('metadata', {}),
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to transform result {raw.get('id', 'unknown')}: {e}. "
                    "Skipping this result."
                )
                continue

        return results


def create_dense_retriever(
    settings: Settings,
    embedding_client: Optional[BaseEmbedding] = None,
    vector_store: Optional[BaseVectorStore] = None,
) -> DenseRetriever:
    """使用传入依赖，缺省时通过工厂创建嵌入客户端和向量库，返回 DenseRetriever。

    输入：
        settings：应用配置。
        embedding_client：查询嵌入客户端。
        vector_store：向量存储实现。

    主要调用：EmbeddingFactory.create、VectorStoreFactory.create。
    """
    # 延迟导入以避免循环依赖
    if embedding_client is None:
        from src.providers.embedding.embedding_factory import EmbeddingFactory
        embedding_client = EmbeddingFactory.create(settings)

    if vector_store is None:
        from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)

    return DenseRetriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
