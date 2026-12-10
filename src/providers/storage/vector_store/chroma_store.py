"""基于 ChromaDB 的本地持久化向量存储，支持元数据过滤。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

from src.settings import resolve_path
from src.providers.storage.vector_store.base_vector_store import BaseVectorStore

if TYPE_CHECKING:
    from src.settings import Settings

logger = logging.getLogger(__name__)


class ChromaStore(BaseVectorStore):
    """基于 ChromaDB 的本地持久化向量存储，支持元数据过滤。"""

    def __init__(self, settings: Settings, **kwargs: Any) -> None:
        """读取 settings.vector_store 和可选目录、集合名覆盖参数，创建持久化客户端并获取集合；缺少依赖、配置无效或连接失败时抛出异常。"""
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "chromadb package is required for ChromaStore. "
                "Install it with: pip install chromadb"
            )

        # 读取配置。
        try:
            vector_store_config = settings.vector_store
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.vector_store. "
                "Please ensure 'vector_store' section exists in settings.yaml"
            ) from e

        # 集合名允许通过参数覆盖。
        self.collection_name = kwargs.get(
            'collection_name',
            getattr(vector_store_config, 'collection_name', 'knowledge_hub')
        )

        # 持久化目录允许通过参数覆盖。
        persist_dir_str = kwargs.get(
            'persist_directory',
            getattr(vector_store_config, 'persist_directory', './data/db/chroma')
        )
        self.persist_directory = resolve_path(persist_dir_str)

        # 确保持久化目录存在。
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Initializing ChromaStore: collection='{self.collection_name}', "
            f"persist_directory='{self.persist_directory}'"
        )

        # 初始化使用持久化存储的 ChromaDB 客户端。
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize ChromaDB client at '{self.persist_directory}': {e}"
            ) from e

        # 获取或创建集合。
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # 使用余弦相似度。
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get or create collection '{self.collection_name}': {e}"
            ) from e

        logger.info(
            f"ChromaStore initialized successfully. "
            f"Collection count: {self.collection.count()}"
        )

    def upsert(
        self,
        records: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """接收 records 列表，每项含 id、vector 和可选 metadata；校验后批量写入，已有 ID 被覆盖，无返回值。
        trace 为可选追踪；空列表、无效记录或写入失败时抛出异常。"""
        # 校验记录。
        self.validate_records(records)

        # 整理 ChromaDB 输入数据。
        ids = []
        embeddings = []
        metadatas = []
        documents = []  # ChromaDB 需要 documents 字段。

        for record in records:
            ids.append(str(record['id']))
            embeddings.append(record['vector'])

            # 提取元数据，缺省时使用空字典。
            metadata = record.get('metadata', {})
            # 确保元数据可以序列化为 JSON。
            # ChromaDB 元数据值须为字符串、整数、浮点数或布尔值。
            sanitized_metadata = self._sanitize_metadata(metadata)

            # ChromaDB 不接受空元数据字典。
            if not sanitized_metadata:
                sanitized_metadata = {'_placeholder': 'true'}

            metadatas.append(sanitized_metadata)

            # 正文优先取 metadata.text，否则用 id。
            document = metadata.get('text', record['id'])
            documents.append(str(document))

        # 执行插入或更新，相同 ID 覆盖原记录。
        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )
            logger.debug(f"Successfully upserted {len(records)} records to ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to upsert {len(records)} records to ChromaDB: {e}"
            ) from e

    def query(
        self,
        vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """接收查询 vector、top_k、可选 filters 和 trace，校验后检索相似向量，返回按相似度降序排列的记录，含 id、score 和 metadata；参数无效或查询失败时抛出异常。"""
        # 校验查询参数。
        self.validate_query_vector(vector, top_k)

        # 将过滤条件转为 ChromaDB 的 where 子句。
        where_clause = self._build_where_clause(filters) if filters else None

        # 执行查询。
        try:
            results = self.collection.query(
                query_embeddings=[vector],
                n_results=top_k,
                where=where_clause,
                include=["metadatas", "distances", "documents"]
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query ChromaDB with top_k={top_k}: {e}"
            ) from e

        # 将结果转为统一格式。
        # ChromaDB 返回嵌套列表：[[id1, id2, ...]]。
        output = []

        if results and results['ids'] and results['ids'][0]:
            ids = results['ids'][0]
            distances = results['distances'][0] if 'distances' in results else [0.0] * len(ids)
            metadatas = results['metadatas'][0] if 'metadatas' in results else [{}] * len(ids)
            documents = results['documents'][0] if 'documents' in results else [''] * len(ids)

            for i, record_id in enumerate(ids):
                # 将距离转换为相似度分数。
                # ChromaDB 返回余弦距离：0 表示相同，2 表示相反。
                # 转换公式：score = 1 - (distance / 2)。
                distance = distances[i]
                score = 1.0 - (distance / 2.0)

                output.append({
                    'id': record_id,
                    'score': max(0.0, score),  # 将分数限制在 [0, 1]。
                    'text': documents[i] if documents[i] else '',  # 补入 documents 中的正文。
                    'metadata': metadatas[i] if metadatas[i] else {}
                })

        logger.debug(f"Query returned {len(output)} results")
        return output

    def delete(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """接收非空 ids 列表，删除对应向量记录，无返回值。
        trace 为可选追踪；参数无效、删除失败或后端不支持时抛出异常。"""
        if not ids:
            raise ValueError("IDs list cannot be empty")

        try:
            self.collection.delete(ids=[str(id_) for id_ in ids])
            logger.debug(f"Successfully deleted {len(ids)} records from ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {len(ids)} records from ChromaDB: {e}"
            ) from e

    def clear(
        self,
        collection_name: Optional[str] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """清空 collection_name 指定集合，省略时使用当前默认集合，无返回值。
        该操作会移除全部记录；失败或后端不支持时抛出异常。"""
        try:
            target_collection = collection_name or self.collection_name

            # 删除后重建集合，以清空 Chroma 数据。
            self.client.delete_collection(name=target_collection)
            self.collection = self.client.get_or_create_collection(
                name=target_collection,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Successfully cleared collection '{target_collection}'")
        except Exception as e:
            raise RuntimeError(
                f"Failed to clear collection '{collection_name or self.collection_name}': {e}"
            ) from e

    def delete_by_metadata(
        self,
        filter_dict: Dict[str, Any],
        trace: Optional[Any] = None,
    ) -> int:
        """接收非空 filter_dict，先查询匹配 ID 再删除，返回删除数量。
        空条件抛出 ValueError，存储操作失败抛出 RuntimeError。"""
        if not filter_dict:
            raise ValueError("filter_dict cannot be empty")

        try:
            where = self._build_where_clause(filter_dict)
            # 先查询符合条件的 ID。
            results = self.collection.get(where=where, include=[])
            matching_ids = results.get("ids", [])

            if not matching_ids:
                logger.debug(f"delete_by_metadata: no records matched {filter_dict}")
                return 0

            self.collection.delete(ids=matching_ids)
            logger.info(
                f"delete_by_metadata: deleted {len(matching_ids)} records "
                f"matching {filter_dict}"
            )
            return len(matching_ids)
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete by metadata {filter_dict}: {e}"
            ) from e

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """接收原始 metadata，保留 ChromaDB 支持的字符串、整数、浮点数和布尔值；转换或过滤其他类型，返回兼容字典。"""
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                # 跳过 None 值。
                continue
            elif isinstance(value, (list, tuple)):
                # 转为逗号分隔的字符串。
                sanitized[key] = ",".join(str(v) for v in value)
            else:
                # 其余类型转为字符串。
                sanitized[key] = str(value)

        return sanitized

    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """接收 filters 字典，返回 ChromaDB 的 where 条件；普通值转为相等匹配，已有操作符条件直接保留。"""
        # 简单实现仅处理精确相等条件。
        # 更复杂的过滤条件需要扩展此方法。
        where = {}
        for key, value in filters.items():
            if isinstance(value, dict):
                # 已经是 ChromaDB 操作符格式，如 {'$eq': 'value'}。
                where[key] = value
            else:
                # 简单相等条件。
                where[key] = value

        return where

    def get_collection_stats(self) -> Dict[str, Any]:
        """读取当前 ChromaDB 集合，返回含 count、name 和 metadata 的统计字典。"""
        return {
            'count': self.collection.count(),
            'name': self.collection_name,
            'metadata': self.collection.metadata
        }

    def get_by_ids(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """按 ids 读取正文和元数据，返回与输入顺序一致的字典列表，每项含 id、text、metadata；缺失 ID 以空字典占位。
        供稀疏检索补全 BM25 结果；读取失败时抛出异常。"""
        if not ids:
            raise ValueError("IDs list cannot be empty")

        # 确保所有 ID 都是字符串。
        str_ids = [str(id_) for id_ in ids]

        try:
            # 调用 ChromaDB 的 get 按 ID 读取记录。
            results = self.collection.get(
                ids=str_ids,
                include=["metadatas", "documents"]
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get records by IDs from ChromaDB: {e}"
            ) from e

        # 建立 ID 到结果的映射，以便常数时间查找。
        id_to_result: Dict[str, Dict[str, Any]] = {}

        if results and results.get('ids'):
            result_ids = results['ids']
            documents = results.get('documents', [None] * len(result_ids))
            metadatas = results.get('metadatas', [{}] * len(result_ids))

            for i, record_id in enumerate(result_ids):
                id_to_result[record_id] = {
                    'id': record_id,
                    'text': documents[i] if documents and documents[i] else '',
                    'metadata': metadatas[i] if metadatas and metadatas[i] else {}
                }

        # 按输入 ID 的顺序返回结果。
        output = []
        for id_ in str_ids:
            if id_ in id_to_result:
                output.append(id_to_result[id_])
            else:
                # 未找到 ID 时保留空字典占位。
                output.append({})

        logger.debug(f"Retrieved {len([r for r in output if r])} of {len(ids)} records by IDs")
        return output
