"""生成稳定的文本块 ID，并将正文、向量和元数据写入向量库。
"""

import hashlib
from typing import List, Dict, Any, Optional

from src.types import Chunk
from src.settings import Settings
from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory


class VectorUpserter:
    """生成稳定的文本块 ID，并将正文、向量和元数据写入向量库。
    """

    def __init__(self, settings: Settings, collection_name: Optional[str] = None):
        """按设置和可选集合名调用 VectorStoreFactory.create，保存向量库实例。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            collection_name：覆盖配置的集合名。

        主要调用：VectorStoreFactory.create。
        """
        self.settings = settings
        kwargs = {}
        if collection_name:
            kwargs['collection_name'] = collection_name
        self.vector_store = VectorStoreFactory.create(settings, **kwargs)

    def upsert(
        self,
        chunks: List[Chunk],
        vectors: List[List[float]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        """将片段及其向量写入向量库；同 ID 已存在时更新，不重复插入。

        输入：chunks 是片段列表，vectors 是等长且顺序对应的向量列表；trace 可记录过程。
        输出：写入的片段 ID 列表，顺序与输入一致，后续 BM25 必须使用这些 ID 才能关联正文。
        关键调用：_generate_chunk_id 根据来源路径、块编号和正文生成稳定 ID，
        vector_store.upsert 写入向量、正文与元数据。
        空输入、数量不一致或缺少必需元数据会报错；数据库写入失败也会向上传递。"""
        # 检查文本块和向量数量一致
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match vector count ({len(vectors)})"
            )

        if not chunks:
            raise ValueError("Cannot upsert empty chunks list")

        # 生成稳定的文本块 ID 并构造记录
        records = []
        chunk_ids = []

        for chunk, vector in zip(chunks, vectors):
            # 生成确定性的文本块 ID
            chunk_id = self._generate_chunk_id(chunk)
            chunk_ids.append(chunk_id)

            # 构造存储记录
            record = {
                "id": chunk_id,
                "vector": vector,
                "metadata": {
                    **chunk.metadata,  # 保留原有全部元数据
                    "text": chunk.text,  # 保存正文以供检索
                    "chunk_id": chunk_id,  # 同时保存 ID，便于查询
                },
            }
            records.append(record)

        # 写入或更新记录，重复写入不增加副本
        try:
            self.vector_store.upsert(records, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Vector store upsert failed: {str(e)}"
            ) from e

        return chunk_ids

    def _generate_chunk_id(self, chunk: Chunk) -> str:
        """从文本块的来源路径、块序号和正文生成稳定 ID 并返回；必需元数据缺失时抛出 ValueError。

        输入：
            chunk：当前文本块。

        主要调用：hashlib.sha256。
        """
        # 检查必需的元数据
        if "source_path" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'source_path'")
        if "chunk_index" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'chunk_index'")

        source_path = chunk.metadata["source_path"]
        chunk_index = chunk.metadata["chunk_index"]

        # 计算稳定的哈希
        source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]
        content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:8]

        # 格式：{source_hash}_{index:04d}_{content_hash}
        chunk_id = f"{source_hash}_{chunk_index:04d}_{content_hash}"

        return chunk_id

    def upsert_batch(
        self,
        batches: List[tuple[List[Chunk], List[List[float]]]],
        trace: Optional[Any] = None,
    ) -> List[str]:
        """按批次顺序合并所有文本块和向量，统一调用 upsert，返回写入 ID 列表。

        输入：
            batches：文本块列表与向量列表组成的批次。
            trace：可选追踪对象。

        主要调用：self.upsert。
        """
        # 合并所有批次
        all_chunks = []
        all_vectors = []

        for chunks, vectors in batches:
            all_chunks.extend(chunks)
            all_vectors.extend(vectors)

        # 统一调用一次 upsert
        return self.upsert(all_chunks, all_vectors, trace=trace)
