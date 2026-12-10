"""分批协调向量编码与 BM25 词频统计，校验两种输出与原块对应。
"""

from typing import List, Dict, Any, Optional, Tuple
import time
from dataclasses import dataclass

from src.types import Chunk
from src.ingestion.encoding.dense_encoder import DenseEncoder
from src.ingestion.encoding.sparse_encoder import SparseEncoder


@dataclass
class BatchResult:
    """分批编码结果，包含向量、词频统计、块数量和处理耗时。
    """
    dense_vectors: List[List[float]]
    sparse_stats: List[Dict[str, Any]]
    batch_count: int
    total_time: float
    successful_chunks: int
    failed_chunks: int


class BatchProcessor:
    """分批协调向量编码与 BM25 词频统计，校验两种输出与原块对应。
    """

    def __init__(
        self,
        dense_encoder: DenseEncoder,
        sparse_encoder: SparseEncoder,
        batch_size: int = 100,
    ):
        """保存两种编码器和批大小；批大小必须为正数。 初始化实例，无返回值。

        输入：
            dense_encoder：向量编码器。
            sparse_encoder：词频编码器。
            batch_size：每批文本块数量。
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder
        self.batch_size = batch_size

    def process(
        self,
        chunks: List[Chunk],
        trace: Optional[Any] = None,
    ) -> BatchResult:
        """分批把正文片段转换为向量和关键词统计。

        输入：chunks 是按顺序排列的 Chunk 列表，trace 可收集编码阶段信息。
        输出：BatchResult，其中 dense_vectors 与 sparse_stats 都和输入片段一一对应。
        关键调用：dense_encoder.encode 负责向量，sparse_encoder.encode 负责分词及词频。
        任何批次失败就停止；结果数量等校验通过后才返回。此处不写索引，后续存储阶段才落库。"""
        if not chunks:
            raise ValueError("Cannot process empty chunks list")

        start_time = time.perf_counter()

        # 将文本块分批
        batches = self._create_batches(chunks)
        batch_count = len(batches)

        # 处理所有批次
        dense_vectors: List[List[float]] = []
        sparse_stats: List[Dict[str, Any]] = []
        successful_chunks = 0
        failed_chunks = 0

        for batch_idx, batch in enumerate(batches):
            batch_start = time.perf_counter()

            try:
                batch_dense = self.dense_encoder.encode(batch, trace=trace)
                batch_sparse = self.sparse_encoder.encode(batch, trace=trace)
                self.validate_outputs(batch, batch_dense, batch_sparse)
                if dense_vectors and len(batch_dense[0]) != len(dense_vectors[0]):
                    raise RuntimeError("Inconsistent vector dimensions across batches")
                # 仅在两种编码结果均通过校验后保存该批次结果
                dense_vectors.extend(batch_dense)
                sparse_stats.extend(batch_sparse)
                successful_chunks += len(batch)
            except Exception as e:
                if trace:
                    try:
                        trace.record_stage(
                            f"batch_{batch_idx}_error",
                            {"error": str(e), "batch_size": len(batch)},
                        )
                    except Exception:
                        pass  # 记录追踪信息失败不能掩盖编码错误
                raise

            batch_duration = time.perf_counter() - batch_start

            # 有追踪对象时记录批次耗时
            if trace:
                trace.record_stage(
                    f"batch_{batch_idx}",
                    {
                        "batch_size": len(batch),
                        "duration_seconds": batch_duration,
                        "chunks_processed": len(batch)
                    }
                )

        total_time = time.perf_counter() - start_time

        # 记录整体处理统计
        if trace:
            trace.record_stage(
                "batch_processing",
                {
                    "total_chunks": len(chunks),
                    "batch_count": batch_count,
                    "batch_size": self.batch_size,
                    "successful_chunks": successful_chunks,
                    "failed_chunks": failed_chunks,
                    "total_time_seconds": total_time
                }
            )

        return BatchResult(
            dense_vectors=dense_vectors,
            sparse_stats=sparse_stats,
            batch_count=batch_count,
            total_time=total_time,
            successful_chunks=successful_chunks,
            failed_chunks=failed_chunks
        )

    @staticmethod
    def validate_outputs(chunks, dense_vectors, sparse_stats) -> None:
        """检查向量、词频记录与输入块数量一致，向量非空且维度一致，并按位置核对词频记录的 chunk_id；不满足时抛出 RuntimeError，通过时无返回值。

        输入：
            chunks：按原文顺序排列的文本块。
            dense_vectors：与文本块对应的向量列表。
            sparse_stats：与文本块对应的词频记录。
        """
        if len(dense_vectors) != len(chunks) or len(sparse_stats) != len(chunks):
            raise RuntimeError("Encoding count mismatch: every chunk needs dense and sparse output")
        if not dense_vectors or not dense_vectors[0]:
            raise RuntimeError("Embedding vectors must not be empty")
        dimension = len(dense_vectors[0])
        for chunk, vector, stat in zip(chunks, dense_vectors, sparse_stats):
            if len(vector) != dimension:
                raise RuntimeError("Inconsistent vector dimensions")
            if stat.get("chunk_id") != chunk.id:
                raise RuntimeError(f"Sparse output alignment mismatch for chunk {chunk.id}")

    def _create_batches(self, chunks: List[Chunk]) -> List[List[Chunk]]:
        """按实例的 batch_size 切分输入块列表，返回保持原顺序的批次列表。

        输入：
            chunks：按原文顺序排列的文本块。
        """
        batches = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batches.append(batch)
        return batches

    def get_batch_count(self, total_chunks: int) -> int:
        """根据文本块总数和 batch_size 向上取整，返回批次数。

        输入：
            total_chunks：文本块总数。
        """
        if total_chunks <= 0:
            return 0
        return (total_chunks + self.batch_size - 1) // self.batch_size
