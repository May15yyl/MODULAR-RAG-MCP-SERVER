"""
Embedding Module.

This package contains embedding components:
- Dense encoder
- Sparse encoder (BM25)
- Batch processor
"""

from src.ingestion.encoding.dense_encoder import DenseEncoder
from src.ingestion.encoding.sparse_encoder import SparseEncoder
from src.ingestion.encoding.batch_processor import BatchProcessor, BatchResult

__all__ = ["DenseEncoder", "SparseEncoder", "BatchProcessor", "BatchResult"]
