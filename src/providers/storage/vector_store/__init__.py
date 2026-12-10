"""
Vector Store Module.

This package contains vector store abstractions and implementations:
- Base vector store class
- Vector store factory
- Implementations (Chroma, etc.)
"""

from src.providers.storage.vector_store.base_vector_store import BaseVectorStore
from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory

# Auto-register ChromaStore provider
try:
    from src.providers.storage.vector_store.chroma_store import ChromaStore
    VectorStoreFactory.register_provider('chroma', ChromaStore)
except ImportError:
    # ChromaDB not installed, skip registration
    pass

__all__ = [
    'BaseVectorStore',
    'VectorStoreFactory',
    'ChromaStore',
]
