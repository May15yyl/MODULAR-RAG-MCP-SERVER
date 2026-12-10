"""统一组装命令行、MCP 和网页共用的检索对象。这里只连接对象，不发起模型请求；检索数量、重排及失败处理由各入口决定。"""
from dataclasses import dataclass
from typing import TYPE_CHECKING
from src.settings import Settings, resolve_path

if TYPE_CHECKING:
    from src.retrieval.hybrid_search import HybridSearch
    from src.retrieval.reranking.reranker import CoreReranker
    from src.providers.embedding.base_embedding import BaseEmbedding

@dataclass(frozen=True)
class RetrievalComponents:
    hybrid_search: "HybridSearch"
    reranker: "CoreReranker"
    embedding_client: "BaseEmbedding"


def build_retrieval(settings: Settings, collection: str, *, embedding_client=None, reranker=None) -> RetrievalComponents:
    """为一个知识库组装检索链路。

    输入：settings 是项目配置，collection 是知识库名；可复用 embedding_client 和 reranker。
    输出：RetrievalComponents，含混合检索器、重排器和向量客户端。
    关键调用：VectorStoreFactory.create 连接向量库，BM25Indexer 读取词项索引，create_hybrid_search 把双路检索连接起来。
    此函数只创建对象，不执行问题编码或搜索；每次构建都绑定指定知识库。"""
    from src.retrieval.query_processor import QueryProcessor
    from src.retrieval.hybrid_search import create_hybrid_search
    from src.retrieval.dense_retriever import create_dense_retriever
    from src.retrieval.sparse_retriever import create_sparse_retriever
    from src.retrieval.reranking.reranker import create_core_reranker
    from src.providers.storage.bm25_indexer import BM25Indexer
    from src.providers.embedding.embedding_factory import EmbeddingFactory
    from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory

    if embedding_client is None:
        embedding_client = EmbeddingFactory.create(settings)
    if reranker is None:
        reranker = create_core_reranker(settings=settings)
    store = VectorStoreFactory.create(settings, collection_name=collection)
    dense = create_dense_retriever(settings=settings, embedding_client=embedding_client, vector_store=store)
    index = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
    sparse = create_sparse_retriever(settings=settings, bm25_indexer=index, vector_store=store)
    sparse.default_collection = collection
    search = create_hybrid_search(settings=settings, query_processor=QueryProcessor(),
                                  dense_retriever=dense, sparse_retriever=sparse)
    return RetrievalComponents(search, reranker, embedding_client)
