"""Shared construction must preserve collection isolation and index freshness."""
from dataclasses import replace
from pathlib import Path
import yaml
from src.settings import Settings

class LocalEmbedding:
    def embed(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

def test_shared_retrieval_uses_project_paths_and_isolates_collections(tmp_path, monkeypatch):
    from src.bootstrap import build_retrieval
    import src.settings as config
    settings = Settings.from_dict(yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8")))
    settings = replace(settings, vector_store=replace(settings.vector_store, persist_directory=str(tmp_path / "chroma")))
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    elsewhere = tmp_path / "other"; elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    embedding = LocalEmbedding()
    first = build_retrieval(settings, "alpha", embedding_client=embedding)
    second = build_retrieval(settings, "bravo", embedding_client=embedding, reranker=first.reranker)
    assert first.embedding_client is embedding
    assert second.reranker is first.reranker
    assert first.reranker.is_enabled is False
    dense = first.hybrid_search.dense_retriever
    sparse = first.hybrid_search.sparse_retriever
    assert sparse.bm25_indexer.index_dir == tmp_path / "data/db/bm25/alpha"
    assert second.hybrid_search.sparse_retriever.default_collection == "bravo"
    dense.vector_store.upsert([{"id": "alpha-one", "vector": [1.0, 0.0], "metadata": {"text": "alpha evidence", "source_path": "a.pdf"}}])
    assert [r.chunk_id for r in dense.retrieve("alpha")] == ["alpha-one"]
    assert second.hybrid_search.dense_retriever.retrieve("alpha") == []
    assert sparse.retrieve(["alpha"]) == []
    # A separate ingestion/index writer becomes visible without recreating the retriever.
    from src.providers.storage.bm25_indexer import BM25Indexer
    writer = BM25Indexer(str(tmp_path / "data/db/bm25/alpha"))
    writer.add_documents([{"chunk_id": "alpha-one", "term_frequencies": {"alpha": 1}, "doc_length": 1}], collection="alpha")
    assert [r.chunk_id for r in sparse.retrieve(["alpha"])] == ["alpha-one"]
