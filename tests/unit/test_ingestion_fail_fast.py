from unittest.mock import MagicMock
import pytest
from src.types import Chunk, Document
from src.ingestion.encoding.batch_processor import BatchProcessor
from src.ingestion.encoding.dense_encoder import DenseEncoder
from src.ingestion.pipeline import IngestionPipeline
from src.providers.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.vector_upserter import VectorUpserter


def stat(cid, terms=None):
    terms = {"shared": 1} if terms is None else terms
    return {"chunk_id": cid, "term_frequencies": terms, "doc_length": sum(terms.values())}


def pipeline(tmp_path):
    p = IngestionPipeline.__new__(IngestionPipeline)
    p.collection, p.force = "test", False
    p.integrity_checker = MagicMock()
    p.integrity_checker.compute_sha256.return_value = "hash"
    p.integrity_checker.should_skip.return_value = False
    p.loader = MagicMock()
    image = tmp_path / "image.png"
    image.touch()
    p.loader.load.return_value = Document(id="doc_content_hash", text="content", metadata={"source_path": "a.pdf", "images": [{"id": "img", "path": str(image)}]})
    chunks = [Chunk(id=str(i), text=f"chunk {i}", metadata={"source_path": "a.pdf", "chunk_index": i}) for i in range(6)]
    p.chunker = MagicMock()
    p.chunker.split_document.return_value = chunks
    for name in ("chunk_refiner", "metadata_enricher", "image_captioner"):
        transform = MagicMock()
        transform.transform.side_effect = lambda chunks, trace: chunks
        setattr(p, name, transform)
    dense, sparse = MagicMock(), MagicMock()
    dense.encode.side_effect = lambda chunks, trace=None: [[float(c.id), 1.] for c in chunks]
    sparse.encode.side_effect = lambda chunks, trace=None: [stat(c.id) for c in chunks]
    p.batch_processor = BatchProcessor(dense, sparse, batch_size=2)
    p.vector_upserter = MagicMock()
    p.vector_upserter.upsert.side_effect = lambda chunks, vectors, trace: [VectorUpserter._generate_chunk_id(None, c) for c in chunks]
    p.bm25_indexer = BM25Indexer(str(tmp_path / "bm25"))
    p.image_storage = MagicMock()
    return p


@pytest.mark.parametrize("encoder", ["dense_encoder", "sparse_encoder"])
def test_middle_batch_failure_stops_document_before_storage(tmp_path, encoder):
    p = pipeline(tmp_path)
    enc = getattr(p.batch_processor, encoder)
    real = enc.encode.side_effect
    def fail(chunks, trace=None):
        if chunks[0].id == "2":
            raise RuntimeError("middle batch failed")
        return real(chunks, trace)
    enc.encode.side_effect = fail
    result = p.run("a.pdf")
    assert not result.success and "middle batch failed" in result.error
    assert enc.encode.call_count == 2
    p.vector_upserter.upsert.assert_not_called()
    p.image_storage.register_image.assert_not_called()
    p.integrity_checker.mark_failed.assert_called_once()
    p.integrity_checker.mark_success.assert_not_called()


@pytest.mark.parametrize("malformation", ["dense_count", "sparse_count", "alignment", "dimensions"])
def test_invalid_encoding_stops_before_storage(tmp_path, malformation):
    p = pipeline(tmp_path)
    if malformation == "dense_count":
        p.batch_processor.dense_encoder.encode.side_effect = lambda chunks, trace=None: [[1.]]
    elif malformation == "dimensions":
        p.batch_processor.dense_encoder.encode.side_effect = lambda chunks, trace=None: [[1.] if c.id == "2" else [1., 2.] for c in chunks]
    else:
        p.batch_processor.sparse_encoder.encode.side_effect = lambda chunks, trace=None: [stat("wrong")] if malformation == "sparse_count" else [stat(c.id) for c in reversed(chunks)]
    result = p.run("a.pdf")
    assert not result.success
    p.vector_upserter.upsert.assert_not_called()


@pytest.mark.parametrize("hash_fails", [True, False])
def test_failure_history_never_masks_original(tmp_path, hash_fails):
    p = pipeline(tmp_path)
    if hash_fails:
        p.integrity_checker.compute_sha256.side_effect = RuntimeError("original")
    else:
        p.loader.load.side_effect = RuntimeError("original")
    p.integrity_checker.mark_failed.side_effect = RuntimeError("history unavailable")
    result = p.run("a.pdf")
    assert not result.success and result.error == "original"


@pytest.mark.parametrize("failure_stage", ["bm25", "images"])
def test_partial_storage_retry_keeps_exact_ids_and_other_documents(tmp_path, failure_stage):
    p = pipeline(tmp_path)
    p.bm25_indexer.add_documents([stat("other", {"shared": 2, "other": 1}), stat("empty", {})], collection="test")
    records = {}
    def upsert(chunks, vectors, trace):
        ids = [VectorUpserter._generate_chunk_id(None, c) for c in chunks]
        records.update({cid: (c.text, v) for cid, c, v in zip(ids, chunks, vectors)})
        return ids
    p.vector_upserter.upsert.side_effect = upsert
    if failure_stage == "bm25":
        real = p.bm25_indexer.add_documents
        p.bm25_indexer.add_documents = MagicMock(side_effect=RuntimeError("storage failed"))
    else:
        p.image_storage.register_image.side_effect = RuntimeError("storage failed")
    result = p.run("a.pdf")
    assert not result.success and len(records) == 6
    p.integrity_checker.mark_success.assert_not_called()
    if failure_stage == "bm25":
        p.image_storage.register_image.assert_not_called()
        p.bm25_indexer.add_documents = real
    p.image_storage.register_image.side_effect = None
    for _ in range(2):
        # A new indexer emulates a process restart between attempts.
        p.bm25_indexer = BM25Indexer(str(tmp_path / "bm25"))
        assert p.run("a.pdf").success
        assert len(records) == 6
        assert p.bm25_indexer._metadata["num_docs"] == 8
        assert p.bm25_indexer._metadata["avg_doc_length"] == 9 / 8
        postings = p.bm25_indexer._index["shared"]["postings"]
        assert len(postings) == 7
        assert {x["chunk_id"] for x in postings} == set(records) | {"other"}
        assert p.bm25_indexer._index["other"]["postings"] == [{"chunk_id": "other", "tf": 1, "doc_length": 3}]


def test_remove_then_add_does_not_resurrect_deleted_document(tmp_path):
    index = BM25Indexer(str(tmp_path))
    index.build([stat("delete_0", {"shared": 1, "unique": 2}), stat("keep", {"shared": 2}), stat("empty", {})])
    assert index.remove_document("delete_")
    assert index._metadata["avg_doc_length"] == 1
    index.add_documents([stat("new")])
    assert index._metadata["num_docs"] == 3
    assert "unique" not in index._index
    assert {p["chunk_id"] for p in index._index["shared"]["postings"]} == {"keep", "new"}


def test_dense_default_passes_whole_business_batch_to_provider():
    embedding = MagicMock()
    chunks = [Chunk(id=str(i), text="text", metadata={"source_path": "a.pdf"}) for i in range(201)]
    embedding.embed.return_value = [[1., 2.]] * len(chunks)
    assert len(DenseEncoder(embedding).encode(chunks)) == len(chunks)
    embedding.embed.assert_called_once()
