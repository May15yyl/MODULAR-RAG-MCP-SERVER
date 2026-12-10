"""Smoke coverage for the public package layout."""
import importlib
import pytest

@pytest.mark.unit
@pytest.mark.parametrize("module", [
    "src", "src.settings", "src.types", "src.bootstrap",
    "src.ingestion", "src.ingestion.loading", "src.ingestion.chunking",
    "src.ingestion.chunking.splitters", "src.ingestion.encoding",
    "src.ingestion.storage", "src.ingestion.transforms",
    "src.retrieval", "src.retrieval.reranking", "src.generation",
    "src.evaluation", "src.evaluation.evaluators", "src.providers",
    "src.providers.llm", "src.providers.embedding", "src.providers.storage.vector_store",
    "src.mcp_server", "src.mcp_server.tools", "src.mcp_server.response",
    "src.dashboard", "src.observability", "src.observability.trace",
])
def test_package_import(module):
    assert importlib.import_module(module) is not None
