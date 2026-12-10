"""Offline CLI regression checks: no configuration secrets or live corpus access."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import evaluate
from src import bootstrap
from src import settings


@pytest.fixture
def offline_evaluation(monkeypatch, tmp_path):
    config = settings.Settings(
        llm=settings.LLMSettings("fake", "test", 0.5, 100),
        embedding=settings.EmbeddingSettings("fake", "test", 3),
        vector_store=settings.VectorStoreSettings("fake", str(tmp_path), "demo"),
        retrieval=settings.RetrievalSettings(5, 5, 3, 60),
        rerank=settings.RerankSettings(True, "fake", "test", 3),
        evaluation=settings.EvaluationSettings(True, "custom", ["hit_rate", "mrr"]),
        observability=settings.ObservabilitySettings("INFO", False, "unused", False),
    )
    monkeypatch.setattr(settings, "load_settings", lambda: config)
    monkeypatch.setattr(evaluate, "fingerprint_collection", lambda name: ("corpus", {"c1"}))
    monkeypatch.setattr(evaluate.importlib.metadata, "version", lambda name: "test-version")
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({
        "collection": "demo", "corpus_sha256": "corpus", "split": "dev",
        "test_cases": [{"query": "q", "case_id": "one", "expected_chunk_ids": ["c1"]}],
    }), encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(evaluate.sys, "argv", [
        "evaluate", "--test-set", str(path), "--output", str(output), "--retrieval-only", "--json",
    ])
    return path, output


@pytest.mark.parametrize("fail", [False, True])
def test_json_progress_metadata_and_failure_exit(offline_evaluation, monkeypatch, capsys, fail):
    path, output = offline_evaluation

    class Search:
        def search(self, *, query, top_k, return_details):
            assert (query, top_k, return_details) == ("q", 3, True)
            print("dependency output")
            if fail:
                raise RuntimeError("private failure")
            return [{"chunk_id": "c1", "text": "evidence"}]

    def build(config, collection):
        assert collection == "demo"
        assert config.rerank.enabled is False
        assert config.llm.temperature == 0
        return SimpleNamespace(hybrid_search=Search())

    monkeypatch.setattr(bootstrap, "build_retrieval", build)
    assert evaluate.main() == (1 if fail else 0)
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data == json.loads(output.read_text(encoding="utf-8"))
    assert data["failed_queries"] == int(fail)
    assert data["query_count"] == 1
    assert "1/1 one:" in captured.err
    assert "dependency output" in captured.err
    assert "private failure" not in captured.out + captured.err
    assert data["metadata"]["dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["metadata"]["corpus_sha256"] == "corpus"
    assert len(data["metadata"]["code_sha256"]) == 64
    assert data["metadata"]["generation_enabled"] is False


def test_existing_output_is_preserved_before_dependencies(offline_evaluation, monkeypatch):
    _, output = offline_evaluation
    output.write_text("existing report", encoding="utf-8")

    def unexpected_access(*args):
        pytest.fail("Existing report must be rejected before configuration or corpus access")

    monkeypatch.setattr(settings, "load_settings", unexpected_access)
    monkeypatch.setattr(evaluate, "fingerprint_collection", unexpected_access)
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    assert output.read_text(encoding="utf-8") == "existing report"
