from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.dashboard.services import qa_service as qa
from src.types import RetrievalResult


@pytest.fixture
def backend(monkeypatch):
    chunk = RetrievalResult(chunk_id='one', score=1, text='常用的节奏型称为锣鼓点。',
                            metadata={'source_path': 'practice.pdf', 'chunk_index': 0})
    details = SimpleNamespace(results=[chunk], used_fallback=False,
                              dense_results=[chunk], sparse_results=[chunk])
    search = Mock(search=Mock(return_value=details))
    reranker = SimpleNamespace(is_enabled=False)
    build = Mock(return_value=SimpleNamespace(hybrid_search=search, reranker=reranker))
    generate = Mock(return_value={'answer': '称为锣鼓点 [C1]。', 'abstained': False,
                                  'contexts': [{'citation':'C1','id':'one','text':chunk.text,
                                                'source':'practice.pdf','chunk_index':0}],
                                  'citation_id_validity': 1., 'usage': {}})
    factory = Mock(return_value=generate)
    monkeypatch.setattr(qa, 'load_settings', lambda: object())
    monkeypatch.setattr(qa, 'build_retrieval', build)
    monkeypatch.setattr(qa, 'GroundedAnswerGenerator', factory)
    monkeypatch.setattr(qa, 'TraceCollector', lambda: Mock())
    monkeypatch.setattr(qa.DataService, 'list_collections', lambda self: ['practice'])
    return SimpleNamespace(details=details, search=search, build=build,
                           generate=generate, factory=factory, chunk=chunk)


def test_answer_uses_selected_collection_and_returns_real_evidence(backend):
    result = qa.answer_question(' 节奏型叫什么？ ', 'practice', 3)
    assert backend.build.call_args.args[1] == 'practice'
    backend.generate.assert_called_once_with('节奏型叫什么？', [backend.chunk])
    assert result.answer == '称为锣鼓点 [C1]。'
    assert result.contexts[0]['id'] == 'one'
    assert result.dense_count == result.sparse_count == 1
    assert result.elapsed_ms >= 0


def test_empty_results_do_not_call_generation(backend):
    backend.details.results = []
    result = qa.answer_question('问题', 'practice')
    assert result.abstained and not result.contexts
    backend.factory.assert_not_called()


def test_degraded_retrieval_is_visible(backend):
    backend.details.used_fallback = True
    result = qa.answer_question('问题', 'practice')
    assert any('降级' in message for message in result.warnings)


@pytest.mark.parametrize('stage', ['retrieval', 'generation'])
def test_failures_are_safe_and_distinguish_stages(backend, stage):
    target = backend.search.search if stage == 'retrieval' else backend.generate
    target.side_effect = RuntimeError('secret API response')
    with pytest.raises(qa.QuestionAnswerError) as caught:
        qa.answer_question('问题', 'practice')
    assert caught.value.stage == stage
    assert 'secret' not in str(caught.value)


@pytest.mark.parametrize('query,collection,top_k', [(' ', 'practice', 3), ('q', 'unknown', 3), ('q', 'practice', 0)])
def test_invalid_input_never_starts_retrieval(backend, query, collection, top_k):
    with pytest.raises(qa.QuestionAnswerError):
        qa.answer_question(query, collection, top_k)
    backend.build.assert_not_called()


def test_rerank_fallback_is_visible(backend):
    backend.build.return_value.reranker = SimpleNamespace(
        is_enabled=True, rerank=Mock(return_value=SimpleNamespace(results=[backend.chunk], used_fallback=True)))
    result = qa.answer_question('问题', 'practice')
    assert any('重排' in message for message in result.warnings)
    assert backend.search.search.call_args.kwargs['top_k'] == 6


def test_trace_failure_does_not_discard_answer(backend, monkeypatch):
    monkeypatch.setattr(qa, 'TraceCollector', lambda: Mock(collect=Mock(side_effect=OSError('disk'))))
    assert qa.answer_question('问题', 'practice').answer
