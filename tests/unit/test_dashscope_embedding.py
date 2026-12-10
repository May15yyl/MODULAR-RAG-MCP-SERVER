from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.providers.embedding.dashscope_embedding import DashScopeEmbedding
from src.providers.embedding.embedding_factory import EmbeddingFactory


def settings():
    return SimpleNamespace(embedding=SimpleNamespace(
        provider='dashscope', model='text-embedding-v4', dimensions=64,
        api_key=None, base_url='https://example.invalid/v1'))


def test_batch_limit_order_and_dimension():
    provider = EmbeddingFactory.create(settings(), api_key='test-only')
    client = MagicMock()
    def response(url, headers, json):
        assert url == 'https://example.invalid/v1/embeddings'
        assert json['dimensions'] == 64
        assert json['encoding_format'] == 'float'
        assert len(json['input']) <= 10
        data = [dict(index=i, embedding=[float(text)] * 64)
                for i, text in enumerate(json['input'])]
        return SimpleNamespace(status_code=200, json=lambda: {'data': data[::-1]})
    client.post.side_effect = response
    with patch('httpx.Client') as factory:
        factory.return_value.__enter__.return_value = client
        vectors = provider.embed([str(i) for i in range(23)])
    assert client.post.call_count == 3
    assert [vector[0] for vector in vectors] == list(range(23))


@pytest.mark.parametrize('data', [[], [{'index': 0, 'embedding': [0.0]}],
                                  [{'index': 1, 'embedding': [0.0] * 64}]])
def test_rejects_invalid_vectors(data):
    provider = DashScopeEmbedding(settings(), api_key='test-only')
    with patch('httpx.Client') as factory:
        response = factory.return_value.__enter__.return_value.post.return_value
        response.status_code = 200
        response.json.return_value = {'data': data}
        with pytest.raises(RuntimeError, match='Invalid Bailian'):
            provider.embed(['test'])


def test_errors_do_not_echo_response_body():
    provider = DashScopeEmbedding(settings(), api_key='test-only')
    with patch('httpx.Client') as factory:
        response = factory.return_value.__enter__.return_value.post.return_value
        response.status_code = 401
        response.text = 'sensitive response'
        with pytest.raises(RuntimeError, match='HTTP 401') as error:
            provider.embed(['test'])
        assert 'sensitive' not in str(error.value)


def test_hello_agents_key_environment(monkeypatch):
    monkeypatch.delenv('DASHSCOPE_API_KEY', raising=False)
    monkeypatch.setenv('EMBED_API_KEY', 'test-only')
    assert DashScopeEmbedding(settings()).api_key == 'test-only'
