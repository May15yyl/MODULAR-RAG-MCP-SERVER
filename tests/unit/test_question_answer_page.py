from unittest.mock import Mock
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from src.dashboard.services import qa_service as qa
from src.dashboard.pages import question_answer as page


@pytest.fixture
def setup_page(monkeypatch):
    monkeypatch.setattr(page.DataService, 'list_collections', lambda self: ['demo_zh', 'cmrc_practice'])
    result = SimpleNamespace(query='节奏型叫什么？', collection='cmrc_practice',
        answer='称为锣鼓点 [C1]。', abstained=False, elapsed_ms=1000,
        dense_count=1, sparse_count=1, warnings=[],
        contexts=[{'citation':'C1','id':'one','source':'practice.pdf','chunk_index':0,'text':'常用的节奏型称为锣鼓点。'}])
    call = Mock(return_value=result)
    monkeypatch.setattr(page, 'answer_question', call)
    app = AppTest.from_string('from src.dashboard.pages.question_answer import render\nrender()', default_timeout=15).run()
    return app, call


def test_submit_shows_answer_evidence_and_rerun_does_not_recall(setup_page):
    app, call = setup_page
    assert app.selectbox[0].value == 'cmrc_practice'
    assert not call.called
    app.text_area[0].input('节奏型叫什么？')
    app.button[0].click().run()
    assert not app.exception
    assert any('锣鼓点' in el.value for el in app.markdown)
    assert any('常用的节奏型' in el.value for el in app.text)
    app.run()
    call.assert_called_once_with('节奏型叫什么？', 'cmrc_practice', 3)
    app.selectbox[0].select('demo_zh').run()
    assert not any('称为锣鼓点' in el.value for el in app.markdown)
    assert call.call_count == 1


def test_error_clears_previous_answer(setup_page):
    app, call = setup_page
    app.text_area[0].input('节奏型叫什么？')
    app.button[0].click().run()
    call.side_effect = qa.QuestionAnswerError('generation', '回答生成失败')
    app.button[0].click().run()
    assert app.error and not app.exception
    assert not any('称为锣鼓点' in el.value for el in app.markdown)


def test_no_collections_disables_question_flow(monkeypatch):
    monkeypatch.setattr(page.DataService, 'list_collections', lambda self: [])
    app = AppTest.from_string('from src.dashboard.pages.question_answer import render\nrender()').run()
    assert app.info and not app.button and not app.exception
