"""Render migrated pages against an isolated temporary knowledge base."""
from pathlib import Path
from dataclasses import replace
import pytest
import yaml

@pytest.mark.parametrize('page', ['overview', 'data_browser', 'ingestion_manager', 'ingestion_traces', 'query_traces', 'evaluation_panel'])
def test_migrated_page_renders_without_live_storage(page, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import src.settings as config
    raw = yaml.safe_load((Path(__file__).resolve().parents[2] / 'config/settings.yaml').read_text(encoding='utf-8'))
    settings = config.Settings.from_dict(raw)
    settings = replace(settings, vector_store=replace(settings.vector_store, persist_directory=str(tmp_path / 'chroma')))
    monkeypatch.setattr(config, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(config, 'load_settings', lambda *a, **kw: settings)
    import src.dashboard.services.config_service as service
    monkeypatch.setattr(service, 'load_settings', lambda *a, **kw: settings)
    app = AppTest.from_string(f'from src.dashboard.pages.{page} import render\nrender()', default_timeout=15)
    app.run()
    assert not app.exception, list(app.exception)
