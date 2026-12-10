"""Public entry points and configuration remain valid after module relocation."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def test_new_modules_keep_project_root_and_lazy_bootstrap():
    code = """
import sys
from pathlib import Path
from src.settings import REPO_ROOT, DEFAULT_SETTINGS_PATH
import src.bootstrap
assert DEFAULT_SETTINGS_PATH == REPO_ROOT / 'config/settings.yaml'
assert DEFAULT_SETTINGS_PATH.is_file()
assert 'ragas' not in sys.modules
from src.generation.answer_generator import GroundedAnswerGenerator
from src.evaluation.runner import EvalRunner
from src.retrieval.hybrid_search import HybridSearch
from src.ingestion.loading.pdf_loader import PdfLoader
from src.ingestion.encoding.batch_processor import BatchProcessor
from src.mcp_server.response.response_builder import ResponseBuilder
"""
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

def test_root_main_delegates_without_stdout(monkeypatch, capsys):
    import main
    import src.mcp_server.server as server
    monkeypatch.setattr(server, 'main', lambda: 17)
    assert main.main() == 17
    assert capsys.readouterr().out == ''
