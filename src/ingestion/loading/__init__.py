"""
Loader Module.

This package contains document loader components:
- Base loader class
- PDF loader
- File integrity checker
"""

from src.ingestion.loading.base_loader import BaseLoader
from src.ingestion.loading.pdf_loader import PdfLoader
from src.ingestion.loading.file_integrity import FileIntegrityChecker, SQLiteIntegrityChecker

__all__ = [
    "BaseLoader",
    "PdfLoader",
    "FileIntegrityChecker",
    "SQLiteIntegrityChecker",
]
