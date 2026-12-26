import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docquery.ingest import chunk_documents, load_samples  # noqa: E402
from docquery.retrieval import Index  # noqa: E402


@pytest.fixture(scope="session")
def docs():
    return load_samples(ROOT / "sample_docs")


@pytest.fixture(scope="session")
def index(docs):
    return Index(chunk_documents(docs))
