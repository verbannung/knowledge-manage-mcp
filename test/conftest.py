import pytest
from pathlib import Path

FIXTURE_PATH = Path(__file__).parent / "fixture" / "sample_kb"


def pytest_configure(config):
    from src.config import init_config

    knowledge_dir = FIXTURE_PATH / ".knowledge"
    knowledge_dir.mkdir(exist_ok=True)

    init_config(
        knowledge_paths=[FIXTURE_PATH],
        ollama_model="qwen3-embedding:8b",
    )