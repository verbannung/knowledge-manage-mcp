import logging
from pathlib import Path

from pydantic_settings import BaseSettings
from src.utils.log_util import logger


class Config(BaseSettings):
    """Application configuration from env or CLI args."""

    # Log settings
    log_level: str = "INFO"
    log_file: str | None = None

    # Knowledge base paths (required)
    knowledge_paths: list[Path]

    # Embedding provider
    embedding_provider: str = "ollama"

    # Ollama settings
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3-embedding"


_config: Config | None = None


def init_config(**kwargs) -> Config:
    global _config
    _config = Config(**kwargs)
    return _config


def get_config() -> Config:
    if _config is None:
        logger.error("Config not initialized. Call init_config() first.")
        raise RuntimeError("Config not initialized. Call init_config() first.")
    return _config
