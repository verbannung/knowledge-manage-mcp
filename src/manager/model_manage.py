from langchain_ollama import OllamaEmbeddings

from src.config import get_config
from src.utils.log_util import logger


class ModelManage:
    """Manages Ollama embedding model. Singleton."""

    _instance: "ModelManage | None" = None

    def __init__(self) -> None:
        self.model_name = get_config().ollama_model
        self.embeddings = OllamaEmbeddings(
            base_url=get_config().ollama_base_url,
            model=self.model_name,
        )
        logger.info(f"Using Ollama embedding model: {self.model_name}")

    @classmethod
    def get_instance(cls) -> "ModelManage":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance


model_manage = ModelManage.get_instance()